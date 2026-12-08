"""Unit and live Metal toolchain tests for offline AGX register/spill checker (M9.18, G32)."""

from __future__ import annotations

import io
import json
import pathlib
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from aminfer_tools.agx_check import (
    DEFAULT_KERNEL_MANIFEST,
    G30_KERNEL_MANIFEST,
    G34_KERNEL_MANIFEST,
    SCHEMA_VERSION,
    VALID_AGX_SUITES,
    AgxCheckError,
    AgxKernelMetrics,
    AgxMetadataError,
    FunctionConstant,
    KernelSpec,
    build_mtl4_pipeline_script,
    has_metal_toolchain,
    parse_agx_gpu_metadata,
    parse_arches,
    parse_macho64_sections,
    parse_metal_tt_macho,
    resolve_kernel_manifest,
    run_agx_register_check,
    select_kernels,
)
from aminfer_tools.cli import main as cli_main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _pack_fb_table(
    fields: list[tuple[int, int, bytes]],
    trailing_blobs: bytes = b"",
) -> bytes:
    """Build a standalone little-endian FlatBuffer table with its vtable right before it.

    `fields` is a list of `(slot_idx, align_unused, raw_4byte_value)`.
    Offsets to trailing blobs must already account for the table size.
    """
    max_slot = max((slot for slot, _, _ in fields), default=-1)
    vtable_len = 4 + 2 * (max_slot + 1)
    obj_len = 4 + 4 * len(fields)
    slots = [0] * (max_slot + 1)
    payload = bytearray()
    for idx, (slot, _align, raw) in enumerate(fields):
        assert len(raw) == 4
        slots[slot] = 4 + 4 * idx
        payload.extend(raw)

    vtable = bytearray(struct.pack("<HH", vtable_len, obj_len))
    for s in slots:
        vtable.extend(struct.pack("<H", s))
    pad = (-len(vtable)) % 4
    vtable.extend(b"\x00" * pad)

    table_start = len(vtable)
    vtable_rel = table_start  # vtable is at offset 0
    table = bytearray(struct.pack("<i", vtable_rel)) + payload + trailing_blobs
    return bytes(vtable) + bytes(table)


def _build_synthetic_agx_metadata(
    *,
    gpr: int | None = 42,
    uniform_gpr: int | None = 32,
    stack_spill_bytes: int | None = 0,
    ti_spill_bytes: int | None = 0,
    threadgroup_mem_bytes: int | None = 0,
    entry_symbol: str | None = "agc.main",
    include_common: bool = True,
    include_compute: bool = True,
) -> bytes:
    """Construct a valid-layout `AGCCodeGenerator.CompileReply` FlatBuffer fixture."""
    # Build ComputeKernelInfo sub-buffer
    comp_bytes = b""
    if include_compute:
        comp_fields: list[tuple[int, int, bytes]] = []
        str_blob = b""
        if entry_symbol is not None:
            encoded = entry_symbol.encode("utf-8")
            str_blob = struct.pack("<I", len(encoded)) + encoded + b"\x00"
            # slot 1 will be at table + 4; relative offset from (table + 4) to trailing str_blob
            # table has 1 field => obj_len = 8 => trailing starts at table + 8 => rel = 4
            comp_fields.append((1, 4, struct.pack("<I", 4)))
        comp_bytes = _pack_fb_table(comp_fields, str_blob)

    # Build ShaderInfo sub-buffer
    common_bytes = b""
    if include_common:
        sh_fields: list[tuple[int, int, bytes]] = []
        if gpr is not None:
            sh_fields.append((0, 4, struct.pack("<I", gpr)))
        if uniform_gpr is not None:
            sh_fields.append((1, 4, struct.pack("<I", uniform_gpr)))
        if stack_spill_bytes is not None:
            sh_fields.append((14, 4, struct.pack("<I", stack_spill_bytes)))
        if threadgroup_mem_bytes is not None:
            sh_fields.append((28, 4, struct.pack("<I", threadgroup_mem_bytes)))
        if ti_spill_bytes is not None:
            sh_fields.append((31, 4, struct.pack("<I", ti_spill_bytes)))
        common_bytes = _pack_fb_table(sh_fields)

    # Root table: slot 0 -> common_info, slot 3 -> compute_info
    root_slots_count = 4
    root_vtable_len = 4 + 2 * root_slots_count
    root_fields_count = (1 if include_common else 0) + (1 if include_compute else 0)
    root_obj_len = 4 + 4 * root_fields_count

    # Compute child table entry offsets inside each sub-buffer
    def _table_entry_in(sub: bytes) -> int:
        # In _pack_fb_table, vtable is at 0, vtable_len = u16(sub, 0), padded to 4
        vt_len = struct.unpack_from("<H", sub, 0)[0]
        return vt_len + ((-vt_len) % 4)

    root_table_off = 4 + root_vtable_len + ((-root_vtable_len) % 4)
    trailing_start = root_table_off + root_obj_len

    # Place common_bytes then comp_bytes right after root table
    common_sub_off = trailing_start
    comp_sub_off = common_sub_off + len(common_bytes)

    root_vtable = bytearray(struct.pack("<HH", root_vtable_len, root_obj_len))
    root_body = bytearray(struct.pack("<i", root_table_off - 4))
    next_field_rel = 4

    slot_offsets = [0, 0, 0, 0]
    if include_common:
        slot_offsets[0] = next_field_rel
        common_target = common_sub_off + _table_entry_in(common_bytes)
        field_pos = root_table_off + next_field_rel
        root_body.extend(struct.pack("<I", common_target - field_pos))
        next_field_rel += 4
    if include_compute:
        slot_offsets[3] = next_field_rel
        comp_target = comp_sub_off + _table_entry_in(comp_bytes)
        field_pos = root_table_off + next_field_rel
        root_body.extend(struct.pack("<I", comp_target - field_pos))
        next_field_rel += 4

    for s in slot_offsets:
        root_vtable.extend(struct.pack("<H", s))
    pad = (-len(root_vtable)) % 4
    root_vtable.extend(b"\x00" * pad)

    header = struct.pack("<I", root_table_off)
    out = header + bytes(root_vtable) + bytes(root_body) + common_bytes + comp_bytes
    assert len(header) + len(root_vtable) == root_table_off
    return out


def _build_macho64(sections: list[tuple[str, str, bytes]]) -> bytes:
    """Build a minimal 64-bit little-endian Mach-O file containing one `LC_SEGMENT_64`."""
    nsects = len(sections)
    seg_cmd_size = 72 + 80 * nsects
    header_size = 32
    data_start = header_size + seg_cmd_size

    cursor = data_start
    sec_headers = bytearray()
    sec_payloads = bytearray()
    for seg_name, sect_name, data in sections:
        sec_headers.extend(
            struct.pack(
                "<16s16sQQIIIIIIII",
                sect_name.encode("ascii").ljust(16, b"\x00")[:16],
                seg_name.encode("ascii").ljust(16, b"\x00")[:16],
                cursor,
                len(data),
                cursor,
                4,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        sec_payloads.extend(data)
        cursor += len(data)

    mach_header = struct.pack(
        "<IIIIIIII", 0xFEEDFACF, 0x01000013, 403, 1, 1, seg_cmd_size, 0, 0
    )
    seg_cmd = struct.pack(
        "<II16sQQQQIIII",
        0x19,
        seg_cmd_size,
        b"__TEXT".ljust(16, b"\x00"),
        0,
        len(sec_payloads),
        data_start,
        len(sec_payloads),
        5,
        5,
        nsects,
        0,
    )
    return mach_header + seg_cmd + bytes(sec_headers) + bytes(sec_payloads)


def _build_full_metal_tt_fixture(
    *,
    gpr: int | None = 42,
    uniform_gpr: int | None = 32,
    stack_spill_bytes: int | None = 0,
    ti_spill_bytes: int | None = 0,
    threadgroup_mem_bytes: int | None = 0,
    text_bytes: int = 1024,
    entry_symbol: str | None = "agc.main",
) -> bytes:
    md = _build_synthetic_agx_metadata(
        gpr=gpr,
        uniform_gpr=uniform_gpr,
        stack_spill_bytes=stack_spill_bytes,
        ti_spill_bytes=ti_spill_bytes,
        threadgroup_mem_bytes=threadgroup_mem_bytes,
        entry_symbol=entry_symbol,
    )
    inner = _build_macho64(
        [
            ("__TEXT", "__text", b"\x90" * text_bytes),
            ("__GPU_METADATA", "__compute", md),
        ]
    )
    return _build_macho64([("__TEXT", "__compute", inner)])


class AgxMetadataParserTests(unittest.TestCase):
    def test_zero_spill_fixture_including_omitted_default_zero_slots(self) -> None:
        macho = _build_full_metal_tt_fixture(
            gpr=35,
            uniform_gpr=20,
            stack_spill_bytes=None,
            ti_spill_bytes=None,
            threadgroup_mem_bytes=None,
            text_bytes=3200,
        )
        metrics = parse_metal_tt_macho(macho)
        self.assertEqual(metrics.gpr, 35)
        self.assertEqual(metrics.uniform_gpr, 20)
        self.assertEqual(metrics.stack_spill_bytes, 0)
        self.assertEqual(metrics.ti_spill_bytes, 0)
        self.assertEqual(metrics.threadgroup_mem_bytes, 0)
        self.assertEqual(metrics.text_bytes, 3200)
        self.assertEqual(metrics.entry_symbol, "agc.main")

    def test_spilling_fixture_extracts_exact_spill_and_local_mem(self) -> None:
        macho = _build_full_metal_tt_fixture(
            gpr=96,
            uniform_gpr=64,
            stack_spill_bytes=224,
            ti_spill_bytes=32,
            threadgroup_mem_bytes=128,
            text_bytes=15066,
        )
        metrics = parse_metal_tt_macho(macho)
        self.assertEqual(
            metrics,
            AgxKernelMetrics(
                gpr=96,
                uniform_gpr=64,
                stack_spill_bytes=224,
                ti_spill_bytes=32,
                threadgroup_mem_bytes=128,
                text_bytes=15066,
                entry_symbol="agc.main",
            ),
        )

    def test_missing_or_corrupt_metadata_fails_closed(self) -> None:
        # Bad magic / truncated Mach-O
        with self.assertRaises(AgxMetadataError):
            parse_macho64_sections(b"\x00\x00\x00\x00")
        with self.assertRaises(AgxMetadataError):
            parse_macho64_sections(
                struct.pack("<IIIIIIII", 0xCAFEBABE, 1, 0, 0, 0, 0, 0, 0)
            )

        # Outer Mach-O missing __TEXT,__compute
        outer_no_compute = _build_macho64([("__TEXT", "__reflection", b"abc")])
        with self.assertRaises(AgxMetadataError):
            parse_metal_tt_macho(outer_no_compute)

        # Inner Mach-O missing __GPU_METADATA,__compute
        inner_no_md = _build_macho64([("__TEXT", "__text", b"\x00" * 64)])
        with self.assertRaises(AgxMetadataError):
            parse_metal_tt_macho(_build_macho64([("__TEXT", "__compute", inner_no_md)]))

        # Inner Mach-O missing __TEXT,__text
        md_ok = _build_synthetic_agx_metadata()
        inner_no_text = _build_macho64([("__GPU_METADATA", "__compute", md_ok)])
        with self.assertRaises(AgxMetadataError):
            parse_metal_tt_macho(
                _build_macho64([("__TEXT", "__compute", inner_no_text)])
            )

        # FlatBuffer missing gpr / uniform_gpr / compute_info / common_info
        with self.assertRaises(AgxMetadataError):
            parse_agx_gpu_metadata(
                _build_synthetic_agx_metadata(gpr=None, uniform_gpr=20), text_bytes=100
            )
        with self.assertRaises(AgxMetadataError):
            parse_agx_gpu_metadata(
                _build_synthetic_agx_metadata(gpr=0, uniform_gpr=20), text_bytes=100
            )
        with self.assertRaises(AgxMetadataError):
            parse_agx_gpu_metadata(
                _build_synthetic_agx_metadata(gpr=32, uniform_gpr=None), text_bytes=100
            )
        with self.assertRaises(AgxMetadataError):
            parse_agx_gpu_metadata(
                _build_synthetic_agx_metadata(include_compute=False), text_bytes=100
            )
        with self.assertRaises(AgxMetadataError):
            parse_agx_gpu_metadata(
                _build_synthetic_agx_metadata(include_common=False), text_bytes=100
            )
        with self.assertRaises(AgxMetadataError):
            parse_agx_gpu_metadata(
                _build_synthetic_agx_metadata(entry_symbol=""), text_bytes=100
            )
        # Truncated FlatBuffer
        with self.assertRaises(AgxMetadataError):
            parse_agx_gpu_metadata(md_ok[:16], text_bytes=100)


class AgxCliAndGateTests(unittest.TestCase):
    def test_manifest_covers_19_baseline_kernels(self) -> None:
        self.assertEqual(len(DEFAULT_KERNEL_MANIFEST), 19)
        specs = {spec.label: spec for spec in DEFAULT_KERNEL_MANIFEST}
        self.assertEqual(len(specs), 19)
        self.assertIn("ami_qwen4_hc_stage1_batch", specs)
        self.assertIn("ami_moe_gate_up_swiglu", specs)
        self.assertIn("ami_qwen4_hc_stage2_batch", specs)
        self.assertIn("dflash2_grouped_conv", specs)
        fc11_bf16 = FunctionConstant(11, "uint", 1)
        for stage1_label in ("ami_qwen4_hc_stage1_batch", "ami_qwen4_hc_stage1_gemv"):
            self.assertIn(fc11_bf16, specs[stage1_label].function_constants)
        for stage2_label in ("ami_qwen4_hc_stage2_batch", "qwen4_hc_stage2_gemv_q4"):
            self.assertNotIn(
                11, [fc.index for fc in specs[stage2_label].function_constants]
            )

    def test_g30_manifest_and_all_suite_cover_all_8_short_suffix_kernels(self) -> None:
        self.assertIn("g30", VALID_AGX_SUITES)
        self.assertEqual(len(G30_KERNEL_MANIFEST), 8)
        self.assertEqual(resolve_kernel_manifest("g30"), G30_KERNEL_MANIFEST)
        self.assertEqual(resolve_kernel_manifest("baseline"), DEFAULT_KERNEL_MANIFEST)

        expected = {
            "moe_ss_gu_q4": ("ami_moe_short_suffix_gate_up_mma", 0),
            "moe_ss_gu_q3": ("ami_moe_short_suffix_gate_up_mma", 1),
            "moe_ss_gu_q2": ("ami_moe_short_suffix_gate_up_mma", 2),
            "moe_ss_gu_iq3": ("ami_moe_short_suffix_gate_up_mma", 3),
            "moe_ss_dn_q4": ("ami_moe_short_suffix_down_mma", 0),
            "moe_ss_dn_q3": ("ami_moe_short_suffix_down_mma", 1),
            "moe_ss_dn_q2": ("ami_moe_short_suffix_down_mma", 2),
            "moe_ss_dn_iq3": ("ami_moe_short_suffix_down_mma", 3),
        }
        g30_by_label = {spec.label: spec for spec in G30_KERNEL_MANIFEST}
        self.assertEqual(set(g30_by_label.keys()), set(expected.keys()))
        for label, (kname, fmt_idx) in expected.items():
            spec = g30_by_label[label]
            self.assertEqual(spec.metal_file, "src/kernels/moe_ffn.metal")
            self.assertEqual(spec.kernel_name, kname)
            self.assertEqual(spec.max_spill_bytes, 0)
            self.assertEqual(
                spec.function_constants,
                (FunctionConstant(8, "u32", fmt_idx),),
            )

        all_specs = resolve_kernel_manifest("all")
        all_labels = {spec.label for spec in all_specs}
        self.assertEqual(len(all_specs), len(all_labels))
        self.assertTrue(set(expected.keys()).issubset(all_labels))
        self.assertEqual(len(all_specs), 47)

    def test_g34_manifest_and_all_suite_cover_c1_c3_d1_dequant_kernels(self) -> None:
        self.assertIn("g34", VALID_AGX_SUITES)
        self.assertEqual(len(G34_KERNEL_MANIFEST), 12)
        self.assertEqual(resolve_kernel_manifest("g34"), G34_KERNEL_MANIFEST)
        self.assertEqual(len(DEFAULT_KERNEL_MANIFEST), 19)

        expected_labels = {
            "dequant_gemv_q3",
            "fused_quad_gemv_q3",
            "dequant_gemv_batch_q3",
            "fused_quad_gemv_batch_q3",
            "dequant_gemv_batch16_q4",
            "dequant_gemv_batch16_q3",
            "dequant_gemv_batch16_q2",
            "fused_quad_gemv_batch16_q4",
            "fused_quad_gemv_batch16_q3",
            "fused_quad_gemv_batch16_q2",
            "dequant_gemm_wide_q4",
            "dequant_gemm_wide_q3",
        }
        g34_by_label = {spec.label: spec for spec in G34_KERNEL_MANIFEST}
        self.assertEqual(set(g34_by_label.keys()), expected_labels)
        for label, spec in g34_by_label.items():
            self.assertEqual(spec.metal_file, "src/kernels/dequant_gemm.metal", msg=label)
            self.assertEqual(spec.max_spill_bytes, 0, msg=label)

        all_labels = {spec.label for spec in resolve_kernel_manifest("all")}
        self.assertTrue(expected_labels.issubset(all_labels))

    def test_parse_arches_and_kernel_filter(self) -> None:
        self.assertEqual(parse_arches(None), ("applegpu_g16g",))
        self.assertEqual(
            parse_arches(["applegpu_g16g,applegpu_g13g", "applegpu_g16g"]),
            ("applegpu_g16g", "applegpu_g13g"),
        )
        with self.assertRaises(ValueError):
            parse_arches([",,,"])

        matched = select_kernels(DEFAULT_KERNEL_MANIFEST, "stage1")
        self.assertEqual(
            [m.label for m in matched],
            ["ami_qwen4_hc_stage1_batch", "ami_qwen4_hc_stage1_gemv"],
        )
        with self.assertRaises(ValueError):
            select_kernels(DEFAULT_KERNEL_MANIFEST, "does_not_exist_xyz")

    def test_build_mtl4_pipeline_script_serializes_function_constants(self) -> None:
        script = build_mtl4_pipeline_script(
            pathlib.Path("/tmp/test.metallib"),
            "ami_gdn_decode",
            (FunctionConstant(0, "u32", 128), FunctionConstant(1, "bool", True)),
        )
        fdescs = script["function_descriptors"]
        assert isinstance(fdescs, dict)
        spec_list = fdescs["specialized_function_descriptors"]
        assert isinstance(spec_list, list)
        cvals = spec_list[0]["constant_values"]
        self.assertEqual(cvals[0]["id"]["data"], 0)
        self.assertEqual(cvals[0]["value_type"], "ConstantUInt")
        self.assertEqual(cvals[0]["value"]["data"], 128)
        self.assertEqual(cvals[1]["id"]["data"], 1)
        self.assertEqual(cvals[1]["value_type"], "ConstantBool")
        self.assertIs(cvals[1]["value"]["data"], True)

    def test_cli_gate_exit_codes_report_only_json_and_filter(self) -> None:
        fake_manifest = (
            KernelSpec(
                "k_clean", "src/kernels/dflare_gpu.metal", "dflash2_grouped_conv"
            ),
            KernelSpec(
                "k_spill", "src/kernels/hybrid_ops.metal", "ami_qwen4_hc_stage1_batch"
            ),
        )

        def fake_lower(
            _lib: pathlib.Path, spec: KernelSpec, arch: str, _wd: pathlib.Path
        ) -> AgxKernelMetrics:
            if spec.label == "k_spill":
                return AgxKernelMetrics(96, 64, 224, 32, 128, 15066)
            return AgxKernelMetrics(15, 32, 0, 32, 0, 1626)

        with (
            mock.patch(
                "aminfer_tools.agx_check.DEFAULT_KERNEL_MANIFEST", fake_manifest
            ),
            mock.patch(
                "aminfer_tools.agx_check.has_metal_toolchain", return_value=True
            ),
            mock.patch(
                "aminfer_tools.agx_check._resolve_macos_sdk_path",
                return_value=pathlib.Path("/tmp"),
            ),
            mock.patch(
                "aminfer_tools.agx_check._compile_metal_to_metallib",
                side_effect=lambda src, out, sdk: out,
            ),
            mock.patch(
                "aminfer_tools.agx_check._lower_pipeline_with_metal_tt",
                side_effect=fake_lower,
            ),
        ):
            # Default --max-spill 0 fails closed with exit 1
            out = io.StringIO()
            with redirect_stdout(out):
                rc_fail = cli_main(
                    ["check-agx-registers", "--repo-root", str(REPO_ROOT), "--json"]
                )
            self.assertEqual(rc_fail, 1)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
            self.assertFalse(payload["all_passed"])
            self.assertEqual(payload["exit_code"], 1)
            self.assertEqual(payload["checked_count"], 2)
            self.assertEqual(payload["passed_count"], 1)
            self.assertEqual(payload["failed_count"], 1)

            # --report-only exits 0 while still marking all_passed=False
            out_rep = io.StringIO()
            with redirect_stdout(out_rep):
                rc_rep = cli_main(
                    [
                        "check-agx-registers",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--report-only",
                        "--json",
                    ]
                )
            self.assertEqual(rc_rep, 0)
            rep_payload = json.loads(out_rep.getvalue())
            self.assertFalse(rep_payload["all_passed"])
            self.assertEqual(rep_payload["exit_code"], 0)

            # --max-spill 224 passes
            out_allow = io.StringIO()
            with redirect_stdout(out_allow):
                rc_allow = cli_main(
                    [
                        "check-agx-registers",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--max-spill",
                        "224",
                    ]
                )
            self.assertEqual(rc_allow, 0)
            self.assertIn("ALL PASS", out_allow.getvalue())

            # --kernel filter selects only k_clean -> passes at --max-spill 0
            out_filt = io.StringIO()
            with redirect_stdout(out_filt):
                rc_filt = cli_main(
                    [
                        "check-agx-registers",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--kernel",
                        "k_clean",
                        "--json",
                    ]
                )
            self.assertEqual(rc_filt, 0)
            filt_payload = json.loads(out_filt.getvalue())
            self.assertEqual(filt_payload["checked_count"], 1)
            self.assertEqual(filt_payload["results"][0]["label"], "k_clean")

            # Unknown --kernel filter fails closed with exit 2
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_none = cli_main(
                    [
                        "check-agx-registers",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--kernel",
                        "nope",
                    ]
                )
            self.assertEqual(rc_none, 2)

    def test_report_only_still_fails_closed_on_toolchain_or_metadata_error(
        self,
    ) -> None:
        with (
            mock.patch(
                "aminfer_tools.agx_check.has_metal_toolchain", return_value=True
            ),
            mock.patch(
                "aminfer_tools.agx_check._resolve_macos_sdk_path",
                return_value=pathlib.Path("/tmp"),
            ),
            mock.patch(
                "aminfer_tools.agx_check._compile_metal_to_metallib",
                side_effect=lambda src, out, sdk: out,
            ),
            mock.patch(
                "aminfer_tools.agx_check._lower_pipeline_with_metal_tt",
                side_effect=AgxMetadataError("missing __GPU_METADATA"),
            ),
        ):
            err = io.StringIO()
            with redirect_stderr(err):
                rc = cli_main(
                    [
                        "check-agx-registers",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--kernel",
                        "dflash2_grouped_conv",
                        "--report-only",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("missing __GPU_METADATA", err.getvalue())

        with (
            mock.patch(
                "aminfer_tools.agx_check.has_metal_toolchain", return_value=False
            ),
            self.assertRaises(AgxCheckError),
        ):
            run_agx_register_check(repo_root=REPO_ROOT)

    def test_justfile_contains_check_agx_recipe(self) -> None:
        just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
        self.assertIn("check-agx *args:", just_text)
        self.assertIn("aminfer-tools check-agx-registers", just_text)

    def test_help_includes_check_agx_registers(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as ctx:
            cli_main(["check-agx-registers", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        text = out.getvalue()
        for flag in (
            "--arch",
            "--kernel",
            "--max-spill",
            "--report-only",
            "--json",
            "--repo-root",
        ):
            self.assertIn(flag, text)


@unittest.skipUnless(has_metal_toolchain(), "xcrun metal / metal-tt not available")
class LiveMetalToolchainAgxTests(unittest.TestCase):
    def test_live_zero_spill_kernel_gdn_conv1d_silu_and_dflash2(self) -> None:
        report = run_agx_register_check(
            arches=["applegpu_g16g"],
            kernel_filter="dflash2_grouped_conv",
            max_spill=0,
            repo_root=REPO_ROOT,
        )
        self.assertEqual(report.exit_code, 0)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.results), 1)
        m = report.results[0].metrics
        self.assertGreater(m.gpr, 0)
        self.assertGreater(m.text_bytes, 0)
        self.assertEqual(m.stack_spill_bytes, 0)

        rep2 = run_agx_register_check(
            arches=["applegpu_g16g"],
            kernel_filter="gdn_conv1d_silu",
            max_spill=0,
            repo_root=REPO_ROOT,
        )
        self.assertEqual(rep2.exit_code, 0)
        m2 = rep2.results[0].metrics
        self.assertGreater(m2.gpr, 0)
        self.assertGreater(m2.text_bytes, 0)
        self.assertEqual(m2.stack_spill_bytes, 0)

    def test_live_full_19_kernel_baseline_matches_audit(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli_main(
                [
                    "check-agx-registers",
                    "--arch",
                    "applegpu_g16g",
                    "--repo-root",
                    str(REPO_ROOT),
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["checked_count"], 19)
        self.assertEqual(payload["passed_count"], 19)
        self.assertEqual(payload["failed_count"], 0)
        self.assertEqual(payload["exit_code"], 0)
        self.assertTrue(payload["all_passed"])

        by_label = {row["label"]: row for row in payload["results"]}
        self.assertEqual(len(by_label), 19)
        for label, row in by_label.items():
            self.assertGreater(row["gpr"], 0, msg=label)
            self.assertLessEqual(row["gpr"], 96, msg=label)
            self.assertGreater(row["text_bytes"], 0, msg=label)
            self.assertEqual(row["stack_spill_bytes"], 0, msg=label)
            self.assertTrue(row["passed"], msg=label)

        for watched in (
            "ami_qwen4_hc_stage1_batch",
            "ami_moe_gate_up_swiglu",
            "ami_qwen4_hc_stage2_batch",
            "ami_qwen4_hc_stage1_gemv",
            "ami_moe_down_proj",
        ):
            self.assertIn(watched, by_label)
            self.assertEqual(by_label[watched]["stack_spill_bytes"], 0, msg=watched)
            self.assertLessEqual(by_label[watched]["gpr"], 96, msg=watched)
            self.assertTrue(by_label[watched]["passed"], msg=watched)

        for stage1_label in ("ami_qwen4_hc_stage1_batch", "ami_qwen4_hc_stage1_gemv"):
            self.assertIn(
                {"index": 11, "kind": "uint", "value": 1},
                by_label[stage1_label]["function_constants"],
            )

    def test_live_g30_suite_zero_spill_on_g16g_and_g13g(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli_main(
                [
                    "check-agx-registers",
                    "--suite",
                    "g30",
                    "--arch",
                    "applegpu_g16g,applegpu_g13g",
                    "--repo-root",
                    str(REPO_ROOT),
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["checked_count"], 16)
        self.assertEqual(payload["passed_count"], 16)
        self.assertEqual(payload["failed_count"], 0)
        self.assertEqual(payload["exit_code"], 0)
        self.assertTrue(payload["all_passed"])
        for row in payload["results"]:
            self.assertEqual(row["stack_spill_bytes"], 0, msg=row["label"])
            self.assertLessEqual(row["threadgroup_mem_bytes"], 16384, msg=row["label"])
            if row["arch"] == "applegpu_g16g":
                self.assertLessEqual(row["gpr"], 96, msg=row["label"])
            self.assertTrue(row["passed"], msg=row["label"])

    def test_live_g34_suite_zero_spill_on_g16g_and_g13g(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli_main(
                [
                    "check-agx-registers",
                    "--suite",
                    "g34",
                    "--arch",
                    "applegpu_g16g,applegpu_g13g",
                    "--repo-root",
                    str(REPO_ROOT),
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["checked_count"], 24)
        self.assertEqual(payload["passed_count"], 24)
        self.assertEqual(payload["failed_count"], 0)
        self.assertEqual(payload["exit_code"], 0)
        self.assertTrue(payload["all_passed"])
        for row in payload["results"]:
            self.assertEqual(row["stack_spill_bytes"], 0, msg=row["label"])
            if row["arch"] == "applegpu_g16g":
                self.assertLessEqual(row["gpr"], 96, msg=row["label"])
            self.assertTrue(row["passed"], msg=row["label"])


if __name__ == "__main__":
    unittest.main()
