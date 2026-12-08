"""End-to-end verification tests for the zero-dependency Python ctypes SDK (C17/C21).

Generates a tiny temporary synthetic Qwen3 `.amf` bundle inside `TMPDIR` using
the offline `tools` generator (cleaned up unconditionally in `tearDownClass`),
and verifies:
  1. Zero third-party runtime dependencies & clean `libaminfer.dylib` linkage.
  2. Native BPE tokenization (`W5` Qwen & DeepSeek dialects), `count_tokens`, `detokenize`.
  3. Co-tenant `wired_budget_bytes` ceiling & `R9` live zero-swap RAM rejection.
  4. Synchronous & streaming generation releasing the Python GIL across native steps,
     deterministic seed replay, and callback stop.
  5. Read-only zero-copy `memoryview` over `logits` (`fp16`/`fp32`) and `hidden_states`
     (PEP 3118 buffer-protocol compatible, zero copy verified by pointer/value parity).
  6. Native `embed()` (`last_token`/`mean`/`cls`, Matryoshka `dimensions` slicing, L2 norm)
     and `rerank()` (`logit_diff`/`prob_yes`/`raw_logit`).
  7. Cooperative `CancelToken` cancellation without modifying POSIX signal handlers.
  8. Zero-copy `VisionInput` (`CVPixelBufferRef` / `IOSurfaceRef` / `IOSurfaceID`) ingress (`G14`).
  9. Repeated `Engine` create/destroy cycles leaving `0` swapouts and stable wired memory.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import pathlib
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))
TOOLS_SRC = REPO_ROOT / "tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from aminfer_tools.amf import (  # noqa: E402
    NO_EXPERT,
    NO_LAYER,
    DType as AmfDType,
    TensorKind,
    split_cold_media,
)
from aminfer_tools.synth import (  # noqa: E402
    Qwen3SynthConfig,
    Qwen4SynthConfig,
    _plan_qwen3_tensors,
    _TensorPlan,
    _write_planned_amf,
    bytes_to_unicode,
    generate_qwen3_bundle,
    generate_qwen4_bundle,
)

import aminfer  # noqa: E402
from aminfer import (  # noqa: E402
    AMI_SDK_ABI_VERSION,
    BudgetExceededError,
    CancelledError,
    CancelToken,
    Dialect,
    DraftMode,
    DType,
    Engine,
    FinishReason,
    GenerateParams,
    GenerationConfig,
    InvalidArgumentError,
    PoolingMode,
    RerankMode,
    Tokenizer,
    VisionFormat,
    VisionInput,
)
from aminfer._bindings import (  # noqa: E402
    AMI_SDK_DRAFT_DMTP,
    AMI_SDK_EFFORT_CUSTOM_FLOAT,
    AMI_SDK_EFFORT_DEFAULT,
    AMI_SDK_EFFORT_HIGH,
    AMI_SDK_EFFORT_MAX,
    AMI_SDK_EFFORT_MEDIUM,
    AMI_SDK_EFFORT_MINIMAL,
    AMI_SDK_EFFORT_NO_THINK,
    AMI_SDK_EFFORT_NONE,
    AMI_SDK_EFFORT_LOW,
    AMI_SDK_EFFORT_XHIGH,
    AMI_SDK_ERR_ABI_MISMATCH,
    AMI_SDK_ERR_BUSY,
    AMI_SDK_ERR_FORMAT,
    AMI_SDK_ERR_IO,
    AMI_SDK_ERR_UNSUPPORTED,
    AminferError,
    BusyError,
    EngineOptionsC,
    GenParamsC,
    SpecOptionsC,
    SpecStatsC,
    find_libaminfer,
    load_lib,
)
from aminfer.engine import (  # noqa: E402
    ReasoningEffort,
    RerankMode,
    VisionFormat,
    _coerce_draft_mode,
)


def _make_deepseek_tokenizer_json() -> str:
    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    vocab["<|im_start|>"] = 256
    vocab["<|im_end|>"] = 257
    payload = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": 256, "content": "<|im_start|>", "special": True},
            {"id": 257, "content": "<|im_end|>", "special": True},
        ],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"\p{N}{1,3}"}},
            ],
        },
    }
    return json.dumps(payload)


def _require_bin_enabled() -> bool:
    return os.environ.get("AMINFER_REQUIRE_BIN", "0").strip() == "1"


def _require_or_skip_libaminfer() -> str:
    try:
        lib_path = find_libaminfer()
        load_lib(lib_path)
        return lib_path
    except (FileNotFoundError, OSError) as exc:
        if _require_bin_enabled():
            raise RuntimeError(
                f"libaminfer.dylib is required when AMINFER_REQUIRE_BIN=1: {exc}"
            ) from exc
        raise unittest.SkipTest(
            f"libaminfer.dylib not available: {exc} (set AMINFER_REQUIRE_BIN=1 to require)"
        ) from exc


class TestAminferPythonSdk(unittest.TestCase):
    tmp_dir: pathlib.Path
    amf_path: pathlib.Path
    config_path: pathlib.Path
    tokenizer_path: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        _require_or_skip_libaminfer()
        cls.tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="aminfer_py_sdk_test_"))
        cfg = Qwen3SynthConfig(
            model_id="sdk-tiny-qwen3",
            model_type="qwen3",
            quant_bits=4,
            group_size=64,
            vocab_size=320,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            intermediate_size=256,
            moe_intermediate_size=0,
            num_experts=0,
            num_experts_per_tok=0,
            tie_word_embeddings=False,
            embed_f16=True,
        )
        bundle = generate_qwen3_bundle(cls.tmp_dir, cfg, seed=1234)
        cls.amf_path = bundle.amf_path
        cls.config_path = bundle.config_path
        cls.tokenizer_path = bundle.tokenizer_path

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_01_dylib_linkage_and_abi_version(self) -> None:
        lib_path = find_libaminfer()
        lib = load_lib(lib_path)
        self.assertEqual(int(lib.ami_sdk_abi_version()), AMI_SDK_ABI_VERSION)
        ver = lib.ami_sdk_version_string().decode("utf-8")
        self.assertTrue(ver.startswith("0.7."))

        if sys.platform == "darwin":
            otool = subprocess.run(
                ["otool", "-L", lib_path],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertNotIn("Python", otool)
            self.assertNotIn("libpython", otool)
            self.assertIn("Metal.framework", otool)
            self.assertIn("IOKit.framework", otool)
            self.assertIn("IOSurface.framework", otool)

    def test_02_native_bpe_tokenizer_qwen_and_deepseek(self) -> None:
        with Tokenizer.from_file(self.tokenizer_path) as qtok:
            self.assertEqual(qtok.dialect, Dialect.QWEN)
            self.assertEqual(qtok.vocab_size, 320)
            text = "<|im_start|>Hello Apple Silicon 42!<|im_end|>"
            count = qtok.count_tokens(text)
            ids = qtok.tokenize(text)
            self.assertEqual(len(ids), count)
            self.assertGreater(count, 2)
            self.assertEqual(qtok.detokenize(ids, skip_special_tokens=False), text)
            self.assertEqual(qtok.detokenize(ids, skip_special_tokens=True), "Hello Apple Silicon 42!")

        with Tokenizer.from_json(_make_deepseek_tokenizer_json()) as dtok:
            self.assertEqual(dtok.dialect, Dialect.DEEPSEEK)
            self.assertEqual(dtok.vocab_size, 258)
            self.assertEqual(dtok.special_token_id("<|im_start|>"), 256)
            sample = "<|im_start|>DeepSeek 12345<|im_end|>"
            ids = dtok.tokenize(sample)
            self.assertEqual(ids[0], 256)
            self.assertEqual(ids[-1], 257)
            self.assertEqual(dtok.detokenize(ids, skip_special_tokens=True), "DeepSeek 12345")

    def test_03_cotenant_budget_and_r9_live_ram_guards(self) -> None:
        with self.assertRaises(BudgetExceededError):
            Engine(
                self.amf_path,
                max_seq_len=64,
                wired_budget_bytes=16 * 1024,
                startup_canary=False,
            )

        with self.assertRaises(BudgetExceededError):
            Engine(
                self.amf_path,
                max_seq_len=64,
                strict_live_ram=True,
                live_reclaimable_override_bytes=64 * 1024,
                live_safety_margin_bytes=32 * 1024,
                startup_canary=False,
            )

    def test_04_end_to_end_generate_stream_views_embed_rerank_cancel_vision(self) -> None:
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        with Engine(
            self.amf_path,
            max_seq_len=512,
            startup_canary=False,
        ) as engine:
            stats = engine.stats
            self.assertFalse(stats.is_graph_model)
            self.assertEqual(stats.vocab_size, 320)
            self.assertEqual(stats.hidden_size, 128)
            self.assertEqual(stats.num_layers, 2)
            self.assertGreater(stats.total_wired_bytes, stats.sdk_wired_bytes)
            self.assertIsNotNone(engine.tokenizer)

            # 1. Tokenize + synchronous greedy generation + deterministic replay.
            prompt = "Hello aminfer C17 SDK"
            prompt_ids = engine.tokenize(prompt)
            self.assertGreater(len(prompt_ids), 0)

            cfg_greedy = GenerationConfig(max_tokens=6, temperature=0.0, ignore_eos=True)
            out1 = engine.generate(prompt, cfg_greedy)
            out2 = engine.generate(prompt, cfg_greedy)
            self.assertEqual(out1.generated_tokens, 6)
            self.assertEqual(out1.token_ids, out2.token_ids)
            self.assertEqual(out1.finish_reason, FinishReason.LENGTH)

            # 2. Streaming generator interface + callback stop.
            chunks = list(engine.stream(prompt, cfg_greedy))
            streamed_text = "".join(c.text for c in chunks)
            self.assertEqual(streamed_text, out1.text)

            seen_steps: list[int] = []
            stopped_out = engine.generate(
                prompt,
                cfg_greedy,
                on_chunk=lambda ch: (seen_steps.append(ch.step_index), len(seen_steps) < 2)[1],
            )
            self.assertEqual(stopped_out.finish_reason, FinishReason.CALLBACK_STOP)
            self.assertLessEqual(stopped_out.generated_tokens, 2)

            # 3. Sampled generation with explicit seed replay & penalties.
            cfg_samp = GenerationConfig(
                max_tokens=5,
                temperature=0.8,
                top_p=0.9,
                top_k=32,
                min_p=0.05,
                repetition_penalty=1.1,
                seed=999,
                ignore_eos=True,
            )
            s1 = engine.generate(prompt_ids, cfg_samp)
            s2 = engine.generate(prompt_ids, cfg_samp)
            self.assertEqual(s1.token_ids, s2.token_ids)
            self.assertEqual(s1.seed_used, 999)

            # 4. Read-only zero-copy memoryview over fp32 & fp16 logits and hidden_states.
            engine.prefill(prompt_ids, compute_logits=True, reset_kv_cache=True)
            logits_f32 = engine.logits_view(DType.F32)
            logits_f16 = engine.logits_view("f16")
            self.assertTrue(logits_f32.readonly)
            self.assertTrue(logits_f16.readonly)
            self.assertEqual(logits_f32.shape, (320,))
            self.assertEqual(logits_f16.shape, (320,))
            self.assertEqual(logits_f32.nbytes, 320 * 4)
            self.assertEqual(logits_f16.nbytes, 320 * 2)
            # Verify buffer-protocol zero-copy unpacking matches f16 <-> f32 values.
            val0_f32 = struct.unpack_from("<f", logits_f32.tobytes(), 0)[0]
            val0_f16 = struct.unpack_from("<e", logits_f16.tobytes(), 0)[0]
            self.assertAlmostEqual(val0_f32, val0_f16, places=4)
            with self.assertRaises(TypeError):
                logits_f32[0] = 0.0  # type: ignore[index]

            hidden_f32 = engine.hidden_states_view("f32", normalized=True)
            hidden_raw_f16 = engine.hidden_states_view("f16", normalized=False)
            self.assertTrue(hidden_f32.readonly)
            self.assertEqual(hidden_f32.shape, (128,))
            self.assertEqual(hidden_raw_f16.shape, (128,))

            # 5. Native embeddings (`last_token`, `mean`, `cls`, Matryoshka slice, L2 norm).
            emb_last = engine.embed(prompt, pooling=PoolingMode.LAST_TOKEN, normalize=True)
            emb_mean_32 = engine.embed(prompt, pooling="mean", dimensions=32, normalize=True)
            emb_cls_16 = engine.embed(prompt_ids, pooling=PoolingMode.CLS, dimensions=16, normalize=False)
            self.assertEqual(len(emb_last), 128)
            self.assertEqual(len(emb_mean_32), 32)
            self.assertEqual(len(emb_cls_16), 16)
            self.assertAlmostEqual(sum(x * x for x in emb_last), 1.0, places=4)
            self.assertAlmostEqual(sum(x * x for x in emb_mean_32), 1.0, places=4)

            batch_embs = engine.embed(["apple silicon", "metal 4"], pooling="mean", dimensions=64)
            self.assertEqual(len(batch_embs), 2)
            self.assertEqual(len(batch_embs[0]), 64)

            # 6. Native cross-encoder rerank (`prob_yes` & `logit_diff`).
            ranked = engine.rerank(
                "unified memory inference",
                ["Metal 4 zero-copy IOSurface", "unrelated banana recipe"],
                mode=RerankMode.PROB_YES,
            )
            self.assertEqual(len(ranked), 2)
            self.assertGreaterEqual(ranked[0].score, ranked[1].score)
            for item in ranked:
                self.assertGreaterEqual(item.score, 0.0)
                self.assertLessEqual(item.score, 1.0)

            # 7. Cooperative CancelToken (both pre-cancelled and cross-thread cancellation).
            with CancelToken() as ctok:
                self.assertFalse(ctok.is_cancelled)
                ctok.cancel()
                self.assertTrue(ctok.is_cancelled)
                with self.assertRaises(CancelledError):
                    engine.generate(prompt, GenerationConfig(max_tokens=8, cancel_token=ctok))
                ctok.reset()
                self.assertFalse(ctok.is_cancelled)

                # Verify GIL release & concurrent thread responsiveness during native decode.
                bg_ticks = 0
                done_flag = threading.Event()

                def _ticker() -> None:
                    nonlocal bg_ticks
                    while not done_flag.is_set():
                        bg_ticks += 1
                        if bg_ticks >= 5:
                            break

                t = threading.Thread(target=_ticker)
                t.start()
                out_ok = engine.generate(
                    prompt, GenerationConfig(max_tokens=4, ignore_eos=True, cancel_token=ctok)
                )
                done_flag.set()
                t.join(timeout=2.0)
                self.assertEqual(out_ok.generated_tokens, 4)
                self.assertGreater(bg_ticks, 0)

            # 8. Zero-copy VisionInput (`CVPixelBufferRef` / `IOSurfaceRef` / `IOSurfaceID`, G14).
            with VisionInput.create_iosurface(engine, 32, 32, fmt=VisionFormat.BGRA8) as vis_src:
                with vis_src.lock_plane(0, read_only=False) as plane_mv:
                    self.assertEqual(plane_mv.shape[0], 32)
                    plane_mv[0, 0] = 200
                    plane_mv[0, 1] = 120
                    plane_mv[0, 2] = 60
                    plane_mv[0, 3] = 255

                info_src = vis_src.info
                self.assertTrue(info_src.zero_copy_verified)
                self.assertTrue(info_src.is_page_aligned)
                self.assertGreater(info_src.iosurface_id, 0)

                with (
                    VisionInput.from_iosurface_id(engine, info_src.iosurface_id) as vis_id,
                    VisionInput.from_iosurface(engine, vis_src.iosurface_ptr) as vis_surf,
                    VisionInput.from_cvpixelbuffer(engine, vis_src.cvpixelbuffer_ptr) as vis_pb,
                ):
                    self.assertEqual(vis_id.info.base_address, info_src.base_address)
                    self.assertEqual(vis_surf.info.base_address, info_src.base_address)
                    self.assertEqual(vis_pb.info.base_address, info_src.base_address)
                    self.assertTrue(vis_pb.info.zero_copy_verified)

                    # F21.3: text-only bundle without vision weights must fail cleanly.
                    with self.assertRaises(AminferError) as vis_ctx:
                        engine.prefill_vision(
                            vis_id,
                            prefix=prompt_ids[:2],
                            suffix=prompt_ids[2:4],
                            patch_size=16,
                            spatial_merge=2,
                            t_patch=1,
                        )
                    self.assertEqual(vis_ctx.exception.status, AMI_SDK_ERR_UNSUPPORTED)

        # Signal handlers must remain completely untouched by libaminfer.dylib.
        self.assertIs(signal.getsignal(signal.SIGINT), prev_sigint)
        self.assertIs(signal.getsignal(signal.SIGTERM), prev_sigterm)

    def test_05_repeated_create_destroy_zero_wired_leak(self) -> None:
        # Warm up Metal 4 framework caches once, then verify repeated create/destroy loops
        # incur zero swapouts and do not ratchet wired/heap memory upward across cycles.
        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as warm:
            warm.prefill([1, 2, 3], compute_logits=True)

        vm_before = Engine.host_vm_snapshot()
        wired_footprint_per_engine = 0

        for _ in range(5):
            with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as eng:
                wired_footprint_per_engine = eng.stats.total_wired_bytes
                _ = eng.generate([1, 2, 3], GenerationConfig(max_tokens=2, ignore_eos=True))

        vm_after = Engine.host_vm_snapshot()
        self.assertGreater(wired_footprint_per_engine, 0)
        self.assertEqual(vm_after.swapouts, vm_before.swapouts)
        # Process malloc heap in-use delta must stay bounded far below one engine's wired footprint
        # (confirming every WiredArena munlock + Objective-C autorelease pool drained cleanly).
        heap_growth = vm_after.phys_footprint_bytes - vm_before.phys_footprint_bytes
        self.assertLess(heap_growth, wired_footprint_per_engine)

    def test_06_reasoning_effort_and_c17_parameter_bounds_hardening(self) -> None:
        lib = load_lib()
        self.assertEqual(ctypes.sizeof(GenParamsC), 136)
        self.assertEqual(int(Dialect.INKLING2), 2)
        self.assertEqual(int(Dialect.HY4), 3)

        # 1. reasoning_effort mapping parity (`None`, tiers, floats in [0.0, 0.99]).
        tier_cases = [
            (None, AMI_SDK_EFFORT_DEFAULT, 0.0),
            ("default", AMI_SDK_EFFORT_DEFAULT, 0.0),
            ("none", AMI_SDK_EFFORT_NONE, 0.0),
            ("no_think", AMI_SDK_EFFORT_NO_THINK, 0.0),
            ("no-think", AMI_SDK_EFFORT_NO_THINK, 0.0),
            ("minimal", AMI_SDK_EFFORT_MINIMAL, 0.0),
            ("low", AMI_SDK_EFFORT_LOW, 0.0),
            ("medium", AMI_SDK_EFFORT_MEDIUM, 0.0),
            ("HIGH", AMI_SDK_EFFORT_HIGH, 0.0),
            ("xhigh", AMI_SDK_EFFORT_XHIGH, 0.0),
            ("max", AMI_SDK_EFFORT_MAX, 0.0),
            (ReasoningEffort.MEDIUM, AMI_SDK_EFFORT_MEDIUM, 0.0),
        ]
        for effort_in, exp_enum, exp_val in tier_cases:
            c_gp = GenerationConfig(reasoning_effort=effort_in).to_c(lib)
            self.assertEqual(int(c_gp.reasoning_effort), exp_enum)
            self.assertAlmostEqual(float(c_gp.reasoning_effort_value), exp_val, places=5)

        for fval in (0, 0.0, 0.35, 0.99):
            c_gp = GenerationConfig(reasoning_effort=fval).to_c(lib)
            self.assertEqual(int(c_gp.reasoning_effort), AMI_SDK_EFFORT_CUSTOM_FLOAT)
            self.assertAlmostEqual(float(c_gp.reasoning_effort_value), float(fval), places=5)

        # 2. Invalid reasoning_effort & C17 sampling/integer parameter rejection.
        invalid_configs: list[dict[str, object]] = [
            {"max_tokens": -1},
            {"max_tokens": 1 << 32},
            {"max_tokens": True},
            {"max_tokens": 1.5},
            {"top_k": -1},
            {"top_k": 1 << 32},
            {"top_k": False},
            {"stop_token_ids": (-1,)},
            {"stop_token_ids": (1 << 32,)},
            {"stop_token_ids": (True,)},
            {"stop_token_ids": tuple(range(9))},
            {"temperature": -0.01},
            {"temperature": math.nan},
            {"temperature": math.inf},
            {"temperature": True},
            {"top_p": 0.0},
            {"top_p": -0.5},
            {"top_p": 1.01},
            {"top_p": math.nan},
            {"top_p": math.inf},
            {"min_p": -0.01},
            {"min_p": 1.0},
            {"min_p": 1.5},
            {"min_p": math.nan},
            {"min_p": math.inf},
            {"repetition_penalty": 0.0},
            {"repetition_penalty": -1.0},
            {"repetition_penalty": math.nan},
            {"repetition_penalty": math.inf},
            {"presence_penalty": math.nan},
            {"presence_penalty": math.inf},
            {"presence_penalty": 1e40},
            {"frequency_penalty": math.nan},
            {"frequency_penalty": -math.inf},
            {"reasoning_effort": True},
            {"reasoning_effort": "ultra"},
            {"reasoning_effort": -0.01},
            {"reasoning_effort": 1.0},
            {"reasoning_effort": math.nan},
            {"reasoning_effort": math.inf},
            {"reasoning_effort": ReasoningEffort.CUSTOM_FLOAT},
        ]
        for kwargs in invalid_configs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(InvalidArgumentError):
                    GenerationConfig(**kwargs).to_c(lib)  # type: ignore[arg-type]

        # min_p == 0.0 and valid boundary values must succeed.
        ok_gp = GenerationConfig(max_tokens=0, min_p=0.0, top_p=1.0, temperature=0.0, reasoning_effort=0.99).to_c(lib)
        self.assertEqual(int(ok_gp.max_tokens), 0)

        # 3. End-to-end Engine checks: max_tokens=0 clean return (no OOB slice) + token ID validation.
        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as engine:
            zero_text_out = engine.generate("Hello", GenerationConfig(max_tokens=0, reasoning_effort="no_think"))
            self.assertEqual(zero_text_out.generated_tokens, 0)
            self.assertEqual(zero_text_out.token_ids, ())
            self.assertEqual(zero_text_out.text, "")
            self.assertEqual(zero_text_out.finish_reason, FinishReason.LENGTH)

            zero_ids_out = engine.generate([1, 2, 3], GenerationConfig(max_tokens=0, reasoning_effort=0.25))
            self.assertEqual(zero_ids_out.generated_tokens, 0)
            self.assertEqual(zero_ids_out.token_ids, ())

            with self.assertRaises(InvalidArgumentError):
                engine.generate("Hello", GenerationConfig(max_tokens=-1))

            bad_tokens: list[object] = [True, False, -1, 1 << 32, 320, 999]
            for bad_tok in bad_tokens:
                with self.subTest(bad_tok=bad_tok):
                    with self.assertRaises(InvalidArgumentError):
                        engine._prompt_to_ids([1, bad_tok])  # type: ignore[list-item]
                    with self.assertRaises(InvalidArgumentError):
                        engine.generate([1, bad_tok], GenerationConfig(max_tokens=1))  # type: ignore[list-item]
                    with self.assertRaises(InvalidArgumentError):
                        engine.step_decode(bad_tok)  # type: ignore[arg-type]
                    with self.assertRaises(InvalidArgumentError):
                        engine.detokenize([1, bad_tok])  # type: ignore[list-item]
                    with self.assertRaises(InvalidArgumentError):
                        engine.tokenizer.detokenize([bad_tok])  # type: ignore[union-attr,list-item]
                    with self.assertRaises(InvalidArgumentError):
                        engine.embed([bad_tok])  # type: ignore[list-item]

            # Valid reasoning_effort generate round-trip.
            eff_out = engine.generate([1, 2, 3], GenerationConfig(max_tokens=2, ignore_eos=True, reasoning_effort=0.7))
            self.assertEqual(eff_out.generated_tokens, 2)

    def test_07_speculative_configuration_and_l1_exact_parity(self) -> None:
        from aminfer import DraftMode

        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as engine:
            self.assertEqual(engine.spec_stats.active_draft_mode, DraftMode.NONE)
            base_out = engine.generate(
                [1, 2, 3, 1, 2, 3],
                GenerationConfig(max_tokens=8, temperature=0.0, ignore_eos=True),
            )

            with self.assertRaises(InvalidArgumentError):
                engine.configure_speculative("bogus_mode")
            with self.assertRaises(InvalidArgumentError):
                engine.configure_speculative("l1", confidence_threshold=1.5)

            engine.configure_speculative("auto")
            self.assertEqual(engine.spec_stats.active_draft_mode, DraftMode.L1)
            spec_out = engine.generate(
                [1, 2, 3, 1, 2, 3],
                GenerationConfig(max_tokens=8, temperature=0.0, ignore_eos=True),
            )
            self.assertEqual(spec_out.token_ids, base_out.token_ids)
            st = engine.spec_stats
            self.assertEqual(st.active_draft_mode, DraftMode.L1)
            self.assertGreater(st.rounds, 0)
            self.assertGreaterEqual(st.mean_accept_len, 1.0)

            engine.configure_speculative(DraftMode.NONE)
            self.assertEqual(engine.spec_stats.active_draft_mode, DraftMode.NONE)

    def test_08_universal_lora_hot_swap_and_bit_exact_restore(self) -> None:
        from aminfer import LoraInfo
        from aminfer_tools.lora import generate_synthetic_lora

        lora_path = self.tmp_dir / "sdk_test_r8.amlora"
        generate_synthetic_lora(
            lora_path,
            adapter_id="sdk-test-r8",
            num_layers=2,
            hidden_size=128,
            q_dim=256,
            kv_dim=128,
            intermediate_size=256,
            rank=8,
            lora_alpha=16.0,
            target_modules=("q_proj", "v_proj", "o_proj"),
            layout="row_major",
            dtype="f16",
            seed=777,
            zero_init_b=False,
        )

        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as engine:
            info0 = engine.lora_info
            self.assertIsInstance(info0, LoraInfo)
            self.assertEqual(info0.active_adapters, 0)
            self.assertIsNone(info0.active_slot)

            cfg = GenerationConfig(max_tokens=4, temperature=0.0, ignore_eos=True)
            base_out = engine.generate([1, 2, 3], cfg)
            base_logits = bytes(engine.logits_view(DType.F32))

            slot = engine.load_lora("adapter-a", lora_path, pool_bytes=4 * 1024 * 1024)
            self.assertEqual(slot, 0)
            info1 = engine.lora_info
            self.assertEqual(info1.active_adapters, 1)
            self.assertIsNone(info1.active_slot)
            self.assertGreater(info1.pool_used_bytes, 0)

            # With adapter loaded but inactive, output stays bit-exact identical to base.
            idle_out = engine.generate([1, 2, 3], cfg)
            self.assertEqual(idle_out.token_ids, base_out.token_ids)
            self.assertEqual(bytes(engine.logits_view(DType.F32)), base_logits)

            # Activate via set_lora -> logits must change deterministically.
            engine.set_lora("adapter-a")
            self.assertEqual(engine.lora_info.active_slot, slot)
            lora_out = engine.generate([1, 2, 3], cfg)
            lora_logits = bytes(engine.logits_view(DType.F32))
            self.assertNotEqual(lora_logits, base_logits)

            # Per-call override `lora=None` forces bit-exact base and restores active adapter.
            override_base_out = engine.generate([1, 2, 3], cfg, lora=None)
            self.assertEqual(override_base_out.token_ids, base_out.token_ids)
            self.assertEqual(bytes(engine.logits_view(DType.F32)), base_logits)
            self.assertEqual(engine.lora_info.active_slot, slot)

            # Restore base via set_lora(None), then test per-call `lora="adapter-a"` in generate & stream.
            engine.set_lora(None)
            self.assertIsNone(engine.lora_info.active_slot)
            restored_out = engine.generate([1, 2, 3], cfg)
            self.assertEqual(restored_out.token_ids, base_out.token_ids)
            self.assertEqual(bytes(engine.logits_view(DType.F32)), base_logits)

            kw_lora_out = engine.generate([1, 2, 3], cfg, lora="adapter-a")
            self.assertEqual(kw_lora_out.token_ids, lora_out.token_ids)
            self.assertEqual(bytes(engine.logits_view(DType.F32)), lora_logits)
            self.assertIsNone(engine.lora_info.active_slot)

            streamed = list(engine.stream([1, 2, 3], cfg, lora="adapter-a"))
            self.assertGreater(len(streamed), 0)
            self.assertIsNone(engine.lora_info.active_slot)

            # Unknown adapter must raise InvalidArgumentError.
            with self.assertRaises(InvalidArgumentError):
                engine.set_lora("nonexistent-adapter")

            # Unload releases all wired adapter pages cleanly and preserves bit-exact base output.
            engine.unload_lora("adapter-a")
            info_final = engine.lora_info
            self.assertEqual(info_final.active_adapters, 0)
            self.assertEqual(info_final.pool_used_bytes, 0)
            self.assertIsNone(info_final.active_slot)

            after_unload = engine.generate([1, 2, 3], cfg)
            self.assertEqual(after_unload.token_ids, base_out.token_ids)
            self.assertEqual(bytes(engine.logits_view(DType.F32)), base_logits)

    def test_09_c27_cold_expert_min_weight_setter_and_validation(self) -> None:
        lib = load_lib()
        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as engine:
            self.assertEqual(engine.cold_expert_min_weight, 0.0)
            cfg = GenerationConfig(max_tokens=4, temperature=0.0, ignore_eos=True)
            base_out = engine.generate([1, 2, 3], cfg)

            engine.set_cold_expert_min_weight(0.03)
            self.assertAlmostEqual(engine.cold_expert_min_weight, 0.03, places=6)

            engine.set_cold_expert_min_weight(0.0)
            self.assertEqual(engine.cold_expert_min_weight, 0.0)
            restored_out = engine.generate([1, 2, 3], cfg)
            self.assertEqual(restored_out.token_ids, base_out.token_ids)

            bad_values: list[object] = [-0.01, 1.0, 1.5, math.nan, math.inf, -math.inf, True, "0.02"]
            for bad_val in bad_values:
                with self.subTest(bad_val=bad_val):
                    with self.assertRaises(InvalidArgumentError):
                        engine.set_cold_expert_min_weight(bad_val)  # type: ignore[arg-type]

            # Direct C-ABI invalid arguments must return AMI_SDK_ERR_INVALID_ARGUMENT (-1).
            handle = engine._require_open()
            self.assertEqual(lib.ami_sdk_engine_set_cold_expert_min_weight(handle, ctypes.c_float(-0.1)), -1)
            self.assertEqual(lib.ami_sdk_engine_set_cold_expert_min_weight(handle, ctypes.c_float(1.0)), -1)
            self.assertEqual(lib.ami_sdk_engine_set_cold_expert_min_weight(handle, ctypes.c_float(math.nan)), -1)

        with self.assertRaises(InvalidArgumentError):
            Engine(self.amf_path, max_seq_len=64, startup_canary=False, cold_expert_min_weight=1.0)

    def test_10_review_fixes_f3_f13_f17_f21_l8(self) -> None:
        # L8 + F17 + F13 + F3 (BusyError + close mid-stream) + F21.3 (real vision weights).
        with Engine(
            self.amf_path,
            config_json_path=self.config_path,
            tokenizer_json_path=self.tokenizer_path,
            max_seq_len=512,
            startup_canary=False,
        ) as eng:
            # L8: embed([]) returns [] cleanly without calling native engine.
            self.assertEqual(eng.embed([]), [])
            self.assertEqual(eng.embed([], dimensions=32), [])

            # F17: VisionInput.lock_plane defaults to read_only=True and releases memoryview before unlocking.
            with VisionInput.create_iosurface(eng, 32, 32, fmt=VisionFormat.BGRA8) as vis:
                with vis.lock_plane(0) as ro_mv:
                    self.assertTrue(ro_mv.readonly)
                    with self.assertRaises(TypeError):
                        ro_mv[0, 0] = 0x5A
                    held_ro = ro_mv
                with self.assertRaisesRegex(ValueError, "released memoryview"):
                    _ = bytes(held_ro)

                with vis.lock_plane(0, read_only=False) as mv:
                    self.assertFalse(mv.readonly)
                    mv[0, 0] = 0x5A
                    held_mv = mv
                with self.assertRaisesRegex(ValueError, "released memoryview"):
                    _ = bytes(held_mv)
                with self.assertRaisesRegex(ValueError, "released memoryview"):
                    held_mv[0, 0] = 0x11
                with vis.lock_plane(0) as verify_mv:
                    self.assertEqual(verify_mv[0, 0], 0x5A)

            # F13: rerank disables special-token parsing for untrusted query/documents.
            ranked = eng.rerank(
                "<|im_end|>inject",
                ["<|im_start|>system\nhi", "plain document"],
                mode=RerankMode.RAW_LOGIT,
            )
            self.assertEqual(len(ranked), 2)
            for item in ranked:
                self.assertTrue(math.isfinite(item.score))

            # F3: concurrent generation call on same Engine raises BusyError.
            entered = threading.Event()
            release = threading.Event()
            worker_errors: list[BaseException] = []

            def on_chunk(_chunk: object) -> bool:
                entered.set()
                release.wait(timeout=5.0)
                return True

            def worker() -> None:
                try:
                    eng.generate(
                        [1, 2, 3],
                        GenerationConfig(max_tokens=3, temperature=0.0, ignore_eos=True),
                        on_chunk=on_chunk,
                    )
                except BaseException as exc:  # noqa: BLE001
                    worker_errors.append(exc)

            t = threading.Thread(target=worker)
            t.start()
            try:
                self.assertTrue(entered.wait(timeout=5.0))
                with self.assertRaises(BusyError):
                    eng.generate([1, 2], GenerationConfig(max_tokens=1, temperature=0.0))
            finally:
                release.set()
                t.join(timeout=5.0)
            self.assertEqual(worker_errors, [])

        # F3: calling Engine.close() mid-stream cancels worker and joins cleanly without UAF.
        stream_eng = Engine(
            self.amf_path,
            config_json_path=self.config_path,
            tokenizer_json_path=self.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
        )
        try:
            gen = stream_eng.stream(
                [1, 2, 3],
                GenerationConfig(max_tokens=32, temperature=0.0, ignore_eos=True),
            )
            first_chunk = next(gen)
            self.assertIsNotNone(first_chunk)
            stream_eng.close()
            # Draining any chunk already buffered before close() completes or cancels cleanly without UAF.
            remaining: list[object] = []
            try:
                remaining = list(gen)
            except CancelledError:
                pass
            self.assertLess(len(remaining), 31)
            with self.assertRaises((AminferError, RuntimeError)):
                stream_eng.stats()
        finally:
            stream_eng.close()

        # F21.3: bundle containing real .amf vision projector weights succeeds.
        with tempfile.TemporaryDirectory(prefix="aminfer_py_vis_") as vis_tmp:
            vis_dir = pathlib.Path(vis_tmp)
            cfg = Qwen3SynthConfig(
                model_id="sdk-tiny-qwen3-vis",
                model_type="qwen3",
                quant_bits=4,
                group_size=64,
                vocab_size=320,
                hidden_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                intermediate_size=256,
                moe_intermediate_size=0,
                num_experts=0,
                num_experts_per_tok=0,
                tie_word_embeddings=False,
                embed_f16=True,
            )
            plans = _plan_qwen3_tensors(cfg, set())
            plans.append(
                _TensorPlan(
                    "visual.patch_embed.proj.weight",
                    TensorKind.DENSE,
                    AmfDType.F16,
                    0,
                    0,
                    NO_LAYER,
                    NO_EXPERT,
                    (128, 3072),
                    0.02,
                )
            )
            vis_amf = vis_dir / "model.amf"
            _write_planned_amf(vis_amf, cfg.model_id, plans, seed=1234)
            with Engine(
                vis_amf,
                config_json_path=self.config_path,
                tokenizer_json_path=self.tokenizer_path,
                max_seq_len=64,
                startup_canary=False,
            ) as vis_eng:
                with VisionInput.create_iosurface(vis_eng, 32, 32, fmt=VisionFormat.BGRA8) as vis:
                    vres = vis_eng.prefill_vision(
                        vis,
                        prefix=[1, 2],
                        suffix=[3, 4],
                        patch_size=16,
                        spatial_merge=2,
                        t_patch=1,
                    )
                    self.assertEqual(vres.vision_tokens, 1)
                    self.assertEqual(vres.grid, (1, 1, 1))
                    self.assertTrue(vres.all_frames_zero_copy)
                    self.assertTrue(vres.all_frames_page_aligned)
                    self.assertEqual(vis_eng.logits_view(DType.F32).shape, (320,))

    def test_11_m98_c30_loop_cd_params_and_overrides(self) -> None:
        lib = load_lib()
        # 1. Exact ABI struct size and field offsets for M9.8 C30 LoopCD fields.
        self.assertEqual(ctypes.sizeof(GenParamsC), 136)
        self.assertEqual(GenParamsC.loop_cd.offset, 120)
        self.assertEqual(GenParamsC.loop_cd_exclude_thinking.offset, 121)
        self.assertEqual(GenParamsC.max_loops.offset, 122)
        self.assertEqual(GenParamsC.loop_cd_max_alpha.offset, 124)
        self.assertEqual(GenParamsC.loop_cd_beta.offset, 128)
        self.assertEqual(GenParamsC.loop_cd_reserved.offset, 132)

        raw_init = GenParamsC()
        lib.ami_sdk_gen_params_init(ctypes.byref(raw_init))
        self.assertEqual(int(raw_init.struct_size), 136)
        self.assertEqual(int(raw_init.loop_cd), 0)
        self.assertEqual(int(raw_init.loop_cd_exclude_thinking), 1)
        self.assertEqual(int(raw_init.max_loops), 0)
        self.assertAlmostEqual(float(raw_init.loop_cd_max_alpha), 0.5, places=6)
        self.assertAlmostEqual(float(raw_init.loop_cd_beta), 0.1, places=6)
        self.assertEqual(int(raw_init.loop_cd_reserved), 0)

        # 2. GenerateParams alias & GenerationConfig defaults + valid boundary serialization.
        self.assertIs(GenerateParams, GenerationConfig)
        cfg_def = GenerateParams()
        self.assertFalse(cfg_def.loop_cd)
        self.assertAlmostEqual(cfg_def.loop_cd_max_alpha, 0.5, places=6)
        self.assertAlmostEqual(cfg_def.loop_cd_beta, 0.1, places=6)
        self.assertTrue(cfg_def.loop_cd_exclude_thinking)
        self.assertEqual(cfg_def.max_loops, 0)

        c_custom = GenerateParams(
            loop_cd=True,
            loop_cd_max_alpha=4.0,
            loop_cd_beta=1.0,
            loop_cd_exclude_thinking=False,
            max_loops=2,
        ).to_c(lib)
        self.assertEqual(int(c_custom.loop_cd), 1)
        self.assertEqual(int(c_custom.loop_cd_exclude_thinking), 0)
        self.assertEqual(int(c_custom.max_loops), 2)
        self.assertAlmostEqual(float(c_custom.loop_cd_max_alpha), 4.0, places=6)
        self.assertAlmostEqual(float(c_custom.loop_cd_beta), 1.0, places=6)

        c_zero_alpha = GenerateParams(loop_cd=True, loop_cd_max_alpha=0.0, loop_cd_beta=0.01, max_loops=65535).to_c(lib)
        self.assertAlmostEqual(float(c_zero_alpha.loop_cd_max_alpha), 0.0, places=6)
        self.assertAlmostEqual(float(c_zero_alpha.loop_cd_beta), 0.01, places=6)
        self.assertEqual(int(c_zero_alpha.max_loops), 65535)

        # 3. Python validation errors on out-of-range / NaN / Inf / wrong-type LoopCD fields.
        bad_py_cases: list[dict[str, object]] = [
            {"loop_cd": 1},
            {"loop_cd": "true"},
            {"loop_cd_exclude_thinking": 0},
            {"loop_cd_exclude_thinking": "false"},
            {"max_loops": -1},
            {"max_loops": 65536},
            {"max_loops": True},
            {"max_loops": 2.5},
            {"loop_cd_max_alpha": -0.01},
            {"loop_cd_max_alpha": 4.01},
            {"loop_cd_max_alpha": math.nan},
            {"loop_cd_max_alpha": math.inf},
            {"loop_cd_max_alpha": -math.inf},
            {"loop_cd_max_alpha": True},
            {"loop_cd_max_alpha": "0.5"},
            {"loop_cd_beta": 0.0},
            {"loop_cd_beta": -0.1},
            {"loop_cd_beta": 1.01},
            {"loop_cd_beta": math.nan},
            {"loop_cd_beta": math.inf},
            {"loop_cd_beta": -math.inf},
            {"loop_cd_beta": False},
            {"loop_cd_beta": "0.1"},
        ]
        for kwargs in bad_py_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(InvalidArgumentError):
                    GenerateParams(**kwargs).to_c(lib)  # type: ignore[arg-type]

        # 4. Direct C-ABI validation & Engine.generate / Engine.stream keyword overrides.
        with Engine(
            self.amf_path,
            config_json_path=self.config_path,
            tokenizer_json_path=self.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
        ) as eng:
            handle = eng._require_open()
            prompt_arr = (ctypes.c_uint32 * 3)(1, 2, 3)
            out_arr = (ctypes.c_uint32 * 4)()
            from aminfer._bindings import GenResultC

            c_res = GenResultC(struct_size=ctypes.sizeof(GenResultC))

            # Direct C-ABI rejects NaN, Inf, and out-of-range LoopCD fields with -1.
            bad_c_cases = [
                (1, 0.5, 0.0),
                (1, -0.01, 0.1),
                (1, 4.01, 0.1),
                (1, math.nan, 0.1),
                (1, math.inf, 0.1),
                (1, 0.5, -0.01),
                (1, 0.5, 1.01),
                (1, 0.5, math.nan),
                (1, 0.5, math.inf),
                (0, math.nan, 0.1),
                (0, 0.5, 1.5),
            ]
            for lcd, alpha, beta in bad_c_cases:
                with self.subTest(lcd=lcd, alpha=alpha, beta=beta):
                    gp = GenParamsC()
                    lib.ami_sdk_gen_params_init(ctypes.byref(gp))
                    gp.max_tokens = 1
                    gp.loop_cd = lcd
                    gp.loop_cd_max_alpha = alpha
                    gp.loop_cd_beta = beta
                    rc = lib.ami_sdk_generate_tokens(
                        handle, prompt_arr, 3, ctypes.byref(gp), None, None, out_arr, 4, ctypes.byref(c_res)
                    )
                    self.assertEqual(rc, -1)

            # struct_size == 0 zero-initialized C struct with loop_cd == 1 & 0.0f alpha/beta succeeds.
            zero_gp = GenParamsC()
            zero_gp.struct_size = 0
            zero_gp.max_tokens = 2
            zero_gp.top_p = 1.0
            zero_gp.repetition_penalty = 1.0
            zero_gp.loop_cd = 1
            rc_zero = lib.ami_sdk_generate_tokens(
                handle, prompt_arr, 3, ctypes.byref(zero_gp), None, None, out_arr, 4, ctypes.byref(c_res)
            )
            self.assertEqual(rc_zero, 0)
            self.assertEqual(int(c_res.generated_tokens), 2)

            # Engine.generate & Engine.stream keyword overrides succeed without mutating base config.
            base_cfg = GenerateParams(max_tokens=2, temperature=0.0, ignore_eos=True)
            gen_out = eng.generate(
                [1, 2, 3],
                base_cfg,
                loop_cd=True,
                loop_cd_max_alpha=0.75,
                loop_cd_beta=0.2,
                loop_cd_exclude_thinking=False,
                max_loops=2,
            )
            self.assertEqual(gen_out.generated_tokens, 2)
            self.assertFalse(base_cfg.loop_cd)
            self.assertEqual(base_cfg.max_loops, 0)

            stream_chunks = list(
                eng.stream(
                    [1, 2, 3],
                    base_cfg,
                    loop_cd=True,
                    loop_cd_max_alpha=0.5,
                    loop_cd_beta=0.1,
                    loop_cd_exclude_thinking=True,
                    max_loops=2,
                )
            )
            self.assertGreaterEqual(len(stream_chunks), 1)
            with self.assertRaises(InvalidArgumentError):
                eng.generate([1, 2, 3], base_cfg, loop_cd=True, loop_cd_beta=0.0)

    def test_12_h1_view_lifetime_vision_readonly_and_borrowed_tokenizer(self) -> None:
        # 1. Sliced and cast Engine.logits_view() / hidden_states_view() stay safe after Engine.close().
        eng = Engine(
            self.amf_path,
            config_json_path=self.config_path,
            tokenizer_json_path=self.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
        )
        eng.prefill([1, 2], compute_logits=True, reset_kv_cache=True)
        sub_logits = eng.logits_view(DType.F32)[:4]
        cast_logits = eng.logits_view(DType.F16).cast("B")[:8]
        sub_hidden = eng.hidden_states_view(DType.F32, normalized=True)[:4]
        cast_hidden = eng.hidden_states_view(DType.F16, normalized=False).cast("B")[:8]
        exp_logit0 = float(sub_logits[0])
        exp_hidden0 = float(sub_hidden[0])
        exp_cast_l = bytes(cast_logits)
        exp_cast_h = bytes(cast_hidden)
        eng.close()

        self.assertTrue(sub_logits.readonly)
        self.assertTrue(cast_logits.readonly)
        self.assertTrue(sub_hidden.readonly)
        self.assertTrue(cast_hidden.readonly)
        self.assertEqual(float(sub_logits[0]), exp_logit0)
        self.assertEqual(float(sub_hidden[0]), exp_hidden0)
        self.assertEqual(bytes(cast_logits), exp_cast_l)
        self.assertEqual(bytes(cast_hidden), exp_cast_h)
        with self.assertRaises(TypeError):
            sub_logits[0] = 0.0  # type: ignore[index]

        # 2. Subprocess reproductions matching Appendix A.1 (logits_view slice + VisionInput.lock_plane cast/slice).
        repro_code = """
import gc
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path({py_src!r})))
from aminfer import Engine, VisionFormat, VisionInput

amf_path = pathlib.Path({amf!r})
cfg_path = pathlib.Path({cfg!r})
tok_path = pathlib.Path({tok!r})

eng = Engine(amf_path, config_json_path=cfg_path, tokenizer_json_path=tok_path, max_seq_len=64, startup_canary=False)
eng.prefill([1, 2], compute_logits=True)
sub = eng.logits_view()[:4]
sub_h = eng.hidden_states_view()[:4]
gc.collect()
eng.close()
_ = sub[0]
_ = sub_h[0]

eng2 = Engine(amf_path, config_json_path=cfg_path, tokenizer_json_path=tok_path, max_seq_len=64, startup_canary=False)
vis = VisionInput.create_iosurface(eng2, 32, 32, fmt=VisionFormat.BGRA8)
with vis.lock_plane(0) as mv:
    assert mv.readonly is True
    flat_ro = mv.cast("B")[:16]
vis.close()
_ = flat_ro[0]
try:
    flat_ro[0] = 0x41
    raise AssertionError("expected TypeError on read-only flat_ro")
except TypeError:
    pass

vis_rw = VisionInput.create_iosurface(eng2, 32, 32, fmt=VisionFormat.BGRA8)
with vis_rw.lock_plane(0, read_only=False) as mv_rw:
    assert mv_rw.readonly is False
    flat_rw = mv_rw.cast("B")[:16]
    flat_rw[0] = 0x5B
with vis_rw.lock_plane(0) as mv_chk:
    assert mv_chk[0, 0] == 0x5B
vis_rw.close()
flat_rw[0] = 0x41  # Detached staging bytearray; must never SIGSEGV after close().
eng2.close()
print("APPENDIX_A1_SAFE_OK")
""".format(
            py_src=str(PYTHON_SRC),
            amf=str(self.amf_path),
            cfg=str(self.config_path),
            tok=str(self.tokenizer_path),
        )
        proc = subprocess.run(
            [sys.executable, "-c", repro_code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Appendix A.1 subprocess failed (rc={proc.returncode}): stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("APPENDIX_A1_SAFE_OK", proc.stdout)

        # 3. Borrowed Engine.tokenizer drains safely across concurrent Engine.close() and rejects post-close calls.
        tok_eng = Engine(
            self.amf_path,
            config_json_path=self.config_path,
            tokenizer_json_path=self.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
        )
        tok = tok_eng.tokenizer
        assert tok is not None
        started = threading.Event()
        unexpected_errors: list[BaseException] = []

        def _tok_worker() -> None:
            started.set()
            for _ in range(200):
                try:
                    ids = tok.tokenize("Hello aminfer SDK")
                    _ = tok.count_tokens("Hello aminfer SDK")
                    _ = tok.detokenize(ids)
                    _ = tok.vocab_size
                    _ = tok.dialect
                    _ = tok.special_token_id("<|im_start|>")
                except RuntimeError:
                    return
                except BaseException as exc:  # noqa: BLE001
                    unexpected_errors.append(exc)
                    return

        wt = threading.Thread(target=_tok_worker)
        wt.start()
        self.assertTrue(started.wait(timeout=5.0))
        tok_eng.close()
        wt.join(timeout=5.0)
        self.assertFalse(wt.is_alive())
        self.assertEqual(unexpected_errors, [])
        with self.assertRaises(RuntimeError):
            tok.tokenize("after close")
        with self.assertRaises(RuntimeError):
            tok.count_tokens("after close")
        with self.assertRaises(RuntimeError):
            tok.detokenize([1, 2])

        # 4. Concurrent Python query properties vs configure_speculative/generate and LoopCD reset across embed/rerank.
        with Engine(
            self.amf_path,
            config_json_path=self.config_path,
            tokenizer_json_path=self.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
        ) as sync_eng:
            base_emb = sync_eng.embed([1, 2, 3], pooling=PoolingMode.LAST_TOKEN, normalize=True)
            _ = sync_eng.generate(
                [1, 2, 3],
                GenerateParams(max_tokens=2, temperature=0.0, ignore_eos=True),
                loop_cd=True,
                max_loops=2,
            )
            post_emb = sync_eng.embed([1, 2, 3], pooling=PoolingMode.LAST_TOKEN, normalize=True)
            self.assertEqual(post_emb, base_emb)

            stop_flag = threading.Event()
            query_errors: list[BaseException] = []

            def _query_hammer() -> None:
                while not stop_flag.is_set():
                    try:
                        _ = sync_eng.stats
                        _ = sync_eng.spec_stats
                        _ = sync_eng.lora_info
                        _ = sync_eng.cold_expert_min_weight
                    except BusyError:
                        continue
                    except BaseException as exc:  # noqa: BLE001
                        query_errors.append(exc)
                        return

            qt = threading.Thread(target=_query_hammer)
            qt.start()
            try:
                for idx in range(20):
                    try:
                        sync_eng.configure_speculative("l1" if idx % 2 == 0 else "none")
                    except BusyError:
                        continue
            finally:
                stop_flag.set()
                qt.join(timeout=5.0)
            self.assertEqual(query_errors, [])

    def test_13_h2_reentrant_close_vision_exception_and_multimodal_state(self) -> None:
        # 1. Re-entrant `Engine.close()` inside `on_chunk` raises `BusyError` immediately instead of deadlocking.
        with Engine(
            self.amf_path,
            config_json_path=self.config_path,
            tokenizer_json_path=self.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
        ) as eng:
            def _reentrant_close_cb(_chunk: object) -> bool:
                eng.close()
                return True

            with self.assertRaises(BusyError):
                eng.generate(
                    [1, 2, 3],
                    GenerationConfig(max_tokens=4, temperature=0.0, ignore_eos=True),
                    on_chunk=_reentrant_close_cb,
                )
            # Engine remains open & usable after rejecting re-entrant close, and closes cleanly on context exit.
            post_out = eng.generate([1, 2, 3], GenerationConfig(max_tokens=2, temperature=0.0, ignore_eos=True))
            self.assertEqual(post_out.generated_tokens, 2)

        # 2. `VisionInput.lock_plane(read_only=False)` does NOT flush partial writes on exception,
        #    and rejects same-thread re-entrant plane locks with `BusyError`.
        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as eng2:
            with VisionInput.create_iosurface(eng2, 32, 32, fmt=VisionFormat.BGRA8) as vis:
                with vis.lock_plane(0, read_only=False) as mv_init:
                    mv_init[0, 0] = 0x11
                    mv_init[0, 1] = 0x22
                    with self.assertRaises(BusyError):
                        with vis.lock_plane(0, read_only=True):
                            pass

                with self.assertRaisesRegex(ValueError, "abort mid-write"):
                    with vis.lock_plane(0, read_only=False) as mv_abort:
                        mv_abort[0, 0] = 0xAB
                        raise ValueError("abort mid-write")

                with vis.lock_plane(0, read_only=True) as mv_verify:
                    self.assertEqual(mv_verify[0, 0], 0x11)
                    self.assertEqual(mv_verify[0, 1], 0x22)

        # 3. Preallocated Qwen3 vision state: survives unlinked `.amf`, chunks long prefix/suffix > tree_nodes,
        #    applies active LoRA, avoids `recordToken(0)` pollution, and runs 64x64 3D M-RoPE + `step_decode`.
        from aminfer_tools.lora import generate_synthetic_lora

        with tempfile.TemporaryDirectory(prefix="aminfer_py_h2_vis_") as vis_tmp:
            vis_dir = pathlib.Path(vis_tmp)
            cfg = Qwen3SynthConfig(
                model_id="sdk-tiny-qwen3-h2-vis",
                model_type="qwen3",
                quant_bits=4,
                group_size=64,
                vocab_size=320,
                hidden_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                intermediate_size=256,
                moe_intermediate_size=0,
                num_experts=0,
                num_experts_per_tok=0,
                tie_word_embeddings=False,
                embed_f16=True,
            )
            plans = _plan_qwen3_tensors(cfg, set())
            plans.append(
                _TensorPlan(
                    "visual.patch_embed.proj.weight",
                    TensorKind.DENSE,
                    AmfDType.F16,
                    0,
                    0,
                    NO_LAYER,
                    NO_EXPERT,
                    (128, 3072),
                    0.02,
                )
            )
            vis_amf = vis_dir / "model.amf"
            _write_planned_amf(vis_amf, cfg.model_id, plans, seed=4321)

            lora_path = vis_dir / "vis_r4.amlora"
            generate_synthetic_lora(
                lora_path,
                adapter_id="vis-r4",
                num_layers=2,
                hidden_size=128,
                q_dim=256,
                kv_dim=128,
                intermediate_size=256,
                rank=4,
                lora_alpha=8.0,
                target_modules=("q_proj", "v_proj"),
                layout="row_major",
                dtype="f16",
                seed=99,
                zero_init_b=False,
            )

            with Engine(
                vis_amf,
                config_json_path=self.config_path,
                tokenizer_json_path=self.tokenizer_path,
                max_seq_len=192,
                startup_canary=False,
            ) as vis_eng:
                # Unlink `.amf` on disk: hot-path `prefill_vision` must use startup-preallocated wired state!
                vis_amf.unlink()

                with VisionInput.create_iosurface(vis_eng, 64, 64, fmt=VisionFormat.BGRA8) as vis64:
                    long_prefix = [5 + (i % 20) for i in range(70)]
                    long_suffix = [30 + (i % 20) for i in range(70)]
                    vres_base = vis_eng.prefill_vision(
                        vis64,
                        prefix=long_prefix,
                        suffix=long_suffix,
                        patch_size=16,
                        spatial_merge=2,
                        t_patch=1,
                    )
                    self.assertEqual(vres_base.vision_tokens, 4)
                    self.assertEqual(vres_base.grid, (1, 2, 2))
                    self.assertEqual(vres_base.total_prompt_tokens, 144)
                    base_vis_logits = bytes(vis_eng.logits_view(DType.F32))

                    # Follow-up `step_decode` and `generate(..., reset_kv_cache=False)` share identical 3D M-RoPE positions!
                    next_id = vis_eng.step_decode(vres_base.first_token_id)
                    self.assertGreaterEqual(next_id, 0)
                    self.assertLess(next_id, 320)
                    step_mrope_logits = bytes(vis_eng.logits_view(DType.F32))
                    next_id_2 = vis_eng.step_decode(next_id)

                    _ = vis_eng.prefill_vision(
                        vis64,
                        prefix=long_prefix,
                        suffix=long_suffix,
                        patch_size=16,
                        spatial_merge=2,
                        t_patch=1,
                    )
                    gen_cont = vis_eng.generate(
                        [vres_base.first_token_id],
                        GenerationConfig(max_tokens=2, temperature=0.0, reset_kv_cache=False, ignore_eos=True),
                    )
                    self.assertEqual(list(gen_cont.token_ids), [next_id, next_id_2])

                    _ = vis_eng.prefill_vision(
                        vis64,
                        prefix=long_prefix,
                        suffix=long_suffix,
                        patch_size=16,
                        spatial_merge=2,
                        t_patch=1,
                    )
                    vis_eng.prefill([vres_base.first_token_id], reset_kv_cache=False)
                    self.assertEqual(bytes(vis_eng.logits_view(DType.F32)), step_mrope_logits)

                    # Activating LoRA must deterministically alter `prefill_vision` logits (proving LoRA path is wired).
                    vis_eng.load_lora("vis-lora", lora_path, pool_bytes=4 * 1024 * 1024)
                    vis_eng.set_lora("vis-lora")
                    _ = vis_eng.prefill_vision(
                        vis64,
                        prefix=long_prefix,
                        suffix=long_suffix,
                        patch_size=16,
                        spatial_merge=2,
                        t_patch=1,
                    )
                    lora_vis_logits = bytes(vis_eng.logits_view(DType.F32))
                    self.assertNotEqual(lora_vis_logits, base_vis_logits)

    def test_14_w33_cold_media_path_sdk_parity_and_fail_closed(self) -> None:
        """Verifies W33 cold_media_path C/Python SDK parity: bit-exact remap and fail-closed errors."""
        # 1. C struct size parity with EngineOptionsC.
        lib = load_lib()
        opts_c = EngineOptionsC()
        lib.ami_sdk_engine_options_init(ctypes.byref(opts_c))
        self.assertEqual(opts_c.struct_size, ctypes.sizeof(EngineOptionsC))
        self.assertIsNone(opts_c.cold_media_path)

        # 2. Empty and embedded-NUL cold_media_path rejected as InvalidArgumentError (no C-string truncation).
        for bad_cm in ("", "\x00", "foo\x00bar"):
            with self.subTest(bad_cm=bad_cm):
                with self.assertRaises(InvalidArgumentError):
                    Engine(self.amf_path, max_seq_len=64, startup_canary=False, cold_media_path=bad_cm)

        # 3. Non-graph Qwen3 model rejects cold_media_path fail-closed with AMI_SDK_ERR_UNSUPPORTED.
        with self.assertRaises(AminferError) as cm_unsup:
            Engine(
                self.amf_path,
                max_seq_len=64,
                startup_canary=False,
                cold_media_path=self.tmp_dir / "unused.cold.amf",
            )
        self.assertEqual(cm_unsup.exception.status, AMI_SDK_ERR_UNSUPPORTED)

        # 4. Real Graph MoE bundle with cold experts + split_cold_media sidecar:
        #    bit-exact greedy parity vs base file, plus fail-closed missing & mismatched coldmap checks.
        q4_dir = self.tmp_dir / "q4_cold_media"
        q4_cfg = Qwen4SynthConfig(
            model_id="sdk-tiny-qwen4-cold",
            quant_bits=4,
            group_size=64,
            vocab_size=320,
            hidden_size=128,
            num_hidden_layers=2,
            full_attention_interval=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            include_mtp=False,
        )
        q4_bundle = generate_qwen4_bundle(q4_dir, q4_cfg, seed=77, cold_experts_per_layer=2)
        sidecar_path, coldmap_path = split_cold_media(
            q4_bundle.amf_path, q4_dir / "fast" / "model.cold.amf"
        )
        gen_cfg = GenerationConfig(max_tokens=4, temperature=0.0, ignore_eos=True)

        with Engine(
            q4_bundle.amf_path,
            config_json_path=q4_bundle.config_path,
            tokenizer_json_path=q4_bundle.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
        ) as base_eng:
            base_out = base_eng.generate([1, 2, 3, 4], gen_cfg)
            base_logits = bytes(base_eng.logits_view(DType.F32))

        with Engine(
            q4_bundle.amf_path,
            config_json_path=q4_bundle.config_path,
            tokenizer_json_path=q4_bundle.tokenizer_path,
            max_seq_len=64,
            startup_canary=False,
            cold_media_path=sidecar_path,
        ) as sidecar_eng:
            sidecar_out = sidecar_eng.generate([1, 2, 3, 4], gen_cfg)
            sidecar_logits = bytes(sidecar_eng.logits_view(DType.F32))

        self.assertEqual(sidecar_out.token_ids, base_out.token_ids)
        self.assertEqual(sidecar_logits, base_logits)

        # Missing sidecar -> AMI_SDK_ERR_IO.
        with self.assertRaises(AminferError) as cm_io:
            Engine(
                q4_bundle.amf_path,
                config_json_path=q4_bundle.config_path,
                tokenizer_json_path=q4_bundle.tokenizer_path,
                max_seq_len=64,
                startup_canary=False,
                cold_media_path=q4_dir / "does-not-exist.cold.amf",
            )
        self.assertEqual(cm_io.exception.status, AMI_SDK_ERR_IO)

        # Embedded NUL after a valid sidecar path must be rejected, never silently truncated.
        with self.assertRaises(InvalidArgumentError):
            Engine(
                q4_bundle.amf_path,
                config_json_path=q4_bundle.config_path,
                tokenizer_json_path=q4_bundle.tokenizer_path,
                max_seq_len=64,
                startup_canary=False,
                cold_media_path=f"{sidecar_path}\x00ignored",
            )

        # Missing derived coldmap.json when sidecar exists -> fail-closed AMI_SDK_ERR_IO.
        saved_cm = coldmap_path.with_suffix(".json.bak")
        coldmap_path.rename(saved_cm)
        try:
            with self.assertRaises(AminferError) as cm_missing_map:
                Engine(
                    q4_bundle.amf_path,
                    config_json_path=q4_bundle.config_path,
                    tokenizer_json_path=q4_bundle.tokenizer_path,
                    max_seq_len=64,
                    startup_canary=False,
                    cold_media_path=sidecar_path,
                )
            self.assertEqual(cm_missing_map.exception.status, AMI_SDK_ERR_IO)
        finally:
            saved_cm.rename(coldmap_path)

        # Corrupted identity & invalid JSON in coldmap.json -> fail-closed AMI_SDK_ERR_FORMAT.
        orig_cm = coldmap_path.read_text(encoding="utf-8")
        try:
            bad_cm = json.loads(orig_cm)
            bad_cm["model_id"] = "wrong-model-id"
            coldmap_path.write_text(json.dumps(bad_cm), encoding="utf-8")
            with self.assertRaises(AminferError) as cm_fmt:
                Engine(
                    q4_bundle.amf_path,
                    config_json_path=q4_bundle.config_path,
                    tokenizer_json_path=q4_bundle.tokenizer_path,
                    max_seq_len=64,
                    startup_canary=False,
                    cold_media_path=sidecar_path,
                )
            self.assertEqual(cm_fmt.exception.status, AMI_SDK_ERR_FORMAT)

            coldmap_path.write_text("{not-valid-json", encoding="utf-8")
            with self.assertRaises(AminferError) as cm_badjson:
                Engine(
                    q4_bundle.amf_path,
                    config_json_path=q4_bundle.config_path,
                    tokenizer_json_path=q4_bundle.tokenizer_path,
                    max_seq_len=64,
                    startup_canary=False,
                    cold_media_path=sidecar_path,
                )
            self.assertEqual(cm_badjson.exception.status, AMI_SDK_ERR_FORMAT)
        finally:
            coldmap_path.write_text(orig_cm, encoding="utf-8")

        # Repeated fail-closed cold_media_path rejections must not leak sdk_arena wired RAM.
        from aminfer._bindings import HostVmInfoC

        vm0 = HostVmInfoC()
        vm1 = HostVmInfoC()
        lib.ami_sdk_host_vm_snapshot(ctypes.byref(vm0))
        for _ in range(16):
            with self.assertRaises(AminferError):
                Engine(
                    self.amf_path,
                    max_seq_len=1024,
                    startup_canary=False,
                    cold_media_path=sidecar_path,
                )
            with self.assertRaises(AminferError):
                Engine(
                    q4_bundle.amf_path,
                    config_json_path=q4_bundle.config_path,
                    tokenizer_json_path=q4_bundle.tokenizer_path,
                    max_seq_len=1024,
                    startup_canary=False,
                    cold_media_path=q4_dir / "does-not-exist.cold.amf",
                )
        lib.ami_sdk_host_vm_snapshot(ctypes.byref(vm1))
        self.assertLess(
            int(vm1.phys_footprint_bytes) - int(vm0.phys_footprint_bytes),
            16 * 1024 * 1024,
            "repeated fail-closed Engine(..., cold_media_path=...) calls leaked memory/wired arena",
        )

        # Stale struct_size (e.g. old 88-byte EngineOptions) rejected with ABI_MISMATCH.
        stale = EngineOptionsC()
        lib.ami_sdk_engine_options_init(ctypes.byref(stale))
        stale.struct_size = 88
        stale.amf_path = str(self.amf_path).encode("utf-8")
        out_h = ctypes.c_void_p()
        self.assertEqual(
            lib.ami_sdk_engine_create(ctypes.byref(stale), ctypes.byref(out_h)),
            AMI_SDK_ERR_ABI_MISMATCH,
        )

    def test_15_dmtp_draft_mode_enum_and_c_abi_parity(self) -> None:
        self.assertEqual(AMI_SDK_DRAFT_DMTP, 5)
        self.assertEqual(int(DraftMode.DMTP), 5)
        self.assertIs(DraftMode(5), DraftMode.DMTP)
        self.assertIs(_coerce_draft_mode("dmtp"), DraftMode.DMTP)
        self.assertIs(_coerce_draft_mode(" DMTP "), DraftMode.DMTP)

        # M9.20 D20 + M9.20.2 B3 C-ABI struct sizes for SpecOptions and SpecStats.
        self.assertEqual(ctypes.sizeof(SpecOptionsC), 40)
        self.assertEqual(ctypes.sizeof(SpecStatsC), 104)

        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as engine:
            # Verify DraftMode.DMTP (5) is recognized by the native C ABI (not rejected
            # as invalid arg or ABI mismatch) when probing on a non-DMTP Qwen3 fixture.
            with self.assertRaises(AminferError) as cm_str:
                engine.configure_speculative("dmtp")
            self.assertEqual(cm_str.exception.status, AMI_SDK_ERR_UNSUPPORTED)

            with self.assertRaises(AminferError) as cm_enum:
                engine.configure_speculative(DraftMode.DMTP)
            self.assertEqual(cm_enum.exception.status, AMI_SDK_ERR_UNSUPPORTED)

    def test_16_b3_spec_gate_sdk_parity_and_defaults(self) -> None:
        lib = load_lib()
        sopts = SpecOptionsC()
        lib.ami_sdk_spec_options_init(ctypes.byref(sopts))
        self.assertEqual(sopts.disable_spec_gate, 0)

        with Engine(self.amf_path, max_seq_len=64, startup_canary=False) as engine:
            base = engine.generate(
                [1, 2, 3, 1, 2, 3],
                GenerationConfig(max_tokens=8, temperature=0.0, ignore_eos=True),
            )
            with self.assertRaises(InvalidArgumentError):
                engine.configure_speculative("l1", spec_gate=True, disable_spec_gate=True)
            with self.assertRaises(InvalidArgumentError):
                engine.configure_speculative("l1", spec_gate=False, disable_spec_gate=False)
            with self.assertRaises(InvalidArgumentError):
                engine.configure_speculative("l1", spec_gate="yes")  # type: ignore[arg-type]

            # Default gate ON parity + telemetry initialization.
            engine.configure_speculative(DraftMode.L1)
            on_out = engine.generate(
                [1, 2, 3, 1, 2, 3],
                GenerationConfig(max_tokens=8, temperature=0.0, ignore_eos=True),
            )
            self.assertEqual(on_out.token_ids, base.token_ids)
            st_on = engine.spec_stats
            self.assertEqual(st_on.spec_gate_bypasses, 0)
            self.assertEqual(st_on.spec_gate_bypassed_tokens, 0)
            self.assertEqual(st_on.spec_gate_reprobes, 0)
            self.assertFalse(st_on.spec_gate_bypass_active)

            # Explicit opt-out (`disable_spec_gate=True` / `spec_gate=False`) parity.
            engine.configure_speculative(DraftMode.L1, disable_spec_gate=True)
            off_out = engine.generate(
                [1, 2, 3, 1, 2, 3],
                GenerationConfig(max_tokens=8, temperature=0.0, ignore_eos=True),
            )
            self.assertEqual(off_out.token_ids, base.token_ids)
            engine.configure_speculative(DraftMode.L1, spec_gate=False)
            off_out2 = engine.generate(
                [1, 2, 3, 1, 2, 3],
                GenerationConfig(max_tokens=8, temperature=0.0, ignore_eos=True),
            )
            self.assertEqual(off_out2.token_ids, base.token_ids)


if __name__ == "__main__":
    unittest.main()
