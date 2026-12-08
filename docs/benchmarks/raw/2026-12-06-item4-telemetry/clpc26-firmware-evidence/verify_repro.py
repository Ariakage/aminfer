#!/usr/bin/env python3
"""Cross-verify: scanned 27.2 output vs the compiled-in apple_bridge.m table,
and scanned-26 keys vs scanned-27 keys for shared drivers."""
import argparse
import os
import pathlib
import re
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]


def _default_bridge() -> pathlib.Path:
    if env_bridge := os.environ.get("AMINFER_BRIDGE"):
        return pathlib.Path(env_bridge)
    return REPO_ROOT / "src" / "bridge" / "apple_bridge.m"


def _default_scratch() -> pathlib.Path:
    if env_scratch := os.environ.get("AMINFER_CLPC_SCRATCH"):
        return pathlib.Path(env_scratch)
    return SCRIPT_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-verify scanned CLPC tables against src/bridge/apple_bridge.m."
    )
    parser.add_argument(
        "--bridge",
        type=pathlib.Path,
        default=_default_bridge(),
        help="Path to src/bridge/apple_bridge.m (env: AMINFER_BRIDGE)",
    )
    parser.add_argument(
        "--scratch-dir",
        type=pathlib.Path,
        default=_default_scratch(),
        help="Directory containing scan26.out.txt and scan27.out.txt (env: AMINFER_CLPC_SCRATCH)",
    )
    parser.add_argument(
        "--scan27",
        type=pathlib.Path,
        default=None,
        help="Override path to scan27.out.txt",
    )
    parser.add_argument(
        "--scan26",
        type=pathlib.Path,
        default=None,
        help="Override path to scan26.out.txt",
    )
    return parser


def parse_rust_scan(path):
    """Parse clpc.py rust output -> indices dict + {bundle: {comp: key32}}"""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    m = re.search(r"INDICES_\d+: ClpcIndices = ClpcIndices \{ cpu: (\d+), gpu: (\d+), ane: (\d+), ram: (\d+), dcs: (\d+), chip: (\d+) \}", text)
    indices = dict(zip(("cpu","gpu","ane","ram","dcs","chip"), (int(x) for x in m.groups())))
    keys = {}
    for block in re.finditer(r'ClpcKeys \{\s+bundle: "([^"]+)",\s+cpu: 0x([0-9a-f]{4})_([0-9a-f]{4}),\s+gpu: 0x([0-9a-f]{4})_([0-9a-f]{4}),\s+ane: 0x([0-9a-f]{4})_([0-9a-f]{4}),\s+ram: 0x([0-9a-f]{4})_([0-9a-f]{4}),\s+dcs: 0x([0-9a-f]{4})_([0-9a-f]{4}),\s+chip: 0x([0-9a-f]{4})_([0-9a-f]{4}),', text):
        b = block.group(1)
        vals = [int(block.group(2*i)+block.group(2*i+1), 16) for i in range(1, 7)]
        keys[b] = dict(zip(("cpu","gpu","ane","ram","dcs","chip"), vals))
    media = re.findall(r'\("([^"]+)", report_id\((\d+), 0x([0-9a-f]{4})_([0-9a-f]{4})\), "([A-Z]+)", "([^"]+)"\)', text)
    return indices, keys, media

def parse_bridge(path):
    """Parse the compiled-in AMI_CLPC_KEYS table -> {bundle: {comp: key32}}"""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    keys = {}
    for row in re.finditer(r'\{ "(com\.apple\.driver\.[^"]+)",\s+0x([0-9a-f]{8})u,\s+0x([0-9a-f]{8})u,\s+0x([0-9a-f]{8})u,\s+0x([0-9a-f]{8})u,\s+0x([0-9a-f]{8})u,\s+0x([0-9a-f]{8})u \},', text):
        keys[row.group(1)] = dict(zip(("cpu","gpu","ane","ram","dcs","chip"),
                                      (int(row.group(i), 16) for i in range(2, 8))))
    idx = {}
    tbl27 = re.search(r"AMI_CLPC_TABLE_27\s*=\s*\{([^}]+)\}", text)
    if tbl27:
        body = tbl27.group(1)
        for comp in ("cpu", "gpu", "ane", "ram", "dcs", "chip", "ave", "isp"):
            m = re.search(rf"\.{comp}\s*=\s*(\d+)", body)
            if m is not None:
                idx[comp] = int(m.group(1))
    else:
        for comp in ("CPU","GPU","ANE","RAM","DCS","CHIP","AVE","ISP"):
            m = re.search(rf"#define AMI_CLPC_IDX_{comp} (\d+)u", text)
            if m is not None:
                idx[comp.lower()] = int(m.group(1))
    return idx, keys

def main(argv=None):
    args = build_parser().parse_args(argv)
    scan27_path = args.scan27 or (args.scratch_dir / "scan27.out.txt")
    scan26_path = args.scan26 or (args.scratch_dir / "scan26.out.txt")
    idx27_scan, keys27_scan, media27 = parse_rust_scan(scan27_path)
    idx26_scan, keys26_scan, media26 = parse_rust_scan(scan26_path)
    idx27_bridge, keys27_bridge = parse_bridge(args.bridge)

    print("== 1) METHOD VALIDATION: scanned 27.2 vs compiled-in bridge table ==")
    fail = 0
    exp_idx = {"cpu":16,"gpu":25,"ane":24,"ram":26,"dcs":27,"chip":9}
    if idx27_scan != exp_idx:
        print(f"  INDEX MISMATCH: scan {idx27_scan} vs expected {exp_idx}"); fail += 1
    else:
        print(f"  indices match: {idx27_scan}")
    if set(keys27_scan) != set(keys27_bridge):
        print(f"  DRIVER SET MISMATCH: scan-only={set(keys27_scan)-set(keys27_bridge)} bridge-only={set(keys27_bridge)-set(keys27_scan)}"); fail += 1
    else:
        print(f"  driver set identical ({len(keys27_scan)} drivers)")
    bad = []
    for b in sorted(keys27_scan):
        for comp in ("cpu","gpu","ane","ram","dcs","chip"):
            if keys27_scan[b][comp] != keys27_bridge[b][comp]:
                bad.append((b, comp, hex(keys27_scan[b][comp]), hex(keys27_bridge[b][comp])))
    if bad:
        for x in bad: print(f"  KEY MISMATCH: {x}"); fail += 1
    else:
        print(f"  all 17x6=102 keys byte-identical")
    bridge_media = {"ave_idx": idx27_bridge.get("ave"), "isp_idx": idx27_bridge.get("isp")}
    scan_media = [(m[0], int(m[1]), int(m[2]+m[3],16), m[4], m[5]) for m in media27]
    print(f"  scan media: {scan_media}; bridge AVE idx={bridge_media['ave_idx']} ISP idx={bridge_media['isp_idx']}")
    if scan_media != [("com.apple.driver.AppleT8152CLPC", 60, 0x65415645, "AVE", "mJ"),
                      ("com.apple.driver.AppleT8152CLPC", 58, 0x65495350, "ISP", "mJ")] or bridge_media != {"ave_idx":60,"isp_idx":58}:
        print("  MEDIA MISMATCH"); fail += 1
    else:
        print("  media rows match (AVE idx60 key 0x65415645, ISP idx58 key 0x65495350, T8152 only, mJ)")
    print(f"  => method validation: {'PASS' if fail==0 else 'FAIL'}")

    print()
    print("== 2) macOS 26 derivation cross-checks ==")
    print(f"  INDICES_26: {idx26_scan}")
    print(f"  documented expectations: cpu idx 16 retained ({idx26_scan['cpu']==16}), gpu 24 ({idx26_scan['gpu']==24}), ane 23 ({idx26_scan['ane']==23})")
    shared = sorted(set(keys26_scan) & set(keys27_scan))
    only26 = sorted(set(keys26_scan) - set(keys27_scan))
    only27 = sorted(set(keys27_scan) - set(keys26_scan))
    print(f"  drivers in 26 scan: {len(keys26_scan)}; shared with 27: {len(shared)}; only-in-26: {only26}; only-in-27: {only27}")
    keydiff = [(b,c,hex(keys26_scan[b][c]),hex(keys27_scan[b][c])) for b in shared for c in ("cpu","gpu","ane","ram","dcs","chip") if keys26_scan[b][c]!=keys27_scan[b][c]]
    print(f"  low identifiers unchanged across 26->27 for all shared drivers: {'YES' if not keydiff else 'NO: '+str(keydiff)}")
    print(f"  MEDIA_26 rows: {len(media26)} -> {media26}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
