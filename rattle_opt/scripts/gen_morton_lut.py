#!/usr/bin/env python3
"""Generate and verify the 3x128 7-bit 3D Morton LUT tables used in src/morton_key3.hpp."""
import re
import sys
from pathlib import Path


def spread3(v: int) -> int:
    out = 0
    for b in range(7):
        if (v >> b) & 1:
            out |= 1 << (3 * b)
    return out


def tables():
    return {
        "kMorton3D7BitZ": [spread3(i) << 0 for i in range(128)],
        "kMorton3D7BitY": [spread3(i) << 1 for i in range(128)],
        "kMorton3D7BitX": [spread3(i) << 2 for i in range(128)],
    }


def verify_header(hdr_path: Path) -> None:
    txt = hdr_path.read_text()
    for name, expected in tables().items():
        m = re.search(rf"{name}\[128\]\s*=\s*\{{([^}}]+)\}}", txt, re.S)
        if not m:
            raise SystemExit(f"FAIL: table {name} not found in {hdr_path}")
        got = [int(tok, 0) for tok in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
        if got != expected:
            raise SystemExit(f"FAIL: table {name} mismatch (len {len(got)} vs {len(expected)})")
    print(f"OK: all 3x128 LUT entries in {hdr_path} match bit-spread derivation.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify":
        verify_header(Path(sys.argv[2]))
    else:
        for name, vals in tables().items():
            print(f"static constexpr U32 {name}[128] = {{")
            for r in range(0, 128, 8):
                print("    " + ", ".join(f"0x{v:06x}U" for v in vals[r:r + 8]) + ",")
            print("};")
