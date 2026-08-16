"""Download remaining raw sources. Safe to re-run; cached files are skipped."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drugresp.config import load_config
from drugresp.io_load import ensure_raw_file

# Required first, then optional large files.
ORDER = [
    "cellosaurus",
    "depmap_expression",
    "depmap_mutations",
    "depmap_copy_number",
    "ctrpv2_archive",
]


def main() -> int:
    cfg = load_config()
    raw = Path(cfg["paths"]["raw"])
    failed = []
    for key in ORDER:
        spec = cfg["download"]["sources"][key]
        dest = raw / spec["filename"]
        print(f"=== {key} -> {dest.name} ===", flush=True)
        try:
            path, digest = ensure_raw_file(
                dest,
                spec["urls"],
                spec.get("sha256"),
                min_bytes=int(spec.get("min_bytes") or 0),
            )
            print(f"OK {path.name} {path.stat().st_size} {digest}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {key}: {exc}", flush=True)
            failed.append(key)
    print("done; failed=", failed, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
