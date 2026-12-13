"""Verify SHA-256 checksums of upstream backbone weights and bundled ReCAST-RNA adapter checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ReCAST-RNA adapter and upstream backbone weights.")
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Repository or workspace root")
    args = parser.parse_args()

    root = Path(args.root)
    manifest = json.loads((REPO_ROOT / "configs" / "weights_manifest.json").read_text(encoding="utf-8"))
    all_ok = True
    for name, meta in manifest.items():
        target = root / meta["relative_path"]
        if not target.exists():
            print(f"[MISSING] {name}: expected at {target}")
            if meta.get("redistributed_in_git", True):
                all_ok = False
            continue
        if "sha256" in meta:
            digest = sha256_file(target)
            if digest != meta["sha256"]:
                print(f"[SHA256 MISMATCH] {name}: got {digest}, expected {meta['sha256']}")
                all_ok = False
            else:
                print(f"[VERIFIED] {name}: SHA-256 match ({target.stat().st_size / (1024**2):.2f} MiB)")
        else:
            print(f"[PRESENT] {name}: {target} ({target.stat().st_size / 1024:.1f} KiB)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
