"""Verify SHA-256 checksums of bundled ReCAST-RNA adapter checkpoints and upstream backbone weights."""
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


def verify_manifest(root: Path, external_dir: Path | None = None, require_external: bool = False) -> int:
    manifest_p = REPO_ROOT / "configs" / "weights_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    all_ok = True
    for name, meta in manifest.items():
        if name.startswith("_") or not isinstance(meta, dict):
            continue
        rel = meta.get("relative_path") or meta.get("path")
        if not rel:
            continue
        is_bundled = bool(meta.get("redistributed_in_git", meta.get("bundled_in_repo", True)))
        if (not is_bundled) and external_dir is not None and str(rel).startswith("external/"):
            target = external_dir / Path(str(rel)[len("external/") :])
        else:
            target = root / rel

        if not target.exists():
            tag = "[MISSING REQUIRED]" if (is_bundled or require_external) else "[EXTERNAL NOT DOWNLOADED]"
            print(f"{tag} {name}: expected at {target}")
            if not is_bundled and "upstream_reference" in meta:
                print(f"    Upstream: {meta['upstream_reference']}")
            if is_bundled or require_external:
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SHA-256 checksums of ReCAST-RNA bundled & upstream weights.")
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Repository or workspace root")
    parser.add_argument("--external-dir", type=str, default=None, help="Optional directory containing upstream ProRB/RNAtranslator weights")
    parser.add_argument("--require-external", action="store_true", help="Fail if non-redistributed upstream backbones are absent")
    args = parser.parse_args()
    ext = Path(args.external_dir) if args.external_dir else None
    return verify_manifest(Path(args.root), external_dir=ext, require_external=bool(args.require_external))


if __name__ == "__main__":
    sys.exit(main())
