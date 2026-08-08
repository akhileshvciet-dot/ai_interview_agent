"""Copy app/ and data/ into netlify/functions so zip-it-and-ship-it bundles them.

Netlify ships only a function's own directory (plus pip-installed dependencies).
The FastAPI app package and its JSON data must therefore live inside
`netlify/functions/` for the Mangum handler (`netlify/functions/api.py`) to
import `app.main` and read the curriculum/candidates at runtime.

Run automatically by the `netlify.toml` build command; safe to run locally too.
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = ROOT / "netlify" / "functions"

SOURCES = ("app", "data")
EXCLUDE_DIRS = {"__pycache__"}
EXCLUDE_SUFFIXES = (".pyc",)


def _copy_tree(src: Path, dst: Path) -> None:
    try:
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
    except PermissionError:
        # Windows/OneDrive can hold a transient lock on __pycache__/.pyc files,
        # which defeats delete-then-copy. Fall back to an in-place sync: stale
        # pycache bytecode is harmless (Python recompiles against the copied
        # sources), so prune it best-effort and keep going.
        shutil.rmtree(dst, ignore_errors=True)
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if item.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
        elif item.suffix not in EXCLUDE_SUFFIXES:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst / rel)


def main() -> int:
    for name in SOURCES:
        src = ROOT / name
        dst = FUNCTIONS / name
        if not src.exists():
            print(f"[prepare] missing source directory: {src}")
            return 1
        _copy_tree(src, dst)
        print(f"[prepare] {src} -> {dst}")
    print(f"[prepare] functions bundle ready at {FUNCTIONS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
