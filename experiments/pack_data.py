r"""Pack the game logs into one zip for sharing (Google Drive): data/raw, data/labels, data/hand_labels.

Run:  .venv\Scripts\python.exe -m experiments.pack_data        -> release/CSEC_4910_data_v1.zip
The zip holds README.md (= docs/data_archive.md), MANIFEST.txt (code commit; every file's size and
SHA-256) and the data/ tree. data/mock (fake games from tests) is left out. release/ is git-ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

from .run import code_version

INCLUDE = ("data/raw", "data/labels", "data/hand_labels")


def files(root: Path) -> list[Path]:
    return sorted(p for d in INCLUDE for p in (root / d).rglob("*") if p.is_file())


def pack(root: Path, out: Path) -> tuple[int, int]:
    paths = files(root)
    manifest = [f"code commit: {code_version()}", f"files: {len(paths)}", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(root / "docs" / "data_archive.md", "README.md")
        for p in paths:
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {len(data):>12}  {rel}")
            z.writestr(rel, data)
        z.writestr("MANIFEST.txt", "\n".join(manifest) + "\n")
    return len(paths), out.stat().st_size


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("release/CSEC_4910_data_v1.zip"))
    args = ap.parse_args(argv)
    n, size = pack(Path("."), args.out)
    print(f"{n} files -> {args.out} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
