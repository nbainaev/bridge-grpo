"""Package the completed study without raw sample/reference caches."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
EXCLUDED_SUFFIXES = {'.npz', '.npy', '.log', '.tmp', '.pyc', '.zip'}
EXCLUDED_PARTS = {'__pycache__', '.git', 'raw'}
EXCLUDED_NAMES = {'manifest.json', 'library_receipts.json'}


def included(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    return (path.is_file() and path.suffix not in EXCLUDED_SUFFIXES
            and not EXCLUDED_PARTS.intersection(rel.parts)
            and path.name not in EXCLUDED_NAMES)


def main() -> None:
    paths = sorted(p for p in ROOT.rglob('*') if included(p))
    records = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for p in paths]
    manifest = dict(study='bridge14', date='2026-12-22', files=records,
                    excluded='Raw trajectories, endpoint/reference arrays, .npz/.npy caches, console logs, Python caches, previous archives and Library receipts.',
                    note='Model weights and aggregate scalar diagnostics are included. Manifest does not hash itself.')
    manifest_path = ROOT / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    target = ROOT.parent / 'bridge14.zip'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as out:
        for path in paths + [manifest_path]:
            out.write(path, 'bridge14/' + str(path.relative_to(ROOT)))
    with zipfile.ZipFile(target) as inp:
        assert inp.testzip() is None, 'ZIP CRC failure'
        names = inp.namelist()
        assert len([n for n in names if n.startswith('bridge14/results/main/')
                    and n.endswith('.json')]) == 210
        assert len([n for n in names if n.startswith('bridge14/results/main/')
                    and n.endswith('.pt')]) == 209
        assert not any(Path(n).suffix in EXCLUDED_SUFFIXES for n in names)
        for rec in records:
            data = inp.read('bridge14/' + rec['path'])
            assert len(data) == rec['bytes']
            assert hashlib.sha256(data).hexdigest() == rec['sha256']
    print(json.dumps(dict(path=str(target), files=len(paths)+1,
                          bytes=target.stat().st_size,
                          sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                          crc_and_manifest_verified=True)))


if __name__ == '__main__':
    main()
