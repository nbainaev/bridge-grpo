#!/usr/bin/env python3
"""Build the source/config/test archive; exclude caches, weights and run outputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED={".git",".venv","__pycache__","build","dist","runs",".pytest_cache",".ruff_cache"}

def included(path):
    rel=path.relative_to(ROOT)
    if any(part in EXCLUDED or part.endswith(".egg-info") for part in rel.parts):
        return False
    if path.suffix in {".pyc",".pt",".pth",".zip",".whl",".npz",".npy"}:
        return False
    return path.name not in {"MANIFEST.json","SHA256SUMS","library_receipts.json"}

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=str(ROOT.parent/"dsbm.zip"))
    args=parser.parse_args(argv)
    files=sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p))
    items=[{"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,
            "sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
    manifest={"project":"bridge-mnist","version":"0.1.0","research_experiments_executed":False,
              "delivery":"from-scratch DSBM code, proposed configs, bounded tests; dataset provided separately",
              "pretrained_weights_included":False,"raw_trajectory_results_included":False,
              "historical_results":"reports/previous_pilot.json is explicitly from the previous SBFlow pilot",
              "files":items}
    (ROOT/"MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    (ROOT/"SHA256SUMS").write_text("".join(f"{v['sha256']}  {v['path']}\n" for v in items))
    output=Path(args.output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in files+[ROOT/"MANIFEST.json",ROOT/"SHA256SUMS"]:
            archive.write(p,Path("mnist_dsbm")/p.relative_to(ROOT))
    with zipfile.ZipFile(output) as archive:
        bad=archive.testzip()
        if bad:
            raise RuntimeError(f"archive CRC failed: {bad}")
        stored=json.loads(archive.read("mnist_dsbm/MANIFEST.json"))
        for item in stored["files"]:
            content=archive.read("mnist_dsbm/"+item["path"])
            if hashlib.sha256(content).hexdigest()!=item["sha256"]:
                raise RuntimeError(f"archive hash mismatch: {item['path']}")
    print(json.dumps({"path":str(output),"bytes":output.stat().st_size,
                      "sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
                      "entries":len(files)+2,"crc_and_manifest_verified":True},indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
