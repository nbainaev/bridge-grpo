"""Package the complete study, excluding dataset and generated arrays and temporary work."""
import ast,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
METHODS=['dpok','flow_grpo','ram_local','grpo','ea_grpo','ea_anneal','am','gt_matching']

def included(path):
    rel=path.relative_to(ROOT)
    if not path.is_file() or path.is_symlink():return False
    if any(p in {'__pycache__','cache','input','.git'} for p in rel.parts):return False
    if path.suffix in {'.zip','.log','.pyc','.tmp','.npz','.npy'}:return False
    if 'receipt' in path.name or path.name in {'manifest15.json','archive15.json'}:return False
    return True

def main():
    for method in METHODS:
        for seed in (2101,2102,2103):
            path=ROOT/'results/main'/f'{method}_s{seed}.json'
            r=json.loads(path.read_text())
            assert r['status'] in {'completed','failed'}
            assert r['base_hash_before']==r['base_hash_after']
            if r['status']=='completed':assert path.with_suffix('.pt').is_file()
    for name in ['mnist15.md','methods15.md','README.md','learning15.png','learning_rl15.png','translations15.png','difference15.png','results/summary15.json','results/summary15.csv']:
        assert (ROOT/name).is_file(),name
    for path in ROOT.glob('*.py'):ast.parse(path.read_text(),filename=path.name)
    files=sorted(p for p in ROOT.rglob('*') if included(p))
    records=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
    manifest=dict(study='mnist15',files=records,excluded='Dataset arrays, generated reference caches, raw trajectories/endpoints, duplicate input zip, console logs and Python caches.',
                  retained='Code, weights, scalar results, and documentation. Restore the original MNIST subset separately.')
    (ROOT/'manifest15.json').write_text(json.dumps(manifest,indent=2))
    files.append(ROOT/'manifest15.json');target=ROOT/'mnist.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in files:archive.write(path,'mnist/'+str(path.relative_to(ROOT)))
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for record in records:
            content=archive.read('mnist/'+record['path'])
            assert hashlib.sha256(content).hexdigest()==record['sha256']
    receipt=dict(file=target.name,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),entries=len(files),crc_verified=True,manifest_verified=True)
    (ROOT/'archive15.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))

if __name__=='__main__':main()
