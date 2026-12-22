"""Separate predeclared 400-update GT diagnostic, outside the matched ranking."""
import json, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def prepare():
    paths=[]
    for seed in (2101,2102,2103):
        cfg=json.loads((ROOT/'configs/main'/f'gt_matching_s{seed}.json').read_text())
        cfg.update(batches=400,eval_every=100)
        path=ROOT/'configs/oracle_long'/f'gt_matching_s{seed}.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and json.loads(path.read_text())!=cfg:
            raise RuntimeError('Existing long-oracle config differs')
        path.write_text(json.dumps(cfg,indent=2));paths.append(path)
    return paths

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    paths=prepare()
    if args.prepare_only:
        print('Prepared separate 400-update oracle configs; no training executed',flush=True);return
    if len(list((ROOT/'results/main').glob('*.json')))!=24:
        raise RuntimeError('Finish the matched main attempts first')
    os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='1'
    from train15 import run_one
    start=time.perf_counter();records=[]
    for path in paths:
        r=run_one(path,ROOT/'results/oracle_long'/path.name)
        records.append(dict(seed=r['config']['seed'],status=r['status'],costs=r['costs']))
    (ROOT/'results/oracle_long_pipeline.json').write_text(json.dumps(dict(wall_seconds=time.perf_counter()-start,attempts=records,
        comparison='Separate 400-update, 12800-target-exposure diagnostic, outside the main 60-update ranking; repeated first60 updates are not new independent replicas.'),indent=2))

if __name__=='__main__':main()
