"""Run independent controller attempts in isolated CPU processes."""
import argparse,concurrent.futures,json,multiprocessing,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def one(path):
    from train15 import run_one
    output=ROOT/'results/main'/Path(path).name
    result=run_one(path,output)
    return dict(file=Path(path).name,status=result['status'],seconds=result['costs']['total_seconds'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='1'
    for path in [ROOT/'cache/reference_test.npz',ROOT/'results/reference_test.json']:
        if not path.is_file(): raise RuntimeError('Prepare the test evaluation reference before launching main: '+str(path))
    configs=sorted((ROOT/'configs/main').glob('*.json'))
    order=['dpok','flow_grpo','ram_local','grpo','ea_grpo','ea_anneal','am','gt_matching']
    configs=sorted(configs,key=lambda x:(int(x.stem.split('_s')[-1]),order.index(x.stem.rsplit('_s',1)[0])))
    start=time.perf_counter();records=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        futures={executor.submit(one,str(p)):p for p in configs}
        for future in concurrent.futures.as_completed(futures):
            path=futures[future]
            try: result=future.result()
            except Exception as error:
                result=dict(file=path.name,infrastructure_error=type(error).__name__+': '+str(error))
            records.append(result)
            print(json.dumps(dict(completed=len(records),total=len(configs),elapsed_seconds=time.perf_counter()-start,**result)),flush=True)
    output=dict(workers=a.workers,wall_seconds=time.perf_counter()-start,attempts=records)
    (ROOT/'results/pipeline.json').write_text(json.dumps(output,indent=2))
    if any('infrastructure_error' in row for row in records): raise RuntimeError('See recorded infrastructure errors')

if __name__=='__main__':main()
