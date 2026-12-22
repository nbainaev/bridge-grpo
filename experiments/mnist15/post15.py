"""Continue the already authorized pilot after the main worker pool finishes."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def ready():
    pipeline=ROOT/'results/pipeline.json'
    if not pipeline.is_file():return False
    result=json.loads(pipeline.read_text())
    if len(result.get('attempts',[]))!=24:return False
    if any('infrastructure_error'in r for r in result['attempts']):
        raise RuntimeError('Main infrastructure error: inspect pipeline before continuing')
    return len(list((ROOT/'results/main').glob('*.json')))==24

def main():
    last=None;start=time.perf_counter()
    while not ready():
        n=len(list((ROOT/'results/main').glob('*.json')))
        if n!=last:print(json.dumps({'waiting_for_main':True,'recorded_main_attempts':n,'expected':24}),flush=True);last=n
        time.sleep(20)
    phases=[['oracle_long15.py'],['analyze15.py'],['report15.py'],['plots15.py'],['finish15.py','--include-oracle-long']]
    records=[]
    for phase in phases:
        print(json.dumps({'starting_post_phase':phase}),flush=True);tick=time.perf_counter()
        p=subprocess.run([sys.executable,*phase],cwd=ROOT)
        records.append(dict(command=phase,seconds=time.perf_counter()-tick,returncode=p.returncode))
        status=dict(phases=records,wall_including_wait=time.perf_counter()-start)
        (ROOT/'results/post_pipeline.json').write_text(json.dumps(status,indent=2))
        if p.returncode:raise RuntimeError('Post phase failed: '+str(phase))
    print(json.dumps({'post_pipeline':'completed','next':'Human-readable interpretation, final review, archive and Library save'}),flush=True)

if __name__=='__main__':main()
