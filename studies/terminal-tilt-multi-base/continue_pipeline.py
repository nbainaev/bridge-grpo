"""Wait for full validation selection, then run the declared held-out phases.

This convenience runner does not change configs or inspect held-out results to
make decisions. Use it once; normal run_study commands are equivalent.
"""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    selected=ROOT/'results/selected.json'
    while not selected.exists(): time.sleep(2)
    cfg=json.loads(selected.read_text())
    assert len(list((ROOT/'results/tune').glob('*.json')))==144
    assert all(m in cfg for m in ['dpok','flow_grpo','ram_local','grpo','ea_grpo','ea_anneal','am'])
    processes=[]
    for phase,workers in [('main',6),('mechanism',2)]:
        log=(ROOT/(phase+'.log')).open('w')
        proc=subprocess.Popen([sys.executable,'run_study.py','--phase',phase,'--workers',str(workers)],
                              cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        processes.append((phase,proc,log))
        print('STARTED',phase,'pid',proc.pid,flush=True)
    failures=[]
    for phase,proc,log in processes:
        code=proc.wait();log.close()
        print('FINISHED',phase,'exit',code,flush=True)
        if code: failures.append(phase)
    if failures: raise RuntimeError('Failed phases: '+','.join(failures))
    subprocess.run([sys.executable,'summarize.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'make_report.py'],cwd=ROOT,check=True)

if __name__=='__main__':main()
