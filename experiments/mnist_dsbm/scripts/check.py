#!/usr/bin/env python3
"""Run bounded tests and write an auditable result; never launch a research run."""
from __future__ import annotations
import json
import sys
import time
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import torch
from bridge_mnist.io import environment, sha256_file

class RecordedResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.records=[]
    def startTest(self,test):
        self.started=time.perf_counter()
        super().startTest(test)
    def addSuccess(self,test):
        self.records.append({"test":test.id(),"status":"passed","seconds":time.perf_counter()-self.started})
        super().addSuccess(test)
    def addFailure(self,test,error):
        self.records.append({"test":test.id(),"status":"failed","seconds":time.perf_counter()-self.started})
        super().addFailure(test,error)
    def addError(self,test,error):
        self.records.append({"test":test.id(),"status":"error","seconds":time.perf_counter()-self.started})
        super().addError(test,error)
    def addSkip(self,test,reason):
        self.records.append({"test":test.id(),"status":"skipped","reason":reason})
        super().addSkip(test,reason)

def main():
    torch.set_num_threads(2)
    started=time.perf_counter()
    suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    result=unittest.TextTestRunner(verbosity=2,resultclass=RecordedResult).run(suite)
    report={"status":"passed" if result.wasSuccessful() else "failed", "research_experiments_executed":False,
            "test_only":True,"tests_run":result.testsRun,"failures":len(result.failures),
            "errors":len(result.errors),"skipped":len(result.skipped),"wall_seconds":time.perf_counter()-started,
            "records":result.records,"environment":environment(),
            "source_sha256":{str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/"src").rglob("*.py"))}}
    output=ROOT/"reports"/"unit_tests.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    return 0 if result.wasSuccessful() else 1

if __name__=="__main__":
    raise SystemExit(main())
