"""Command line. Planning is inert; every training stage is an explicit command."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch

from .config import budget_plan, load_config
from .io import write_json


def parser():
    p=argparse.ArgumentParser(prog="bridge-mnist",description="From-scratch DSBM and terminal-reward MNIST adaptation")
    p.add_argument("--threads",type=int,default=2,help="PyTorch CPU threads; default 2")
    commands=p.add_subparsers(dest="command",required=True)
    for name in ("check-config","plan"):
        q=commands.add_parser(name);q.add_argument("--config",required=True)
    q=commands.add_parser("audit-data")
    q.add_argument("--config",default="configs/evaluators.json")
    q.add_argument("--data-root")
    q=commands.add_parser("smoke",help="Bounded tests only, always test_only; no research schedule")
    q.add_argument("--data-root",default="data/mnist")
    q.add_argument("--output",default="reports/smoke")
    q=commands.add_parser("summarize",help="Aggregate explicit completed/failed/missing run paths; does not train")
    q.add_argument("--inputs",nargs="+",required=True)
    q.add_argument("--output",required=True)
    for name in ("train-evaluators","pretrain","validate-base","calibrate-task","finetune","oracle","evaluate"):
        q=commands.add_parser(name)
        q.add_argument("--config",required=True)
        q.add_argument("--output",required=True)
        q.add_argument("--data-root")
        if name in {"pretrain","finetune","oracle"}:
            q.add_argument("--resume")
        if name not in {"train-evaluators","pretrain"}:
            q.add_argument("--base",required=True)
            q.add_argument("--evaluators",required=True)
        if name in {"calibrate-task","finetune","oracle"}:
            q.add_argument("--quality",required=True)
        if name in {"finetune","oracle","evaluate"}:
            q.add_argument("--task",required=True)
        if name == "evaluate":
            q.add_argument("--controller",default=None)
            q.add_argument("--partition",choices=("test","val"),default="test")
    return p


def _plan(path):
    c=load_config(path)
    result=budget_plan(c)
    if c["kind"] == "suite":
        base=Path(path).resolve().parent.parent
        result["recipes"]={group:[{"config":rel,**budget_plan(load_config(base/rel))} for rel in c[group]]
                           for group in ("pretrains","tasks","finetunes","oracles")}
        result["base_seeds"]=c["base_seeds"]
        result["rl_seeds"]=c["rl_seeds"]
        result["expansion_note"]="A task is paired with its declared pretrain_config; no run is launched or implicitly expanded."
    return result


def _validate_research_dispatch(command, cfg):
    """Reject wrong recipes/test fixtures before loading data or any weights."""
    kinds={"train-evaluators":{"evaluators"}, "pretrain":{"pretrain"},
           "validate-base":{"pretrain"}, "calibrate-task":{"task"},
           "finetune":{"finetune"}, "oracle":{"oracle"},
           "evaluate":{"pretrain","finetune","oracle","task"}}
    if command not in kinds:
        return
    if cfg["kind"] not in kinds[command]:
        raise ValueError(f"{command} requires kind in {sorted(kinds[command])}")
    if cfg.get("test_only") is not False:
        raise ValueError("research commands require explicit test_only=false; use the bounded smoke command for tests")
    if cfg.get("dsbm",{}).get("test_only",False):
        raise ValueError("research commands reject a nested dsbm.test_only configuration")


def main(argv=None):
    args=parser().parse_args(argv)
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        if args.command == "summarize":
            from .analysis import summarize_runs
            result=summarize_runs(args.inputs,args.output)
        elif args.command == "smoke":
            from .smoke import run_smoke
            result=run_smoke(args.data_root,args.output)
        elif args.command == "plan":
            result=_plan(args.config)
        else:
            cfg=load_config(args.config)
            _validate_research_dispatch(args.command,cfg)
            if getattr(args,"data_root",None):
                if "data" not in cfg:
                    raise ValueError("this configuration does not define a data section")
                cfg["data"]["root"]=args.data_root
            if args.command == "check-config":
                result={"status":"valid","kind":cfg["kind"],"name":cfg.get("name"),"experiments_executed":False}
            elif args.command == "audit-data":
                if "data" not in cfg:
                    raise ValueError("audit-data requires a configuration with a data section")
                from .data import MNISTData
                result=MNISTData(cfg["data"]).audit()
            elif args.command == "train-evaluators":
                if cfg["kind"] != "evaluators":
                    raise ValueError("train-evaluators requires an evaluators config")
                from .data import MNISTData
                from .evaluators import train_evaluators
                bundle=train_evaluators(MNISTData(cfg["data"]),cfg,args.output)
                result={"status":"complete","fingerprint":bundle.fingerprint,"metadata":bundle.metadata}
            else:
                from . import workflow
                if args.command == "pretrain":
                    result=workflow.pretrain(cfg,args.output,resume=args.resume)
                elif args.command == "validate-base":
                    result=workflow.validate_base(cfg,args.base,args.evaluators,args.output)
                elif args.command == "calibrate-task":
                    result=workflow.calibrate_task(cfg,args.base,args.evaluators,args.quality,args.output)
                elif args.command in {"finetune","oracle"}:
                    result=getattr(workflow,args.command)(cfg,args.base,args.evaluators,args.task,args.quality,args.output,resume=args.resume)
                else:
                    result=workflow.evaluate(cfg,args.base,args.evaluators,args.task,args.controller,args.output,partition=args.partition)
        print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
        if args.command == "validate-base" and not result.get("passed",False):
            return 2
        return 0
    except (ValueError,RuntimeError,FileNotFoundError,FloatingPointError) as error:
        result={"status":"failed","command":args.command,"error_type":type(error).__name__,"error":str(error)}
        if getattr(args,"output",None):
            write_json(Path(args.output)/"failure.json",result)
        print(json.dumps(result,ensure_ascii=False),file=sys.stderr)
        return 1
