"""Bounded real-data integration test, never a research experiment recipe.

Tiny random models and an artificial all-class task exercise software paths.
Their weights are test_only and cannot pass through the research CLI gates.
"""
from __future__ import annotations

import copy
import tempfile
import time
from pathlib import Path
import torch

from .data import MNISTData, state_to_pixels
from .dsbm import train_dsbm, load_checkpoint
from .evaluators import train_evaluators, load_evaluators
from .io import environment, json_hash, write_json, require_research_artifact
from .models import ResidualController, state_hash, parameter_count
from .oracle import MatchingOracle, OracleConfig
from .rewards import FrozenReward, freeze_task_spec
from .rl import Finetuner, RLConfig
from .sde import em_rollout


def run_smoke(data_root="data/mnist", output="reports/smoke"):
    started=time.perf_counter()
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(),2))
    data_config={"root":str(data_root),"split_seed":1601,"val_fraction":.15,"image_size":16}
    data=MNISTData(data_config)
    source=data.partition("fit",[1],limit=24)
    target=data.partition("fit",[7],limit=24)
    source_val=data.partition("val",[1],purpose="evaluation",limit=8)
    checks={"offline_sha256_verified":True,"fit_val_overlap_zero":data.audit()["fit_val_overlap"]==0}
    cfg={"seed":1901,"device":"cpu","model":{"image_channels":1,"base_channels":4,"time_dim":16},
         "sigma":.4,"steps":4,"cycles":2,"updates_per_projection":2,"first_projection_updates":2,
         "batch_size":8,"cache_size":16,"cache_refresh_updates":1,"rollout_batch_size":8,
         "lr":1e-3,"grad_clip":1.,"loss_weighting":"none","test_only":True,
         "metadata":{"test_only":True,"data_hash":data.fingerprint,"data_config":data_config,
                     "source_classes":[1],"target_classes":[7],"training_partition":"fit",
                     "source":source.summary(),"target":target.summary()}}
    records={}
    # All temporary weights are discarded; only the bounded test report survives.
    with tempfile.TemporaryDirectory(prefix="bridge_mnist_smoke_") as tmp:
        temp=Path(tmp)
        trainer=train_dsbm(source.states,target.states,cfg,temp/"base")
        loaded=load_checkpoint(temp/"base/checkpoint.pt")
        checks["both_directions_updated"]=all(state_hash(model)!=trainer.initial_hashes[name] for name,model in
                                                 [("forward",trainer.forward_model),("backward",trainer.backward_model)])
        checks["checkpoint_load_exact"]=state_hash(loaded.forward_model)==state_hash(trainer.forward_model)
        try:
            require_research_artifact(loaded.checkpoint,"smoke base")
            checks["research_rejects_smoke_base"]=False
        except ValueError:
            checks["research_rejects_smoke_base"]=True
        eval_config={"data":data_config,"evaluators":{"seed":1902,"steps":2,"batch_size":8,
                     "eval_every":1,"width":4,"feature_dim":8,"lr":1e-3,"projections":8,
                     "feature_samples":64,"fit_limit":80,"val_limit":80,"device":"cpu"}}
        train_evaluators(data,eval_config,temp/"evaluators",test_only=True)
        evaluators=load_evaluators(temp/"evaluators/evaluators.pt")
        base=loaded.forward_model.eval().requires_grad_(False)
        endpoint=em_rollout(base,source_val.states,4,.4,torch.Generator().manual_seed(1903)).endpoint
        # All ten classes avoids dependence on an intentionally untrained judge.
        # This is only a software-test fixture, not an MNIST scientific task.
        task_config={"name":"smoke_all_classes_ink","target_classes":list(range(10)),
                     "calibration_partition":"val","attribute":{"kind":"ink","threshold_mode":"base_quantile","quantile":.5},
                     "calibration":{"min_accepted":1}}
        spec=freeze_task_spec(task_config,state_to_pixels(endpoint),evaluators.reward,base_hash=state_hash(base),
                              evaluator_hash=evaluators.fingerprint,data_hash=data.fingerprint,test_only=True)
        reward=FrozenReward(evaluators.reward,spec)
        probe=state_to_pixels(endpoint).detach().requires_grad_(True)
        checks["hard_reward_detached"]=not reward(probe).requires_grad
        smooth=reward.smooth(probe).sum()
        smooth.backward()
        checks["privileged_smooth_gradient_finite"]=probe.grad is not None and bool(torch.isfinite(probe.grad).all())
        base_hash=state_hash(base)
        evaluator_hashes=(state_hash(evaluators.reward),state_hash(evaluators.independent))
        for method in ("grpo_loo","ea_grpo","ea_then_grpo","dpok","flow_grpo","ram_local","am"):
            torch.manual_seed(1904)
            controller=ResidualController(width=12)
            initial=state_hash(controller)
            rl_cfg=RLConfig(method=method,steps=4,sigma=.4,beta=.1,groups=2,group_size=8,batches=1,
                            epochs=2,time_samples=2,lr=3e-4,seed=1904,eval_every=1,ea_anneal_start=0,ea_anneal_end=1)
            tuner=Finetuner(base,controller,reward,rl_cfg,decode=state_to_pixels,
                           smooth_reward=reward.smooth if method=="am" else None)
            result=tuner.train_batch(source.states[:2],1)
            records[method]={"hard_queries":tuner.counters["training_reward_queries"],
                             "updates":tuner.counters["optimizer_updates"],
                             "intermediate_task_rewards":tuner.counters["intermediate_task_rewards"],
                             "parameters":parameter_count(controller),"finite_loss":bool(torch.isfinite(torch.tensor(result["loss"]))),
                             "weights_changed":state_hash(controller)!=initial,
                             "test_only":True}
            checks[method+"_execution"]=records[method]["finite_loss"] and records[method]["hard_queries"]==16 and records[method]["updates"]==2
        torch.manual_seed(1904)
        oracle=MatchingOracle(base,ResidualController(width=12),source.states,target.states,
                             OracleConfig(steps=4,sigma=.4,batch_size=8,epochs=2,seed=1904))
        oracle_result=oracle.train_batch()
        records["gt_matching"]={"hard_queries":0,"updates":oracle.counters["optimizer_updates"],
                                "target_sample_exposures":oracle.counters["target_sample_exposures"],
                                "finite_loss":bool(torch.isfinite(torch.tensor(oracle_result["loss"]))),"test_only":True}
        checks["oracle_execution"]=records["gt_matching"]["finite_loss"] and oracle.counters["optimizer_updates"]==2
        checks["frozen_base_unchanged"]=state_hash(base)==base_hash
        checks["frozen_evaluators_unchanged"]=evaluator_hashes==(state_hash(evaluators.reward),state_hash(evaluators.independent))
        checks["test_partition_never_loaded"]=not data.audit()["test_loaded"]
        checks["all_step_noise_finite"]=bool(torch.isfinite(endpoint).all())
        counters=dict(trainer.counters)
    report={"status":"passed" if all(checks.values()) else "failed", "test_only":True,
            "research_experiments_executed":False,"checks":checks,"methods":records,
            "pretrain_test_counters":counters,"evaluator_test_optimizer_updates":4,
            "wall_seconds":time.perf_counter()-started,"environment":environment(),
            "limits":{"image_size":16,"base_width":4,"dsbm_projections":4,"updates_per_projection":2,
                      "steps":4,"rl_batches_per_method":1,"rl_epochs":2},
            "claim":"Software integration only; no convergence, accuracy, speedup or method ranking is inferred.",
            "temporary_weights_retained":False}
    write_json(output/"smoke.json",report)
    if report["status"]!="passed":
        raise RuntimeError("bounded smoke failed: "+str([k for k,v in checks.items() if not v]))
    return report
