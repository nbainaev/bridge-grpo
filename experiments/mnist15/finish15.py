"""Post-training fixed-example translation and absolute-difference grids.

Run only after the main worker pool finishes. Existing matched frozen-base
metrics are validated and reused, never recomputed. This script generates only
the fixed first-batch examples and saves JSON/figures, never raw sample arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import core15 as c
from data15 import load_data
from evaluation15 import Evaluator
from train15 import atomic_json

ROOT=Path(__file__).resolve().parent
SEEDS=(2101,2102,2103)
METHODS=('dpok','flow_grpo','ram_local','grpo','ea_grpo','ea_anneal','am','gt_matching')
NAMES={'dpok':'DPOK','flow_grpo':'Flow-GRPO','ram_local':'RAM-local',
       'grpo':'GRPO-LOO','ea_grpo':'EA-GRPO','ea_anneal':'EA → GRPO',
       'am':'AM, smooth oracle','gt_matching':'GT matching, 60 updates'}
N_FINAL=384
GRID_SEED=2101
EVAL_SEED=15200
GRID_COUNT=12


def reference_signature(evaluator):
    """Fingerprint scientific reference values, independent of NPZ timestamps."""
    digest=hashlib.sha256()
    for key in sorted(evaluator.references):
        digest.update(key.encode())
        for field in sorted(evaluator.references[key]):
            value=evaluator.references[key][field]
            digest.update(field.encode())
            if value is not None:
                array=np.ascontiguousarray(value)
                digest.update(str(array.dtype).encode());digest.update(str(array.shape).encode())
                digest.update(array.tobytes())
    for model in (evaluator.reward,evaluator.independent):
        digest.update(c.tensor_state_hash(model).encode())
    return digest.hexdigest()


def final_source_rows(evaluator,seed,n=N_FINAL):
    rng=torch.Generator().manual_seed(EVAL_SEED+seed+10000)
    if n<=len(evaluator.source): return torch.randperm(len(evaluator.source),generator=rng)[:n]
    return torch.randint(len(evaluator.source),(n,),generator=rng)


def source_hash(evaluator,rows):
    return hashlib.sha256(evaluator.indices[rows].numpy().tobytes()).hexdigest()


def read_matched_base(base,evaluator):
    """Validate already-computed 3x384 metrics; perform zero new rollouts/queries."""
    path=ROOT/'results/frozen_base_final.json'
    record=json.loads(path.read_text())
    assert record['base_hash']==c.tensor_state_hash(base)
    assert record['training_reward_queries']==0
    by_seed={int(row['seed']):row for row in record['rows']}
    assert set(by_seed)==set(SEEDS)
    for seed in SEEDS:
        row=by_seed[seed];metrics=row['metrics']
        assert row['split']=='test' and row['n']==N_FINAL and metrics['n']==N_FINAL
        assert row['evaluation_seed']==EVAL_SEED+seed+10000
        assert metrics['source_indices_sha256']==source_hash(evaluator,final_source_rows(evaluator,seed))
        assert metrics['kl']==0.0 and metrics['kl_max']==0.0
    return dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                validated_seeds=list(SEEDS),n_per_seed=N_FINAL,
                new_rollouts=0,new_reward_queries=0,
                note='Existing matched frozen-base results reused without recomputation')


def load_control(record_path,base_hash,expected_source_hash,label,expected_task):
    if not record_path.exists():
        raise FileNotFoundError('Main result is missing; finish training first: '+str(record_path))
    record=json.loads(record_path.read_text())
    if record['status']=='failed':
        return None,dict(label=label,status='failed',record=str(record_path.relative_to(ROOT)),
                         failure=record.get('failure'))
    if record['status']!='completed': raise ValueError('Unsupported result status: '+str(record_path))
    cfg=record['config']
    assert cfg['seed']==GRID_SEED and cfg['split']=='test'
    assert cfg['final_samples']==N_FINAL and cfg.get('eval_seed',EVAL_SEED)==EVAL_SEED
    assert record['final']['source_indices_sha256']==expected_source_hash
    assert record['base_hash_before']==base_hash and record['base_hash_after']==base_hash
    assert record['task']==expected_task
    model_path=record_path.with_suffix('.pt')
    saved=torch.load(model_path,map_location='cpu',weights_only=True)
    assert saved['config']==cfg and saved['base_hash']==base_hash
    assert saved['task']==expected_task
    control=c.Controller(width=cfg.get('controller_width',12))
    control.load_state_dict(saved['control']);control.eval().requires_grad_(False)
    assert c.tensor_state_hash(control)==record['final_controller_hash']
    metadata=dict(label=label,status='completed',method=cfg['method'],controller_seed=GRID_SEED,
                  optimizer_updates=record['costs']['optimizer_updates'],
                  record=str(record_path.relative_to(ROOT)),
                  checkpoint=str(model_path.relative_to(ROOT)),
                  checkpoint_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest())
    return control,metadata


@torch.no_grad()
def annotate_images(images,evaluator):
    reward_class=evaluator.reward(images).argmax(1)
    independent_class=evaluator.independent(images).argmax(1)
    ink=images.flatten(1).mean(1)
    hard=(reward_class==int(evaluator.task['target_label']))&(ink>=float(evaluator.task['threshold']))
    return dict(hard_reward=hard.long().tolist(),reward_classifier_argmax=reward_class.tolist(),
                independent_classifier_argmax=independent_class.tolist(),mean_ink=ink.tolist())


@torch.no_grad()
def prefix_outputs(base,control,pixels,stage,noise_seed):
    """Reproduce final evaluation's complete first batch, including raw clipping.

    This is exactly the first iteration of evaluation15.outputs with batch=32.
    The 12 displayed examples are selected only after this full batch runs so
    both RNG tensor shape and convolution batch shape match final evaluation.
    """
    assert len(pixels)==32
    generator=torch.Generator().manual_seed(noise_seed)
    noise=torch.randn(len(pixels),1,c.K,1024,generator=generator)
    _,u,endpoints=c.rollout(base,control,c.normalize(pixels),noise,stage,store=False)
    raw=endpoints[:,0]
    images=c.denormalize(raw)
    if not torch.isfinite(raw).all() or not torch.isfinite(u).all():
        raise FloatingPointError('Nonfinite endpoint or control in fixed translation examples')
    scaler=c.load_scaler()
    raw_pixels=((raw-scaler['offset'])/scaler['scale'])[:GRID_COUNT]
    lower=(raw_pixels<0).float().mean(1)
    upper=(raw_pixels>1).float().mean(1)
    diagnostics=dict(n=GRID_COUNT,purpose='Fixed-example diagnostic only; not a population metric',
        noise_prefix_sha256=hashlib.sha256(noise.contiguous().numpy().tobytes()).hexdigest(),
        domain='Inverse-scaled pixels before clamp(0,1)',
        lower_fraction_per_image=lower.tolist(),upper_fraction_per_image=upper.tolist(),
        outside_fraction_per_image=(lower+upper).tolist(),
        lower_fraction=float(lower.mean()),upper_fraction=float(upper.mean()),
        outside_fraction=float((lower+upper).mean()),
        raw_min_per_image=raw_pixels.min(1).values.tolist(),
        raw_max_per_image=raw_pixels.max(1).values.tolist(),
        raw_endpoint_rms_per_image=raw[:GRID_COUNT].square().mean(1).sqrt().tolist(),
        path_kl_per_image=(.5*u[:GRID_COUNT].square().sum((-1,-2))[:,0]).tolist())
    return images[:GRID_COUNT],diagnostics


def plot_translation_rows(rows,task,source_ids,path):
    nrows=len(rows)
    fig,axes=plt.subplots(nrows,GRID_COUNT,figsize=(15.4,1.08*nrows+1.4),squeeze=False)
    for r,row in enumerate(rows):
        images=row.get('images')
        for j,axis in enumerate(axes[r]):
            axis.set_xticks([]);axis.set_yticks([])
            if images is None:
                axis.set_facecolor('#ededed')
                axis.text(.5,.5,'failed',ha='center',va='center',fontsize=8,transform=axis.transAxes)
            else:
                axis.imshow(images[j,0].numpy(),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                if row['kind']=='source':
                    axis.set_title(f'TEST id {source_ids[j]}',fontsize=7)
                elif row['kind']=='real':
                    axis.set_title(f'TEST id {row["metadata"]["original_indices"][j]}',fontsize=7)
                else:
                    reward=row['metadata']['annotations']['hard_reward'][j]
                    predicted=row['metadata']['annotations']['independent_classifier_argmax'][j]
                    color=('#207339' if reward==1 and predicted==task['target_label'] else
                           '#a65d00' if reward==1 else '#333333')
                    axis.set_title(f'R={reward} C={predicted}',fontsize=7,color=color)
            for spine in axis.spines.values(): spine.set_linewidth(.4)
        axes[r,0].set_ylabel(row['label'],fontsize=8,rotation=0,ha='right',va='center',labelpad=9)
    fig.suptitle('Fixed MNIST translations: first 12 final-evaluation inputs, controller seed 2101',fontsize=13,y=.995)
    fig.text(.17,.012,
        'Same source inputs and Gaussian innovations for all generated rows; no selection by output quality. '
        'R: frozen binary reward; C: independent classifier.\n'
        'AM uses a smooth privileged reward; GT matching sees real FIT targets. '
        'The final real TEST row is unpaired and is not the desired image for each column.',fontsize=8,va='bottom')
    fig.subplots_adjust(left=.17,right=.995,top=.955,bottom=.07,hspace=.35,wspace=.07)
    fig.savefig(path,dpi=180);plt.close(fig)


def plot_difference_rows(rows,base_images,path):
    comparisons=[row for row in rows if row['kind']=='method']
    max_difference=max([float((row['images']-base_images).abs().max())
                        for row in comparisons if row.get('images') is not None]+[0.0])
    vmax=max(max_difference,1e-8)
    fig,axes=plt.subplots(len(comparisons),GRID_COUNT,
                          figsize=(15.4,1.08*len(comparisons)+1.4),squeeze=False)
    color_image=None
    for r,row in enumerate(comparisons):
        images=row.get('images')
        differences=None if images is None else (images-base_images).abs()
        if differences is not None:
            row['metadata']['difference_from_base']=dict(
                n=GRID_COUNT,purpose='Fixed-example diagnostic only; not a population metric',
                mean_absolute_difference_per_image=differences.flatten(1).mean(1).tolist(),
                maximum_absolute_difference_per_image=differences.flatten(1).max(1).values.tolist(),
                mean_absolute_difference=float(differences.mean()),
                maximum_absolute_difference=float(differences.max()))
        for j,axis in enumerate(axes[r]):
            axis.set_xticks([]);axis.set_yticks([])
            if differences is None:
                axis.set_facecolor('#ededed')
                axis.text(.5,.5,'failed',ha='center',va='center',fontsize=8,transform=axis.transAxes)
            else:
                color_image=axis.imshow(differences[j,0].numpy(),cmap='magma',vmin=0,vmax=vmax,
                                        interpolation='nearest')
                mae=float(differences[j].mean())
                axis.set_title(f'MAE {mae:.3g}',fontsize=7)
            for spine in axis.spines.values(): spine.set_linewidth(.4)
        axes[r,0].set_ylabel(row['label'],fontsize=8,rotation=0,ha='right',va='center',labelpad=9)
    if color_image is not None:
        cax=fig.add_axes([.945,.13,.012,.72])
        colorbar=fig.colorbar(color_image,cax=cax)
        colorbar.set_label('|output − frozen base|, pixel intensity',fontsize=8)
        colorbar.ax.tick_params(labelsize=7)
    fig.suptitle('Absolute change from frozen base, same 12 inputs and noise',fontsize=13,y=.995)
    fig.text(.17,.015,
        f'Common linear color scale [0, {vmax:.5g}] for all pixels, images and methods. '
        'Differences are measured after the common inverse scaling and clamp to [0,1].\n'
        'Fixed examples, no quality selection. MAE is the mean absolute pixel difference for that image; '
        'unpaired real TEST examples are not compared pixelwise.',fontsize=8,va='bottom')
    fig.subplots_adjust(left=.17,right=.93,top=.94,bottom=.09,hspace=.35,wspace=.07)
    fig.savefig(path,dpi=180);plt.close(fig)
    return dict(quantity='absolute output minus base, after common clamp(0,1)',
                normalization='linear, common to every image and method',vmin=0.0,vmax=vmax,
                vmax_policy='Maximum absolute change among all fixed displayed method outputs; no example selection')


@torch.no_grad()
def translation_grid(base,evaluator,include_oracle_long=False,oracle_long_dir=None):
    started=time.perf_counter()
    base_hash=c.tensor_state_hash(base)
    reused_base=read_matched_base(base,evaluator)
    selected=final_source_rows(evaluator,GRID_SEED)
    expected_hash=source_hash(evaluator,selected)
    prefix=evaluator.source[selected[:32]]
    source_ids=evaluator.indices[selected[:GRID_COUNT]].tolist()
    final_seed=EVAL_SEED+GRID_SEED+10000;noise_seed=final_seed+100
    rows=[dict(kind='source',label=f'Source TEST {evaluator.task["source_label"]}',
               images=prefix[:GRID_COUNT],metadata=dict(original_indices=source_ids))]
    base_images,clipping=prefix_outputs(base,None,prefix,evaluator.task['stage'],noise_seed)
    rows.append(dict(kind='base',label='Frozen base',images=base_images,
                     metadata=dict(label='Frozen base',status='completed',
                         annotations=annotate_images(base_images,evaluator),clipping=clipping)))
    prefix_rollouts=1
    for method in METHODS:
        path=ROOT/'results/main'/f'{method}_s{GRID_SEED}.json'
        control,metadata=load_control(path,base_hash,expected_hash,NAMES[method],evaluator.task)
        if metadata['status']=='failed':
            rows.append(dict(kind='method',label=NAMES[method],images=None,metadata=metadata));continue
        images,clipping=prefix_outputs(base,control,prefix,evaluator.task['stage'],noise_seed)
        prefix_rollouts+=1
        metadata.update(annotations=annotate_images(images,evaluator),clipping=clipping)
        rows.append(dict(kind='method',label=NAMES[method],images=images,metadata=metadata))
    if include_oracle_long:
        folder=ROOT/'results/oracle_long' if oracle_long_dir is None else Path(oracle_long_dir)
        path=folder/f'gt_matching_s{GRID_SEED}.json'
        record=json.loads(path.read_text())
        label=f'GT matching, {record["config"]["batches"]} updates'
        control,metadata=load_control(path,base_hash,expected_hash,label,evaluator.task)
        if metadata['status']=='failed':
            rows.append(dict(kind='method',label=label,images=None,metadata=metadata))
        else:
            images,clipping=prefix_outputs(base,control,prefix,evaluator.task['stage'],noise_seed)
            prefix_rollouts+=1
            metadata.update(annotations=annotate_images(images,evaluator),clipping=clipping)
            rows.append(dict(kind='method',label=label,images=images,metadata=metadata))
    # Real target images are evaluation-only, unpaired and never used to fit a controller.
    pixels,labels,indices=load_data('test')
    target_rows=torch.nonzero(labels==int(evaluator.task['target_label'])).flatten()
    real=pixels[target_rows]
    predictions=torch.cat([evaluator.reward(batch).argmax(1) for batch in real.split(128)])
    mask=(predictions==int(evaluator.task['target_label']))&(real.flatten(1).mean(1)>=float(evaluator.task['threshold']))
    eligible=target_rows[mask]
    if len(eligible)<GRID_COUNT: raise RuntimeError('Too few real TEST subtype samples for fixed grid')
    real_seed=final_seed+200
    real_rng=torch.Generator().manual_seed(real_seed)
    real_rows=eligible[torch.randperm(len(eligible),generator=real_rng)[:GRID_COUNT]]
    real_metadata=dict(label='Real TEST subtype, unpaired',eligible_count=len(eligible),
        original_indices=indices[real_rows].tolist(),selection_seed=real_seed,
        criterion='true target class AND frozen reward classifier target argmax AND fixed mean-ink threshold',
        data_access='TEST evaluation only; unpaired examples, no fitting or checkpoint selection')
    rows.append(dict(kind='real',label='Real TEST subtype\n(unpaired)',
                     images=pixels[real_rows],metadata=real_metadata))
    plot_translation_rows(rows,evaluator.task,source_ids,ROOT/'translations15.png')
    difference_scale=plot_difference_rows(rows,base_images,ROOT/'difference15.png')
    assert c.tensor_state_hash(base)==base_hash
    noise_digests={row['metadata']['clipping']['noise_prefix_sha256'] for row in rows
                   if 'clipping' in row['metadata']}
    assert len(noise_digests)==1,'Visualizations must use exactly matched Gaussian noise'
    metadata=dict(schema_version=1,status='completed',controller_seed=GRID_SEED,
        evaluation_seed=final_seed,noise_seed=noise_seed,
        source_original_indices=source_ids,full_final_source_indices_sha256=expected_hash,
        n_displayed=GRID_COUNT,prefix_batch_size=32,final_evaluation_size=N_FINAL,
        selection_policy='First 12 of the fixed 384-sample final evaluation input selection; same first batch32, source inputs and Gaussian innovations for every generated row; no output-quality selection',
        base_hash_before=base_hash,base_hash_after=base_hash,
        reused_matched_base_results=reused_base,
        noise_audit=dict(shape=[32,1,c.K,1024],dtype='torch.float32',seed=noise_seed,
                        sha256=next(iter(noise_digests)),identical_across_generated_rows=True,
                        source_prefix_indices_sha256=source_hash(evaluator,selected[:32])),
        reference_signature=reference_signature(evaluator),
        task=evaluator.task,
        rows=[dict(kind=row['kind'],**row['metadata']) for row in rows],
        difference_scale=difference_scale,
        figures=['translations15.png','difference15.png'],
        costs=dict(generated_prefix_paths=32*prefix_rollouts,
            generated_prefix_transitions=32*prefix_rollouts*c.N,
            annotated_hard_reward_queries=GRID_COUNT*prefix_rollouts,
            real_test_classifier_evaluations=len(real),
            training_reward_queries=0,seconds=time.perf_counter()-started),
        raw_array_policy='No generated image, trajectory or raw-endpoint arrays saved; only rendered figures and scalar/list diagnostics for these fixed examples',
        clipping_caveat='Only the same 12 fixed examples per generated row; a descriptive diagnostic, not a population metric')
    atomic_json(ROOT/'results/translation_grid.json',metadata)
    print(json.dumps(dict(translations_saved='translations15.png',difference_saved='difference15.png',
                         n=GRID_COUNT,seconds=metadata['costs']['seconds'])),flush=True)
    return metadata


def require_main_finished():
    missing=[]
    for method in METHODS:
        for seed in SEEDS:
            path=ROOT/'results/main'/f'{method}_s{seed}.json'
            if not path.exists(): missing.append(str(path.relative_to(ROOT)));continue
            if json.loads(path.read_text()).get('status') not in ('completed','failed'):
                missing.append(str(path.relative_to(ROOT)))
    if missing:
        raise RuntimeError('Run only after all 24 main attempts finish. Missing/nonterminal: '+', '.join(missing))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--include-oracle-long',action='store_true')
    parser.add_argument('--oracle-long-dir',type=Path)
    args=parser.parse_args()
    require_main_finished()
    torch.set_num_threads(args.threads)
    base=c.load_base();evaluator=Evaluator('test')
    translation_grid(base,evaluator,args.include_oracle_long,args.oracle_long_dir)


if __name__=='__main__': main()
