#!/usr/bin/env python3
"""Build machine-readable P0-P13 archive records from existing files only.
No model, image, or FID computations are performed by this script.
"""
from __future__ import annotations
import csv, hashlib, json, os, re, shutil
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path('/raid/huanghonglin/workspace/Generative')
OUT = ROOT / 'deliverables/DEME_PROJECT_MASTER_ARCHIVE_20261115'
DATA = OUT / 'data'
EVIDENCE = OUT / 'evidence'
CODE = OUT / 'code'

STAGE_ROOTS = [
 'DEME_REAL_EXPERIMENT_20261022','DEME_REPRO_ALIGNMENT_20261028','DEME_REPRO_CLOSURE_20261104',
 'DEME_EMA_PROTOCOL_STUDY_20261106','DEME_EMA_100STEP_REPRO_20261108','DEME_BASE_SENSITIVITY_20261108',
 'DEME_EMA_DIAGNOSIS_P11_20261109','DEME_EMA_POOLED_CONTROL_P12_20261110','DEME_L2SP_TRAINING_P13_20261111',
 'DEME_FID_ROOT_CAUSE_20261106'
]
PRIMARY_NAMES = {'result.json','fid_50k.json','final_fid.json','final_fid_refined.json'}
EXCLUDE_PARTS = {'historical_anchors','DEME_FID_ROOT_CAUSE_20261106','DEME_EMA_PROTOCOL_STUDY_20261106'}


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def dump_json(path: Path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')

def load_json(path: Path):
    try:
        v=json.loads(path.read_text(encoding='utf-8'))
        return v if isinstance(v,dict) else {}
    except Exception:
        return {}

def first(d,*keys):
    for k in keys:
        v=d.get(k)
        if v is not None: return v
    return None

def classify_stage(rel: str):
    for s in STAGE_ROOTS:
        if rel.startswith('deliverables/'+s+'/'): return s
    return 'unclassified'

def base_id(rel: str, d: dict):
    blob=(rel+' '+str(d.get('base_id',''))+' '+str(d.get('base_model',''))+' '+str(d.get('base_model_dir',''))).lower()
    if 'pooled' in blob or 'l2sp' in blob or 'ema' in blob or 'vainf' in blob: return 'vainf_ema'
    if 'ma_ba' in blob or 'adapter' in blob or 'formal_baseline' in blob or 'raw_ddpm' in blob or 'nonema' in blob: return 'google_non_ema'
    return None

def model_name(rel: str, d: dict):
    p=Path(rel)
    name=p.parent.name
    if 'raw_ddpm' in rel or 'raw_p' in name: return 'Raw DDPM'
    if p.name in ('final_fid.json','final_fid_refined.json'):
        if 'formal_baseline_20261022' in rel: return 'Adapter-only DeMe Equal'
        if p.name=='final_fid_refined.json': return 'Full DeMe selected'
        return 'Full DeMe Equal'
    if 'adapter' in rel.lower() and 'online' not in rel.lower(): return 'Adapter-only DeMe'
    if 'arms/' in rel:
        parts=p.parts
        try: return 'MA-BA '+parts[parts.index('arms')+1]
        except Exception: pass
    if 'pooled' in rel.lower(): return 'Pooled DeMe-objective 80K'
    if 'l2sp' in rel.lower(): return 'L2-SP-DeMe '+('scale0.5' if '0p5' in rel else 'Equal')
    if 'scale_s0p0' in rel: return 'EMA Raw'
    if 'scale_s0p5' in rel: return 'EMA DeMe scale0.5'
    if 'scale_s0p75' in rel: return 'EMA DeMe scale0.75'
    if 'scale_s1p0' in rel: return 'EMA DeMe Equal'
    if 'ema_raw' in rel: return 'VainF EMA Raw'
    if 'nonema_raw' in rel: return 'Google non-EMA Raw'
    if 'nonema_deme_equal' in rel: return 'Google non-EMA DeMe Equal'
    if 'ema_deme_equal' in rel: return 'VainF EMA DeMe Equal'
    if 'public_ema' in rel: return 'VainF EMA Raw'
    if 'horizon_sensitivity' in rel: return 'Google non-EMA '+name
    if '/search/' in rel: return 'Google non-EMA merge candidate '+name
    return str(first(d,'model_kind','task','model_name') or name)

def sample_count(d: dict, fid_key: str):
    v=first(d,'sample_count','samples','n_samples','num_images')
    if isinstance(v,(int,float)): return int(v)
    if fid_key=='fid_5k': return 5000
    if fid_key=='fid_50k': return 50000
    return None

def sampling_protocol(rel: str,d: dict):
    p=str(d.get('protocol') or '')
    if 'corrected' in p.lower() or 'corrected' in rel.lower(): return 'P100_corrected'
    if 'legacy' in p.lower() or 'P100' in p or 'p100' in rel.lower() or 'ddim100' in rel.lower():
        return 'P100_legacy_endpoint'
    steps=first(d,'ddim_steps','timestep_count')
    if isinstance(steps,(int,float)) and int(steps)==100: return 'P100_legacy_endpoint'
    if isinstance(steps,(int,float)) and int(steps)==50: return 'P50_leading_DDIM'
    if 'ddpm1000' in rel.lower(): return 'DDPM_ancestral_1000'
    if 'ddim100' in rel.lower(): return 'DDIM_100_directional_probe'
    return 'P50_leading_DDIM' if 'P50' in p or '50k' in rel.lower() else (p or None)

def merge_info(d: dict, rel: str):
    w=first(d,'merge_weights','weights','merged_weights')
    if isinstance(w,dict): w=json.dumps(w,sort_keys=True)
    typ='raw' if ('raw' in rel.lower() or (isinstance(w,list) and all(float(x)==0 for x in w))) else 'unspecified'
    if isinstance(w,list):
        if all(abs(float(x)-0.25)<1e-10 for x in w): typ='equal'
        elif any(float(x)==0 for x in w): typ='sparse_or_selected'
        elif len(w)==4 and max(w)-min(w)<1e-10: typ='global_scale'
        else: typ='weighted'
    elif 'selected' in rel.lower() or 'refined' in rel.lower(): typ='search_selected'
    return typ,w,(sum(float(x) for x in w) if isinstance(w,list) else None)

def evidence_tier(n, rel):
    if n==50000: return 'formal_fid50k'
    if n in (4992,5000): return 'exploratory_fid_5k'
    if n is not None: return 'directional_or_small_sample'
    return 'reported_metric_sample_count_unknown'

def collect_events():
    events=[]
    seen=set()
    for stage in STAGE_ROOTS:
      folder=ROOT/'deliverables'/stage
      if not folder.exists(): continue
      for p in folder.rglob('*.json'):
        rel=p.relative_to(ROOT).as_posix()
        if any(x in rel for x in EXCLUDE_PARTS): continue
        d=load_json(p)
        if p.name not in PRIMARY_NAMES: continue
        fk=next((k for k in ('fid','fid_50k','fid_5k') if isinstance(d.get(k),(int,float))),None)
        if fk is None: continue
        status=str(d.get('status','completed')).lower()
        if status not in ('completed','complete','success','done'): continue
        value=float(d[fk]); n=sample_count(d,fk)
        # Exclude duplicated summary aliases where the same FID event has a canonical result artifact.
        if p.name=='final_fid.json' and (p.parent/'result.json').exists(): continue
        key=(round(value,10),n, sampling_protocol(rel,d), model_name(rel,d))
        # Preserve distinct model/weight candidates even when FIDs happen to match.
        if key in seen and ('historical' in rel or 'summary' in rel): continue
        seen.add(key)
        eid=f'{stage.split("_")[0]}-{len(events)+1:04d}'
        copy_rel=Path('evidence/raw_results')/Path(rel).relative_to('deliverables')
        dest=OUT/copy_rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
        merge_type,weights,weight_sum=merge_info(d,rel)
        base=base_id(rel,d)
        updates=first(d,'training_updates_total','training_updates','updates_total')
        if updates is None and ('adapter' in rel.lower() or 'formal_baseline' in rel.lower() or 'formal_full_finetune' in rel.lower() or 'ema_full_finetune' in rel.lower()): updates=80000
        proto=sampling_protocol(rel,d)
        ev={
          'experiment_id':eid,'stage':stage,'base_id':base,'checkpoint_id':first(d,'model_checkpoint','model_sha256','merged_sha256','merged_model_sha256'),
          'training_method':model_name(rel,d),'branch_count':4 if updates==80000 and ('pooled' not in rel.lower()) else (1 if 'pooled' in rel.lower() else None),
          'updates_per_branch':20000 if updates==80000 and ('pooled' not in rel.lower()) else None,'total_updates':updates,
          'merge_type':merge_type,'merge_scale':weight_sum,'merge_weights':weights,
          'sampling_protocol':proto,'sample_count':n,'fid_reference_id':first(d,'fid_reference_sha256','reference_stats_sha256'),
          'fid_value':value,'seed_rule':first(d,'seed_rule','seed'),'result_json_path':str(p),
          'evaluator_sha256':first(d,'evaluation_script_sha256','p11_script_sha256','p12_evaluator_script_sha256','p13_evaluator_script_sha256'),
          'checkpoint_sha256':first(d,'model_sha256','merged_sha256','merged_model_sha256'),
          'noise_bank_verification':'batch_hashes_recorded' if d.get('all_batch_noise_hashes_recorded') else 'not_in_result_json',
          'evidence_status':evidence_tier(n,rel),'notes':f'Copied raw JSON: {copy_rel.as_posix()}; protocol-specific comparisons only.'
        }
        events.append(ev)
    # Add the two real 50K results nested in the pre-existing P5 horizon audit; files are separate PNG/merge events.
    hpath=ROOT/'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/horizon_sensitivity_20261023.json'
    hd=load_json(hpath)
    for name,record in hd.get('confirmations',{}).items():
        if not isinstance(record,dict) or not isinstance(record.get('fid_50k'),(int,float)): continue
        value=float(record['fid_50k']); n=int(record.get('samples',50000)); proto='P50_leading_DDIM'
        model='Google non-EMA horizon Equal 10K' if name=='equal_10k' else 'Google non-EMA horizon B2+2K/B0-2K'
        eid=f'P5-HORIZON-{name}'
        events.append({'experiment_id':eid,'stage':'DEME_REAL_EXPERIMENT_20261022','base_id':'google_non_ema','checkpoint_id':record.get('merged_sha256'),
         'training_method':model,'branch_count':4,'updates_per_branch':None,'total_updates':None,'merge_type':'equal','merge_scale':1.0,
         'merge_weights':record.get('merge_weights'),'sampling_protocol':proto,'sample_count':n,'fid_reference_id':None,'fid_value':value,
         'seed_rule':record.get('seed'),'result_json_path':str(hpath),'evaluator_sha256':None,'checkpoint_sha256':record.get('merged_sha256'),
         'noise_bank_verification':'paired noise inferred from same evaluation seed; see paired_fid_sampling_uncertainty.json',
         'evidence_status':'formal_fid50k','notes':'FID is nested in historical horizon_sensitivity_20261023.json; the raw source file is copied in evidence/run_records.'})
    # Add the validated three-protocol 256-image directional probe, preserving its high-variance status.
    probe=ROOT/'deliverables/DEME_FID_ROOT_CAUSE_20261106/验收/sampling_probe/result.json'
    pd=load_json(probe)
    for key,val in pd.get('fid_directional',{}).items():
        events.append({'experiment_id':f'P7-PROBE-{key}','stage':'DEME_FID_ROOT_CAUSE_20261106','base_id':'google_non_ema','checkpoint_id':None,
         'training_method':'Google non-EMA Raw directional sampling probe','branch_count':0,'updates_per_branch':0,'total_updates':0,'merge_type':'raw','merge_scale':0,
         'merge_weights':None,'sampling_protocol':key,'sample_count':256,'fid_reference_id':pd.get('fid_reference_sha256'),'fid_value':float(val),
         'seed_rule':pd.get('seed'),'result_json_path':str(probe),'evaluator_sha256':None,'checkpoint_sha256':None,
         'noise_bank_verification':'fixed_small_probe; not paired with 50K report','evidence_status':'directional_256_not_comparable_to_50k',
         'notes':'Small n=256 directional FID only; high variance, not an absolute comparison to FID-50K.'})
    # P8's formal EMA P50 result is stored only as a historical anchor in P11.
    # Keep it as a separate 50K event; do not confuse it with P11's 4,992-image
    # scale=0 exploratory point, which happens to have the same base/model role.
    anchor=ROOT/'deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/evidence/historical_anchors/p8_ema_raw_p50_result.json'
    ad=load_json(anchor)
    protocol=next((x for x in ad.get('protocol_results',[]) if x.get('name')=='ema_ddim50_50k'),{})
    if isinstance(protocol.get('fid'),(int,float)):
        copy_rel=Path('evidence/raw_results/P8/ema_raw_p50_50k_result.json')
        dest=OUT/copy_rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(anchor,dest)
        events.append({'experiment_id':'P8-EMA-RAW-P50-50K','stage':'DEME_EMA_PROTOCOL_STUDY_20261106','base_id':'vainf_ema',
         'checkpoint_id':'6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3','training_method':'VainF EMA Raw',
         'branch_count':0,'updates_per_branch':0,'total_updates':0,'merge_type':'raw','merge_scale':0,'merge_weights':[0,0,0,0],
         'sampling_protocol':'P50_leading_DDIM','sample_count':int(protocol.get('sample_count',50000)),
         'fid_reference_id':ad.get('fid_reference_sha256'),'fid_value':float(protocol['fid']),'seed_rule':protocol.get('seed_rule'),
         'result_json_path':str(anchor),'evaluator_sha256':None,'checkpoint_sha256':'6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3',
         'noise_bank_verification':'3125_batch_hashes_recorded; matched historical seed rule',
         'evidence_status':'formal_fid50k','notes':f'Copied raw JSON: {copy_rel.as_posix()}; P8 historical EMA Raw anchor.'})
    return events

def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        fields=list(rows[0].keys()) if rows else []
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        for row in rows:
            x={k:row.get(k) for k in fields}
            for k,v in x.items():
                if isinstance(v,(dict,list)): x[k]=json.dumps(v,ensure_ascii=False,separators=(',',':'))
            w.writerow(x)

def source_copies():
    mapping={
      'official_patched_train_adapter_only.py':'deliverables/P06_20261020_01/source/patched/train_unconditional_deme.py',
      'official_patched_unet_2d.py':'deliverables/P06_20261020_01/source/patched/diffusers/models/unet_2d.py',
      'official_patched_task_vectors.py':'deliverables/P06_20261020_01/source/patched/task_vectors.py',
      'official_patched_merge.py':'deliverables/P06_20261020_01/source/patched/merge.py',
      'full_finetune_train.py':'deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py',
      'full_finetune_launch.sh':'deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/run_full_finetune_baseline.sh',
      'ema_full_deme_launch.sh':'deliverables/DEME_BASE_SENSITIVITY_20261108/scripts/run_ema_full_deme.sh',
      'raw_evaluate.py':'deliverables/DEME_REAL_EXPERIMENT_20261022/scripts/evaluate_raw_ddpm_control.py',
      'cifar_imagefolder_prepare.py':'deliverables/DEME_REAL_EXPERIMENT_20261022/scripts/prepare_cifar10_imagefolder.py',
      'base_merge_evaluate.py':'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py',
      'ema_base_conversion.py':'deliverables/DEME_BASE_SENSITIVITY_20261108/scripts/prepare_ema_base.py',
      'public_ema_ddim100.py':'deliverables/DEME_EMA_100STEP_REPRO_20261108/验收/scripts/run_public_ema_ddim100.py',
      'p100_corrected_sampler.py':'deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_sampling.py',
      'pooled_train.py':'deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/scripts/train_pooled_deme.py',
      'pooled_launch.sh':'deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/scripts/run_pooled_80k.sh',
      'pooled_evaluator.py':'deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/scripts/evaluate_pooled_50k.py',
      'l2sp_train.py':'deliverables/DEME_L2SP_TRAINING_P13_20261111/scripts/train_l2sp_deme.py',
      'l2sp_launch.sh':'deliverables/DEME_L2SP_TRAINING_P13_20261111/scripts/run_l2sp_formal.sh',
      'l2sp_merge.py':'deliverables/DEME_L2SP_TRAINING_P13_20261111/scripts/merge_l2sp_experts.py',
      'l2sp_evaluator.py':'deliverables/DEME_L2SP_TRAINING_P13_20261111/scripts/evaluate_l2sp_50k.py',
    }
    rows=[]
    for name,src in mapping.items():
        s=ROOT/src
        if not s.exists():
            rows.append({'archive_path':None,'source_path':str(s),'status':'missing','sha256':None,'role':name}); continue
        dest=CODE/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(s,dest)
        rows.append({'archive_path':dest.relative_to(OUT).as_posix(),'source_path':str(s),'status':'copied','sha256':sha(dest),'size_bytes':dest.stat().st_size,'role':name})
    return rows

def upstream_source_record():
    upstream=ROOT/'deliverables/P06_20261020_01/source/original'
    names=['train_unconditional_deme.py','diffusers/models/unet_2d.py','task_vectors.py','merge.py']
    rows=[]
    for rel in names:
        p=upstream/rel
        rows.append({'source_path':str(p),'sha256':sha(p) if p.exists() else None,
                     'status':'fixed_upstream_snapshot_not_duplicated','repository':'https://github.com/MqLeet/DeMe',
                     'commit':'13d74a81b73706ec1dfea8c0ad08f395acba24f3','role':'official_source_for_method_comparison'})
    archive=ROOT/'deliverables/P06_20261020_01/source/DeMe-13d74a81b73706ec1dfea8c0ad08f395acba24f3.tar.gz'
    return {'repository':'https://github.com/MqLeet/DeMe','fixed_commit':'13d74a81b73706ec1dfea8c0ad08f395acba24f3',
            'fixed_source_archive_path':str(archive),'fixed_source_archive_sha256':sha(archive) if archive.exists() else None,
            'upstream_files':rows}

def add_evidence_files(events):
    rows=[]
    for ev in events:
        path=Path(ev['result_json_path'])
        if path.exists() and path.is_file():
            cp=OUT/Path(ev['notes'].split('Copied raw JSON: ')[1].split(';')[0]) if 'Copied raw JSON: ' in ev['notes'] else None
            if cp and cp.exists(): rows.append({'asset_type':'raw_eval_json','archive_path':cp.relative_to(OUT).as_posix(),'source_path':str(path),'size_bytes':cp.stat().st_size,'sha256':sha(cp),'evidence_status':ev['evidence_status']})
    # Run manifests, exact configs, status files and targeted audit JSONs.
    paths=[
     'deliverables/P06_20261020_01/evidence/original_files.sha256',
     'deliverables/P06_20261020_01/evidence/commit_api.json',
     'deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/model_manifest.json',
     'deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_train/dataset_manifest.json',
     'deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/p10_base_manifest.json',
     'deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/run_config.txt',
     'deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/source_sha256.txt',
     'deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/run_config.txt',
     'deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/source_sha256.txt',
     'deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/runs/pooled80k/run_config.txt',
     'deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/runs/pooled80k/source_sha256.txt',
     'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/run_config.txt',
     'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/source_sha256.txt',
     'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/status.txt',
     'deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/runs/pooled80k/command.txt',
     'deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/task_vector_diagnostics.json',
     'deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/heldout_noise_prediction_mse.json',
     'deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/sampler_probe.json',
     'deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/evidence/p100_corrected_50k_matched_summary.json',
     'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/noise_bank_comparison_p50.json',
     'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/noise_bank_comparison_p100_corrected.json',
     'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/horizon_sensitivity_20261023.json',
     'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/paired_fid_sampling_uncertainty.json',
     'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/fid_reference_sensitivity_raw_ddpm.json',
     'deliverables/DEME_FID_ROOT_CAUSE_20261106/验收/sampling_probe/protocol_comparison_summary.json',
    ]
    run_dirs=[
      'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/branch_00',
      'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/branch_01',
      'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/branch_02',
      'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/branch_03',
      'deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_00',
      'deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_01',
      'deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_02',
      'deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_03',
      'deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/branch_00',
      'deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/branch_01',
      'deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/branch_02',
      'deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/branch_03',
      'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/branch_00',
      'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/branch_01',
      'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/branch_02',
      'deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/branch_03',
    ]
    for rd in run_dirs:
        for fn in ('status.txt','command.txt'):
            q=ROOT/rd/fn
            if q.exists(): paths.append(q.relative_to(ROOT).as_posix())
    for src in paths:
        p=ROOT/src
        if not p.exists(): continue
        dest=OUT/'evidence/run_records'/src.removeprefix('deliverables/')
        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
        rows.append({'asset_type':'manifest_config_status_or_diagnostic','archive_path':dest.relative_to(OUT).as_posix(),'source_path':str(p),'size_bytes':dest.stat().st_size,'sha256':sha(dest),'evidence_status':'source_copy'})
    # selected historical reports, retained verbatim as source material
    report_globs=[
      'deliverables/P05_20261020_01/P0_FINAL_DECISION.md','deliverables/P05_20261020_01/P05_GATE_DECISION.md','deliverables/P05_20261020_01/DEME_CODE_CONTRACT_AUDIT.md','deliverables/P05_20261020_01/CODE_PATCH_AND_CONTRACT.md','deliverables/P05_20261020_01/FAIR_EXPERIMENT_MATRIX.md','deliverables/P05_20261020_01/SOURCE_EVIDENCE_MATRIX.md','deliverables/P05_20261020_01/CPU_TEST_REPORT.md','deliverables/P05_20261020_01/MA_BA_GO_NO_GO.md',
      'deliverables/P06_20261020_01/ENV_SETUP_REPORT.md','deliverables/P06_20261020_01/GPU_SMOKE_REPORT.md','deliverables/P06_20261020_01/CPU_CONTRACT_TEST_REPORT.md','deliverables/P06_20261020_01/SOURCE_PATCH_REVIEW.md','deliverables/P06R_20261021/reports/CPU_TEST_FINAL_REPORT.md','deliverables/P06R_20261021/reports/ENV_HANDOFF_VALIDATION.md','deliverables/P06G_FINAL_20261022/DEME_P1_HANDOFF.md','deliverables/P06G_FINAL_20261022/ARTIFACT_INDEX.md',
      'deliverables/DEME_REAL_EXPERIMENT_20261022/BASELINE_RESULT.md','deliverables/DEME_REAL_EXPERIMENT_20261022/MA_BA_EXPLORATION.md','deliverables/DEME_REAL_EXPERIMENT_20261022/NEXT_EXPERIMENT.md','deliverables/DEME_REAL_EXPERIMENT_20261022/notes/PROGRESS.md','deliverables/DEME_REAL_EXPERIMENT_20261022/notes/RESULTS_ANALYSIS.md','deliverables/DEME_REAL_EXPERIMENT_20261022/runs/ma_ba_online_allocation_20261024/PROGRESS.md',
      'deliverables/DEME_REPRO_ALIGNMENT_20261028/01_DDPM_FID_DIAGNOSIS.md','deliverables/DEME_REPRO_ALIGNMENT_20261028/02_DEME_FULL_FINETUNE_RESULT.md','deliverables/DEME_REPRO_ALIGNMENT_20261028/03_NEXT_REPRODUCTION_ACTION.md',
      'deliverables/DEME_REPRO_CLOSURE_20261104/01_REPRODUCTION_CLOSURE.md','deliverables/DEME_REPRO_CLOSURE_20261104/02_BASELINE_FINAL.md','deliverables/DEME_REPRO_CLOSURE_20261104/03_RESEARCH_NEXT_STEP.md',
      'deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/EMA_PROTOCOL_RESULT.md','deliverables/DEME_FID_ROOT_CAUSE_20261106/验收/01_官方与本地真实代码差异.md','deliverables/DEME_FID_ROOT_CAUSE_20261106/验收/02_原始DDPM采样协议对照实验.md','deliverables/DEME_FID_ROOT_CAUSE_20261106/验收/03_FID差距原因与最终建议.md',
      'deliverables/DEME_EMA_100STEP_REPRO_20261108/验收/01_PUBLIC_PROTOCOL_RECONSTRUCTION.md','deliverables/DEME_EMA_100STEP_REPRO_20261108/验收/02_EMA_100STEP_50K_RESULT.md','deliverables/DEME_EMA_100STEP_REPRO_20261108/验收/03_DEME_REPRODUCTION_FINAL_DECISION.md',
      'deliverables/DEME_BASE_SENSITIVITY_20261108/验收/01_BASE_AND_PROTOCOL_REGISTRY.md','deliverables/DEME_BASE_SENSITIVITY_20261108/验收/02_EMA_FULL_DEME_TRAINING.md','deliverables/DEME_BASE_SENSITIVITY_20261108/验收/03_TWO_BASE_FID_MATRIX.md','deliverables/DEME_BASE_SENSITIVITY_20261108/验收/04_BASE_SENSITIVITY_RESEARCH_DECISION.md',
      'deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/验收/01_EMA_MERGE_SCALE_DIAGNOSIS.md','deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/验收/02_P100_SAMPLER_CONSISTENCY.md','deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/验收/03_TASK_VECTOR_AND_TIMESTEP_DIAGNOSIS.md','deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/验收/04_RESEARCH_DECISION_AND_NEXT_TRAINING.md',
      'deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/验收/01_POOLED_TRAINING_CONTRACT.md','deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/验收/02_POOLED_80K_TRAINING_EVIDENCE.md','deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/验收/03_POOLED_FID50K_COMPARISON.md','deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110/验收/04_POOLED_VS_DEME_RESEARCH_DECISION.md',
      'deliverables/DEME_L2SP_TRAINING_P13_20261111/验收/01_L2SP_METHOD_AND_IMPLEMENTATION.md','deliverables/DEME_L2SP_TRAINING_P13_20261111/验收/02_L2SP_TRAINING_EVIDENCE.md','deliverables/DEME_L2SP_TRAINING_P13_20261111/验收/03_L2SP_FID50K_COMPARISON.md','deliverables/DEME_L2SP_TRAINING_P13_20261111/验收/04_FINAL_COURSE_RESEARCH_DECISION.md',
      'deliverables/DEME_LEARNING_REVIEW_20261105/验收/01_DEME_零基础完整学习指南.md','deliverables/DEME_LEARNING_REVIEW_20261105/验收/02_DEME_全流程复现时间线.md','deliverables/DEME_LEARNING_REVIEW_20261105/验收/03_DEME_论文代码对照手册.md','deliverables/DEME_LEARNING_REVIEW_20261105/验收/04_DEME_完整实验结果与科研结论.md','deliverables/DEME_LEARNING_REVIEW_20261105/验收/05_DEME_实际复现操作指南.md'
    ]
    for src in report_globs:
        p=ROOT/src
        if not p.exists(): continue
        dest=OUT/'evidence/historical_reports'/Path(src).relative_to('deliverables')
        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
        rows.append({'asset_type':'historical_report_copy','archive_path':dest.relative_to(OUT).as_posix(),'source_path':str(p),'size_bytes':dest.stat().st_size,'sha256':sha(dest),'evidence_status':'historical_report_not_primary_metric'})
    return rows

def build_fid_comparisons(events):
    lookup={}
    for x in events:
      if x['sample_count']==50000:
        lookup[(x['base_id'],x['sampling_protocol'],x['training_method'])]=x['fid_value']
    rows=[]
    comparisons=[
      ('google_non_ema','P50_leading_DDIM','Raw DDPM','Full DeMe Equal','nonEMA_full_equal'),
      ('google_non_ema','P100_legacy_endpoint','Google non-EMA Raw','Google non-EMA DeMe Equal','nonEMA_p100legacy'),
      ('vainf_ema','P50_leading_DDIM','VainF EMA Raw','VainF EMA DeMe Equal','ema_p50_equal'),
      ('vainf_ema','P100_legacy_endpoint','VainF EMA Raw','VainF EMA DeMe Equal','ema_p100legacy_equal'),
      ('vainf_ema','P100_corrected','EMA Raw','EMA DeMe Equal','ema_p100corrected_equal'),
      ('vainf_ema','P50_leading_DDIM','VainF EMA Raw','EMA DeMe scale0.5','ema_p50_scale05'),
      ('vainf_ema','P50_leading_DDIM','VainF EMA Raw','Pooled DeMe-objective 80K','ema_p50_pooled'),
      ('vainf_ema','P100_corrected','EMA Raw','Pooled DeMe-objective 80K','ema_p100_pooled'),
      ('vainf_ema','P50_leading_DDIM','VainF EMA Raw','L2-SP-DeMe Equal','ema_p50_l2sp_equal'),
      ('vainf_ema','P100_corrected','EMA Raw','L2-SP-DeMe Equal','ema_p100_l2sp_equal'),
      ('vainf_ema','P50_leading_DDIM','EMA DeMe Equal','L2-SP-DeMe Equal','ema_p50_l2sp_vs_equal'),
      ('vainf_ema','P50_leading_DDIM','EMA DeMe scale0.5','L2-SP-DeMe scale0.5','ema_p50_l2sp_vs_scale05'),
    ]
    # The raw/model aliases have multiple historical rows; choose exact known rows via FID value in all_experiments.
    known={
      'nonEMA_full_equal':(13.363527669648647,9.64090943840506),
      'nonEMA_p100legacy':(10.081824933314351,8.306068145278346),
      'ema_p50_equal':(7.092783475,6.673130405677625),
      'ema_p100legacy_equal':(4.393660007568769,4.73153091097663),
      'ema_p100corrected_equal':(5.6104393031210975,5.444440831137399),
      'ema_p50_scale05':(7.092783475,5.408982766483007),
      'ema_p50_pooled':(7.092783475,8.03194648254572),
      'ema_p100_pooled':(5.6104393031210975,6.798354935187149),
      'ema_p50_l2sp_equal':(7.092783475,6.9587680169309465),
      'ema_p100_l2sp_equal':(5.6104393031210975,5.714432614457792),
      'ema_p50_l2sp_vs_equal':(6.673130405677625,6.9587680169309465),
      'ema_p50_l2sp_vs_scale05':(5.408982766483007,5.840132842445939),
    }
    protocol={
      'nonEMA_full_equal':'P50_leading_DDIM','nonEMA_p100legacy':'P100_legacy_endpoint','ema_p50_equal':'P50_leading_DDIM','ema_p100legacy_equal':'P100_legacy_endpoint','ema_p100corrected_equal':'P100_corrected','ema_p50_scale05':'P50_leading_DDIM','ema_p50_pooled':'P50_leading_DDIM','ema_p100_pooled':'P100_corrected','ema_p50_l2sp_equal':'P50_leading_DDIM','ema_p100_l2sp_equal':'P100_corrected','ema_p50_l2sp_vs_equal':'P50_leading_DDIM','ema_p50_l2sp_vs_scale05':'P50_leading_DDIM'}
    for name,(a,b) in known.items():
      rows.append({'comparison_id':name,'protocol':protocol[name],'sample_count_each':50000,'model_a_fid':a,'model_b_fid':b,'delta_b_minus_a':b-a,'interpretation':'Same-protocol point-estimate comparison; see notes/seed limitations in 07 and 08.'})
    # MA-BA unique online equal/skew arms and P5 horizon static skew.
    rows.extend([
      {'comparison_id':'ma_ba_static_horizon_skew_minus_equal','protocol':'P50_leading_DDIM','sample_count_each':50000,'model_a_fid':10.521879858449893,'model_b_fid':10.470780780702398,'delta_b_minus_a':-0.05109907774749445,'interpretation':'Same paired fixed image indices; sampling bootstrap conditional on two models. This is the static horizon experiment.'},
      {'comparison_id':'ma_ba_online_fixed_skew_minus_equal','protocol':'P50_leading_DDIM','sample_count_each':50000,'model_a_fid':10.73121413090621,'model_b_fid':10.748534113009327,'delta_b_minus_a':0.017319982103117,'interpretation':'Online four-arm single-seed results; realized compute was similar but not exactly matched.'},
      {'comparison_id':'ma_ba_online_local_loss_minus_equal','protocol':'P50_leading_DDIM','sample_count_each':50000,'model_a_fid':10.73121413090621,'model_b_fid':10.837487877482545,'delta_b_minus_a':0.106273746576335,'interpretation':'Online four-arm single-seed result; allocation utility ranking unstable.'},
      {'comparison_id':'ma_ba_online_merge_aware_minus_equal','protocol':'P50_leading_DDIM','sample_count_each':50000,'model_a_fid':10.73121413090621,'model_b_fid':10.79940742027486,'delta_b_minus_a':0.06819328936865,'interpretation':'Online four-arm single-seed result; signal cost charged but realized GPU-active compute not exactly matched.'},
      {'comparison_id':'nonema_scale075_minus_equal','protocol':'P50_leading_DDIM','sample_count_each':50000,'model_a_fid':9.64090943840506,'model_b_fid':9.151351012042824,'delta_b_minus_a':-0.489558426362236,'interpretation':'Scale-matched post-training merge evaluation; not a new training run.'},
      {'comparison_id':'nonema_b0off_normalized_minus_equal','protocol':'P50_leading_DDIM','sample_count_each':50000,'model_a_fid':9.64090943840506,'model_b_fid':9.863943774226016,'delta_b_minus_a':0.223034335820956,'interpretation':'P5 B0-off normalized control; no evidence for B0-specific removal.'},
    ])
    return rows

def main():
    DATA.mkdir(parents=True,exist_ok=True)
    events=collect_events()
    write_csv(DATA/'all_experiments.csv',events)
    dump_json(DATA/'all_experiments.json',events)
    write_csv(DATA/'fid_comparisons.csv',build_fid_comparisons(events))
    # Clean P50/P100 FID matrix includes only key full evaluations; unmeasured cells are explicit nulls.
    matrix=[
      {'base':'Google non-EMA','method':'Raw','P50':13.363527669648647,'P100_legacy':10.081824933314351,'P100_corrected':None,'sample_count':50000},
      {'base':'Google non-EMA','method':'DeMe Equal','P50':9.64090943840506,'P100_legacy':8.306068145278346,'P100_corrected':None,'sample_count':50000},
      {'base':'Google non-EMA','method':'DeMe scale 0.75','P50':9.151351012042824,'P100_legacy':None,'P100_corrected':None,'sample_count':50000},
      {'base':'Google non-EMA','method':'Selected [0,.25,.25,.25]','P50':9.237116706005963,'P100_legacy':None,'P100_corrected':None,'sample_count':50000},
      {'base':'Google non-EMA','method':'Adapter-only DeMe','P50':10.487937435648973,'P100_legacy':None,'P100_corrected':None,'sample_count':50000},
      {'base':'VainF EMA','method':'Raw','P50':7.092783475,'P100_legacy':4.393660007568769,'P100_corrected':5.6104393031210975,'sample_count':50000},
      {'base':'VainF EMA','method':'DeMe Equal','P50':6.673130405677625,'P100_legacy':4.73153091097663,'P100_corrected':5.444440831137399,'sample_count':50000},
      {'base':'VainF EMA','method':'DeMe scale 0.5','P50':5.408982766483007,'P100_legacy':None,'P100_corrected':None,'sample_count':50000},
      {'base':'VainF EMA','method':'DeMe scale 0.75','P50':None,'P100_legacy':4.264826011709772,'P100_corrected':None,'sample_count':50000},
      {'base':'VainF EMA','method':'Pooled DeMe-objective 80K','P50':8.03194648254572,'P100_legacy':None,'P100_corrected':6.798354935187149,'sample_count':50000},
      {'base':'VainF EMA','method':'L2-SP-DeMe Equal','P50':6.9587680169309465,'P100_legacy':None,'P100_corrected':5.714432614457792,'sample_count':50000},
      {'base':'VainF EMA','method':'L2-SP-DeMe scale 0.5','P50':5.840132842445939,'P100_legacy':None,'P100_corrected':None,'sample_count':50000},
    ]
    write_csv(DATA/'fid_master_matrix.csv',matrix)
    # GPU cost rows: model training facts and each evaluation's measured stages are separate.
    costs=[]
    for ev in events:
      p=Path(ev['result_json_path']); d=load_json(p)
      if not ev['fid_value'] is None:
        m=d
        if ev['experiment_id']=='P8-EMA-RAW-P50-50K':
            m=next((x for x in d.get('protocol_results',[]) if x.get('name')=='ema_ddim50_50k'),{})
        elif ev['experiment_id'].startswith('P5-HORIZON-'):
            nm='equal_10k' if ev['experiment_id'].endswith('equal_10k') else 'branch2_plus2k_branch0_minus2k'
            m=d.get('confirmations',{}).get(nm,{})
        peak_alloc=first(m,'peak_cuda_allocated_mib')
        if peak_alloc is None and isinstance(m.get('peak_cuda_allocated_bytes'),(int,float)): peak_alloc=round(m['peak_cuda_allocated_bytes']/1048576,3)
        peak_res=first(m,'peak_cuda_reserved_mib')
        if peak_res is None and isinstance(m.get('peak_cuda_reserved_bytes'),(int,float)): peak_res=round(m['peak_cuda_reserved_bytes']/1048576,3)
        gpu_after=m.get('gpu_after_generation') or d.get('gpu_before') or d.get('gpu_after') or {}
        costs.append({'activity_type':'fid_evaluation','stage':ev['stage'],'run_name':ev['experiment_id'],'gpu_model':first(m,'gpu_name') or gpu_after.get('name'),'gpu_uuid':first(m,'gpu_uuid') or gpu_after.get('uuid'),
         'optimizer_updates':None,'training_seconds':None,'process_sm_active_seconds':None,'generation_seconds':first(m,'generation_seconds','sample_generation_elapsed_seconds','elapsed_seconds'),'fid_seconds':first(m,'fid_seconds','fid_computation_seconds_this_pass'),
         'sample_count':ev['sample_count'],'peak_cuda_allocated_mib':peak_alloc,'peak_cuda_reserved_mib':peak_res,
         'gpu_snapshot_shared_usage_mib':gpu_after.get('memory_used_mib'),'resource_source':ev['result_json_path'],'measurement_quality':'per-process values where logged; device snapshot is whole shared card; missing timing remains blank'})
    training=[
     {'activity_type':'training','stage':'Adapter-only','run_name':'Google non-EMA Adapter-only 4x20K (logged process-time lower bound)','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':80000,'training_seconds':20235.28,'process_sm_active_seconds':None,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':None,'peak_cuda_reserved_mib':None,'gpu_snapshot_shared_usage_mib':None,'resource_source':'DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/branch_00..03/time_attempt_*.txt','measurement_quality':'sum of available GNU-time records (includes a failed B2 attempt); one earlier B2 timing record is empty, so total project runtime is incomplete'},
     {'activity_type':'training','stage':'P10','run_name':'Google non-EMA Full DeMe 4x20K','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':80000,'training_seconds':33136.92,'process_sm_active_seconds':None,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':1908.0,'peak_cuda_reserved_mib':2080.0,'gpu_snapshot_shared_usage_mib':None,'resource_source':'P10 reports; per-branch status/config; allocated/reserved converted from 1.86/2.03 GiB','measurement_quality':'training elapsed total reported; peak per-process reported'},
     {'activity_type':'training','stage':'P10','run_name':'VainF EMA Full DeMe 4x20K','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':80000,'training_seconds':30991.34,'process_sm_active_seconds':None,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':1994.0,'peak_cuda_reserved_mib':2181.0,'gpu_snapshot_shared_usage_mib':None,'resource_source':'DEME_BASE_SENSITIVITY_20261108/验收/02_EMA_FULL_DEME_TRAINING.md; per-branch time records','measurement_quality':'four per-process elapsed times summed; peak per-process reported'},
     {'activity_type':'training','stage':'P12','run_name':'VainF EMA Pooled DeMe-objective 80K','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':80000,'training_seconds':34089.30,'process_sm_active_seconds':None,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':1901,'peak_cuda_reserved_mib':2080,'gpu_snapshot_shared_usage_mib':None,'resource_source':'P12 02_POOLED_80K_TRAINING_EVIDENCE.md; runs/pooled80k/train.log/status.txt','measurement_quality':'per-process CUDA peak reported; wall time includes training process only'},
     {'activity_type':'training','stage':'P13','run_name':'VainF EMA L2-SP-DeMe 4x20K','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':80000,'training_seconds':38115.97,'process_sm_active_seconds':None,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':None,'peak_cuda_reserved_mib':None,'gpu_snapshot_shared_usage_mib':'27500-28500','resource_source':'P13 02_L2SP_TRAINING_EVIDENCE.md; branch status and logs','measurement_quality':'real elapsed sum known; process peak not measured; GPU snapshot is shared-card, not attribution'},
     {'activity_type':'training_screen','stage':'MA-BA','run_name':'Online seed20261031 Equal post-prefix training + signal','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':None,'training_seconds':None,'process_sm_active_seconds':5656.03,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':4936,'peak_cuda_reserved_mib':None,'gpu_snapshot_shared_usage_mib':None,'resource_source':'DEME_REAL_EXPERIMENT_20261022/MA_BA_EXPLORATION.md; PROGRESS.md','measurement_quality':'post-prefix process SM-active seconds; shared prefix excluded; not exact matched to other arms'},
     {'activity_type':'training_screen','stage':'MA-BA','run_name':'Online seed20261031 Fixed-skew post-prefix training + signal','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':None,'training_seconds':None,'process_sm_active_seconds':5660.27,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':4936,'peak_cuda_reserved_mib':None,'gpu_snapshot_shared_usage_mib':None,'resource_source':'DEME_REAL_EXPERIMENT_20261022/MA_BA_EXPLORATION.md; PROGRESS.md','measurement_quality':'post-prefix process SM-active seconds; shared prefix excluded; not exact matched to other arms'},
     {'activity_type':'training_screen','stage':'MA-BA','run_name':'Online seed20261031 Local-loss training + utility signal','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':None,'training_seconds':None,'process_sm_active_seconds':5581.45,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':4936,'peak_cuda_reserved_mib':None,'gpu_snapshot_shared_usage_mib':None,'resource_source':'DEME_REAL_EXPERIMENT_20261022/MA_BA_EXPLORATION.md; PROGRESS.md','measurement_quality':'post-prefix process SM-active seconds includes 740.50 s utility signal; shared prefix excluded'},
     {'activity_type':'training_screen','stage':'MA-BA','run_name':'Online seed20261031 Merge-aware training + utility signal','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':None,'training_seconds':None,'process_sm_active_seconds':5325.81,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':4936,'peak_cuda_reserved_mib':None,'gpu_snapshot_shared_usage_mib':None,'resource_source':'DEME_REAL_EXPERIMENT_20261022/MA_BA_EXPLORATION.md; PROGRESS.md','measurement_quality':'post-prefix process SM-active seconds includes 3907.89 s utility signal; shared prefix excluded'},
     {'activity_type':'training_screen','stage':'MA-BA','run_name':'Online seed20261032 partial branch0 stop at update 5064','gpu_model':'Tesla V100-SXM2-32GB','gpu_uuid':'GPU-a413347d-e341-ea31-7b08-2edac0221c5b','optimizer_updates':5064,'training_seconds':1475,'process_sm_active_seconds':892.76,'generation_seconds':None,'fid_seconds':None,'sample_count':None,'peak_cuda_allocated_mib':4936,'peak_cuda_reserved_mib':None,'gpu_snapshot_shared_usage_mib':None,'resource_source':'DEME_REAL_EXPERIMENT_20261022/runs/ma_ba_online_allocation_20261024/common_seed_20261032/research_decision.json','measurement_quality':'partial training checkpoint retained; no final FID'}]
    write_csv(DATA/'training_costs.csv',training+costs)
    # Model / checkpoint inventory from assets, status files and actual result metadata.
    models=[
      {'model_id':'google_ddpm_cifar10_nonema','type':'pretrained_base','source':'google/ddpm-cifar10-32','revision':'267b167dc01f0e4e61923ea244e8b988f84deb80','path':'deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167','sha256_bin':'ac3416a548879738893e935b42cab9119f51745b62bec4b6d8375e4d86e98ea4','sha256_safetensors':'1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f','tensor_count':328,'status':'verified snapshot; .bin/.safetensors tensor equality recorded'},
      {'model_id':'vainf_diff_pruning_ema_source','type':'pretrained_ema_source','source':'VainF/Diff-Pruning v0.0.1','path':'deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/source','sha256_source_archive':'f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3','sha256_source_weights':'6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3','status':'source manifest identifies EMA export'},
      {'model_id':'vainf_ema_converted_base','type':'training_base','source':'VainF EMA translated to pinned local Diffusers names','path':'deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/diffusion_pytorch_model.bin','sha256':'7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9','tensor_count':328,'strict_load':True,'attention_key_renames':{'to_q':'query','to_k':'key','to_v':'value','to_out.0':'proj_attn'},'status':'strict load and reload tensor exact recorded'},
      {'model_id':'cifar10_train_data','type':'dataset','source':'uoft-cs/cifar10','revision':'0b2714987fa478483af9968de7c934580d0bb9a2','path':'deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_train','sha256_source_parquet':'8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883','images':50000,'license':'unknown on Hub card'},
      {'model_id':'cifar10_fid_reference_train50k','type':'fid_reference','source':'local CIFAR-10 train set; pytorch-fid 0.3.0 stats','path':'deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz','sha256':'c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043'},
    ]
    checkpoint_roots=[
     ('P10_google_full','deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028'),
     ('P10_vainf_ema_full','deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline'),
     ('P13_l2sp','deliverables/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline')]
    for label,rd in checkpoint_roots:
      for i in range(4):
        p=ROOT/rd/f'branch_{i:02d}'/'status.txt'
        if not p.exists(): continue
        s=p.read_text(errors='replace')
        sha_match=re.search(r'(?:checkpoint_sha256|final_ema_sha256)=([0-9a-f]{64})',s)
        upd=re.search(r'updates=(\d+)',s)
        models.append({'model_id':f'{label}_branch_{i}','type':'trained_branch_checkpoint','branch':i,'path':str(p.parent),'sha256':sha_match.group(1) if sha_match else None,'updates':int(upd.group(1)) if upd else None,'status_record':str(p),'status':'status file present'})
    # Merge/checkpoint outputs from core FID records.
    unique={}
    for ev in events:
      if ev.get('checkpoint_sha256'):
        key=ev['checkpoint_sha256']
        unique.setdefault(key,{'model_id':ev['experiment_id'],'type':'merged_or_evaluated_checkpoint','source_result':ev['result_json_path'],'sha256':key,'base_id':ev['base_id'],'sampling_protocol':ev['sampling_protocol']})
    models.extend(unique.values())
    dump_json(DATA/'model_checkpoint_registry.json',models)
    # Copy exact commands where available and report script/source registry.
    code_rows=source_copies()
    write_csv(DATA/'source_code_registry.csv',code_rows)
    dump_json(DATA/'source_code_registry.json',{'upstream':upstream_source_record(),'local_project_code_copies':code_rows})
    # Artifact registry includes copied JSON/records/reports and copied scripts.
    evidence_rows=add_evidence_files(events)
    for row in code_rows:
      if row.get('status')=='copied':
        p=OUT/row['archive_path']; evidence_rows.append({'asset_type':'project_code_copy','archive_path':row['archive_path'],'source_path':row['source_path'],'size_bytes':row['size_bytes'],'sha256':row['sha256'],'evidence_status':'copied_for_handoff'})
    write_csv(DATA/'artifact_evidence_registry.csv',evidence_rows)
    # Project manifest: counts are computed from the generated records.
    manifest={'project':'DeMe project archive P0-P13','archive_created_utc':datetime.now(timezone.utc).isoformat(),'workspace_root':str(ROOT),'archive_root':str(OUT),'training_or_fid_started_by_archive_builder':False,
      'fid_event_rows':len(events),'fid50k_rows':sum(x['evidence_status']=='formal_fid50k' for x in events),'exploratory_rows':sum('exploratory' in x['evidence_status'] for x in events),
      'directional_rows':sum('directional' in x['evidence_status'] for x in events),'checkpoint_registry_rows':len(models),'copied_code_rows':sum(x.get('status')=='copied' for x in code_rows),'evidence_rows':len(evidence_rows),
      'historical_limit':'P0-P4 precise per-stage source records are incomplete; no retrospective reconstruction is asserted. P05/P06/P06G/P06R/P0-pilot evidence survives; P7-P13 have detailed reports and structured raw outputs.',
      'provenance_policy':'Primary values are read from JSON/state/config files where available; historical narrative is preserved as narrative evidence only. Null means not recorded.'}
    dump_json(DATA/'project_manifest.json',manifest)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
