# -*- coding: utf-8 -*-
"""DeMe local evidence curation. Never moves/deletes original acceptance material.
Run from Python on Windows. All copied assets are SHA256-verified.
"""
from __future__ import annotations
import csv, hashlib, json, os, shutil, sys
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict

ROOT = Path(r"F:\CLASS\生成式")
SRC = ROOT / "验收"
DST = ROOT / "workspace"
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"}
SKIP_SUFFIX = {".pyc", ".pyo", ".lock"}
COPIED = []
ABSENT = []
IGNORED_LARGE = []

def hashfile(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b=f.read(4*1024*1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def cp(src_relative, dest_relative, *, base=SRC, required=True, cap_mb=None):
    s = base/src_relative
    d = DST/dest_relative
    if not s.is_file():
        if required: ABSENT.append({"source":str(s),"destination":str(d),"type":"required_curated_file"})
        return
    if cap_mb is not None and s.stat().st_size > cap_mb*1024*1024:
        IGNORED_LARGE.append({"source":str(s),"bytes":s.stat().st_size,"reason":"large_log_or_binary_not_duplicated"})
        return
    d.parent.mkdir(parents=True,exist_ok=True)
    src_sha=hashfile(s)
    if d.exists():
        if hashfile(d)!=src_sha: raise RuntimeError(f"Refusing to overwrite modified file: {d}")
        action="existing_identical"
    else:
        shutil.copy2(s,d); action="copied"
    if hashfile(d)!=src_sha: raise RuntimeError(f"Corrupt copy: {s}")
    COPIED.append({"source":str(s),"dest":str(d.relative_to(DST)), "bytes":s.stat().st_size, "sha256":src_sha,"action":action})

def tree(src_relative,dest_relative,*,base=SRC,cap_mb=None):
    s=base/src_relative
    if not s.is_dir():
        ABSENT.append({"source":str(s),"destination":str(DST/dest_relative),"type":"missing_source_directory"})
        return
    for root, dirs, files in os.walk(s):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            sp=Path(root)/f
            if sp.suffix.lower() in SKIP_SUFFIX: continue
            relative=sp.relative_to(s)
            cp(src_relative/relative, dest_relative/relative,base=base,required=False,cap_mb=cap_mb)

def text_file(rel, content):
    p=DST/rel
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_text(encoding="utf-8")!=content:
            raise RuntimeError(f"Refusing to replace edited workspace documentation: {p}")
    else:
        p.write_text(content,encoding="utf-8")

if not SRC.is_dir() or not DST.is_dir(): raise RuntimeError("Expected local directory unavailable")
# Source originals and patched upstream frozen code: two clearly separated trees.
tree(Path("P05_20261020_01/source/original"),Path("vendor/deme_official_pinned"))
tree(Path("P05_20261020_01/source/patched"),Path("vendor/deme_local_patched"))

# Full P14 2.44 MB evidence archive, copy as one documented immutable reference snapshot.
tree(Path("DEME_PROJECT_MASTER_ARCHIVE_20261115"),Path("provenance/P14_master_snapshot"))
# Core implementation snapshots are additionally positioned for discoverability.
p14 = Path("DEME_PROJECT_MASTER_ARCHIVE_20261115/code")
p14code = {
 "full_finetune_train.py":"src/train/full_deme_train.py",
 "full_finetune_launch.sh":"src/train/full_deme_launch.sh",
 "ema_full_deme_launch.sh":"src/train/ema_full_deme_launch.sh",
 "cifar_imagefolder_prepare.py":"src/data/prepare_cifar10.py",
 "ema_base_conversion.py":"src/data/convert_ema_base.py",
 "official_patched_unet_2d.py":"src/model/official_patched_unet_2d.py",
 "official_patched_merge.py":"src/merge/official_patched_merge.py",
 "official_patched_task_vectors.py":"src/merge/official_patched_task_vectors.py",
 "base_merge_evaluate.py":"src/merge/base_merge_evaluate.py",
 "raw_evaluate.py":"src/evaluation/raw_evaluate.py",
 "p100_corrected_sampler.py":"src/evaluation/p100_corrected_sampler.py",
 "public_ema_ddim100.py":"src/evaluation/public_ema_ddim100.py",
 "pooled_train.py":"src/methods/pooled/pooled_train.py",
 "pooled_launch.sh":"src/methods/pooled/pooled_launch.sh",
 "pooled_evaluator.py":"src/methods/pooled/pooled_evaluator.py",
 "l2sp_train.py":"src/methods/l2sp/l2sp_train.py",
 "l2sp_launch.sh":"src/methods/l2sp/l2sp_launch.sh",
 "l2sp_merge.py":"src/methods/l2sp/l2sp_merge.py",
 "l2sp_evaluator.py":"src/methods/l2sp/l2sp_evaluator.py",
 "official_patched_train_adapter_only.py":"src/methods/adapter_only/official_patched_train_adapter_only.py",
}
for s,d in p14code.items():cp(p14/s,Path(d))

# Exact actual local full training overlay; keep original name and do not conflate with upstream.
tree(Path("DEME_REPRO_ALIGNMENT_20261028/scripts"),Path("src/actual_training_overlay"),cap_mb=2)

# Evaluated Min-SNR and P100 implementations, immutable P15 copies.
tree(Path("1117/验收/code"),Path("src/methods/minsnr_p15"))
tree(Path("1117/验收/data"),Path("data/source_p15"))

# P16/P17 materials are mixed in one physical acceptance tree. Preserve their source context.
tree(Path("1118/验收1/code"),Path("src/methods/p16_p17_mixed"))
tree(Path("1118/验收1/data"),Path("data/source_p16_p17_mixed"))
tree(Path("1118/验收1/evidence"),Path("evidence/source_p16_p17_mixed"),cap_mb=3)

# Full P15 evidence: exclude 4 x ~27 MB verbose training stdout, retain machine-readable records.
tree(Path("1117/验收/evidence"),Path("evidence/source_p15"),cap_mb=2)

# Primary report material by research question; copied, not modified.
reports={
 "docs/experiments/00_reproduction/P14_paper_code_models.md":"DEME_PROJECT_MASTER_ARCHIVE_20261115/03_PAPER_CODE_AND_MODEL_PROVENANCE.md",
 "docs/experiments/00_reproduction/P14_full_implementation.md":"DEME_PROJECT_MASTER_ARCHIVE_20261115/04_FULL_DEME_TECHNICAL_IMPLEMENTATION.md",
 "docs/experiments/00_reproduction/P14_protocols.md":"DEME_PROJECT_MASTER_ARCHIVE_20261115/05_TRAINING_AND_SAMPLING_PROTOCOLS.md",
 "docs/experiments/00_reproduction/P14_full_results.md":"DEME_PROJECT_MASTER_ARCHIVE_20261115/06_ALL_EXPERIMENTS_AND_RESULTS.md",
 "docs/experiments/01_checkpoint_sampler/P14_checkpoint_sampling_study.md":"DEME_PROJECT_MASTER_ARCHIVE_20261115/07_BASE_AND_SAMPLER_SENSITIVITY.md",
 "docs/experiments/01_checkpoint_sampler/P7_fid_diagnosis.md":"DEME_FID_ROOT_CAUSE_20261106/03_FID差距原因与最终建议.md",
 "docs/experiments/01_checkpoint_sampler/P8_ema_baseline.md":"DEME_EMA_PROTOCOL_STUDY_20261106/EMA_PROTOCOL_RESULT.md",
 "docs/experiments/01_checkpoint_sampler/P15_corrected_P100.md":"1117/验收/01_CORRECTED_P100_MATRIX.md",
 "docs/experiments/02_merging/P11_scale_study.md":"1009/01_EMA_MERGE_SCALE_DIAGNOSIS.md",
 "docs/experiments/02_merging/P11_sampler_check.md":"1009/02_P100_SAMPLER_CONSISTENCY.md",
 "docs/experiments/02_merging/P11_task_vector_diagnostics.md":"1009/03_TASK_VECTOR_AND_TIMESTEP_DIAGNOSIS.md",
 "docs/experiments/03_ma_ba/early_budget_allocation.md":"DEME_REAL_EXPERIMENT_20261022/MA_BA_EXPLORATION.md",
 "docs/experiments/03_ma_ba/novelty_review.md":"notes/MA_BA_NOVELTY_REVIEW.md",
 "docs/experiments/04_pooled/P12_objective.md":"1110/01_POOLED_TRAINING_CONTRACT.md",
 "docs/experiments/04_pooled/P12_training.md":"1110/02_POOLED_80K_TRAINING_EVIDENCE.md",
 "docs/experiments/04_pooled/P12_fid.md":"1110/03_POOLED_FID50K_COMPARISON.md",
 "docs/experiments/05_l2sp/P13_method.md":"1111/01_L2SP_METHOD_AND_IMPLEMENTATION.md",
 "docs/experiments/05_l2sp/P13_training.md":"1111/02_L2SP_TRAINING_EVIDENCE.md",
 "docs/experiments/05_l2sp/P13_fid.md":"1111/03_L2SP_FID50K_COMPARISON.md",
 "docs/experiments/06_minsnr/P15_method.md":"1117/验收/02_MINSNR5_METHOD_AND_IMPLEMENTATION.md",
 "docs/experiments/06_minsnr/P15_training.md":"1117/验收/03_MINSNR5_TRAINING_EVIDENCE.md",
 "docs/experiments/06_minsnr/P15_fid.md":"1117/验收/04_MINSNR5_FID50K_COMPARISON.md",
 "docs/experiments/07_expert_kd/P16_gate.md":"1118/验收1/02_GATE_DIAGNOSTIC.md",
 "docs/experiments/07_expert_kd/P17_training.md":"1118/验收1/04_PAIRED_TRAINING_A_B.md",
 "docs/experiments/07_expert_kd/P17_fid.md":"1118/验收1/05_FID50K_RESULTS.md",
 "docs/experiments/07_expert_kd/P18_protocol_diff.md":"1118/验收/01_PROTOCOL_DIFF_MATRIX.md",
 "docs/experiments/07_expert_kd/P18_diagnosis.md":"1118/验收/06_ROOT_CAUSE_DECISION_AND_LIMITATIONS.md",
 "docs/experiments/07_expert_kd/P19_protocol.md":"1119/验收/01_ASSET_AND_PROTOCOL_AUDIT.md",
 "docs/experiments/07_expert_kd/P19_training.md":"1119/验收/04_PAIRED_TRAINING_A_B.md",
 "docs/experiments/07_expert_kd/P19_fid.md":"1119/验收/05_FID50K_RESULTS.md",
 "docs/experiments/07_expert_kd/P19_conclusion.md":"1119/验收/06_SCIENTIFIC_CONCLUSION_AND_LIMITATIONS.md",
}
for d,s in reports.items(): cp(Path(s),Path(d))

# Preserve user-authored narrative unmodified; current document is edited by the user.
cp(Path("叙事逻辑.md"),Path("docs/01_research_narrative/叙事逻辑_用户修订原稿.md"),base=ROOT)
# Reference user assignment as an artifact, not as a fake source derived from the Internet.
cp(Path("generativeAI_assignment.pdf"),Path("docs/course/generativeAI_assignment.pdf"),base=ROOT)

# Recompute a full metadata-only inventory for every original file; no deletion, no moves.
copied_sources={x["source"].lower():x["dest"] for x in COPIED}
inv=[]
for p in SRC.rglob("*"):
    if not p.is_file(): continue
    stat=p.stat()
    rel=p.relative_to(SRC).as_posix()
    inv.append({"source_relative":rel,"bytes":stat.st_size,"extension":p.suffix.lower(),
                "curated_copy":copied_sources.get(str(p).lower(),""),
                "source_modified_iso":datetime.fromtimestamp(stat.st_mtime,timezone.utc).isoformat()})
inv.sort(key=lambda x:x["source_relative"].lower())
audit=DST/"audit";audit.mkdir(parents=True,exist_ok=True)
with (audit/"source_inventory.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(inv[0]))
    writer.writeheader();writer.writerows(inv)
with (audit/"curated_file_registry.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=["source","dest","bytes","sha256","action"])
    writer.writeheader();writer.writerows(COPIED)
with (audit/"source_missing_or_excluded.json").open("w",encoding="utf-8") as f:
    json.dump({"missing_curated_sources":ABSENT,"large_excluded":IGNORED_LARGE},f,ensure_ascii=False,indent=2)
manifest={
    "project":"DeMe reproduction and research evidence curated workspace",
    "created_at_utc":datetime.now(timezone.utc).isoformat(),
    "original_acceptance_root":str(SRC),
    "workspace_root":str(DST),
    "source_file_count":len(inv),
    "source_total_bytes":sum(x["bytes"] for x in inv),
    "curated_file_count":len(COPIED),
    "curated_total_bytes":sum(x["bytes"] for x in COPIED),
    "verified_file_copy":True,
    "source_modified_or_moved":False,
    "known_limits":["Original trained checkpoints are mostly server-only","P19 detailed run source/data not present locally","P18 detailed diagnostic source/data not present locally","P20 results not yet ingested"],
    "source_missing_count":len(ABSENT)
}
(audit/"PROJECT_MANIFEST.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(manifest,ensure_ascii=False,indent=2))
print("Missing curated files:", ABSENT[:12])
print("Large logs skipped:", len(IGNORED_LARGE))
