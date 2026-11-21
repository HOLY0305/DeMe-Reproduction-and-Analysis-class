# -*- coding: utf-8 -*-
"""DeMe V2 local archival integration, no training, FID or modification to acceptance sources.
- Preserves historical run versions by stage and source hash.
- Integrates V2 delta and P20 final acceptance into the research workspace.
- Imports verified paired sample PNGs into the PPT workspace.
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv, hashlib, json, shutil, os

TOP=Path(r"F:\CLASS\生成式")
W=TOP/"workspace"
PPT=TOP/"ppt_workspcae"
V2=TOP/"验收"/"DEME_WORKSPACE_COMPLETION_V2_20261121"
P20=TOP/"验收"/"1121"/"DEME_P20_FINAL_ACCEPTANCE_20261121"
assert all(p.is_dir() for p in (W,PPT,V2,P20))
REPORT=W/"audit"/"V2_integration"
REPORT.mkdir(parents=True,exist_ok=True)
copied=[]; skipped=[]; errors=[]; stats=Counter()

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def copy(source,target,expected=None,tag=None):
    if not source.is_file():raise RuntimeError(f"Source missing: {source}")
    source_sha=sha(source)
    if expected and source_sha.lower()!=expected.lower():
        raise RuntimeError(f"Source sha mismatch: {source} expected={expected} actual={source_sha}")
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha(target)!=source_sha:
            raise RuntimeError(f"Destination version collision. Existing changed: {target}")
        action="already_identical"
    else:
        shutil.copy2(source,target);action="copied"
    if sha(target)!=source_sha: raise RuntimeError(f"Postcopy hash mismatch: {target}")
    rec={"tag":tag or "file","source":str(source),"destination":str(target.relative_to(W)) if target.is_relative_to(W) else str(target.relative_to(PPT)),"sha256":source_sha,"bytes":source.stat().st_size,"action":action}
    copied.append(rec);stats[action]+=1
    return action

def map_v2(row):
    p=Path(row["delta_path"].replace("\\","/"))
    a=p.parts
    if not a:raise RuntimeError(row)
    group=a[0]
    stage=row["stage"]
    if group=="code":
        code_map={
           "google_full_deme":"src/historical/google_full_deme",
           "ma_ba":"src/methods/ma_ba",
           "p10":"src/historical/p10",
           "p11":"src/merge/p11_runtime",
           "p12":"src/methods/pooled/p12_runtime",
           "p13":"src/methods/l2sp/p13_runtime",
           "p18":"src/methods/expert_kd/p18_diagnostics",
           "p19":"src/methods/expert_kd/p19_stable",
           "p20_missing_only":"src/merge/p20_original_runtime",
           "other_missing":"src/historical/other",
        }
        if len(a)<2:raise ValueError(p)
        return Path(code_map.get(a[1],"src/historical"))/Path(*a[2:])
    if group=="configs":return Path("configs/stages")/Path(*a[1:])
    if group=="data":return Path("data/stages")/Path(*a[1:])
    if group=="logs":return Path("evidence/stage_logs")/Path(*a[1:])
    if group=="sample_pairs":return Path("assets/paired_samples")/Path(*a[1:])
    if group=="docs":return Path("docs/reproducibility/V2")/Path(*a[1:])
    if group in ("MANIFEST","CHECKS","TASK_INPUT"):return Path("audit/V2_server_delta")/p
    if group=="README_HANDOFF.md":return Path("docs/reproducibility/V2/README_HANDOFF.md")
    return Path("audit/V2_server_delta/other")/p

# Strict integrity check before altering workspace; source V2 manifest verified.
v2_csv=V2/"MANIFEST"/"DELTA_FILES.csv"
with v2_csv.open(encoding="utf-8-sig",newline="") as f: entries=list(csv.DictReader(f))
assert len(entries)==642, f"unexpected delta manifest: {len(entries)}"
plan=[]
for e in entries:
    source=V2/e["delta_path"]
    dest=W/map_v2(e)
    assert source.is_file(),source
    assert dest.is_relative_to(W)
    plan.append((e,source,dest))
# Stage all files then copy.
for e,source,dest in plan:
    copy(source,dest,e["sha256"],"V2_DELTA:"+e["stage"])

# P20 final: integrate originals except duplicated ZIP files, preserving evidence and script names.
p20_reg=json.loads((P20/"data/evidence_registry.json").read_text(encoding="utf-8-sig"))
assert p20_reg["status"]=="PASS"
p20_skip={"evidence/original_p20_partial_fail_stop.zip",
          "evidence/original_p20_partial_fail_stop.zip.sha256"}
p20_count=0
for row in p20_reg["files"]:
    relative=Path(row["path"])
    s=relative.as_posix()
    if s in p20_skip or s.startswith("package/"):
        skipped.append({"source":str(P20/relative),"reason":"nested original archive already available in 验收"})
        continue
    if s.startswith("data/") or s.startswith("results/"):
        d=W/"data/stages/p20_final"/relative
    elif s.startswith("figures/"):
        d=W/"reports/figures/p20"/relative.name
    elif s.startswith("scripts/"):
        d=W/"src/merge/p20_final_recovery"/relative.name
    elif s.startswith("evidence/"):
        d=W/"evidence/p20_final"/relative.name
    elif s.startswith("protocol/"):
        d=W/"configs/stages/p20_final"/relative.name
    elif s.startswith("logs/"):
        d=W/"evidence/stage_logs/p20_final"/relative.name
    elif s=="P20_FINAL_REPORT.md":
        d=W/"docs/experiments/08_p20_scale"/relative.name
    elif s=="00_ARTIFACT_INDEX.md":
        d=W/"docs/experiments/08_p20_scale"/relative.name
    else:
        d=W/"audit/V2_integration/p20_misc"/relative
    copy(P20/relative,d,row["sha256"],"P20_FINAL")
    p20_count+=1

# Optional derived data: copy into separate, clearly optional data group.
opt_csv=V2/"MANIFEST"/"OPTIONAL_LARGE_DATA_MANIFEST.csv"
with opt_csv.open(encoding="utf-8-sig",newline="") as f:optional=list(csv.DictReader(f))
assert len(optional)==3
for e in optional:
    s=V2/e["delta_path"]
    d=W/"data/derived_features/ma_ba_update_matched"/s.name
    copy(s,d,e["sha256"],"OPTIONAL_MABA_DERIVED")

# Slide samples mirror: only the 112 manifest-certified PNGs (no loose screenshots).
sample_csv=V2/"sample_pairs"/"samples_manifest.csv"
with sample_csv.open(encoding="utf-8-sig",newline="") as f: samples=list(csv.DictReader(f))
assert len(samples)==112
assert len({(x["pair_group"],x["model_id"],x["sample_index"]) for x in samples})==112
for row in samples:
    rel=Path(row["delta_path"])
    source=V2/rel
    assert rel.parts[0]=="sample_pairs"
    assert source.is_file()
    d=PPT/"11_正式配对生成样例"/Path(*rel.parts[1:])
    copy(source,d,row["source_png_sha256"],"PPT_PAIRED_SAMPLE")
copy(sample_csv,PPT/"11_正式配对生成样例"/"samples_manifest.csv",tag="PPT_PAIRED_MANIFEST")
copy(V2/"sample_pairs"/"SAMPLE_PAIR_STATUS.json",PPT/"11_正式配对生成样例"/"SAMPLE_PAIR_STATUS.json",tag="PPT_PAIRED_STATUS")

# Core P20 assets for slides (reference the very same verified worktree).
for rel in ("data/p20_fid_scale_curve.csv","data/p20_fid_scale_curve.json"):
    copy(P20/rel,PPT/"06_原始与可编辑数据"/"P20"/Path(rel).name,tag="PPT_P20")
for rel in ("P20_FINAL_REPORT.md","00_ARTIFACT_INDEX.md"):
    copy(P20/rel,PPT/"04_合并尺度"/"P20"/Path(rel).name,tag="PPT_P20")
copy(P20/"figures/p20_fid_vs_scale.png",PPT/"09_预制图表"/"P20_five_point_fid_scale.png",tag="PPT_P20")
copy(P20/"data/model_noise_identity_and_recovery_audit.json",
     PPT/"06_原始与可编辑数据/P20/model_noise_identity_and_recovery_audit.json",tag="PPT_P20")

# Registries kept readable, deterministic.
cols=["tag","source","destination","sha256","bytes","action"]
with (REPORT/"IMPORT_FILE_REGISTRY.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(copied)
(REPORT/"SOURCE_REFERENCES.json").write_text(json.dumps({
 "v2_source_dir":str(V2),"v2_coverage_report":str(V2/"MANIFEST/COVERAGE_MATRIX.csv"),
 "p20_source_dir":str(P20),"p20_package_and_original_fail_zip_not_duplicated":True,
 "optional_ma_ba_feature_arrays_imported":True,
 "skipped_files":skipped},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
summary={
"status":"IMPORT_FILES_SHA_VERIFIED",
"run_time_utc":datetime.now(timezone.utc).isoformat(),
"v2_delta_manifest_entries":len(entries),
"p20_final_files_integrated":p20_count,
"optional_large_feature_arrays":len(optional),
"paired_sample_pngs":len(samples),
"files_verified_or_copied_total":len(copied),
"new_copies":stats["copied"],"identical_existing":stats["already_identical"],
"bytes_verified_total":sum(x["bytes"] for x in copied),
"excluded_nested_archives":len(skipped),
"input_directories_modified":False,
"known_historical_limits":["P0-P4 run-level assets incomplete","MA-BA seed20261032 partial only","model checkpoints and 50K PNG full sets not locally bundled"]
}
(REPORT/"IMPORT_SUMMARY.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False,indent=2))
