# -*- coding: utf-8 -*-
"""Validate curated DeMe workspace against stored source SHA records.
Does not modify acceptance sources or train models.
"""
import csv, hashlib, json, sys
from pathlib import Path
from datetime import datetime,timezone

D=Path(r"F:\CLASS\生成式\workspace")
S=D.parent/"验收"
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

with (D/"audit"/"curated_file_registry.csv").open("r",encoding="utf-8-sig",newline="") as f:
    rows=list(csv.DictReader(f))
errors=[]
bytes_total=0
for e in rows:
    dest=D/e["dest"]
    origin=Path(e["source"])
    if not dest.is_file(): errors.append({"type":"missing_curated_dest","file":str(dest)});continue
    actual=sha(dest)
    if actual != e["sha256"]:errors.append({"type":"curated_sha_mismatch","file":str(dest)})
    if origin.is_file() and sha(origin)!=e["sha256"]: errors.append({"type":"source_changed_after_copy","file":str(origin)})
    bytes_total+=dest.stat().st_size

required=[
 "README.md",
 "docs/01_research_narrative/叙事逻辑_用户修订原稿.md",
 "docs/02_EVIDENCE_CHAIN.md",
 "docs/03_EXPERIMENT_INDEX.md",
 "docs/04_REPRODUCTION_AND_CODE.md",
 "docs/05_MISSING_ASSETS.md",
 "docs/06_WORK_HANDOFF.md",
 "data/summary/selected_results.csv",
 "tasks/LUNA_SERVER_SUPPLEMENT_TASKBOOK.md",
 "provenance/P14_master_snapshot/data/all_experiments.csv",
 "src/train/full_deme_train.py",
 "src/methods/minsnr_p15/train_minsnr_deme.py",
 "src/methods/p16_p17_mixed/train_p17.py",
 "vendor/deme_official_pinned/README.md",
 "vendor/deme_local_patched/README.md",
]
for p in required:
    if not (D/p).is_file():errors.append({"type":"required_document_missing","file":p})
with (D/"data/summary/selected_results.csv").open("r",encoding="utf-8-sig",newline="") as f:
    data=list(csv.DictReader(f))
if len(data)<20: errors.append({"type":"results_too_short","rows":len(data)})
keys={(r["base_id"],r["protocol"],r["method"]) for r in data}
if len(keys)!=len(data): errors.append({"type":"duplicate_result_keys"})
a=[r for r in data if r["method"]=="Full_DeMe_scale05" and r["protocol"]=="P50_leading" and r["base_id"]=="VainF_EMA"]
if len(a)!=1 or abs(float(a[0]["fid_50k"])-5.408982766483007)>1e-10:
    errors.append({"type":"key_fid_mismatch"})

source_inv=list(csv.DictReader((D/"audit/source_inventory.csv").open("r",encoding="utf-8-sig",newline="")))
status="PASS" if not errors else "FAIL"
report={"status":status,"timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "source_inventory_files":len(source_inv),"curated_files_hash_verified":len(rows),
        "curated_total_bytes":bytes_total,"selected_result_rows":len(data),
        "source_root":str(S),"workspace_root":str(D),
        "checks":["curated_dst_sha256","original_src_sha256","required_project_documents",
                  "results_table_key_uniqueness","key_fid_anchor"],
        "known_open_gaps":["P0-P4 early run-level evidence incomplete",
                           "MA-BA seed20261032 partial follow-up",
                           "formal large checkpoints and full 50K PNG absent"],
        "errors":errors}
(D/"audit/INTEGRITY_REPORT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2,ensure_ascii=False))
sys.exit(0 if not errors else 2)
