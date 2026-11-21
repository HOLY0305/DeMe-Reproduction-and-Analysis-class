# -*- coding: utf-8 -*-
"""Single final QA of the SHA-verified DeMe workspace consolidation.
No historical experimental files are modified.
"""
from pathlib import Path
from collections import Counter,defaultdict
import csv, json, hashlib,sys
from PIL import Image

ROOT=Path(r"F:\CLASS\生成式")
W=ROOT/"workspace"
P=ROOT/"ppt_workspcae"
R=W/"audit/V2_integration"
errs=[]

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(4*1024*1024),b""):h.update(x)
    return h.hexdigest()
def readcsv(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
imports=readcsv(R/"IMPORT_FILE_REGISTRY.csv")
assert len(imports)==806,len(imports)
for row in imports:
    base=P if row["tag"].startswith("PPT_") else W
    dst=base/row["destination"]
    if not dst.is_file(): errs.append(f"missing {dst}");continue
    if sha(dst)!=row["sha256"]: errs.append(f"SHA mismatch {dst}")
data=readcsv(W/"data/summary/selected_results.csv")
if len(data)!=25: errs.append(f"wrong selected result rows: {len(data)}")
if len({(x["base_id"],x["protocol"],x["method"]) for x in data})!=len(data):
    errs.append("duplicate selected result identity")
p20=readcsv(ROOT/"验收/1121/DEME_P20_FINAL_ACCEPTANCE_20261121/data/p20_fid_scale_curve.csv")
if len(p20)!=5: errs.append("P20 curve not five rows")
expected={"0.0":7.092783475037436,"0.25":5.775697082257238,"0.5":5.408982766483007,
          "0.75":5.6759614238695235,"1.0":6.673130405677625}
for row in p20:
    if abs(float(row["fid"])-expected[str(float(row["scale"]))])>1e-10:
        errs.append("P20 unexpected FID "+row["scale"])
assert abs(float(next(x for x in data if x["method"]=="Full_DeMe_scale025")["fid_50k"])-expected["0.25"])<1e-10
assert abs(float(next(x for x in data if x["method"]=="Full_DeMe_scale075" and x["protocol"]=="P50_leading")["fid_50k"])-expected["0.75"])<1e-10
manifest=readcsv(P/"11_正式配对生成样例/samples_manifest.csv")
if len(manifest)!=112:errs.append(f"sample manifest len {len(manifest)}")
counts=defaultdict(set)
for e in manifest:
    counts[(e["pair_group"],e["model_id"])].add(int(e["sample_index"]))
    p=P/"11_正式配对生成样例"/Path(*Path(e["delta_path"]).parts[1:])
    if not p.is_file() or sha(p)!=e["source_png_sha256"]:
        errs.append("paired sample mismatch "+str(p))
    else:
        try:
            with Image.open(p) as im:
                if im.size!=(32,32) or im.mode!="RGB":errs.append("paired image shape "+str(p))
        except Exception as ex:errs.append(f"invalid image {p}: {ex}")
if len(counts)!=7 or not all(v==set(range(16)) for v in counts.values()):
    errs.append("not seven verified models with sample indices 0..15")
if len({(e["pair_group"],e["model_id"],e["sample_index"]) for e in manifest})!=112:
    errs.append("duplicated samples")
present=[
 "README.md","docs/08_FINAL_RESEARCH_STATUS.md",
 "docs/reproducibility/V2/REPRO_RUNBOOK.md",
 "docs/reproducibility/V2/EXPERIMENT_SOURCE_MAP.csv",
 "docs/reproducibility/V2/METHOD_IMPLEMENTATION_MAP.csv",
 "docs/experiments/08_p20_scale/P20_FINAL_REPORT.md",
 "audit/V2_server_delta/MANIFEST/COVERAGE_MATRIX.csv",
 "audit/V2_server_delta/MANIFEST/MODEL_PACK_INDEX.csv",
 "src/methods/expert_kd/p19_stable",
 "src/methods/expert_kd/p18_diagnostics",
 "src/methods/ma_ba",
 "data/derived_features/ma_ba_update_matched",
 "assets/paired_samples"
]
for path in present:
    if not (W/path).exists():errs.append("missing key project item "+path)
models=readcsv(W/"audit/V2_server_delta/MANIFEST/MODEL_PACK_INDEX.csv")
cov=readcsv(W/"audit/V2_server_delta/MANIFEST/COVERAGE_MATRIX.csv")
if len(cov)!=21:errs.append(f"coverage 21 expected got {len(cov)}")
if len(models)<25:errs.append(f"model pack index too short {len(models)}")
if not all(x["overall_status"]=="MISSING_ON_SERVER" for x in cov[:5]):
    errs.append("historical P0-P4 coverage not represented")
ppt=W/"docs/06_WORK_HANDOFF.md"
if "P20 仍等待正式验收" in ppt.read_text(encoding="utf-8"):
    errs.append("stale P20 pending in current Work handoff")
pre=R/"IMPORT_SUMMARY.json"
summary=json.loads(pre.read_text(encoding="utf-8"))
out={"status":"PASS" if not errs else "FAIL",
"imported_and_verified_entries":len(imports),
"p20_five_point_results_verified":True,"selected_result_rows":len(data),
"paired_images_verified":len(manifest),
"paired_groups_and_models":{"/".join(k):len(v) for k,v in counts.items()},
"coverage_stages":len(cov),"model_index_entries":len(models),
"optional_MA_BA_features":summary["optional_large_feature_arrays"],
"known_historical_gaps":["P0-P4 early run-level provenance incomplete","MA-BA seed20261032 partial follow-up","formal model checkpoint bytes absent"],
"errors":errs}
(R/"FINAL_WORKSPACE_QA.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
sys.exit(0 if not errs else 2)
