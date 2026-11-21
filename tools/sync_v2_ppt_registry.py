# -*- coding: utf-8 -*-
from pathlib import Path
import csv,json,hashlib,shutil,datetime
ROOT=Path(r"F:\CLASS\生成式")
W=ROOT/"workspace"
P=ROOT/"ppt_workspcae"
REG=P/"10_来源索引与缺口/素材来源清单.csv"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(1048576),b""):h.update(x)
    return h.hexdigest()
with REG.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
fields=list(rows[0])
changes=[]
allowed={
 "docs/02_EVIDENCE_CHAIN.md",
 "docs/03_EXPERIMENT_INDEX.md",
 "data/summary/selected_results.csv",
}
for e in rows:
    source=Path(e["source"])
    if not source.is_relative_to(W):continue
    rel=source.relative_to(W).as_posix()
    if rel not in allowed:continue
    target=P/e["dest"]
    old=e["sha256"];new=sha(source)
    if new!=old or sha(target)!=new:
        shutil.copy2(source,target)
    if sha(target)!=new:raise RuntimeError("copy mismatch: "+str(target))
    changes.append({"source":str(source),"dest":str(target),"prior_sha256":old,
                    "current_sha256":new,"bytes":source.stat().st_size})
    e["sha256"]=new
    e["bytes"]=str(source.stat().st_size)
    e["status"]="updated_after_P20_V2"
assert len(changes)==3,len(changes)
with REG.open("w",encoding="utf-8-sig",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
with (P/"10_来源索引与缺口/V2派生文件更新记录.csv").open("w",encoding="utf-8-sig",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=list(changes[0]));wr.writeheader();wr.writerows(changes)
summary=P/"10_来源索引与缺口/整理汇总.json"
state=json.loads(summary.read_text(encoding="utf-8"))
state["course_critical_gap"]=None
state["P20"]="COMPLETE_20261121"
state["paired_assets"]="112 SHA256-verified formal P50 generation PNG"
state["V2_update_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
summary.write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
# The original workspace check tool had a static gap list, refresh it without changing its actual SHA checks.
check=W/"tools/check_integrity.py"
txt=check.read_text(encoding="utf-8")
begin=txt.index('    "known_open_gaps":[')
end=txt.index('],',begin)+2
txt=txt[:begin]+'''    "known_open_gaps":["P0-P4 early run-level evidence incomplete",
                           "MA-BA seed20261032 partial follow-up",
                           "formal large checkpoints and full 50K PNG absent"],'''+txt[end:]
check.write_text(txt,encoding="utf-8")
print(json.dumps({"status":"DERIVED_REGISTRY_SYNCED","files":len(changes),"PPT_p20":state["P20"]},ensure_ascii=False))
