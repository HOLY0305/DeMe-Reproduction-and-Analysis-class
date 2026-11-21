# -*- coding: utf-8 -*-
from pathlib import Path
import hashlib, zipfile, json
r=Path(r"F:\CLASS\生成式\workspace")
items=[
 ("tasks/LUNA_SERVER_SUPPLEMENT_TASKBOOK.md","LUNA_SERVER_SUPPLEMENT_TASKBOOK.md"),
 ("tasks/README_UPLOAD_LUNA.md","README_UPLOAD_LUNA.md"),
 ("docs/05_MISSING_ASSETS.md","LOCAL_MISSING_ASSETS.md"),
 ("audit/PROJECT_MANIFEST.json","LOCAL_PROJECT_MANIFEST.json")
]
out=r/"tasks/DEME_WORKSPACE_LUNA_SUPPLEMENT_TASKBOOK_20261120.zip"
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for rel, name in items:
        p=r/rel
        if not p.is_file(): raise FileNotFoundError(p)
        z.write(p,arcname=name)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    print("zip files:",z.namelist())
sha=hashlib.sha256(out.read_bytes()).hexdigest()
(out.parent/(out.name+".sha256")).write_text(sha+"  "+out.name+"\n",encoding="ascii")
print("ZIP",out,"\nBYTES",out.stat().st_size,"\nSHA256",sha)
