# -*- coding: utf-8 -*-
"""Read-only preflight to keep credentials and oversized artifacts out of a GitHub upload.
Prints rule names and file paths only; never prints matched secret content.
"""
from pathlib import Path
from collections import Counter
import os,re,json
R=Path(r"F:\CLASS\生成式\workspace")
patterns=[
 ("possible_GitHub_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")),
 ("possible_API_token",re.compile(r"(?i)(?:sk-[A-Za-z0-9_-]{24,}|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16})")),
 ("password_assignment",re.compile(r"(?im)\b(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key)\s*[:=]\s*['\"]?(?!none|null|example|your_|changeme|xxxx|test\b)[a-zA-Z0-9_./:+=-]{9,}")),
 ("private_key_marker",re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
]
sensitive_name=re.compile(r"(?i)(?:^|[/\\])(?:\.env(?:\..*)?|id_rsa.*|id_ed25519.*|.*(?:secret|credentials|token).*\.json|.*\.pem|.*\.p12|.*\.key)$")
exts={".md",".py",".json",".jsonl",".csv",".txt",".yaml",".yml",".toml",".sh",".ps1",".ini",".cfg",".gitignore",".xml",".bib"}
count=Counter()
largest=[]
hits=[]
licenses=[]
for base,dirs,files in os.walk(R):
    dirs[:]=[d for d in dirs if d!=".git"]
    for file in files:
        p=Path(base)/file
        rel=p.relative_to(R).as_posix()
        n=p.stat().st_size
        count["files"]+=1;count["bytes"]+=n
        if n>=50*1024*1024:
            largest.append({"relative_path":rel,"mb":round(n/1024**2,2)})
        if file.upper() in ("LICENSE","LICENSE.MD","LICENSE.TXT","COPYING","NOTICE","NOTICE.TXT"):
            licenses.append(rel)
        if sensitive_name.search(rel):hits.append({"relative_path":rel,"rule":"sensitive_filename"})
        if p.suffix.lower() not in exts and file!=".gitignore":continue
        if n>20*1024*1024:continue
        try:data=p.read_text(encoding="utf-8",errors="replace")
        except OSError:continue
        for rule,pat in patterns:
            if pat.search(data):
                hits.append({"relative_path":rel,"rule":rule})
        count["text_scanned"]+=1
count["risk_hits"]=len(hits)
out={
 "status":"RISK_REVIEW_REQUIRED" if hits else "NO_RECOGNIZED_SECRET_PATTERNS",
 "root":str(R),"files":count["files"],
 "total_mb":round(count["bytes"]/1024**2,2),
 "scanned_text_files":count["text_scanned"],
 "files_over_50MiB":largest,
 "existing_license_documents":licenses,
 "flagged_paths_and_rule_names_only":hits[:100],
 "flagged_count":len(hits),
 "warning":"Pattern scan is best-effort; no matching values are printed."
}
report=R/"audit/GITHUB_PREFLIGHT.json"
report.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
