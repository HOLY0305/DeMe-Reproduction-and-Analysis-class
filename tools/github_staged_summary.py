from pathlib import Path
import subprocess
root=Path(r"F:\CLASS\生成式\workspace")
names=subprocess.check_output(["git","ls-files","-z"],cwd=root).decode("utf-8").split("\0")
files=[(p.stat().st_size,p.relative_to(root).as_posix()) for s in names if s and (p:=root/s).is_file()]
files.sort(reverse=True)
print("tracked_files:",len(files))
print("tracked_MiB:",round(sum(n for n,p in files)/1024**2,2))
print("largest_staged_MiB:",round(files[0][0]/1024**2,2))
print("largest:")
for n,p in files[:12]:print(round(n/1024**2,2),p)
