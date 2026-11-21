# -*- coding: utf-8 -*-
from pathlib import Path
R=Path(r"F:\CLASS\生成式")
W=R/"workspace"
P=R/"ppt_workspcae"
def update(p,selector,new_value):
    lines=p.read_text(encoding="utf-8").splitlines()
    hits=[i for i,x in enumerate(lines) if selector(x)]
    if len(hits)!=1:
        raise RuntimeError(f"Expected one matching line in {p}, got {len(hits)}")
    lines[hits[0]]=new_value
    p.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("updated",p.name,hits[0]+1)

a=W/"docs/04_REPRODUCTION_AND_CODE.md"
update(a,lambda x:x.startswith("6. 训练扩展："),"6. 训练扩展：src/methods 内现有 Pooled、L2-SP、Min-SNR、MA-BA、P17/P18/P19 专家蒸馏与诊断的真实历史运行源码。实际命令、版本和结果映射见 docs/reproducibility/V2/REPRO_RUNBOOK.md，完整模型权重尚未下载。")
a=W/"docs/06_WORK_HANDOFF.md"
update(a,lambda x:x.startswith("6. ") and "P20" in x,"6. docs/05_MISSING_ASSETS.md：最新缺口仅包括 P0–P4 运行记录不完整、MA-BA seed20261032 部分跟进及大模型/完整数据未下载；P20 已验收。")
update(a,lambda x:x.startswith("- 生成样例图与配对可视化"),"- 正式配对生成图已在 assets/paired_samples 内，PPT 镜像在 F:\\CLASS\\生成式\\ppt_workspcae\\11_正式配对生成样例；须根据 samples_manifest.csv 证明同初始噪声。")
update(a,lambda x:x.startswith("- 报告主结果："),"- 报告主结果：Google non-EMA Full Equal、VainF EMA Equal、s=0.5 及完整 P20 五点曲线（最小 FID 5.408983），不混用 P100 legacy 与 corrected。")
update(a,lambda x:x.startswith("仅当 "), "课程论文与 PPT 可以使用现有正式资料；若要提交 GitHub，须检查源码许可证、配置与真实运行命令以及隐私/路径信息。后续模型权重按实际推理需求另行下载，不应自动追加新实验。")
a=P/"PPT_逐页素材索引.md"
update(a,lambda x:x.startswith("| **待插入：样例**"),"| **正式配对样例** | 同一初始噪声下基线与训练改进差异如何？ | P11 DeMe s=.5 vs P15 Min-SNR-5 s=.5 各16张，共32张 | 11_正式配对生成样例/training_modification/ |")
update(a,lambda x:x.startswith("| **待更新：P20**"),"| **P20 五点消融** | 合并强度与 FID 变化趋势？ | s=0/.25/.5/.75/1 分别为 7.0928/5.7757/5.4090/5.6760/6.6731 | 09_预制图表/P20_five_point_fid_scale.png |")
print("DONE")
