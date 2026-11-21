# -*- coding: utf-8 -*-
from pathlib import Path
import csv, json, datetime

R=Path(r"F:\CLASS\生成式")
W=R/"workspace"
P=R/"ppt_workspcae"
assert (W/"audit/V2_integration/IMPORT_SUMMARY.json").is_file()
assert (W/"docs/experiments/08_p20_scale/P20_FINAL_REPORT.md").is_file()
assert (P/"11_正式配对生成样例/samples_manifest.csv").is_file()

def write(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(s.strip()+"\n",encoding="utf-8")

data=W/"data/summary/selected_results.csv"
with data.open(encoding="utf-8-sig",newline="") as f:
    rows=list(csv.DictReader(f))
cols=list(rows[0])
new=[
 ["VainF_EMA","P50_leading","Full_DeMe_scale025","0.25","5.775697082257238","P20","verified_P20_final","P20_FINAL_ACCEPTANCE_20261121/data/p20_fid_scale_curve.csv"],
 ["VainF_EMA","P50_leading","Full_DeMe_scale075","0.75","5.6759614238695235","P20","verified_P20_final","P20_FINAL_ACCEPTANCE_20261121/data/p20_fid_scale_curve.csv"]]
for x in new:
    rec=dict(zip(cols,x))
    same=[y for y in rows if (y["base_id"],y["protocol"],y["method"])==(rec["base_id"],rec["protocol"],rec["method"])]
    if not same:rows.append(rec)
    elif len(same)!=1 or abs(float(same[0]["fid_50k"])-float(rec["fid_50k"]))>1e-10:raise ValueError("conflicting FID")
with data.open("w",encoding="utf-8-sig",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader();wr.writerows(rows)
(P/"06_原始与可编辑数据/讲解用_精选结果总表.csv").write_bytes(data.read_bytes())

write(W/"README.md",r"""
# DeMe 正式科研工程工作区（P0–P20）

最后整合日期：2026-11-21。源目录 F:\CLASS\生成式\验收 只读保留。课堂 PPT 素材位于 F:\CLASS\生成式\ppt_workspcae。

## 阅读顺序
1. docs/01_research_narrative/叙事逻辑_用户修订原稿.md：用户原稿，未更改。
2. docs/02_EVIDENCE_CHAIN.md：研究问题与证据链。
3. docs/03_EXPERIMENT_INDEX.md：真实 P0–P20 实验索引。
4. docs/08_FINAL_RESEARCH_STATUS.md：全项目当前结论及缺口。
5. docs/reproducibility/V2/REPRO_RUNBOOK.md：服务器真实运行代码与命令来源。
6. data/summary/selected_results.csv：含 P20 两个新系数的可编辑结果汇总。
7. audit/V2_integration/IMPORT_FILE_REGISTRY.csv：所有新拷贝的实际源路径、目标路径和 SHA256。

## 工程目录
- vendor：官方固定源码和本地 patched 版本。
- src/train、src/model、src/merge、src/evaluation：DeMe 核心训练、结构、合并及采样实现。
- src/historical：Google Full DeMe 与早期实际运行代码。
- src/methods：MA-BA、Pooled、L2-SP、Min-SNR、P17/P18/P19 专家蒸馏/诊断。
- configs/stages：按实验归档的实际配置。
- data/stages：各阶段原始 JSON/CSV；data/derived_features/ma_ba_update_matched 为三份可选大型 Inception 派生特征。
- evidence/stage_logs：训练/评估日志及失败记录。
- assets/paired_samples：112 张经 SHA256 核对的固定初始噪声生成图片。
- docs/experiments：各研究问题的详细报告，其中 08_p20_scale 是五点消融。
- docs/reproducibility/V2：运行手册、方法与源码映射、缺失及限制。
- provenance/P14_master_snapshot：原始 P14 归档。
- audit/V2_server_delta 和 audit/V2_integration：服务器覆盖审计和本地导入记录。
- reports：后续论文/PPT/图片输出位置。

## 核心事实
VainF EMA 四专家 P50，s=0/.25/.5/.75/1 五点 FID：
7.092783 / 5.775697 / 5.408983 / 5.675961 / 6.673130。预设网格最低 s=.5，并非连续全局最优。
本项目实际训练型扩展包含 MA-BA、L2-SP、Min-SNR 和合并后 Expert KD；另有 Pooled 与 Adapter-only 对照。相关负结果保持原样。

## 限制
P0–P4 原始逐步运行证据不完整；MA-BA seed20261032 只是部分跟进。完整训练权重、50K 图片全集和 CIFAR-10 全量训练数据未在此目录，模型路径与哈希在 audit/V2_server_delta/MANIFEST/MODEL_PACK_INDEX.csv。完整离线 GPU 复算须另备模型、环境和数据。
""")

write(W/"docs/05_MISSING_ASSETS.md",r"""
# 2026-11-21 剩余资产缺口

P18/P19 真实源码及原始数据、MA-BA 主实验调度源码、P20 五点完整结果和图、正式配对生成样例均已通过 V2 归档，不再是缺失项。

仍存在三个明确限制：
1. P0–P4 原始运行命令、配置、原始结果记录不完整；仅有后续总结和部分历史材料。
2. MA-BA seed20261032 为部分 follow-up，不得冒充完整四臂复现实验；主 seed20261031 四臂有正式结果。
3. 本地没有完整正式 checkpoint、全量 50K PNG 与 CIFAR-10 全数据。需要在 Windows 重新生成图像或完整复跑时另行准备。

详情：audit/V2_server_delta/MANIFEST/COVERAGE_MATRIX.csv、MANIFEST/MISSING_ASSETS.md 和 docs/reproducibility/V2/KNOWN_MISSING_AND_LIMITS.md。
""")

write(W/"docs/08_FINAL_RESEARCH_STATUS.md",r"""
# DeMe P0–P20 最终研究状态

## 正式 P50 FID 结果
Google non-EMA Raw = 13.363528，Full DeMe Equal = 9.640909。
VainF EMA Raw = 7.092783475，Equal = 6.673130406。

同一 VainF EMA P10 四专家，P50 leading DDIM 50K：

| s | 每专家任务向量权重 | FID-50K |
|---:|---:|---:|
| 0 | 0 | 7.092783475037436 |
| 0.25 | 0.0625 | 5.775697082257238 |
| 0.5 | 0.125 | 5.408982766483007 |
| 0.75 | 0.1875 | 5.6759614238695235 |
| 1 | 0.25 | 6.673130405677625 |

五点最低 s=.5，不能外推到全局最优。corrected P100 的 s=.5 FID 4.488657 和 Equal 5.444441 是历史独立采样协议，不是 P20 新评估。

L2-SP s=.5 FID 5.840133，Min-SNR-5 s=.5 FID 5.496311；P17 Raw A=8.250585/B=8.099118；P19 stable EMA A=6.952120/B=6.999024。均未在当前设置下超过 DeMe s=.5。MA-BA 主 seed20261031 四臂完成，seed20261032 仅部分跟进。

## 科研叙事
初始复现数值差距 → 基座身份和采样协议 → 非均匀合并与整体尺度混杂 → 固定四专家五点缩放消融 → 训练型扩展与方法边界。按研究问题重组并不表示实际时间顺序完全如此。

## 资产定位
真实程序：src/train、src/historical、src/methods、src/merge。
配置/结果：configs/stages、data/stages、data/summary。
可复现说明：docs/reproducibility/V2/REPRO_RUNBOOK.md。
P20 原始报告：docs/experiments/08_p20_scale/P20_FINAL_REPORT.md。
相同输入 112 张图：assets/paired_samples；PPT 镜像在 ppt_workspcae/11_正式配对生成样例。
模型索引：audit/V2_server_delta/MANIFEST/MODEL_PACK_INDEX.csv。

## 工程界限
P0–P4 原始执行记录不完整，MA-BA seed20261032 未完成；正式权重和 50K PNG 全量未下载。本地材料适合课程 PPT/论文与历史代码审计，不宣称完全独立离线复算就绪。
""")

def replace_line(p,starts,newline):
    s=p.read_text(encoding="utf-8")
    ls=s.splitlines()
    n=0
    for i,line in enumerate(ls):
        if line.startswith(starts):ls[i]=newline;n+=1
    if n:p.write_text("\n".join(ls)+"\n",encoding="utf-8")
    else:print("NOTE no matching row",p.name,starts)

replace_line(W/"docs/03_EXPERIMENT_INDEX.md","| P20 |",
 "| P20 | VainF EMA 同四专家 s=0/.25/.5/.75/1 | 已完成：FID 7.0928 / 5.7757 / 5.4090 / 5.6760 / 6.6731；无新训练 | docs/experiments/08_p20_scale/ |")
replace_line(W/"docs/02_EVIDENCE_CHAIN.md","| P20 |",
 "| P20 | 五点固定专家 scale 曲线，s=.5 最低 FID 5.4090 | docs/experiments/08_p20_scale/P20_FINAL_REPORT.md、data/stages/p20_final/data/p20_fid_scale_curve.csv | 限预设网格与单 seed P50 |")
for doc in (W/"docs/04_REPRODUCTION_AND_CODE.md",W/"docs/06_WORK_HANDOFF.md"):
    s=doc.read_text(encoding="utf-8")
    s+="\n\n## 2026-11-21 V2 增量说明\nMA-BA、P18、P19 真实源码与实验结果、P20 五点结果已补齐到 workspace，112 张正式同噪声样例位于 assets/paired_samples。P0–P4 部分历史记录、MA-BA seed20261032 以及完整权重仍保留缺口。以 docs/08_FINAL_RESEARCH_STATUS.md 为最新状态。\n"
    doc.write_text(s,encoding="utf-8")

write(P/"README_从这里开始.md",r"""
# DeMe 课堂 PPT 素材目录（P20 与配对图已补齐）

完整研究工程目录在 F:\CLASS\生成式\workspace；本目录只保存制作幻灯片必需的来源、数据与图。

阅读 PPT_逐页素材索引.md，依次浏览 01原论文、02叙事、03复现与基座、04合并尺度、05算法扩展、06原始结果、08核心源码、09预制图表。

P20 已完成：06_原始与可编辑数据/P20 含五点正式 CSV/JSON；04_合并尺度/P20 有最终报告；09_预制图表/P20_five_point_fid_scale.png 是实际五点 FID 曲线。

11_正式配对生成样例 包含 112 张图片和源哈希登记：
- training_modification：P11 s=.5 与 P15 Min-SNR-5 s=.5，各16张。
- merge_scale：EMA Raw、P10 Equal、P11 s=.5、P20 s=.25/.75，各16张。
所有组使用匹配的 P50 初始噪声。07_现有图片_非配对对照 仅是早期示意图，不能冒充正式同输入对照。

注意：P50、P100 corrected、P100 legacy 必须分别标注；P20 s=.5 只是五点网格最佳，不能声称全局最优。课程要求训练型改进，参数合并缩放只是后处理消融。
""")
old=P/"待补资料_P20和生成样例.md"
old_dest=P/"10_来源索引与缺口/历史待补说明_20261120.md"
if old.is_file() and not old_dest.exists():old.replace(old_dest)
write(P/"已补齐资料_P20和配对样例.md",r"""
# 已补齐：P20 五点消融与正式同输入样例

P20 P50 FID（s=0/.25/.5/.75/1）：
7.092783475037436 / 5.775697082257238 / 5.408982766483007 / 5.6759614238695235 / 6.673130405677625。

原始数据：06_原始与可编辑数据/P20。
真实曲线：09_预制图表/P20_five_point_fid_scale.png。
配对 PNG：11_正式配对生成样例（训练修改32张，合并尺度80张）。
样例来源/模型 SHA/noise hash：11_正式配对生成样例/samples_manifest.csv。

V2 源资料核验 3125/3125 同噪声批次，使用 sample index 0–15。完整 checkpoint 和 50K PNG 全量未下载，不影响 PPT 使用已经存在的 112 张图片。
""")
page=P/"PPT_逐页素材索引.md"
s=page.read_text(encoding="utf-8")
s=s.replace("**目前缺失；必须从服务器真实生成结果补齐**","11_正式配对生成样例/training_modification/")
s=s.replace("**P20 未验收，不可预设结果**","P20 五点正式曲线：09_预制图表/P20_five_point_fid_scale.png")
page.write_text(s,encoding="utf-8")
state={"status":"DOCS_REFRESHED","time_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"result_summary_rows":len(rows),"p20_completed":True,"paired_images":112}
(W/"audit/V2_integration/DOCUMENTATION_UPDATE.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(state,ensure_ascii=False,indent=2))
