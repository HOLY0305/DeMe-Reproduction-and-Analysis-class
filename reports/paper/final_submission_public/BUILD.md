# 构建说明

## PDF

使用 XeLaTeX 与 BibTeX。LaTeX 源文件位于 `latex/`，PDF 输出到本目录：

```powershell
cd latex
.\build.ps1
```

该课程模板使用的 `CjC.cls` 及若干模板样式文件未随公开包分发：来源仓库没有提供可确认的统一许可。请从模板来源取得并放入 `latex/` 后再编译。来源说明见本地模板说明及 [上游模板仓库](https://github.com/DaozeTang/CHINESE-JOURNAL-OF-COMPUTERS--Overleaf-Latex-Template)。所需本地模板文件包括 `CjC.cls`、`captionhack.sty`、`cuted.sty`、`flushend.sty`、`gbt7714.sty`、`gbt7714-numerical.bst`、`picins.sty` 和 `stfloats.sty`。

## 同噪声图

复现论文附录中的同噪声样本图需要 Python、Matplotlib、Pillow，以及仓库内的 `assets/paired_samples/` 图像。运行：

```powershell
python figure_sources/redraw_fig_a2_same_noise_samples.py
```

表格坐标图的 SVG/PDF/PNG 输出和绘图 CSV 均在 `figures/coordinate_redraw_v1/`。该目录中的 PDF 是 LaTeX 直接使用的矢量图版本。
