# Post-run finalization-only source patch

- Original training/preflight `run_p19.py`: `code/pre_finalize/run_p19.py`, SHA256 `fe386c3cc11b070885811839d08096330e21d792f233e0d2d5e752b4cca9c501`; this matches the preflight source manifest.
- Current report/finalization `run_p19.py` SHA256: `10144beabdc869224b76da2c987689f7d0cc9e9a749e3a363691a12f64270558`.
- Changes: bind the already imported shared Pillow `Image` symbol for post-run image format validation; render literal A and B checkpoint registry paths in the f-string report.
- Applied after both 2,000-update training arms and both one-shot P50 FID calls completed. No training, checkpoint, optimizer, EMA, sampler, FID, or model code changed.
