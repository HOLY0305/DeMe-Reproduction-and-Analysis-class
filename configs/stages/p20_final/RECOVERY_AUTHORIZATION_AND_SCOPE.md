# DeMe-P20 s=0.25 FID 技术补全授权与边界

用户于 2026-11-21 明确授权：只对 P20 已有 s=0.25 的 50,000 张图片补算一次 FID，并据此完成五点最终验收。

本补救不重新合并模型、不重新生成样本、不改动原 P20 首次 `FAILED_NO_SCORE` 记录或 P20 部分失败 ZIP。只在该独立最终验收目录中保存补救 invocation、FID 原始结果、审计和报告。

固定目标：

- P20 cell：`scale_s0p25_P50_confirm50000_seed20261024`
- 模型 SHA256：`9aa7796b01fc006e510923cb0d47e54a9b545657041c17ff2a0a4e33c975bd8b`
- FID reference SHA256：`c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`
- 唯一允许的新增动作：调用一次历史 P20/P10 helper 的 FID 函数
- 固定实现：`pytorch-fid==0.3.0`，InceptionV3 pool3/2048D，FID batch size 32，DataLoader `num_workers=2`
- 唯一运行时修复：在创建 DataLoader worker 前设置 `TMPDIR` 与 `tempfile.tempdir` 为 `/dev/shm/p20_tmp`

禁止新增训练、重新采样、其他系数、P100、改动 P10–P19 或启动 P21。若图片/噪声/模型审计失败，不调用 FID。
