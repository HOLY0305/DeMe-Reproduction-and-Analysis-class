# DeMe-P17 验收总索引

协议：`P17_POSTMERGE_FOUR_EXPERT_KD_AB_V1`。状态：A/B 各 2,000 optimizer updates，P50 FID-50K 各一次。

**结论：B 优于相同预算的 A，但没有优于历史 P11 s=0.5 基线。**

- 历史基线：5.408982766500
- A：8.250585481489
- B：8.099118476988
- B−A：-0.151467004501；B−基线：+2.690135710488；A−基线：+2.841602714989
- A/B 输入事件：各 8,000，逐条一致；stream SHA256 `423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743`
- 最终精简 ZIP：`/raid/huanghonglin/workspace/Generative/deliverables/DEME_POSTMERGE_KD_AB_P17_20261118.zip`（SHA256 见同名 `.sha256`）

## 文件导航

- `01_P16_VS_P17_PROTOCOL.md`：历史 P16 Gate 与独立 P17 关系
- `02_ASSET_IDENTITY_AND_PRECHECK.md`：权重身份、严格加载和 Stage 0/1 预检
- `03_P17_METHOD_IMPLEMENTATION.md`：固定方法与实现
- `04_PAIRED_TRAINING_A_B.md`：训练和输入配对
- `05_FID50K_RESULTS.md`：两次评价和噪声 bank
- `06_RESEARCH_CONCLUSION_AND_HANDOFF.md`：有符号比较、科研结论与档案交接

完成 P17 后停止；未启动 P18 或额外实验。
