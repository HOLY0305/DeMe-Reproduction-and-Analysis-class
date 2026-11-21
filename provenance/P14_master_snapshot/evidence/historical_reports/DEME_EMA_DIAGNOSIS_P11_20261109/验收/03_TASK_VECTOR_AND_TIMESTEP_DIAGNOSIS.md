# Task Vector 与 timestep 误差诊断

## Task Vector 检查

Task Vector 严格按同一基座计算 `tau_i = theta_i - theta_base`。EMA 与 non-EMA 均复用各自四个完整 20K Checkpoint；参数 key、shape、dtype 一致。EMA scale=0/0.5/0.75/1 的合并权重及 checkpoint hashes 见 `../runs/merge_models/merge_registry.json`。本分析在 CPU 上完成。

### 全局位移幅度

| 基座 | B0 | B1 | B2 | B3 | 平均 Task Vector 相对 base 范数 |
|---|---:|---:|---:|---:|---:|
| VainF EMA | 7.48% | 7.20% | 7.07% | 7.11% | 5.10% |
| Google non-EMA | 7.55% | 7.22% | 7.06% | 7.09% | 5.22% |

EMA 四支 Task Vector L2 范数为 `[70.64, 68.00, 66.84, 67.20]`，基座 L2 范数为 944.84；non-EMA 对应为 `[71.98,68.80,67.26,67.56]`，基座范数为 952.87。EMA 专家更新幅度没有显示出比 non-EMA 大的整体位移。

### 分层相对位移

下表为各分支 `||tau_i|| / ||theta_base||`，Projection adapter 按插入位置计入 Down/Mid/Up：adapter 0–3 属于 Down，4 属于 Mid，5–8 属于 Up。

| Base / module group | B0 | B1 | B2 | B3 | `||mean(tau)|| / ||base||` |
|---|---:|---:|---:|---:|---:|
| EMA Down | 7.59% | 7.48% | 7.64% | 7.71% | 5.21% |
| EMA Mid | 8.12% | 8.23% | 8.01% | 8.06% | 5.29% |
| EMA Up | 7.33% | 6.92% | 6.71% | 6.73% | 5.02% |
| EMA Other | 16.46% | 16.88% | 15.47% | 15.45% | 10.35% |
| non-EMA Down | 7.69% | 7.54% | 7.64% | 7.70% | 5.38% |
| non-EMA Mid | 8.09% | 8.15% | 7.88% | 7.91% | 5.32% |
| non-EMA Up | 7.41% | 6.95% | 6.70% | 6.73% | 5.14% |
| non-EMA Other | 16.83% | 17.05% | 15.91% | 15.97% | 11.83% |

“Other” contains time embedding and input/output stem tensors; its base norm is much smaller, so its relative ratio should not be read as dominating the total network change.

### Pairwise Task Vector cosine

| Pair | EMA | non-EMA |
|---|---:|---:|
| B0–B1 | 0.238 | 0.266 |
| B0–B2 | 0.240 | 0.265 |
| B0–B3 | 0.239 | 0.261 |
| B1–B2 | 0.342 | 0.375 |
| B1–B3 | 0.336 | 0.368 |
| B2–B3 | 0.616 | 0.659 |

按参数层组的 pairwise cosine：

| Pair | EMA Down | EMA Mid | EMA Up | non-EMA Down | non-EMA Mid | non-EMA Up |
|---|---:|---:|---:|---:|---:|---:|
| B0–B1 | 0.197 | 0.167 | 0.267 | 0.234 | 0.185 | 0.292 |
| B0–B2 | 0.223 | 0.188 | 0.256 | 0.255 | 0.201 | 0.280 |
| B0–B3 | 0.222 | 0.188 | 0.256 | 0.248 | 0.197 | 0.277 |
| B1–B2 | 0.272 | 0.193 | 0.400 | 0.314 | 0.215 | 0.430 |
| B1–B3 | 0.268 | 0.189 | 0.394 | 0.308 | 0.212 | 0.423 |
| B2–B3 | 0.560 | 0.481 | 0.668 | 0.610 | 0.525 | 0.706 |

All global pairwise cosines are positive and of similar magnitude across the two bases. This does not show a gross EMA-specific direction conflict. Cosine measures the angle between final cumulative parameter displacements; it is not an instantaneous gradient-conflict measurement and does not establish that a given pair improves or harms FID.

## Held-out timestep noise-prediction MSE

Evaluation used 512 unique images from the CIFAR-10 test split, 128 per interval, with shared image, timestep and noise tensors across all models. Each model saw the same fixed noised inputs. The detailed per-band means, standard deviations, standard errors, image hashes, timestep/noise bank hash, checkpoint paths and hashes are in [`../runs/heldout_noise_prediction_mse.json`](../runs/heldout_noise_prediction_mse.json). The command completed on the authorized V100 in roughly 14 seconds as measured by the command session; no model weights changed.

Mean noise-prediction MSE (lower is better):

| Model | `[0,250)` | `[250,500)` | `[500,750)` | `[750,1000)` |
|---|---:|---:|---:|---:|
| EMA Raw | 0.104445 | 0.017509 | 0.003090 | 0.000214 |
| EMA Branch 0 | 0.104488 | 0.017470 | 0.003096 | 0.000211 |
| EMA Branch 1 | 0.104458 | 0.017434 | 0.003095 | 0.000210 |
| EMA Branch 2 | 0.104406 | 0.017396 | 0.003094 | 0.000211 |
| EMA Branch 3 | 0.104467 | 0.017426 | 0.003100 | 0.000210 |
| EMA Equal | 0.104377 | 0.017470 | 0.003091 | 0.000212 |
| EMA scale 0.5 | 0.104385 | 0.017504 | 0.003095 | 0.000219 |
| non-EMA Raw | 0.105379 | 0.017579 | 0.003115 | 0.000251 |
| non-EMA Equal | 0.104572 | 0.017444 | 0.003097 | 0.000223 |

The branch trained for a bin does not consistently achieve the best MSE in that bin: B0 is marginally worse than Raw in its own interval, B1 and B3 are slightly lower, and B2 is nearly unchanged. All EMA expert/merge values are close to Raw; in particular, the 50K FID gain of EMA scale `.5` does not correspond to a clear global reduction in this local MSE diagnostic. The per-model standard errors are in the JSON; the observed mean differences are small relative to those per-model SEs. Per-example paired MSE deltas were not retained, so no paired interval is claimed.

This provides no strong evidence of sharp timestep specialization or a large local-denoising penalty from averaging. It cannot rule out subtler functional interactions or explain FID: pixel-noise MSE and the distributional metric evaluate different properties. The non-EMA rows are contextual reference only.

During preparation, checkpoint inspection showed that full-finetuning `.bin` files contain `OrderedDict` state dicts, not serialized model objects. The loader was repaired to instantiate each pinned CIFAR U-Net, insert the nine projections for DeMe weights, and strictly load the checkpoint. CPU strict-load checks succeeded for EMA Raw (328 tensors), non-EMA Raw (328), EMA Branch 0, EMA Equal, EMA scale `.5`, and non-EMA Equal (337 tensors each for DeMe models). The actual GPU calculation used those strictly loaded models.

Raw values, per-example standard errors, exact test-image hashes, timestep samples and model hashes will be in `../runs/heldout_noise_prediction_mse.json`.

