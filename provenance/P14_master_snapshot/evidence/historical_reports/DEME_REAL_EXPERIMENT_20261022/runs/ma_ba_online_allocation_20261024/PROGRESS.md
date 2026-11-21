# Online allocation experiment progress

## Scope

Investigate whether local-loss or merge-aware branch utility can guide training allocation across training seeds. Planned arms remain Equal, fixed B0-to-B2 skew, local-loss allocation, and merge-aware allocation; the exact compute-matching rule will be frozen from measured per-branch and proxy costs before arm-specific continuations begin. No quality claim is made from the pilot prefix.

## Run state

- Authorized device: `GPU-a413347d-e341-ea31-7b08-2edac0221c5b` (V100-SXM2-32GB).
- Training seed: `20261031`.
- Common prefix target: 12K optimizer updates per branch; source/configuration copied from the completed formal baseline, with a minimal optional `--seed` entry added to its runtime training script. The frozen patched source was not changed.
- Branch 0 first start exited before training because the newly added seed log used Accelerate's logger before `Accelerator()` initialization. Moved that log call after initialization; no optimizer updates or CUDA allocation occurred in that attempt.
- Retry is training in `branch_00/train_attempt_02.log`; reached at least step 78 at 18:06 HKT. Checkpoints are configured every 1K updates.
- `continue_common_seed_20261031.sh` waits for branch 0's 12K checkpoint, then runs branches 1–3 sequentially, checking free memory on the authorized UUID before each run. It does not terminate other processes or select another GPU.
- `pmon_process.csv` records per-process GPU SM utilization for branch 0; the ordinary run log and `/usr/bin/time` records are retained.

## Resource note

The authorized V100 had 4,955 MiB free before launch, matching the measured start condition of the successful formal run; the current run uses about 4.9 GiB and leaves about 19 MiB free. Other users' processes remain untouched. If the common prefix is interrupted, resume from its latest `checkpoint-*` state rather than restart.

## Evidence motivating the online comparison

- Existing equal vs. skew 50K FIDs differ by only `-0.051099` (Skew − Equal) on one training trajectory.
- Two held-out local-loss probes selected opposite receiver/donor directions; local utility is not yet a reliable allocation signal.
- Existing two-bank merge-aware finite differences ranked B2 highest in both banks, but this was one training trajectory and FID-4K remains a proxy.
- The global merged epsilon-loss proxy moved slightly against the observed FID direction for the B2 skew, with its paired interval crossing zero. This supports testing merge-aware utility directly rather than assuming local loss predicts FID.

## Planned comparison protocol

Use three paired training seeds. Train each seed's four branches to a shared 12K prefix so the 8K/10K/12K checkpoints support the two utility estimates. Compare Equal, the fixed 20/25/30/25 update-share skew derived from `(8K,10K,12K,10K)`, local-loss allocation, and merge-aware allocation. For merge-aware scoring, use two independent 2,048-image banks per candidate (4,096 total per candidate); final 50K latent banks are independent. Measure per-process SM-active time and wall time; utility-evaluation GPU time is charged to that policy when matching total compute. Exact post-prefix budgets will be set from measured costs before any arm continuation. Report both GPU time and effective optimizer updates because those will differ under compute matching.

Allocation rule to freeze before continuation: estimate each branch's positive gain per GPU-active second from its 8K→10K and 10K→12K checkpoints. The local arm uses the held-out DeMe objective; the merge-aware arm uses the average two-bank FID finite difference around the 10K equal anchor. Convert positive utilities to normalized training-time shares; if no utility is positive, local probes disagree on the highest or lowest branch, or merge-proxy banks disagree on the highest-utility branch, fall back to Equal. Set each seed's post-prefix compute budget to measured `max(T_merge_proxy + T_8K_training, T_local_probe + T_8K_training)`; here `T_8K_training` is +2K updates per branch (8K total). Equal and fixed-skew spend the full budget training, while each adaptive arm charges its own signal-evaluation GPU time against that same budget. Report optimizer updates and process-attributed SM-active seconds separately. This directly tests whether signal quality can repay its evaluation cost.

Each local-loss signal will use two independent timestep/noise banks over the same 10,000 CIFAR-10 test images, matching the earlier sensitivity check; each merge proxy will use two independent 2,048-sample banks. Seed mappings and the decision rules are pre-recorded in `plan.json` before any new utility score or final FID is observed.

## Live checkpoint

At 18:15 HKT on 2026-10-24, branch 0 had completed 2,000 optimizer updates and continued at step 2,164; the checkpoint-2,000 EMA adapter file was written. All 9 adapter tensors changed on the first successful update. The highest recorded process allocation so far is 4,792 MiB; sampled per-process SM utilization is roughly 54–70%. These are intermediate training observations, not quality results.

At 18:18 HKT, the same branch had advanced to step 2,771/12,000; the last recorded process allocation was 4,770 MiB and the authorized GPU showed 51% utilization. The branch-00 checkpoint-2,000 remains the latest durable recovery point.

Branch 0's measured 8K→10K and 10K→12K intervals are 590s/589s wall time and 317.04s/316.70s process-attributed SM-active time, respectively (pmon sampled at 1s). A first offline log-analysis command used system Python without NumPy; rerunning under the established project venv succeeded and did not touch the training job.

At the next status check, seed 20261031 Branch 1 had reached step 7,374/12,000 and saved checkpoint-7,000. Process memory was 4,774 MiB; the authorized card retained about 183 MiB free. The branch sequence and per-process pmon capture remain active.

## Online allocation continuation (2026-10-24)

At the latest live check, seed 20261031 Branch 1 had reached 9,940/12,000; its trainer and the common-prefix sequence remained active. The authorized V100 had 183 MiB free while the trainer was using the card, so no competing GPU job was started. A seed-specific continuation script now waits for the preregistered utility results, then resumes the four compute-matched allocation arms from copies of each branch's 12K common-prefix checkpoint; its watcher (PID 34613, recorded under `common_seed_20261031/arms/watcher.pid`) is waiting for that allocation decision. A second watcher (PID 34618) will evaluate the completed arms. Initial detached launch attempts did not persist in this execution environment, so both watchers were relaunched in persistent command sessions. GPU utilization sampling now records timestamps as samples arrive and follows each evaluation process to completion, avoiding both fixed-length truncation and post-hoc timestamps.

Branch 1 subsequently completed all 12,000 updates with exit status 0 at 20:01:43 HKT. Measured wall time was 3,433 s; the process-attributed pmon samples integrated to 1,911.5 SM-active seconds, and periodic process-memory samples peaked at 4,936 MiB. The sequence started Branch 2 (timestep range 500–750) on the same authorized V100 after observing 4,955 MiB free. These timings are measured for this run and do not replace the per-checkpoint interval estimates used by the pre-registered allocator.

At the latest check (20:25 HKT), Branch 2 had reached 4,853/12,000 updates and continued normally. While it ran, the authorized GPU showed 185 MiB free; no additional GPU process was started. The branch's allocation decision and downstream evaluation remain queued behind completion of the common prefix and the two utility measurements.

At 20:27 HKT, Branch 2 had advanced to 5,189/12,000 with loss and KD-loss metrics continuing to be logged. Its trainer, the common-prefix sequencer, probe queue, and both downstream watchers remained active; Branch 3 and all probes were still queued.

At the following check, Branch 2 reached 5,474/12,000 and its 5K EMA checkpoint was present (145,081,551 bytes). No traceback, runtime error, or CUDA OOM was found in the training log; the authorized GPU had 181 MiB free while training remained active.

Branch 2 later advanced to 5,730/12,000 with the trainer still active and no sequence error. The signal and allocation/evaluation queues remain in their intended wait states.

At the next recorded milestone, Branch 2 reached 6,288/12,000 and its 6K EMA checkpoint was present. The authorized card retained about 179 MiB free while the run continued; no downstream job was launched early.

The latest status check put Branch 2 at 6,549/12,000; loss and KD-loss records continued, the trainer was active, and the authorized GPU had 183 MiB free. Probe and evaluation jobs remain queued behind this common-prefix sequence.

Branch 2 subsequently passed 7,000 updates and reached 7,062/12,000. Training remained active on the authorized GPU, with the common-prefix and downstream queue processes still alive.

At the next checkpoint check, Branch 2 was at 7,346/12,000 and checkpoint-7,000 existed. No error or OOM was reported; the seed-20261031 pipeline remained queued for Branch 3, probes, allocation, four-arm continuation, and final FID.

Branch 2 then passed 8,000 updates; checkpoint-8,000 was verified on disk (145,081,551 bytes). At the status check it had reached 8,058/12,000 and remained active without a reported error.

The following check found Branch 2 at 8,321/12,000. The 8K checkpoint remained available, and the training and queued next-stage processes remained alive.

Branch 2 subsequently passed 9K and reached 9,037/12,000. The common-prefix sequencer remains responsible for starting Branch 3 after the 12K checkpoint is saved.

Branch 2 then passed 10K; checkpoint-10,000 was verified, and the latest step metric was 10,041/12,000. Training remained active with no reported failure.

Branch 2 completed all 12,000 updates with exit status 0 at 21:00:56 HKT. Its measured wall time was 3,553 s, process-attributed pmon integration was 1,906.25 SM-active seconds, and sampled process memory peaked at 4,936 MiB. The sequencer then started Branch 3 (750–1000) after observing 4,955 MiB free.

Branch 3 is active and its initial log check showed 158/12,000 updates. The active process is on the authorized UUID; the remaining common-prefix and probe/evaluation queues are still alive.

Branch 3 later reached 1,211/12,000, and checkpoint-1,000 was verified on disk (145,081,551 bytes). Training logs remained error-free at this check.

Branch 3 completed all 12,000 updates with exit status 0 at 22:00:09 HKT. Measured wall time was 3,553 s, pmon integration was 1,909.07 SM-active seconds, and periodic process-memory samples peaked at 4,936 MiB. The common-prefix sequence is complete for all four branches.

## Probe queue recovery (2026-10-25)

The first signal-queue shell session exited with a Bash syntax error at the memory-monitor block after the script was edited while that shell was waiting on the common prefix. No `evaluation/local_loss_*`, merge utility, or allocation result existed, so no probe work had started and nothing was repeated. The current script now parses cleanly. I restarted it in a persistent command session; at 11:26 HKT it passed the authorized-GPU memory check (4,955 MiB free) and launched `heldout_checkpoint_loss.py` for noise seed 20261301. The first local-loss probe is now the active GPU job; the merge-aware probe and allocation decision remain queued.

Local-loss probe A completed on all four branches. Its per-example NPZ and `result.json` are saved under `evaluation/local_loss_20261301/`. The single-probe point ranking was B3 > B1 > B2 > B0; paired receiver-minus-donor utility was `2.6852e-8/s`, 95% interval `[1.2050e-8,4.1655e-8]`. This is an intermediate signal only: the pre-registered allocator still requires probe B to agree on both extremes before using a non-equal allocation.

Local-loss probe B also completed and is saved under `evaluation/local_loss_20261302/`. Its ranking was B2 > B3 > B1 > B0, with receiver-minus-donor utility `2.4126e-8/s` and interval `[9.4757e-9,3.8777e-8]`. Both banks selected B0 as the lowest-utility donor, but disagreed on the highest-utility receiver (B3 vs B2), so the pre-registered local-loss decision is Equal fallback. The fixed merge-aware utility probe then started at 11:48 HKT after the authorized V100 was observed with 4,955 MiB free; it evaluates nine merge candidates in two independent 2,048-sample banks.

The merge-aware job is active. It wrote the locked calibration plan and a `status: running` result record, merged the equal-10K anchor, and began its first 2,048-image calibration bank (seed 20261351). The evaluator PID is 313532; process-attributed pmon samples are being recorded. Once both utility signals finish, the planner will materialize `allocation.json`; the local-loss arm will use Equal shares because its two probes disagree on the top branch, with signal time still charged to that arm's compute budget.

## Targeted related-work check

While Branch 3 runs, a primary-source scan surfaced three close neighbors: [Adaptive Non-uniform Timestep Sampling](https://arxiv.org/abs/2411.09998) allocates timestep samples based on observed update effects on the objective; [Adaptive Training Meets Progressive Scaling / TDC](https://arxiv.org/abs/2312.13307) groups timestep experts and uses proxy-based pruning to reduce training cost; [DOGE / Adaptive Projective Gradient Descent](https://arxiv.org/abs/2501.01230) adapts model-merging coefficients. They make generic timestep prioritization or adaptive merge weights alone a weak novelty claim. The narrower potential delta under test is allocating optimizer updates across DeMe's timestep-specific branches using marginal utility measured on the merged generator, while charging that measurement against a fixed compute budget. This is a positioning note from an initial search, not an exhaustive novelty verdict.

## Seed-20261031 utility recovery and arm queue (2026-10-25)

The merge-aware probe had generated all nine 4-branch merge candidates and both 2,048-image latent banks per candidate. The process failed only while assembling utility summaries: the run used SM-active cost, but the final aggregation indexed the wall-time key. I corrected the key selection in `formal_baseline_20261022/evaluation/merge_utility_calibration_20261024.py` and reconstructed the summary from the saved FIDs and existing per-process pmon/checkpoint records; no samples or model weights were regenerated. All nine candidate records are complete and the final-merge formula error is at most `2.38e-7`.

For the 8K→12K branch interval, measured costs were B0 633.74, B1 634.37, B2 633.87, B3 635.93 SM-active seconds per 4K updates. The calibration and validation bank rankings agree exactly (Spearman rho=1.0): B1 > B0 > B2 > B3. `FID_8K - FID_12K` was, respectively, calibration `[+0.023545, +0.058924, -0.033061, -0.054965]` and validation `[+0.034521, +0.069108, -0.032412, -0.058257]`. This is evidence of bank-stable marginal ranking on one training trajectory and 2,048 paired-latent samples per bank, not evidence of training-seed robustness or final FID-50K benefit.

The pre-registered planner wrote `common_seed_20261031/evaluation/allocation.json` before final FID. The local-loss probes disagreed on the top branch (B3 vs B2), so that arm falls back to Equal. The merge-aware probes selected B1 as highest in both banks and had positive aggregate utility, yielding shares B0/B1/B2/B3 = `[0.3122, 0.6878, 0, 0]`. The common post-prefix budget is 5,176.845 SM-active seconds including signal cost. Planned continuation updates are: Equal `[8100,8100,8100,8100]`; fixed skew `[6500,8100,9800,8100]`; local-loss `[7000,6900,6900,6900]`; merge-aware `[2500,5500,0,0]`.

The four-arm continuation watcher was restarted (PID 944223). At launch the authorized V100 had 4,955 MiB free while two other compute processes occupied about 26.9 GiB; no external process was touched. Because prior DeMe trainer peak was 4,936 MiB, the watcher now waits for at least 6,000 MiB free before starting an arm. It is currently waiting for GPU memory; no arm continuation has started. The existing final-FID watcher remains alive and queued behind all four arms.

The detached `nohup` watcher ended after its first memory check without launching a trainer. I restarted the same queue in persistent exec session `60551`; at 14:01 HKT it was alive and waiting at 4,955 MiB free (<6,000 MiB threshold). No GPU work was launched by the watcher.

## GPU selection and arm-training start (2026-10-25)

After the user asked to choose GPU0 or GPU1, a fresh `nvidia-smi` query showed GPU0 (`GPU-a413347d-e341-ea31-7b08-2edac0221c5b`) with 4,955 MiB free and GPU1 (`GPU-e8447680-b8b9-ae56-1534-8858e0988392`) with 2,500 MiB free; both had other compute processes. I selected GPU0, the previously authorized device with greater available memory. The previous 6,000 MiB gate was reverted to the existing 4,900 MiB start condition, justified by the same DeMe trainer's prior successful start at 4,955 MiB and observed 4,936 MiB peak. Equal/B0 resumed from the 12K common checkpoint toward 20.1K at about 14:47 HKT. At 14:50 it reached 12,391 updates (`loss=0.087253`, `kd_loss=0.0003749`) with no traceback or OOM; its process used 4,934 MiB, leaving 21 MiB free at 73% GPU utilization. Queue is held in managed exec session `53720`; no external GPU process was stopped and GPU1 remains unused.

## Equal-arm partial completion and B3 OOM recovery (2026-10-25)

Equal B0 completed 20,100 updates at 15:25:26 HKT (wall 2,288 s, 1,413.57 SM-active s, peak 4,936 MiB); B1 completed at 16:04:06 (2,318 s, 1,414.95 SM-active s, peak 4,934 MiB); B2 completed at 16:42:49 (2,322 s, 1,413.62 SM-active s, peak 4,932 MiB). Each has a final checkpoint-20,100 and exit status 0.

Equal B3 restored checkpoint-12,000 at 16:43:56, reached step 12,003, then failed at 16:44:21 with `torch.cuda.OutOfMemoryError` while requesting 96 MiB; PyTorch reported 99.88 MiB free at failure. The GPU was shared, but the exact source of transient occupancy or allocation failure was not captured. No evidence points to a model/code error. No final checkpoint beyond 12K was written; the 12K checkpoint remains intact. No other process was stopped.

The restart correctly recognized Equal B0–B2 as complete and did not repeat them. I raised the queue threshold to 6,000 MiB and restarted it in persistent session `87118`. At 17:24 HKT GPU0 had 4,955 MiB free and GPU1 had 2,500 MiB; the queue is waiting at B3. The evaluator watcher remains queued behind the four arms. Final FID has not run.

Status recheck at 21:19 HKT: GPU0 remained at 4,955 MiB free and GPU1 at 2,500 MiB; both still had external compute processes. The DeMe continuation process is not running; session `87118` is alive and polling GPU0 for the 6,000 MiB threshold. Equal B0–B2 final checkpoints remain present, B3's verified 12K checkpoint is the resume point, and the 50K evaluator remains queued. No new training or evaluation was started during this check.

## GPU0 account-process and memory threshold recheck (2026-10-25 22:03 HKT)

The `huanghonglin` account has PID 501644, a `llama-server` serving Qwen3VL-8B-Instruct Q4_K_M, using 16,138 MiB on GPU0. Another account (`litengjun`) has PID 362407, a Qwen3.8-27B llama-server using 11,394 MiB. GPU0 total use/free was 27,538/4,955 MiB with 0% utilization; GPU1 was 29,993/2,500 MiB. No DeMe trainer is active, and neither server was stopped.

The 6,000 MiB start gate was a conservative agent-set margin, not a device requirement. Since the DeMe trainer's observed peak across completed branches was 4,932–4,936 MiB and B3 OOMed with only 99.88 MiB reported free while requesting 96 MiB, I changed the queue threshold to 5,200 MiB (measured peak plus 256 MiB). At 4,955 MiB it remains below threshold; persistent queue session `41932` waits at B3 and skips completed B0–B2. This reduces the unnecessary 6 GiB gate without retrying at the same near-zero memory margin that preceded the OOM.

## B3 retry after user requested immediate start (2026-10-26)

At 09:18:38 HKT, GPU0 remained at 4,955 MiB free (GPU1 2,500 MiB). On the user's instruction to start, I stopped the 5,200 MiB waiter, restored the existing 4,900 MiB queue condition, and relaunched the same B3 continuation from checkpoint-12,000 with unchanged batch/config on the authorized GPU0. It passed the previous failure point: at 09:20:44 it was at update 12,205, loss `0.00020272`, KD loss `0.00001489`; the process used 4,932 MiB and GPU0 had 23 MiB free. No new traceback/OOM was present. The queue is active in managed session `51596`; B0–B2 are skipped as complete. This confirms 6,000 MiB is not a hard requirement, but this retry still runs with very little memory headroom. No other process was modified.

## Four-arm continuation progress (2026-10-26 15:00 HKT)

Equal, fixed-skew, and local-loss arms have all four final branch checkpoints. Merge-aware B0 is complete at 14,500; B1 is active toward 17,500. At 15:00:13 HKT B1 reached 13,077 (loss `0.015647`, KD loss `0.0001169`), with no new error. GPU0 had 21 MiB free, 71% utilization, and the DeMe process used about 4,934 MiB. B2/B3 in the merge-aware arm reuse the verified common 12K checkpoints. The continuation queue and 50K evaluator watcher remain active; final FID evaluation has not started.

Measured continuation compute so far: Equal used 5,656.03 SM-active seconds (9,247 wall seconds); fixed-skew 5,660.27 SM-active seconds (9,282 wall seconds); local-loss used 4,840.95 training SM-active seconds plus 740.50 signal seconds = 5,581.45 (7,902 training wall seconds). These realized totals are 479.19/483.43/404.60 SM-active seconds above the precomputed common budget B=5,176.845, because continuation per-update rates were higher than the 8K→12K prefix estimates. Do not describe the runs as exactly budget-matched; preserve and report realized time. Merge-aware has spent 4,531.36 SM-active seconds so far (3,907.89 signal + 623.47 continuation training), leaving 645.49 seconds under B while B1 is still running. Recompute its final realized cost after completion.

At 15:01:45 HKT the active merge-aware B1 trainer reached 13,469/17,500 (loss `0.016361`, KD loss `0.0001273`), still without traceback/OOM. GPU0 had 41 MiB free at 68% utilization; the trainer remained alive.

## Training arms complete; 50K FID evaluation started (2026-10-26)

All four seed-20261031 arms now have their locked final checkpoints: Equal `[20,100,20,100,20,100,20,100]`, fixed-skew `[18,500,20,100,21,800,20,100]`, local-loss `[19,000,18,900,18,900,18,900]`, merge-aware `[14,500,17,500,12,000,12,000]`. B1 merge-aware completed at 15:19:57 HKT (wall 1,507 s, exit 0); B2/B3 reuse the validated common 12K checkpoints.

The first Equal 50K evaluation attempt stopped at import with `ModuleNotFoundError: diffusers`; it had not merged or generated samples. The watcher omitted the same patched-source/runtime `PYTHONPATH` used by training. I added those paths to `evaluate_arms_seed20261031.sh` and restarted the existing evaluator queue. Equal merge completed and formula validation passed; sampling is now underway in `arms/equal/evaluation/samples_50k_seed20261401/`. At 15:58:59 HKT it contained 560 PNGs and 35 completed batch markers. GPU0 had 4,105 MiB free at 64% utilization; evaluation PID 2931856 was active. No FID-50K result exists yet. Subsequent arm evaluations remain queued behind Equal.

At 16:00:40 HKT, Equal sampling had advanced to 1,216/50,000 PNGs (76 batches); evaluation PID 2931856 remained active, GPU0 had 4,105 MiB free, and the log contained no OOM/traceback.

## Equal and fixed-skew FID complete; local-loss evaluation active (2026-10-26 20:19 HKT)

The repaired sequential evaluator completed Equal and fixed-skew using the same 50,000-sample protocol, 50-step DDIM, sample seed `20261401`, and the locked CIFAR-10 reference stats. Equal FID-50K is `10.73121413090621`; fixed-skew is `10.748534113009327`, so fixed-skew minus Equal is `+0.0173199821` (slightly worse for fixed-skew in this single training-seed comparison). Their recorded merge/evaluation wall times are 7,726.66 s and 7,887.98 s respectively. Fixed-skew's merge formula max absolute error is `2.384185791015625e-07`. The FID JSON stores the result under `fid_50k` (not `fid`).

The same watcher automatically advanced to local-loss. It merged the arm and began its independent sample bank; at 20:19:51 HKT, 400/50,000 PNGs existed. GPU0 remained the authorized V100; 4,351 MiB was free at the local-loss start check. No process was restarted or stopped. Local-loss and merge-aware 50K results remain pending; the active queue is recorded in `arms/evaluation_sequence.log` and `arms/evaluator_watcher.log`.

The Equal and fixed-skew image banks are pairable by index: the evaluator uses the same sample seed and seeds each batch with `sample_seed + batch_index`, with matching batch sizes and output order. No Inception feature cache was found. After the existing queue finishes, paired bootstrap uncertainty can be computed from these saved PNGs without regenerating samples; it will describe finite-sample uncertainty for these fixed trained models, not training-seed variability.

## Local-loss FID complete; merge-aware evaluation active (2026-10-26 22:28 HKT)

Local-loss completed with FID-50K `10.837487877482545`, versus Equal `10.73121413090621` (`+0.1062737466`) and fixed-skew `10.748534113009327` (`+0.0889537645`). It used branch targets `[19,000,18,900,18,900,18,900]`, 50,000 samples, 50-step DDIM, and sample seed `20261401`; merge formula max absolute error was `2.384185791015625e-07`. Its merge/evaluation wall time was 7,654.37 s. These are three single-training-seed FIDs, and the realized continuation compute differs by arm as recorded above; the small fixed-skew/equal gap is not evidence of a reliable allocation benefit.

The same watcher automatically advanced to merge-aware. Its merge passed through to sample generation; at 22:28:58 HKT there were 896/50,000 PNGs. GPU0 had 4,105 MiB free at 68% utilization. The evaluator and sequential watcher remained active; merge-aware FID and paired bootstrap remain pending. No training, sampling, or evaluation was relaunched.

Post-run pmon integration now gives merge-aware continuation training `1,417.92` SM-active s (B0 `445.46`, B1 `972.46`). Adding its locked merge-aware signal cost `3,907.89` gives `5,325.81` SM-active s, `148.97` above B=`5,176.845`. Thus all four arms have similar but not identical realized compute; Equal/fixed-skew/local-loss were `5,656.03`/`5,660.27`/`5,581.45` SM-active s. The Equal-vs-fixed-skew contrast in particular is close in realized compute, while the estimated-budget procedure did not achieve exact equality.

At 22:35:29 HKT, merge-aware sampling had advanced to 3,488/50,000 images; the evaluator PID and watcher remained active, GPU0 had 4,105 MiB free at 67% utilization, and no result JSON had been written yet.

## Four-arm FID and paired bootstrap complete (2026-10-27 20:16 HKT)

The existing evaluator completed all four seed-`20261031` arms by 00:34:58 HKT. All have 50,000 saved images, 50-step DDIM, sample seed `20261401`, the same CIFAR-10 reference statistics, equal merge weights, and merge reconstruction error `2.384185791015625e-07`. FID-50K: Equal `10.73121413090621`; fixed-skew `10.748534113009327`; local-loss `10.837487877482545`; merge-aware `10.79940742027486`.

I extracted Inception features from the saved PNGs with the same `pytorch-fid==0.3.0` path and confirmed every recomputed FID matches the evaluator JSON to <`1e-11`. The image indices are paired: all 3,125 batch markers match, including each batch RNG seed. A 1,000-replicate paired nonparametric bootstrap (same resampled indices across arms; fixed real-reference statistics) produced nominal 95% intervals for arm-minus-Equal: fixed-skew `+0.01732` [`−0.00563`, `+0.04068`], local-loss `+0.10627` [`+0.06981`, `+0.14237`], merge-aware `+0.06819` [`+0.00159`, `+0.12745`]. These quantify finite-sample uncertainty conditional on the four fixed models; they do not include training-seed or reference-statistics uncertainty, and intervals are not multiplicity-adjusted.

The bootstrap script, feature arrays, RNG weights, draws, manifest, and result JSON are preserved in `common_seed_20261031/evaluation/paired_fid_bootstrap_50k_seed20261401/` (script: `evaluation/paired_fid_bootstrap.py`). At the final 2026-10-27 status check, only `common_seed_20261031` existed; no DeMe process was active and GPU0 was at 0% utilization with 4,955 MiB free, while resident shared-server processes remained untouched.

## Narrowed second-seed MA-BA confirmation started (2026-10-27 22:26 HKT)

The first seed showed Local-loss worse and Fixed-skew indistinguishable from Equal; Merge-aware was also worse with a costly signal. To avoid repeating weak arms, the follow-up is narrowed to two arms: Equal versus a fresh merge-aware signal on independent seed `20261032`. It trains a four-branch shared 12K prefix, remeasures the existing two-bank merged-FID utility from this seed's own 8K/10K/12K checkpoints, charges signal SM-active time to the adaptive arm, then runs only Equal and Merge-aware at the locked common budget. If the signal is unstable it falls back/stops before continuation; if the second-seed FID is again worse, this variant stops rather than launching another seed. The fixed protocol is in `common_seed_20261032/experiment_plan.json`.

The common-prefix sequencer `run_common_prefix_seed20261032.sh` started Branch 0 `[0,250)` at 22:26:06 HKT on the authorized GPU0 UUID with 4,955 MiB free. It uses seed `20261032`, batch 64, LR `2e-4`, `p=0.4`, and 1K checkpoints. The job is sequential and leaves all other GPU processes untouched. No allocation signal or final FID has been examined for this seed.

At 22:48:56 HKT, Branch 0 had reached update 4,749/12,000 with finite `loss=0.09258` and `kd_loss=0.0003086`; no traceback/OOM was present. GPU0 showed 4,823 MiB used by the DeMe process, 183 MiB free, and 46% utilization; GPU1 remains unused. The merge-signal waiter is queued behind the four-branch prefix. I added a coordinator that waits for the signal runner to finish, locks the Equal/Merge-aware budget before reading final FIDs, and then queues only those two arms and their 50K evaluations. Their sequence/evaluator scripts preserve branch checkpoints, logs, and compute-time profiles. No seed-32 signal or FID result exists yet.

## Stop after the completed MA-BA screen (2026-10-27 22:50 HKT)

The completed seed-`20261031` online comparison is enough to stop the current MA-BA allocation rule: Equal FID-50K `10.731214`; merge-aware `10.799407` (Δ `+0.068193`). A paired 1,000-resample image-index bootstrap gave a nominal 95% interval `[+0.001587,+0.127454]` for merge-aware minus Equal. This interval is conditional on the four trained models and fixed reference; it does not cover training-seed variation. The merge-aware branch budget also realized `5,325.81` SM-active seconds versus Equal `5,656.03`, so this was not an exactly compute-matched contrast. The result is a negative screen of this implementation, not proof that every allocation method fails.

To avoid spending several more GPU hours repeating a screen with no observed gain, I intentionally stopped the seed-`20261032` duplicate at update 5,064. Branch 0 checkpoint-5,000 is preserved; elapsed wall time was 1,475 s, sampled process SM-active time 892.76 s, and peak process memory 4,936 MiB. The exit code 143 is the intentional stop, not a training error. GPU0 returned to 4,955 MiB free / 0% utilization; no DeMe or watcher process remains. The seed-32 experiment plan and `research_decision.json` mark it stopped, and no seed-32 FID exists.

Decision: do not continue this version of MA-BA into more branches or seeds. Revisit only with a materially cheaper signal and a protocol that matches realized GPU-active compute; the next concrete study question is whether the signal can predict merged FID improvement at a cost below the compute it reallocates.
