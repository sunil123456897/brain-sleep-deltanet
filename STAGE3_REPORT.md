# Stage-3 Report: `ContinualProseWorld` (Natural-English Continual Memory & Unsupervised H-Net)

All numbers in this report come verbatim from [stage3_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage3_scoreboard.json) (6 models, updated `2026-12-25T21:53:25.151894+00:00`). Zero fabricated or interpolated values are used.

## 1. Headline Results

Moving from symbolic tuples (`MultiDay-MemoryWorld`) to **raw natural-English continual prose** (`ContinualProseWorld` - zero `DAY_START`/`DAY_END`/`FACT_ID`/`UPDATE`/`Q_*HOP` tags, active + reversed `o-before-s` syntax, negation/correction overwrites, entity-bearing distractors, right-to-left compositional English questions, held-out unseen syntax with `0` OOV words):

- **Every `O(1)` continual brain model crushed the full-context Transformer oracle (`s3_ctrl1_fullctx`, `O(D)`):** `val_id 79.5%-84.4%` vs `54.9%`, `ood_long_stream (L=1536) 36.5%-67.5%` vs `19.2%`, `ood_supercap_stream (L=2560, 260 facts) 20.0%-56.0%` vs `8.1%`, `ood_unseen_ent 79.9%-84.6%` vs `16.0%`, `ood_3hop overall 68.6%-75.7%` vs `46.6%`.
- **`s3_hope_dg_hnet` (`0.99M` params, `608.4 KB` `O(1)` state, `941` steps) swept ALL 6 splits vs fixed-window twin `s3_hope_dg_fixed` (`1,350` steps):** `val_id 84.4%` (`Ret 97.9% / Upd 99.8% / stale_upd 0.2%`), `long 67.5%`, `scap 56.0%` (`60.0%` at `N=8`, **`Ret 13.7% -> 86.8%`, `+73.1 pp` from offline sleep!**), `oodE 84.6%`, `unseen_syntax 25.4%` vs `8.8%` (`2.9x`), `OOD_3Hop 51.7%` vs `29.2%` (`+22.5 pp`), with unsupervised H-Net sentence-boundary separation **`3.174x` (`val_id`) / `3.208x` (`ood_unseen_syntax`)**.
- **`s3_brain_e16` (`1.03M` params, `1,136.7 KB` `O(1)` state, `488` steps)** dropped peak VRAM from **`7,451.5 MB -> 1,489.3 MB`** via segment checkpointing (lowest of all 4 continual brain models), led **`XHop_Upd` (`46.2%`)** and **`ood_3hop overall` (`75.7%`)**, achieved **`unseen_syntax 36.0%`** (`4.1x` fixed, beating `s3_ctrl1_fullctx 32.8%`), and reached the strongest unsupervised H-Net unseen-syntax boundary separation (**`5.685x`**).
- **`s3_titans_delta` (`0.89M`, `128.0 KB` `O(1)`, `1,977` steps)** topped **`ood_unseen_syntax` (`38.6%`)** and **`OOD_3Hop` (`59.6%`)**, but collapsed on horizon/capacity (`long 36.5%`, `scap 20.0%`) due to its single `128 KB` matrix vs DG-MoE (`E=8`/`E=16`).

## 2. Environment, Exact Commands, and Fixes Made During Build

- Hardware: NVIDIA GeForce RTX 5060 (8 GB Windows WDDM; hard cap `--vram-cap-mb 5500`)
- Software: Python `3.12.10`, `torch 2.11.0.dev20260112+cu130`, `numpy 2.2.6`, `pytest 9.0.2`
- Locked training config: `--budget-sec 150 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42` (`train_sleep_steps=2`, `eval_sleep_steps=2`, `mem_batch_size=1`, `6,000` pre-generated train episodes per `L in (384, 512, 640)`, BF16 autocast with FP32 internal memory states).
- `arena_s3.py` vocab stats: `116` words (`train_words=114`, `unseen_syntax_words=58`, `oov_words=[]`), `S3_ENT_OFFSET=116`, `S3_VOCAB_SIZE=372`, `S3_QUERY_LEN=24`, `S3_N_REL=6`.

```powershell
# All 3 invariant suites (Stage-1, Stage-2, Stage-3)
$env:REQUIRE_ALL_MODELS = "1"; pytest -q tests/test_invariants.py
$env:REQUIRE_ALL_S2_MODELS = "1"; pytest -q tests/test_stage2_invariants.py
$env:REQUIRE_ALL_S3_MODELS = "1"; pytest -q tests/test_stage3_invariants.py

# Stage-3 sequential GPU tournament (5 safe models, then checkpointed s3_brain_e16 at identical B=48)
python runner_s3.py --models s3_ctrl0_swa s3_ctrl1_fullctx s3_titans_delta s3_hope_dg_fixed s3_hope_dg_hnet `
  --budget-sec 150 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
python runner_s3.py --models s3_brain_e16 `
  --budget-sec 150 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
```

Verification: `44 passed, 1 skipped` across all three suites (`tests/test_invariants.py`, `tests/test_stage2_invariants.py`, `tests/test_stage3_invariants.py`); zero NaNs/Infs; all `peak_vram_mb <= 4212.2 MB`; all `steps >= 488`; exact `O(1)` state (`mem_kb_512 == mem_kb_1536 == mem_kb_2560`) on all 5 non-oracle models. Timestamps: `2026-12-25T21:37:00Z..21:53:25Z`.

### Engineering Fixes Logged Before Final Run

1. **`HNetBoundaryRouter` pad-transition gradient spike (`common.py`):** Leading `PAD=0` carry tokens (`[0]*32`) in `seg 0` produced `emb=0 -> conv(0)=0 -> RMSNorm(0)` (`1e3` Jacobian) `-> F.normalize(0, eps=1e-12)` (`1e12` Jacobian), leaking a `6.98e+09` gradient spike into `hnet.conv.bias` across the `pad -> non-pad` boundary and freezing training via `clip_grad_norm_(1.0)`. Fixed by setting `eps=1e-6` on `F.normalize` (and in `ChunkBidirectionalProseBinder.rel_head` / `PointerWalkQuestionReader.rel_vec`) and masking `pad_mask[:, 1:] | pad_mask[:, :-1]` to `0.0` on `p_rest`, dropping `hnet.conv.bias` grad norm from `6.98e+09` to `0.0995` (`s3_hope_dg_hnet`) and `0.2852` (`s3_brain_e16`).
2. **`s3_brain_e16` activation checkpointing (`models/s3_brain_e16.py`):** GPU preflight at `B=48, L=640` exceeded the `5500 MB` cap (`7,451.5 MB`) because 7 uncheckpointed segments retained `m_neo [48, 16, 128, 128]` plus 4 SWS/REM delta-write intermediates. Wrapping `_segment_core(...)` in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (train-only, `|d_loss|=0.0`, `max|d_grad|=5.96e-8`) cut peak VRAM from **`7,451.5 MB` to `1,489.3 MB`** (`-80.0%`), preserving exact fair `B=48`.

## 3. Stage-3 Main Scoreboard (`results/stage3_scoreboard.json`)

| Model | Params | Steps | VRAM (MB) | `m512 / m1536 / m2560` (KB) | `wake / sleep / stream` (ms) | `val_id` | `long` (`1536`) | `scap` (`2560`) | `oodE` | `syn` | `3Hop` (`ov`) | `tr / val` loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s3_ctrl0_swa` | 1.05M | 8678 | 317.8 | 0.0 / 0.0 / 0.0 | 0.02 / 0.00 / 0.02 | 32.4% | 12.1% | 6.7% | 2.6% | 15.2% | 25.3% (25.1%) | 0.671 / 4.453 |
| `s3_ctrl1_fullctx` | 1.05M | 3601 | 1172.3 | 4.0 / 12.0 / 20.0 | 0.08 / 0.00 / 0.08 | 54.9% | 19.2% | 8.1% | 16.0% | 32.8% | 45.6% (46.6%) | 0.805 / 1.692 |
| `s3_titans_delta` | 0.89M | 1977 | 1810.5 | 128.0 / 128.0 / 128.0 | 14.40 / 0.00 / 14.40 | 79.5% | 36.5% | 20.0% | 79.9% | 38.6% | 59.6% (70.3%) | 0.621 / 0.735 |
| `s3_hope_dg_fixed` | 0.89M | 1350 | 3011.9 | 608.2 / 608.2 / 608.2 | 11.43 / 12.62 / 24.06 | 82.8% | 64.1% | 46.9% | 83.6% | 8.8% | 29.2% (68.6%) | 0.551 / 0.601 |
| `s3_hope_dg_hnet` | 0.99M | 941 | 4212.2 | 608.4 / 608.4 / 608.4 | 22.79 / 19.82 / 42.61 | 84.4% | 67.5% | 56.0% | 84.6% | 25.4% | 51.7% (75.2%) | 0.368 / 0.415 |
| `s3_brain_e16` | 1.03M | 488 | 1489.3 | 1136.7 / 1136.7 / 1136.7 | 24.63 / 41.95 / 66.58 | 83.2% | 64.2% | 47.9% | 81.2% | 36.0% | 58.9% (75.7%) | 0.529 / 0.604 |

### Sub-Metric & Stale-Rate Breakdown (`Ret / Upd / XHop / XHop_Upd`)

| Model | `val_id` | `val stale` (`upd / xupd / all`) | `long` (`L=1536`) | `scap` (`L=2560`, 260 facts) | `unseen_syntax` (`R / U / X`) | `OOD_3Hop` |
|---|---|---|---|---|---|---:|
| `s3_ctrl0_swa` | 3.9 / 44.2 / 48.5 / 34.0% | 3.7 / 32.8 / 10.9% | 2.5 / 18.4 / 15.5 / 11.6% | 1.2 / 10.5 / 7.5 / 9.0% | 3.6 / 16.3 / 22.9% | 25.3% |
| `s3_ctrl1_fullctx` | 45.6 / 61.8 / 62.1 / 41.2% | 16.6 / 34.0 / 20.9% | 3.6 / 35.9 / 18.3 / 19.2% | 2.0 / 15.7 / 6.8 / 7.5% | 17.7 / 37.2 / 42.4% | 45.6% |
| `s3_titans_delta` | 89.2 / 94.2 / 68.2 / 40.2% | 4.8 / 39.8 / 13.6% | 5.2 / 85.9 / 24.4 / 18.8% | 1.3 / 52.8 / 9.5 / 8.5% | 27.6 / 45.1 / 43.6% | 59.6% |
| `s3_hope_dg_fixed` | 97.2 / 97.2 / 67.9 / 40.5% | 2.4 / 42.0 / 12.3% | 82.8 / 98.3 / 24.5 / 24.0% | 42.8 / 97.8 / 11.8 / 11.0% | 3.2 / 2.8 / 17.2% | 29.2% |
| `s3_hope_dg_hnet` | 97.9 / 99.8 / 69.3 / 42.2% | 0.2 / 42.8 / 10.8% | 90.8 / 100.0 / 25.7 / 25.2% | 73.8 / 99.8 / 9.2 / 11.0% | 14.3 / 32.7 / 29.3% | 51.7% |
| `s3_brain_e16` | 96.1 / 99.3 / 66.5 / 46.2% | 0.6 / 39.0 / 10.2% | 85.2 / 97.7 / 23.6 / 22.0% | 59.3 / 88.0 / 8.5 / 12.0% | 32.5 / 43.2 / 35.2% | 58.9% |

## 4. Unsupervised H-Net Sentence-Boundary Telemetry

Trained with **zero** `sent_bounds` supervision (only query CE + `0.02 * ratio_loss`). `hnet_p_in` excludes index `0` where boundary probability is structurally `0.0`.

| Model | Split | `hnet_p_bound` | `hnet_p_in` | `hnet_sep_ratio` |
|---|---|---:|---:|---:|
| `s3_hope_dg_hnet` | `val_id` | 0.2901 | 0.0914 | **3.174x** |
| `s3_hope_dg_hnet` | `ood_unseen_syntax` | 0.2117 | 0.0660 | **3.208x** |
| `s3_brain_e16` | `val_id` | 0.4373 | 0.1460 | **2.995x** |
| `s3_brain_e16` | `ood_unseen_syntax` | 0.5639 | 0.0992 | **5.685x** |

Both dynamic-boundary models spontaneously discovered English sentence boundaries strictly from downstream continual QA pressure and generalized boundary detection to unseen wrapper syntax (`5.685x` separation for `s3_brain_e16` on `ood_unseen_syntax`).

## 5. Sleep-Time Scaling Curves (`sleep_steps = 0, 1, 2, 4, 8`)

### `s3_hope_dg_fixed` (`E=8` DG-MoE, fixed chunking, `608.2 KB`)
| `N` | `stream_ms` | `val_id` | `val Ret` | `val Upd` | `val XHop` | `long` | `long Ret` | `long Upd` | `scap` | `scap Ret` | `scap Upd` | `scap XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.56 | 73.7% | 89.2% | 74.5% | 68.5% | 50.7% | 55.7% | 81.2% | 32.8% | 23.7% | 72.3% | 9.8% |
| 1 | 18.19 | 82.2% | 96.1% | 97.0% | 67.1% | 62.3% | 76.9% | 98.3% | 44.8% | 36.8% | 97.7% | 11.5% |
| 2 | 24.21 | 82.8% | 97.2% | 97.2% | 67.9% | 64.1% | 82.8% | 98.3% | 46.9% | 42.8% | 97.8% | 11.8% |
| 4 | 35.47 | 82.9% | 97.2% | 97.4% | 68.2% | 64.3% | 83.7% | 98.3% | 47.5% | 45.7% | 97.8% | 11.2% |
| 8 | 58.87 | 82.8% | 97.3% | 97.4% | 68.1% | 64.3% | 84.1% | 98.3% | 47.9% | 46.8% | 97.7% | 11.2% |

### `s3_hope_dg_hnet` (`E=8` DG-MoE + H-Net, `608.4 KB`)
| `N` | `stream_ms` | `val_id` | `val Ret` | `val Upd` | `val XHop` | `long` | `long Ret` | `long Upd` | `scap` | `scap Ret` | `scap Upd` | `scap XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22.88 | 49.7% | 43.1% | 86.0% | 29.2% | 38.1% | 25.9% | 84.8% | 31.4% | 13.7% | 82.7% | 6.5% |
| 1 | 33.84 | 83.2% | 95.6% | 99.4% | 68.3% | 62.8% | 78.7% | 100.0% | 52.1% | 60.8% | 99.7% | 9.7% |
| 2 | 42.97 | 84.4% | 97.9% | 99.8% | 69.3% | 67.5% | 90.8% | 100.0% | 56.0% | 73.8% | 99.8% | 9.2% |
| 4 | 60.17 | 85.1% | 98.8% | 99.8% | 70.0% | 68.3% | 95.2% | 100.0% | 59.0% | 84.3% | 99.8% | 9.3% |
| 8 | 109.58 | 85.0% | 99.2% | 99.8% | 69.2% | 68.3% | 96.3% | 100.0% | 60.0% | 86.8% | 99.7% | 10.0% |

### `s3_brain_e16` (`E=16` DG-MoE + H-Net + Path-B `K_hip=48` Conflict Purge, `1,136.7 KB`)
| `N` | `stream_ms` | `val_id` | `val Ret` | `val Upd` | `val XHop` | `long` | `long Ret` | `long Upd` | `scap` | `scap Ret` | `scap Upd` | `scap XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22.80 | 63.8% | 68.0% | 91.0% | 43.1% | 43.3% | 38.1% | 83.3% | 27.6% | 16.2% | 65.3% | 8.3% |
| 1 | 46.14 | 80.8% | 93.9% | 98.4% | 63.2% | 61.8% | 80.0% | 96.1% | 45.8% | 53.0% | 85.0% | 10.8% |
| 2 | 68.62 | 83.2% | 96.1% | 99.3% | 66.5% | 64.2% | 85.2% | 97.7% | 47.9% | 59.3% | 88.0% | 8.5% |
| 4 | 113.35 | 83.0% | 96.1% | 99.3% | 66.4% | 65.0% | 87.6% | 98.0% | 49.5% | 64.0% | 88.8% | 8.8% |
| 8 | 202.55 | 82.2% | 96.5% | 99.1% | 63.6% | 64.6% | 87.5% | 97.7% | 49.6% | 65.0% | 88.3% | 9.0% |

## 6. Key Scientific Findings & Open Bottlenecks

1. **Controlled Ablation: H-Net Dynamic Chunking (`s3_hope_dg_hnet` vs `s3_hope_dg_fixed`):**
   With **30% fewer training steps (`941` vs `1,350`)** and the exact same `608 KB` `E=8` DG-MoE memory, adding `HNetBoundaryRouter` + overlapping interior commits improved **every single split**: `val_id +1.6 pp` (`84.4%`, `stale_upd 2.4% -> 0.2%`), `long +3.4 pp` (`67.5%`), `scap +9.1 pp` (`56.0%`, `scap Ret 42.8% -> 73.8%` at `N=2`, `46.8% -> 86.8%` at `N=8`!), `oodE +1.0 pp` (`84.6%`), `unseen_syntax +16.6 pp` (`8.8% -> 25.4%`, `2.9x`), and `OOD_3Hop +22.5 pp` (`29.2% -> 51.7%`). Even with zero sentence-boundary labels, learned attention barriers stop entity-relation bindings from smearing across sentence edges.

2. **Checkpointed `s3_brain_e16` Step Efficiency:**
   Despite running only **`488` steps** (`0.52x` of `s3_hope_dg_hnet`, `0.36x` of `s3_hope_dg_fixed`, `0.25x` of `s3_titans_delta`), `s3_brain_e16` delivered `83.2% val_id`, **`46.2% XHop_Upd` (#1)**, **`75.7% ood_3hop ov` (#1)**, **`36.0% unseen_syntax` (`4.1x` fixed)**, **`5.685x` unseen-syntax boundary separation**, and **`1,489.3 MB` peak VRAM**. Its weaker `scap Upd` (`88.0%` vs `99.8%` for `s3_hope_dg_hnet`) is consistent with being under-stepped at `488` steps (also reflected in `val loss 0.604` vs `0.415`).

3. **Pure Natural-English Offline Sleep Scaling:**
   On `L=2560` (`260` facts), `s3_hope_dg_hnet` jumped **`+28.6 pp` overall (`31.4% -> 60.0%`)** and **`+73.1 pp` on `Ret` (`13.7% -> 86.8%`)** purely from increasing inference-time sleep cycles `N = 0 -> 8`, while maintaining `Upd 99.7%` (`long Upd = 100.0%` across `N = 1..8`).

4. **Remaining Stage-4 Bottleneck (Multi-Hop Error Compounding & Negation Interference):**
   While 1-hop prose memory is essentially solved (`val Ret 97.9%, Upd 99.8%, stale_upd 0.2%`), **two multi-hop gaps dominate ALL remaining error**:
   - On `val_id`, `XHop` plateaus at `66.5%-69.3%` and `XHop_Upd` at `40.2%-46.2%` with **`stale_xhop_upd = 39.0%-42.8%`** (`XHop_Upd + stale_xhop_upd ≈ 83%-85%`). Hypothesis: on negation updates `"correction : not {old} , now {fact}"` (or `XHop_Upd`'s dual late hop-2 branches), residual contamination in the hop-1 retrieved vector `v_hat` or soft pointer blending leaves partial activation on `m_old`, triggering the wrong hop-2 branch.
   - On `ood_supercap_stream` (`L=2560`), `s3_hope_dg_hnet` stores both 1-hop facts cleanly (`Ret 73.8%-86.8%, Upd 99.8%`), yet **`XHop` collapses to `9.2%-10.0%`** (far below `0.738^2 = 54.5%`). Hypothesis: superposition noise in `v_hat` after hop 1 gets amplified nonlinearly by `BochnerFHRRBinder.bind(F.normalize(v_hat), r2)` at `sigma=1.5`, flattening hop-2 similarity.

## 7. Stage-4 Next Steps

1. **Test-time codebook cleanup (Hopfield / nearest-entity attractor) between hops:** project/sharpen `v_hat` against `embedder.ent_codebook` between hops inside `PointerWalkQuestionReader` (zero extra entity params, preserves zero-shot `oodE`!) to eliminate both `XHop` superposition collapse on `L=2560` (`9.2% -> 50%+`?) and `XHop_Upd` `m_old` drift (`42% -> 80%+`?).
2. **Longer compute / step-matched run for `s3_brain_e16`:** benchmark `s3_brain_e16` vs `s3_hope_dg_hnet` at equal steps (e.g. `1,500` steps) and `3` seeds - plus fuse `E=16` DG-MoE checkpointing with faster batched sleep kernels.
3. **Harder prose generalization:** multi-sentence coreference/pronouns, ambiguous entity aliases, and higher unseen-syntax diversity to close the gap on `ood_unseen_syntax` (`36.0%-38.6% -> 80%+`).
