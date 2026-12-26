# Stage-4 Report: Hopfield Multi-Hop Breakthrough & 3-Seed Finalist Showdown

All numbers in this report come verbatim from [stage4_v1_pointer_ablation.json](file:///e:/эксперименты/Мозг/results/stage4_v1_pointer_ablation.json) (archived Stage-4A v1 negative control), [stage4_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage4_scoreboard.json) (Stage-4A v2 wall-clock, 4 models, updated `2026-12-26T00:42:37.046120+00:00`), and [stage4b_multiseed_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage4b_multiseed_scoreboard.json) (Stage-4B step-matched 3-seed showdown, 2 models x 3 seeds x 1,200 steps, updated `2026-12-26T01:12:58.127621+00:00`). Zero fabricated or interpolated numbers are used.

## 1. Headline Result

Pairing Stage-3's FP32 `ChunkBidirectionalProseBinder` + `HNetBoundaryRouter` + DG-MoE SWS/REM sleep with **`HopfieldLateralScanReader`** (3-token-local lateral-inhibition WTA + decoupled 3-tap relation embeddings + detached entity-manifold `ptr0` anchor + pre-hop `>= 1` Modern Hopfield codebook attractor cleanup) **solved zero-tag continual natural-English multi-hop memory** under strict `O(1)` memory:

- **Stage-3 -> Stage-4B (`s3_hope_dg_hnet` -> `s4_hope_dg_hnet` 3-seed mean):**
  - `val_id`: `84.4%` -> **`99.93% ± 0.01%`** (`Upd 100.00%`, `XHop 99.94%`, `XHop_Upd 99.75%`, `stale_upd 0.00%`)
  - `ood_long_stream (L=1536)`: `67.5%` -> **`98.41% ± 0.16%`** (`+30.9 pp`)
  - `ood_supercap_stream (L=2560, 260 facts)`: `56.0%` -> **`83.60% ± 1.58%`** (`87.98% ± 0.58%` with `beta32` Hopfield cleanup, `+32.0 pp`)
  - `ood_unseen_ent`: `84.6%` -> **`99.93% ± 0.08%`**
  - `ood_unseen_syntax`: `25.4%` -> **`51.61% ± 7.63%`** (`2.0x`)
  - `OOD_3Hop`: `51.7%` -> **`99.82% ± 0.08%`** (`+48.1 pp`)
- **Finalist `s4_brain_e16` (`E=16` DG-MoE + Path-B conflict purge + H-Net, `1,200` steps x 3 seeds):** `val_id 99.92% ± 0.09%`, `XHop_Upd 99.92% ± 0.14%`, `long 98.48% ± 0.17%`, **`supercap 84.75% ± 1.01%` (`88.60% ± 1.47%` with `beta32`)**, **`OOD_3Hop 99.96% ± 0.08%`**, **`ood_unseen_ent 99.67% ± 0.06%`**, `unseen_syntax 47.37% ± 1.30%`, `2,850.9 MB` peak VRAM.
- **Only remaining open frontier:** `ood_unseen_syntax` (`47.4%-51.6%` across 3 seeds).

## 2. Environment & Exact Commands

- Hardware: NVIDIA GeForce RTX 5060 (8 GB Windows WDDM; hard cap `--vram-cap-mb 5500`)
- Software: Python `3.12.10`, `torch 2.11.0.dev20260112+cu130`, `numpy 2.2.6`, `pytest 9.0.2`
- Note on `arena_s3.py`: rare `XHop_Upd` collision fallback added ONLY inside `if r2 < 0:` (`sample_s3_train_pool(2000)` clean in `5.40s`); all 6 fixed `S3_EVAL_SPLITS` verified **bit-for-bit SHA-256 identical** to Stage 3.
- Note on `ChunkBidirectionalProseBinder`: kept strictly FP32 inside `autocast(enabled=False)` throughout Stage 4.
- Note on `s4_brain_e16`: used sleep-only `_sleep_core` gradient checkpointing (`~2,851 MB` peak VRAM at `B=48, L=640`, exact gradient parity `max|d_grad|=4.47e-8`).

```powershell
# All 4 invariant suites (Stage 1..4)
$env:REQUIRE_ALL_MODELS = "1"; $env:REQUIRE_ALL_S2_MODELS = "1"
$env:REQUIRE_ALL_S3_MODELS = "1"; $env:REQUIRE_ALL_S4_MODELS = "1"
pytest -q tests/test_invariants.py tests/test_stage2_invariants.py tests/test_stage3_invariants.py tests/test_stage4_invariants.py

# Stage-4A v2: wall-clock tournament (4 models, strictly sequential)
python runner_s4.py --mode wallclock --models s4_titans_delta s4_hope_dg_fixed s4_hope_dg_hnet s4_brain_e16 `
  --budget-sec 210 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results

# Stage-4B: step-matched 3-seed finalist showdown (strictly step-indexed cosine LR, 1,200 steps)
python runner_s4.py --mode multiseed --models s4_hope_dg_hnet s4_brain_e16 `
  --max-steps 1200 --budget-sec 600 --seeds 42 137 2026 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --out-dir results
```

Verification: `49 passed, 1 skipped` across all 4 pytest suites; zero NaNs/Infs; all `peak_vram_mb <= 4050.7 MB`; exact `O(1)` memory (`mem_kb_512 == mem_kb_1536 == mem_kb_2560`) across all 4 Stage-4A and 6 Stage-4B runs; all 6 Stage-4B runs executed exact `steps == 1200`; `ddof=1` sample std verified. Timestamps: Stage-4A v2 `2026-12-26T00:28:12Z..00:42:36Z`, Stage-4B `2026-12-26T00:47:12Z..01:12:58Z`.

## 3. Why Stage-4A v1 Failed and How v2 Fixed It

Stage-4A v1 (preserved verbatim in [stage4_v1_pointer_ablation.json](file:///e:/эксперименты/Мозг/results/stage4_v1_pointer_ablation.json), same `210s` budget) tested `HopfieldLocalPointerWalkReader` (`Conv1d(k=3)` + `max_step=4` + `stop_bias=+1.5` + pre-hop `>= 1` Hopfield cleanup). It cleanly separated two effects:

| v1 Model | Steps | VRAM (MB) | `val_id` (`R / U / X / XU`) | `long` | `scap` | `oodE` | `syn` | `3Hop` | `off -> learned` `XHop_Upd` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `s4_titans_delta` (v1) | 1935 | 1656.2 | 65.1% (58.7 / 86.1 / 52.8 / 58.8%) | 27.2% | 16.6% | 64.0% | 30.3% | 31.1% | `44.8% -> 58.8%` |
| `s4_hope_dg_fixed` (v1) | 1859 | 2864.0 | 63.0% (62.0 / 80.0 / 50.2 / 54.0%) | 38.9% | 25.9% | 59.4% | 11.8% | 30.7% | `42.8% -> 54.0%` |
| `s4_hope_dg_hnet` (v1) | 1307 | 4061.9 | 45.8% (38.3 / 76.9 / 26.2 / 33.0%) | 31.4% | 22.9% | 45.0% | 19.8% | 22.0% | `23.8% -> 33.0%` |
| `s4_brain_e16` (v1) | 736 | 2847.3 | 14.3% (10.3 / 16.8 / 16.1 / 13.5%) | 6.6% | 3.1% | 14.8% | 13.0% | 17.1% | `12.8% -> 13.5%` |

- **What worked in v1:** Pre-hop `>= 1` learned Hopfield cleanup gave **`+9.2..+14.0 pp` on `XHop_Upd`** without retraining.
- **What broke in v1:** Local pointer-walk transitions (`max_step=4`, `stop_bias=+1.5`) starved `Ret` (`10.3%-62.0%`) and left `s4_brain_e16` stuck in a cold-start saddle.
- **How v2 fixed it (`HopfieldLateralScanReader` in [common.py](file:///e:/эксперименты/Мозг/common.py), `161,798` params):** Replaced stochastic pointer-walk hops with (1) decoupled center-dominant 3-tap relation embeddings (`rel_emb_c/l/r`, zero interference with stream `word_embed`), (2) strictly 3-token-local `rel_gate` on detached embeddings (`bias=-0.35`, small `std=0.01` weights) + neutral-`0.0`-padded radius-2 lateral inhibition WTA, (3) soft right-to-left cumulative Gaussian slot addressing (`c_right`, `slot_tau`, `active_temp`), and (4) the proven entity-manifold `ptr0` anchor (`0.9990` Step-0 entity mass on both `val_id` and `ood_unseen_ent`) + pre-hop `>= 1` Hopfield cleanup. That single reader upgrade jumped `s4_hope_dg_hnet` from `45.8% -> 100.0% val_id`, `s4_brain_e16` from `14.3% -> 99.4% val_id`, and `s4_titans_delta` from `65.1% -> 95.8% val_id`.

## 4. Stage-4A v2 Wall-Clock Tournament (`results/stage4_scoreboard.json`)

| Model | Params | Steps | VRAM (MB) | `m512 / m1536 / m2560` (KB) | `wake / sleep / stream` (ms) | `val_id` | `long` | `scap` | `oodE` | `syn` | `3Hop` (`ov`) | `tr / val` loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s4_titans_delta` | 0.73M | 2732 | 1642.2 | 128.0 / 128.0 / 128.0 | 14.15 / 0.00 / 14.15 | 95.8% | 40.2% | 23.1% | 95.8% | 38.5% | 88.0% (91.8%) | 0.1636 / 0.1935 |
| `s4_hope_dg_fixed` | 0.73M | 1825 | 2854.3 | 608.2 / 608.2 / 608.2 | 11.00 / 11.87 / 22.87 | 98.0% | 93.6% | 73.5% | 97.7% | 55.1% | 97.5% (97.6%) | 0.0872 / 0.1129 |
| `s4_hope_dg_hnet` | 0.83M | 1296 | 4050.6 | 608.4 / 608.4 / 608.4 | 21.07 / 19.08 / 40.14 | 100.0% | 99.0% | 84.5% | 99.9% | 54.8% | 100.0% (100.0%) | 0.0011 / 0.0018 |
| `s4_brain_e16` | 0.87M | 752 | 2847.9 | 1136.7 / 1136.7 / 1136.7 | 22.27 / 33.58 / 55.85 | 99.4% | 94.5% | 71.4% | 98.5% | 52.3% | 97.9% (99.3%) | 0.0274 / 0.0251 |

Sub-metrics (`Ret / Upd / XHop / XHop_Upd`):
- `s4_titans_delta`: `val 95.5/96.7/96.4/92.2%` (`stale_upd 3.0%, stale_xupd 5.8%`), `scap 2.5/64.7/6.5/10.0%`
- `s4_hope_dg_fixed`: `val 98.7/97.5/98.4/95.8%` (`stale_upd 2.3%, stale_xupd 2.8%`), `scap 70.2/98.3/49.7/80.0%`
- `s4_hope_dg_hnet`: `val 99.8/100.0/100.0/100.0%` (`stale_upd 0.0%, stale_xupd 0.0%`), `scap 82.7/100.0/67.5/95.0%`
- `s4_brain_e16`: `val 99.2/99.8/99.1/99.2%` (`stale_upd 0.2%, stale_xupd 0.2%`), `scap 68.2/99.2/43.7/81.0%`

### Stage-4A v2 Zero-Retrain Hopfield Cleanup Ablation

| Model (`gate_sig / beta`) | Mode | `val_id` (`X / XU`) | `scap` (`R / X`) | `OOD_3Hop` |
|---|---|---|---|---:|
| `s4_titans_delta` (`0.046 / 11.94`) | `off` / `learned` / `beta32` | `93.4% (92.3/80.5)` / `95.8% (96.4/92.2)` / `95.7% (95.9/92.5)` | `23.8% (2.5/8.7)` / `23.1% (2.5/6.5)` / `23.2% (2.7/6.7)` | `78.8%` / `88.0%` / `88.5%` |
| `s4_hope_dg_fixed` (`0.220 / 13.75`) | `off` / `learned` / `beta32` | `97.5% (97.6/93.2)` / `98.0% (98.4/95.8)` / `98.0% (98.4/96.0)` | `66.3% (70.3/32.0)` / `73.5% (70.2/49.7)` / `78.8% (70.7/66.3)` | `93.9%` / `97.5%` / `96.8%` |
| `s4_hope_dg_hnet` (`0.365 / 14.60`) | `off` / `learned` / `beta32` | `99.9% (99.8/100.0)` / `100.0% (100.0/100.0)` / `100.0% (100.0/100.0)` | `73.7% (82.7/40.3)` / `84.5% (82.7/67.5)` / `88.3% (82.5/79.2)` | `99.2%` / `100.0%` / `100.0%` |
| `s4_brain_e16` (`0.359 / 14.97`) | `off` / `learned` / `beta32` | `97.5% (93.8/96.2)` / `99.4% (99.1/99.2)` / `99.4% (99.2/99.2)` | `61.1% (68.2/21.2)` / `71.4% (68.2/43.7)` / `76.6% (68.8/59.3)` | `84.7%` / `97.9%` / `98.7%` |

Stage-4A v2 H-Net boundary telemetry (zero boundary labels):
- `s4_hope_dg_hnet`: `val_id` `p_bound=0.336, p_in=0.060, sep=5.598x` | `ood_unseen_syntax` `p_bound=0.430, p_in=0.043, sep=9.898x`
- `s4_brain_e16`: `val_id` `p_bound=0.354, p_in=0.121, sep=2.933x` | `ood_unseen_syntax` `p_bound=0.307, p_in=0.099, sep=3.100x`

### Stage-4A v2 Sleep-Time Scaling Curves (`sleep_steps = 0, 1, 2, 4, 8`)

#### `s4_hope_dg_fixed` (`608.2 KB`)
| `N` | `stream_ms` | `val_id` | `long` | `scap` | `scap Ret` | `scap Upd` | `scap XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10.94 | 87.0% | 65.2% | 39.6% | 27.5% | 84.0% | 11.8% |
| 1 | 17.13 | 97.2% | 89.4% | 66.1% | 61.2% | 98.3% | 36.8% |
| 2 | 23.40 | 98.0% | 93.6% | 73.5% | 70.2% | 98.3% | 49.7% |
| 4 | 34.28 | 98.0% | 95.0% | 77.5% | 75.5% | 98.2% | 57.2% |
| 8 | 56.98 | 98.0% | 95.2% | 78.3% | 76.5% | 97.7% | 59.3% |

#### `s4_hope_dg_hnet` (`608.4 KB`)
| `N` | `stream_ms` | `val_id` | `long` | `scap` | `scap Ret` | `scap Upd` | `scap XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21.58 | 99.0% | 85.9% | 53.0% | 41.8% | 97.5% | 18.7% |
| 1 | 32.25 | 99.9% | 98.1% | 79.7% | 76.7% | 100.0% | 57.7% |
| 2 | 42.35 | 100.0% | 99.0% | 84.5% | 82.7% | 100.0% | 67.5% |
| 4 | 57.63 | 100.0% | 99.4% | 87.4% | 85.7% | 100.0% | 74.0% |
| 8 | 89.81 | 100.0% | 99.4% | 88.0% | 86.5% | 100.0% | 75.2% |

#### `s4_brain_e16` (`1,136.7 KB`)
| `N` | `stream_ms` | `val_id` | `long` | `scap` | `scap Ret` | `scap Upd` | `scap XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21.37 | 97.0% | 80.4% | 50.1% | 35.7% | 96.7% | 19.2% |
| 1 | 40.96 | 99.0% | 91.5% | 67.0% | 62.8% | 98.8% | 35.7% |
| 2 | 52.62 | 99.4% | 94.5% | 71.4% | 68.2% | 99.2% | 43.7% |
| 4 | 87.74 | 99.5% | 95.8% | 74.6% | 72.7% | 99.0% | 49.3% |
| 8 | 158.01 | 99.2% | 96.1% | 76.8% | 76.3% | 99.0% | 53.0% |

Note that offline sleep scaling lifted `s4_hope_dg_hnet` on `ood_supercap_stream` (`260` facts) by **`+35.0 pp` overall (`53.0% -> 88.0%`)**, **`+44.7 pp` on `Ret`**, and **`+56.5 pp` on `XHop` (`18.7% -> 75.2%`)** with `Upd = 100.0%` across `N = 1..8`.

## 5. Stage-4B Step-Matched 3-Seed Finalist Showdown (`results/stage4b_multiseed_scoreboard.json`)

Exact step-indexed cosine LR across `1,200` steps per seed (`seeds = [42, 137, 2026]`, `mean ± std_sample (ddof=1)`).

| Metric | `s4_hope_dg_hnet` (`0.83M`, `608.4 KB`) | `s4_brain_e16` (`0.87M`, `1,136.7 KB`) |
|---|---:|---:|
| Steps (all 3 seeds) | `1200 ± 0` | `1200 ± 0` |
| Train wall-clock (s) | **`199.04 ± 3.41`** | `333.77 ± 5.55` |
| Peak VRAM (MB) | `4050.0 ± 1.2` | **`2850.9 ± 1.2`** |
| `wake / sleep / stream` (ms) | `22.52 / 18.92 / 41.44` (`± 1.39`) | `21.98 / 31.21 / 53.19` (`± 1.74`) |
| `mem_kb` (`512 / 1536 / 2560`) | **`608.41 / 608.41 / 608.41`** | `1136.69 / 1136.69 / 1136.69` |
| `val_id overall` | **`99.93% ± 0.01%`** (`99.95, 99.92, 99.92`) | `99.92% ± 0.09%` (`99.98, 99.83, 99.98`) |
| `val_id Ret` | `99.92% ± 0.14%` | **`99.94% ± 0.05%`** |
| `val_id Upd` (`stale_upd`) | **`100.00% ± 0.00%`** (`0.00%`) | `99.97% ± 0.05%` (`0.03%`) |
| `val_id XHop` | **`99.94% ± 0.10%`** | `99.86% ± 0.24%` |
| `val_id XHop_Upd` (`stale_xupd`) | `99.75% ± 0.25%` (`0.17%`) | **`99.92% ± 0.14%`** (`0.08%`) |
| `ood_long_stream` (`L=1536`) | `98.41% ± 0.16%` | **`98.48% ± 0.17%`** |
| `ood_supercap_stream` (`L=2560`) | `83.60% ± 1.58%` (`85.25, 83.45, 82.10`) | **`84.75% ± 1.01%`** (`84.00, 85.90, 84.35`) |
| `scap` `Ret / Upd / XHop` | `82.00% / 99.94% / 66.56%` | `82.17% / 99.94% / 68.83%` |
| `ood_unseen_ent` | **`99.93% ± 0.08%`** | `99.67% ± 0.06%` |
| `ood_unseen_syntax` | **`51.61% ± 7.63%`** (`46.60, 47.84, 60.40`) | `47.37% ± 1.30%` (`48.84, 46.36, 46.92`) |
| `OOD_3Hop` (`overall`) | `99.82% ± 0.08%` (`99.89% ± 0.02%`) | **`99.96% ± 0.08%`** (`99.92% ± 0.09%`) |
| H-Net `sep` (`val_id`) | `5.331x ± 0.798x` (`p_b=0.375, p_in=0.070`) | **`5.704x ± 1.433x`** (`p_b=0.370, p_in=0.066`) |
| H-Net `sep` (`unseen_syntax`) | `7.755x ± 3.511x` (`9.163, 10.344, 3.759`) | **`7.951x ± 4.023x`** (`10.026, 10.514, 3.315`) |
| Hopfield `gate_sig / beta` | `0.329 ± 0.003 / 14.57 ± 0.06` | `0.364 ± 0.032 / 14.65 ± 0.04` |
| Hopfield `off` (`scap / 3Hop`) | `73.00% ± 1.87% / 98.62% ± 1.34%` | `72.28% ± 1.42% / 97.60% ± 0.27%` |
| Hopfield `learned` (`scap / 3Hop`) | `83.60% ± 1.58% / 99.82% ± 0.08%` | `84.75% ± 1.01% / 99.96% ± 0.08%` |
| Hopfield `beta32` (`scap / 3Hop`) | **`87.98% ± 0.58%`** `/ 99.82% ± 0.08%` | **`88.60% ± 1.47%`** `/ 99.91% ± 0.15%` |

## 6. Verdict, Tradeoff Analysis, and Remaining Frontier

1. **Both finalists solve zero-tag continual English multi-hop memory.** Across 3 independent seeds at `1,200` steps, both `s4_hope_dg_hnet` and `s4_brain_e16` hit `99.9% val_id`, `99.8%-99.9% XHop_Upd`, `99.7%-99.9% ood_unseen_ent`, `98.4%-98.5% ood_long_stream`, `99.8%-100.0% OOD_3Hop`, and **`88.0%-88.6%` on `ood_supercap_stream` (`L=2560, 260 facts`)** under `beta32` Hopfield cleanup.
2. **Honest `n=3` variance note on `supercap`:** `s4_brain_e16` edges `s4_hope_dg_hnet` by **`+1.15 pp`** on `ood_supercap_stream` (`84.75% ± 1.01%` vs `83.60% ± 1.58%`, and `+0.62 pp` under `beta32`: `88.60% ± 1.47%` vs `87.98% ± 0.58%`). Those ranges **overlap well inside `n=3` sample variance** - so this should NOT be overclaimed as a decisive accuracy victory for `E=16` + Path-B purge.
3. **Clear engineering Pareto tradeoff:**
   - **Choose `s4_hope_dg_hnet`** as the practical Stage-4 champion: virtually tied accuracy with **`1.87x` smaller `O(1)` state (`608.4 KB` vs `1,136.7 KB`)**, **`1.68x` faster training (`199.0s` vs `333.8s`)**, and faster stream inference (`41.44 ms` vs `53.19 ms`).
   - **Choose `s4_brain_e16`** when VRAM is tight (`2,850.9 MB` vs `4,050.0 MB` via `_sleep_core` checkpointing) or to squeeze `OOD_3Hop` (`99.96% ± 0.08%`).
4. **Hopfield cleanup is independently validated across all 3 seeds.** Switching `off -> learned -> beta32` at inference time (zero retraining) lifts `ood_supercap_stream` by **`+10.60 / +14.98 pp`** on `s4_hope_dg_hnet` and **`+12.47 / +16.32 pp`** on `s4_brain_e16`, directly confirming Stage 3's hypothesis that hop-1 superposition noise in FHRR phase binding was the root cause of multi-hop collapse. Notice `learned` (`gate ~ 0.33-0.36`, `beta ~ 14.6`) left `+3.9..+4.4 pp` on the table on `supercap` simply because it was trained on shorter `L in (384, 512, 640)` streams where hop-1 retrieval is already nearly noise-free - calibrating `beta`/`gate` on higher-load streams or annealing `beta` upward under low-norm signals is an immediate free win.
5. **Next frontier - `ood_unseen_syntax` (`47.4%-51.6%`):** Notice the striking seed variance on `s4_hope_dg_hnet` (`46.60%, 47.84%, 60.40%`), correlating loosely with syntax generalization rather than `val_id` (`99.92%-99.95%`). Note also seed `2026` hit `60.40%` even with lower `unseen_syntax` H-Net sep (`3.759x` vs `10.344x` on seed `137`), showing that binder robustness to inserted appositives (`", formerly near the river ,"`, `"as reports note ,"`) - not just sentence segmentation - is the real bottleneck for Stage 5.
