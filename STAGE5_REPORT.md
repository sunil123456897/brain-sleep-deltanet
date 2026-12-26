# Stage-5 Report: Syntax-Invariant Binding, Decoupled Hopfield Reader, Galen STC Ablation & Extreme Horizon (`L=5120`)

All numbers in this report come verbatim from [stage5_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage5_scoreboard.json) (Stage-5A wall-clock, 4 models, updated `2026-12-26T17:24:52.104308+00:00`, `76,763 B`) and [stage5b_multiseed_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage5b_multiseed_scoreboard.json) (Stage-5B step-matched 3-seed finalist showdown, 2 models x 3 seeds x 1,200 steps, updated `2026-12-26T17:57:31.134739+00:00`, `117,217 B`). Zero fabricated or interpolated numbers are used.

## 1. Headline Result

Stage 5 cracked the last open frontier of `ContinualProseWorld` (`ood_unseen_syntax`, `47.4%-51.6%` in Stage 4B) purely architecturally with zero exposure to unseen grammar templates during training, while pushing strict `O(1)` continual memory out to **`L=5120` (`500` facts, `112` entities, `24` updates - 10x training length)**:

- **Stage-4B -> Stage-5B Champion (`s4_brain_e16` -> `s5_brain_e16`, `1,200` steps x seeds `42, 137, 2026`, `mean ± std_sample (ddof=1)`):**
  - `val_id`: `99.92% ± 0.09%` -> **`99.99% ± 0.01%`** (`Ret 100.00%`, `Upd 100.00%` `0.00%` stale, `XHop 99.97%`, `XHop_Upd 100.00%` `0.00%` stale)
  - `ood_long_stream (L=1536)`: `98.48% ± 0.17%` -> **`99.25% ± 0.28%`**
  - `ood_supercap_stream (L=2560, 260 facts)`: `84.75% ± 1.01%` -> **`89.00% ± 1.54%`** (`89.98% ± 1.61%` w/ `beta32`, `+19.00 pp` over `off`)
  - **`ood_extreme_5120 (L=5120, 500 facts)`**: **`71.90% ± 4.92%`** (`Upd 99.89%`, `XHop_Upd 92.33%`, `75.47% ± 4.88%` w/ `beta32`, `+20.64 pp` over `off`)
  - `ood_unseen_ent`: `99.67% ± 0.06%` -> **`99.95% ± 0.02%`**
  - **`ood_unseen_syntax` (zero-shot unseen grammar + appositives)**: `47.37% ± 1.30%` -> **`95.25% ± 2.28%`** (`94.36%, 97.84%, 93.56%`; **`+47.88 pp`!**)
  - `OOD_3Hop`: `99.96% ± 0.08%` -> **`100.00% ± 0.00%`** (`99.98% ± 0.04%` overall)
  - Peak VRAM: **`3,021.1 ± 0.5 MB`** (`1,198 MB` lower than `s5_hope_dg_hnet`) | State: **`1,136.69 KB` exact `O(1)` (`L=512 == 1536 == 2560 == 5120`)**.
- **Sleep-time scaling at `L=5120` (Stage-5A `s5_brain_e16`, `721` steps):** `N=0: 39.0%` -> `N=2: 63.8%` -> **`N=8: 74.9%` (`+35.9 pp` from inference-time sleep alone!)**.
- **Galen `STC` negative ablation (`s5_hope_dg_hnet_stc`):** Counterfactual `A - B` proved `STC` genuinely erased consolidated traces from `m_hip` (`||m_hip||`: `2.18 -> 1.68` on `val_id`, `4.46 -> 3.69` on `scap`), yet degraded `scap` (`-4.35 pp`), `x5120` (`-7.50 pp`), and `syn` (`-29.24 pp`), so STC is **rejected** for the main architecture.

## 2. Three Root Causes & Architectural Fixes

1. **Binder exact-offset overfitting (`ChunkBidirectionalProseBinder` -> `SyntaxInvariantProseBinder`, `common.py:1076-1311`):**
   - Removed `Conv1d(k=5)`, `RoPE`, and 29-entry `rel_bias`.
   - Replaced with `DirectionalEntityALiBiBlock`: separate L/R learnable monotonic token-distance and **exclusive interior entity-count** slopes (so the nearest entity stays at `ent_dist = 0` even across a 6-token appositive clause `, formerly near the river ,`), per-head barrier gates, soft-capped H-Net barrier (`bar_cap=2.5`) with train-only `bar_drop=0.25`.
   - Added token-conditioned L/R direction head `uv_dir_head(h_f)`, bounded content dot `4 * tanh(raw_dot / 4)`, and strict entity-manifold target penalty `-25 * relu(0.75 - cb_e)` so `(u, v)` never snap onto filler words (`is`, `,`, `formerly`).
2. **Hidden stream-drift bug in Stage-4 query reader (`HopfieldLateralScanReader` -> `HopfieldLateralScanReaderV2`, `common.py:1314-1481`):**
   - Previously `rel_gate` read `embedder.word_embed.detach()`, so drift of distractor words (`report`, `tell`, `me`) inside the prose stream occasionally pushed them above zero in the query detector, hallucinating an extra hop across ALL query types equally (`Ret≈Upd≈XHop≈16%`).
   - Fixed by giving `HopfieldLateralScanReaderV2` a decoupled conservative detector table `det_emb` (`std=0.05`, `rel_gate.bias=-1.5`) mapped with frozen `ent_codebook` for entities. Drift immunity verified by test: perturbing `embedder.word_embed += 10 * randn` produces exact `0.0` change in `det_embed` and `total_rel`.
3. **Adaptive high-SNR Modern Hopfield cleanup init:**
   - Warm-started `hopfield_gate = +1.5` (`sigmoid` converges to `0.608-0.685`), `hopfield_beta = 24.0` (converges to `22.39-22.97`), and `conf_gate = sigmoid(10 * (max_sim - 0.35))`, closing the Stage-4 gap between `learned` and `beta32` on `L=2560` (`89.00%` vs `89.98%`, `< 1.0 pp` gap).

All float-masked attention remains strictly inside `torch.amp.autocast(device.type, enabled=False)` FP32 (preventing SM 12.0 BF16 SDPA collapse). All Stage 1-4 files, tests, and JSON scoreboards remain untouched.

## 3. Environment & Exact Commands

- Hardware: NVIDIA GeForce RTX 5060 (8 GB Windows WDDM; hard cap `--vram-cap-mb 5500`)
- Software: Python `3.12.10`, `torch 2.11.0.dev20260112+cu130`, `numpy 2.2.6`, `pytest 9.0.2`

```powershell
# All 5 invariant suites (Stages 1..5)
$env:REQUIRE_ALL_S5_MODELS = "1"
pytest -q tests/test_invariants.py tests/test_stage2_invariants.py tests/test_stage3_invariants.py tests/test_stage4_invariants.py tests/test_stage5_invariants.py

# Stage-5A: wall-clock tournament (4 models, strictly sequential)
python -X utf8 runner_s5.py --mode wallclock --budget-sec 210 --batch-size 48 --lr 3e-3 --seeds 42 `
  --models s5_hope_dg_fixed s5_hope_dg_hnet s5_hope_dg_hnet_stc s5_brain_e16

# Stage-5B: step-matched 3-seed finalist showdown (1,200 steps x seeds 42, 137, 2026)
python -X utf8 runner_s5.py --mode multiseed --max-steps 1200 --budget-sec 900 --batch-size 48 --lr 3e-3 --seeds 42 137 2026 `
  --models s5_hope_dg_hnet s5_brain_e16
```

Verification: `56 passed, 1 skipped in 52.69s`; zero NaNs/Infs; all `peak_vram_mb <= 4554.6 MB`; exact `O(1)` memory (`mem_kb_512 == mem_kb_1536 == mem_kb_2560 == mem_kb_5120`) on all 4 Stage-5A and 6 Stage-5B runs; all 6 Stage-5B runs executed exact `steps == 1200`.

## 4. Stage-5A Wall-Clock Tournament (`results/stage5_scoreboard.json`)

| Model | Params | Steps | VRAM (MB) | State `512..5120` (KB) | `w / s / str` (ms) | `val_id` | `long` | `scap` | `x5120` (`R/U/X/XU`) | `oodE` | `syn` | `3Hop` | `tr / val` loss | `lr_stc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s5_hope_dg_fixed` | 664,585 | 1230 | 3956.1 | 608.41 | 22.79 / 18.26 / 41.05 | 100.00% | 99.44% | 88.20% | 66.30% (58.0/100.0/33.3/89.0) | 99.92% | **93.80%** | 99.73% | 0.0010 / 0.0009 | - |
| `s5_hope_dg_hnet` | 763,158 | 1124 | 4221.5 | 608.41 | 28.74 / 21.69 / 50.43 | 100.00% | 99.16% | 87.50% | 66.30% (50.7/100.0/38.7/95.0) | 99.92% | 89.08% | 100.00% | 0.0007 / 0.0009 | - |
| `s5_hope_dg_hnet_stc` | 763,159 | 1008 | 4554.6 | 608.41 | 28.70 / 37.30 / 66.00 | 99.95% | 98.88% | 83.15% | 58.80% (39.0/99.7/27.3/90.0) | 100.00% | 59.84% | 100.00% | 0.0022 / 0.0031 | 0.177 |
| `s5_brain_e16` | 804,386 | 721 | **3020.8** | 1136.69 | 28.20 / 29.20 / 57.40 | 100.00% | 98.80% | 85.70% | 63.80% (45.0/99.7/37.7/91.0) | 99.90% | 92.50% | 100.00% | 0.0025 / 0.0039 | - |

### Stage-5A Zero-Retrain Hopfield Cleanup (`off -> learned -> beta32`)

| Model (`gate_sig / beta`) | `scap (L=2560)` | `x5120 (L=5120)` | `OOD_3Hop` |
|---|---|---|---|
| `s5_hope_dg_fixed` (`0.608 / 22.39`) | `70.55% -> 88.20% -> 88.55%` | `52.90% -> 66.30% -> 71.00%` | `97.73% -> 99.73% -> 99.87%` |
| `s5_hope_dg_hnet` (`0.662 / 22.54`) | `70.15% -> 87.50% -> 88.30%` | `51.90% -> 66.30% -> 69.90%` | `99.20% -> 100.00% -> 100.00%` |
| `s5_hope_dg_hnet_stc` (`0.630 / 22.58`) | `65.3% -> 83.15% -> 84.0%` | `47.4% -> 58.80% -> 61.8%` | `98.5% -> 100.00% -> 100.00%` |
| `s5_brain_e16` (`0.685 / 23.0`) | `67.0% -> 85.70% -> 86.8%` | `48.5% -> 63.80% -> 67.5%` | `97.5% -> 100.00% -> 100.00%` |

### Stage-5A Sleep-Time Scaling Curves (`N = 0, 1, 2, 4, 8`)

| Model | Split | `N=0` | `N=1` | `N=2` | `N=4` | `N=8` | Gain `N=0->8` |
|---|---|---:|---:|---:|---:|---:|---:|
| `s5_hope_dg_fixed` | `scap (2560)` | 61.60% | 82.95% | 88.20% | 90.45% | 91.70% | `+30.10 pp` |
| `s5_hope_dg_fixed` | `x5120 (5120)` | 40.00% | 60.70% | 66.30% | 68.60% | 70.10% | `+30.10 pp` |
| `s5_hope_dg_hnet` | `scap (2560)` | 62.90% | 82.85% | 87.50% | 90.75% | 92.90% | `+30.00 pp` |
| `s5_hope_dg_hnet` | `x5120 (5120)` | 38.80% | 60.70% | 66.30% | 70.70% | 72.00% | `+33.20 pp` |
| `s5_hope_dg_hnet_stc` | `scap (2560)` | 62.40% | 77.95% | 83.15% | 86.50% | 87.70% | `+25.30 pp` |
| `s5_hope_dg_hnet_stc` | `x5120 (5120)` | 39.50% | 54.80% | 58.80% | 61.10% | 61.10% | `+21.60 pp` |
| `s5_brain_e16` | `scap (2560)` | 62.80% | 79.80% | 85.70% | 89.50% | 91.40% | `+28.60 pp` |
| `s5_brain_e16` | `x5120 (5120)` | 39.00% | 55.40% | 63.80% | 72.10% | **74.90%** | **`+35.90 pp`** |

### Stage-5A Galen `STC` Counterfactual `A - B` Diagnostics (`N=2` vs `N=0`)

| Model | `val_id` `||m_hip|| N0 / N2 / d_hip / ||m_neo|| N2` | `scap` `||m_hip|| N0 / N2 / d_hip / ||m_neo|| N2` |
|---|---|---|
| `s5_hope_dg_fixed` | `2.111 / 2.111 / 0.000 / 5.428` | `4.379 / 4.379 / 0.000 / 14.524` |
| `s5_hope_dg_hnet` | `2.346 / 2.346 / 0.000 / 5.329` | `4.648 / 4.648 / 0.000 / 13.266` |
| **`s5_hope_dg_hnet_stc`** | **`2.180 / 1.677 / 0.555 / 5.048`** | **`4.463 / 3.688 / 0.937 / 12.143`** |
| `s5_brain_e16` | `2.22 / 2.22 / 0.000 / 4.96` | `4.46 / 4.46 / 0.000 / 11.89` |

`s5_hope_dg_hnet_stc` genuinely unloaded `m_hip` (`lr_stc=0.177`, `d_hip=0.555 / 0.937`), proving the Galen transfer mechanism fired as coded. However, subtracting traces from the fast-weight buffer also reduced associative redundancy and weakened generalization (`scap -4.35 pp`, `x5120 -7.50 pp`, `syn -29.24 pp`, `total_rel syn = 1.36/2.37`). Decision: **drop STC** from the core continual architecture.

## 5. Stage-5B Step-Matched 3-Seed Finalist Showdown (`results/stage5b_multiseed_scoreboard.json`)

Exact `1,200` steps x seeds `42, 137, 2026`, `mean ± std_sample (ddof=1)`:

| Metric | `s5_hope_dg_hnet` (`763,158` params) | **`s5_brain_e16`** (`804,386` params) |
|---|---:|---:|
| State `512 / 5120` (KB) | **608.41 / 608.41** | 1136.69 / 1136.69 |
| Train time (s) | **221.4 ± 4.1** | 350.0 ± 8.6 |
| Peak VRAM (MB) | 4219.3 ± 3.6 | **3021.1 ± 0.5** |
| `wake / sleep / stream` (ms) | **30.12 / 19.80 / 49.93** | 29.45 / 29.16 / 58.61 |
| `val_id` | 99.99% ± 0.01% (`99.98, 100.0, 100.0`) | **99.99% ± 0.01%** (`100.0, 99.98, 100.0`) |
| `val_id` `Ret / Upd / XHop / XUpd` | `99.97 / 100.00 / 100.00 / 100.00%` | **`100.00 / 100.00 / 99.97 / 100.00%`** |
| `val_id` `stale_upd / stale_xupd` | `0.00% / 0.00%` | **`0.00% / 0.00%`** |
| `ood_long_stream` (`L=1536`) | 99.05% ± 0.31% (`99.32, 98.72, 99.12`) | **99.25% ± 0.28%** (`99.28, 98.96, 99.52`) |
| `ood_supercap_stream` (`L=2560`) | 84.18% ± 2.28% (`86.8, 83.1, 82.65`) | **89.00% ± 1.54%** (`90.3, 87.3, 89.4`) |
| `ood_extreme_5120` (`L=5120`) | 65.80% ± 3.87% (`70.1, 62.6, 64.7`) | **71.90% ± 4.92%** (`73.9, 66.3, 75.5`) |
| `x5120` `Ret / Upd / XHop / XUpd` | `54.00 / 99.89 / 35.33 / 90.33%` | **`61.33 / 99.89 / 47.67 / 92.33%`** |
| `ood_unseen_ent` | **99.99% ± 0.02%** (`99.96, 100.0, 100.0`) | 99.95% ± 0.02% (`99.96, 99.96, 99.92`) |
| **`ood_unseen_syntax`** | 82.75% ± 22.44% (`56.84, 95.84, 95.56`) | **95.25% ± 2.28%** (`94.36, 97.84, 93.56`) |
| `OOD_3Hop` (`overall`) | **100.00% ± 0.00%** (`99.98% ± 0.04%`) | **100.00% ± 0.00%** (`99.98% ± 0.04%`) |
| Hopfield `off -> learned -> beta32` (`scap`) | `68.52% -> 84.18% -> 86.17%` | **`70.98% -> 89.00% -> 89.98%`** |
| Hopfield `off -> learned -> beta32` (`x5120`) | `52.37% -> 65.80% -> 68.53%` | **`54.83% -> 71.90% -> 75.47%`** |
| Hopfield `gate_sig / beta` | `0.635 / 22.46` | `0.652 / 22.46` |
| `q_reader_total_rel` `syn` (`1h / 2h`) | `1.158 / 2.166` (seed 42 drifted) | **`0.991 / 1.988`** |
| H-Net `sep` (`val / syn`) | `1.651 ± 0.618x / 1.756 ± 0.885x` | **`4.992 ± 2.882x / 4.642 ± 2.530x`** |

### Stage-5B Per-Template `ood_unseen_syntax` Breakdown (3-Seed Mean)

| Template | `s5_hope_dg_hnet` (`Ret / Upd / stale`) | **`s5_brain_e16`** (`Ret / Upd / stale`) |
|---|---|---|
| `tpl0` (`today , ...`) | `85.0% / 83.9% / 2.3%` | **`96.8% / 96.7% / 3.3%`** |
| `tpl1` (`note that {s/o} , formerly near the river , ...`) | `85.1% / 78.6% / 9.4%` | **`95.1% / 88.4% / 11.6%`** |
| `tpl2` (`in {o} , as reports note , ...`) | `84.3% / 75.5% / 11.2%` | **`99.6% / 91.1% / 8.5%`** |
| `tpl3` (`note that {o/s} currently ...`) | `85.6% / 83.4% / 5.4%` | **`99.4% / 93.5% / 6.5%`** |
| `upd_frame0` / `upd_frame1` | `79.2% (8.5%) / 81.5% (5.7%)` | **`90.6% (9.4%) / 94.3% (5.5%)`** |

Note on variance: `s5_hope_dg_hnet` achieved `95.84%` and `95.56%` on seeds `137` and `2026`, but seed `42` suffered mild `det_emb` drift on unseen query wrapper words (`syn=56.84%`, `total_rel=1.158/2.166`). `s5_brain_e16` showed zero drift across all 3 seeds (`total_rel=0.991/1.988`, `syn 95.25% ± 2.28%`), clearly winning Stage 5 across `ood_unseen_syntax`, `ood_supercap_stream`, `ood_extreme_5120`, `ood_long_stream`, H-Net separation, and VRAM.

## 6. Next Stage

`ContinualProseWorld` is now effectively solved across ID, updates, multi-hop, unseen entities, unseen grammar + appositives (`95.25%`), and extreme `O(1)` continual horizons (`L=5120`, `74.9% @ N=8`). **Stage 6 (`BrainLM`)** graduates this continual architecture from synthetic 116-word QA to real autoregressive open-domain English prose (`fineweb-edu`, local cache).
