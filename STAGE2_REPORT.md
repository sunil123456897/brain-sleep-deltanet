# Stage-2 Report: Continual Brain Torture Suite & `MultiDay-VarGap`

All numbers in this report come verbatim from [stage2_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage2_scoreboard.json) (7 models, updated `2026-12-25T20:45:02.110719+00:00`) and [stage2b_vargap_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage2b_vargap_scoreboard.json) (4 models, updated `2026-12-25T20:54:24.654045+00:00`). Zero fabricated or interpolated values are used.

## 1. Headline Result

Replacing Stage-1's fixed-offset conv stem and latent bottlenecks with a strictly causal, codebook-aligned **`NeuralTupleBindStem(max_window=12)`** + frozen **`BochnerFHRRBinder`** (zero `FACT_ID` hardcoding, pure query cross-entropy, differentiable day-to-day carries, strict `O(1)` memory) turned every metric upside down within the same 120-second RTX 5060 budget:

- **Stage-1 best `O(1)` model (`ctrl2_online_lora` / `cand1_lact_titans`):** `val_id 11.0% / 10.8%`, `oodE 10.7% / 8.6%`, `ood_3hop 11.9% / 6.0%`.
- **Stage-2 champion (`s2_hope_dg_sleep`, `0.57M` params, `600.1 KB` `O(1)` state):**
  - Standard & torture suite: `val_id 100.0%`, `ood_horizon (D=12) 98.0%`, `ood_supercap_24 (312 facts > d_k=256) 90.4%` (`91.8%` at `N=8`), `ood_multi_upd (4 writes/key) 100.0% Upd / 99.1% overall / 0.0% stale_upd`, `ood_unseen_ent 100.0%`, `ood_3hop 98.1%`, `ood_3hop_d12 74.4%`.
  - `MultiDay-VarGap` (`L_DAY=112`, random `0..2` internal BG gaps/fact): `val_id 99.9%`, `ood_horizon 98.3%`, `ood_unseen_ent 99.7%`, `OOD_3Hop 99.6%` (`overall 99.9%`).
- **Full-context oracle (`ctrl1_fullctx`, `0.98M`, `O(D)` memory)** was surpassed on every split in Stage-2A (`73.8%` vs `100.0%`) and **collapsed on `MultiDay-VarGap`** (`val_id 34.1%`, `ood_unseen_ent 1.6%`, `OOD_3Hop 9.4%`).

## 2. Environment & Exact Commands

- Hardware: NVIDIA GeForce RTX 5060 (8 GB Windows WDDM; hard cap `--vram-cap-mb 5500`)
- Software: Python `3.12.10`, `torch 2.11.0.dev20260112+cu130`, `numpy 2.2.6`, `pytest 9.0.2`
- Locked training config (both arenas): `--budget-sec 120 --batch-size 64 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42` (`train_sleep_steps=2`, `eval_sleep_steps=2`, `mem_batch_size=1`, BF16 autocast with FP32 internal memory states, `12,000` pre-generated train episodes per `D in {3, 4, 5}`, `D >= 24` eval chunk capped at `16`).

```powershell
# Invariants (Stage-1 preserved + Stage-2 suite)
$env:REQUIRE_ALL_MODELS = "1"
pytest -q tests/test_invariants.py
$env:REQUIRE_ALL_S2_MODELS = "1"
pytest -q tests/test_stage2_invariants.py

# Stage-2A: MultiDay-MemoryWorld + torture splits (7 models, strictly sequential)
python runner_s2.py --arena standard `
  --models ctrl1_fullctx s2_titans_delta s2_titans_mlp s2_cmu_sleep s2_hope_dg_sleep s2_sleepgate_cavity s2_brain_hybrid `
  --budget-sec 120 --batch-size 64 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results

# Stage-2B: MultiDay-VarGap (4 models, strictly sequential)
python runner_s2.py --arena vargap `
  --models ctrl1_fullctx s2_titans_delta s2_hope_dg_sleep s2_brain_hybrid `
  --budget-sec 120 --batch-size 64 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
```

Verification: `REQUIRE_ALL_S2_MODELS=1 pytest` passed `7 passed`; Stage-1 `tests/test_invariants.py` remained green (`30 passed, 1 skipped`). All runs had zero NaNs/Infs, peak VRAM `<= 4057.4 MB`, `steps >= 958`, and exact `O(1)` memory (`D=4 == D=12 == D=24`) on all 6 `s2_*` models. Timestamps: Stage-2A `2026-12-25T20:30:57Z..20:45:02Z`, Stage-2B `2026-12-25T20:48:02Z..20:54:24Z`.

## 3. Stage-2A Scoreboard (`MultiDay-MemoryWorld` + Torture Splits)

Note on `ood_multi_upd`: each of 3 `Upd` keys is overwritten **3 times** (4 distinct writes: `0->3->6->8` for 2 keys, `0->3->6->9` for 1 key). `targets` is the final value; `stale_targets` is the Day-0 original value. Both `stale_rate_upd` (`Upd` queries only) and `stale_rate_xhop_upd` (`XHop_Upd` query) are reported explicitly below.

| Model | Params | Steps | VRAM (MB) | `m4 / m12 / m24` (KB) | `wake / sleep / day` (ms) | `val_id` | `oodH` | `sc24` | `mUpd` (`Upd / ov / st_all`) | `oodE` | `3h4` | `3h12` | `tr_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_fullctx` | 0.98M | 4019 | 796.4 | 2.5 / 7.5 / 15.0 | 0.015 / 0.000 / 0.015 | 73.8% | 43.6% | 30.0% | 100.0% / 55.7% / 6.3% | 25.4% | 6.4% | 7.3% | 0.464 |
| `s2_titans_delta` | 0.57M | 2140 | 1281.1 | 128.0 / 128.0 / 128.0 | 3.468 / 0.000 / 3.468 | 100.0% | 87.7% | 55.8% | 100.0% / 94.8% / 0.5% | 100.0% | 92.6% | 40.9% | 0.001 |
| `s2_titans_mlp` | 0.57M | 958 | 4057.4 | 896.0 / 896.0 / 896.0 | 5.359 / 0.000 / 5.359 | 100.0% | 85.6% | 49.0% | 100.0% / 93.9% / 0.2% | 99.9% | 90.3% | 36.7% | 0.001 |
| `s2_cmu_sleep` | 0.62M | 2105 | 1383.6 | 128.0 / 128.0 / 128.0 | 2.599 / 0.916 / 3.515 | 100.0% | 88.2% | 58.0% | 99.9% / 94.4% / 1.3% | 100.0% | 93.4% | 45.6% | 0.001 |
| `s2_hope_dg_sleep` | 0.57M | 1227 | 2874.8 | 600.1 / 600.1 / 600.1 | 2.800 / 3.132 / 5.933 | 100.0% | 98.0% | 90.4% | 100.0% / 99.1% / 0.7% | 100.0% | 98.1% | 74.4% | 0.001 |
| `s2_sleepgate_cavity` | 0.55M | 1870 | 1228.1 | 321.9 / 321.9 / 321.9 | 3.048 / 1.316 / 4.364 | 92.4% | 93.1% | 26.8% | 93.9% / 92.9% / 2.6% | 92.7% | 88.3% | 87.6% | 0.489 |
| `s2_brain_hybrid` | 0.62M | 1111 | 2750.8 | 608.8 / 608.8 / 608.8 | 3.088 / 2.890 / 5.978 | 36.4% | 33.4% | 32.6% | 40.2% / 34.5% / 10.4% | 36.1% | 18.9% | 17.3% | 3.585 |

### Stage-2A Sub-Metric Breakdown (`Ret / Upd / XHop / XHop_Upd`)

| Model | `val_id` | `ood_horizon` (`D=12`) | `ood_supercap_24` (`D=24`) | `3h12` (`ov / 3h`) | `mUpd` (`st_upd / st_xupd`) | `stale` (`val / sc24`) |
|---|---|---|---|---:|---:|---:|
| `ctrl1_fullctx` | 100.0 / 99.2 / 35.8 / 33.1% | 20.7 / 80.9 / 34.9 / 27.0% | 4.1 / 55.8 / 31.6 / 25.3% | 35.7% / 7.3% | 0.0% / 25.3% | 8.4% / 7.2% |
| `s2_titans_delta` | 100.0 / 100.0 / 99.9 / 100.0% | 91.5 / 98.9 / 76.5 / 76.6% | 52.6 / 89.8 / 34.3 / 28.0% | 77.4% / 40.9% | 0.0% / 2.0% | 0.0% / 1.7% |
| `s2_titans_mlp` | 100.0 / 100.0 / 100.0 / 100.0% | 89.3 / 98.8 / 71.1 / 78.0% | 41.8 / 87.1 / 26.6 / 23.7% | 73.3% / 36.7% | 0.0% / 1.0% | 0.0% / 1.6% |
| `s2_cmu_sleep` | 100.0 / 100.0 / 100.0 / 99.9% | 94.0 / 99.0 / 76.0 / 75.2% | 56.6 / 91.6 / 34.6 / 32.3% | 77.4% / 45.6% | 0.0% / 5.3% | 0.0% / 2.9% |
| `s2_hope_dg_sleep` | 100.0 / 100.0 / 100.0 / 99.8% | 99.9 / 99.9 / 97.0 / 89.6% | 98.3 / 99.8 / 79.1 / 72.3% | 92.5% / 74.4% | 0.0% / 2.7% | 0.0% / 1.0% |
| `s2_sleepgate_cavity` | 95.8 / 93.3 / 90.3 / 85.9% | 94.3 / 95.3 / 90.7 / 90.2% | 1.2 / 63.1 / 18.7 / 19.0% | 90.8% / 87.6% | 0.0% / 10.3% | 8.1% / 4.6% |
| `s2_brain_hybrid` | 43.6 / 41.1 / 28.7 / 24.2% | 40.8 / 40.0 / 23.4 / 21.0% | 40.1 / 41.1 / 20.3 / 21.7% | 30.7% / 17.3% | 8.3% / 16.7% | 24.8% / 21.5% |

## 4. Stage-2B Scoreboard (`MultiDay-VarGap`, `L_DAY=112`)

Every fact inserts `0..2` random `BG` tokens independently in each of 3 internal gaps (`[FACT, <0..2 BG>, s, <0..2 BG>, r, <0..2 BG>, o]`, span `4..10`), breaking fixed-offset 4-tap convs. `vargap_ood_3hop` spans Days `1 -> 3 -> 5` (`D=6`).

| Model | Params | Steps | VRAM (MB) | `m4 / m12` (KB) | `wake / sleep / day` (ms) | `val_id` | `oodH` | `oodE` | `3Hop` (`ov`) | `val stale` | `tr_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_fullctx` | 0.98M | 2620 | 1080.6 | 3.5 / 10.5 | 0.017 / 0.000 / 0.017 | 34.1% | 22.7% | 1.6% | 9.4% (23.1%) | 36.1% | 2.349 |
| `s2_titans_delta` | 0.57M | 1953 | 1641.6 | 128.0 / 128.0 | 3.478 / 0.000 / 3.478 | 100.0% | 95.5% | 100.0% | 99.9% (99.8%) | 0.0% | 0.000 |
| `s2_hope_dg_sleep` | 0.57M | 1158 | 3151.5 | 600.1 / 600.1 | 2.879 / 3.036 / 5.915 | 99.9% | 98.3% | 99.7% | 99.6% (99.9%) | 0.2% | 0.003 |
| `s2_brain_hybrid` | 0.62M | 1054 | 2975.1 | 608.8 / 608.8 | 3.068 / 2.725 / 5.793 | 76.3% | 75.1% | 75.6% | 64.8% (73.6%) | 15.3% | 1.584 |

## 5. Sleep-Time Scaling Curves (`sleep_steps = 0, 1, 2, 4, 8`)

### Stage-2A Sleep Curves

#### `s2_cmu_sleep` (single `128 KB` delta matrix)
| `N` | `day_ms` | `val_id` | `sc24` | `sc24 Ret` | `sc24 Upd` | `sc24 XHop` | `mUpd ov` | `mUpd Upd` | `mUpd st_all` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.58 | 98.4% | 72.0% | 86.9% | 93.3% | 46.1% | 92.4% | 97.3% | 4.9% |
| 1 | 3.08 | 100.0% | 64.4% | 68.9% | 93.8% | 39.8% | 95.2% | 99.9% | 1.8% |
| 2 | 3.52 | 100.0% | 58.0% | 56.6% | 91.6% | 34.6% | 94.4% | 99.9% | 1.3% |
| 4 | 4.40 | 100.0% | 52.0% | 46.0% | 88.3% | 29.2% | 92.7% | 99.9% | 1.1% |
| 8 | 6.15 | 100.0% | 49.1% | 40.1% | 87.3% | 27.3% | 92.0% | 99.9% | 1.0% |

#### `s2_hope_dg_sleep` (8-expert DG-MoE Neocortex, `600.1 KB`)
| `N` | `day_ms` | `val_id` | `sc24` | `sc24 Ret` | `sc24 Upd` | `sc24 XHop` | `mUpd ov` | `mUpd Upd` | `mUpd st_all` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.79 | 96.0% | 36.5% | 22.9% | 77.4% | 15.7% | 74.8% | 97.9% | 4.0% |
| 1 | 4.45 | 100.0% | 86.7% | 95.6% | 99.8% | 70.2% | 98.9% | 100.0% | 0.4% |
| 2 | 5.96 | 100.0% | 90.4% | 98.3% | 99.8% | 79.1% | 99.1% | 100.0% | 0.7% |
| 4 | 8.85 | 100.0% | 91.4% | 98.6% | 99.9% | 80.3% | 99.4% | 100.0% | 0.2% |
| 8 | 14.60 | 100.0% | 91.8% | 98.6% | 99.8% | 80.8% | 99.5% | 100.0% | 0.2% |

#### `s2_sleepgate_cavity` (`K_fac=160` FHRR factor bank, `321.9 KB`)
| `N` | `day_ms` | `val_id` | `sc24` | `sc24 Ret` | `sc24 Upd` | `sc24 XHop` | `mUpd ov` | `mUpd Upd` | `mUpd st_all` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.02 | 92.2% | 28.5% | 3.1% | 65.3% | 19.4% | 92.6% | 93.9% | 3.3% |
| 1 | 3.67 | 92.3% | 26.9% | 1.1% | 63.6% | 18.7% | 92.7% | 93.9% | 2.9% |
| 2 | 4.28 | 92.4% | 26.8% | 1.2% | 63.1% | 18.7% | 92.9% | 93.9% | 2.6% |
| 4 | 5.54 | 92.5% | 25.8% | 1.2% | 59.1% | 19.1% | 92.9% | 93.9% | 2.4% |
| 8 | 7.96 | 92.7% | 25.3% | 1.3% | 57.4% | 19.1% | 92.9% | 93.9% | 2.3% |

#### `s2_brain_hybrid` (`K_hip=64` bank + 8-expert DG-MoE, `608.8 KB`)
| `N` | `day_ms` | `val_id` | `sc24` | `sc24 Ret` | `sc24 Upd` | `sc24 XHop` | `mUpd ov` | `mUpd Upd` | `mUpd st_all` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.07 | 35.9% | 12.7% | 1.6% | 19.0% | 16.8% | 19.8% | 40.2% | 5.3% |
| 1 | 4.89 | 36.6% | 32.9% | 40.4% | 41.2% | 20.8% | 34.6% | 40.3% | 10.3% |
| 2 | 5.86 | 36.4% | 32.6% | 40.1% | 41.1% | 20.3% | 34.5% | 40.2% | 10.4% |
| 4 | 7.46 | 36.3% | 32.3% | 40.2% | 40.9% | 20.1% | 34.3% | 40.2% | 9.8% |
| 8 | 10.96 | 36.0% | 32.0% | 40.1% | 40.8% | 19.3% | 34.3% | 40.2% | 9.7% |

### Stage-2B VarGap Sleep Curves

#### `s2_hope_dg_sleep`
| `N` | `day_ms` | `vargap_val_id` | `val Ret` | `val Upd` | `vargap_oodH` | `oodH Ret` | `oodH Upd` | `oodH XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.78 | 97.8% | 99.6% | 98.6% | 75.1% | 80.7% | 95.2% | 57.9% |
| 1 | 4.45 | 99.8% | 100.0% | 99.9% | 97.4% | 98.9% | 100.0% | 95.6% |
| 2 | 5.93 | 99.9% | 100.0% | 99.9% | 98.3% | 99.4% | 100.0% | 96.9% |
| 4 | 9.73 | 99.9% | 100.0% | 99.9% | 98.7% | 99.6% | 100.0% | 97.4% |
| 8 | 14.75 | 99.9% | 100.0% | 99.9% | 98.7% | 99.7% | 100.0% | 97.3% |

#### `s2_brain_hybrid`
| `N` | `day_ms` | `vargap_val_id` | `val Ret` | `val Upd` | `vargap_oodH` | `oodH Ret` | `oodH Upd` | `oodH XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.06 | 74.7% | 81.8% | 77.5% | 25.2% | 4.6% | 45.9% | 27.6% |
| 1 | 4.85 | 76.2% | 81.8% | 81.2% | 75.6% | 82.3% | 80.6% | 67.8% |
| 2 | 5.85 | 76.3% | 81.6% | 81.2% | 75.1% | 82.2% | 80.4% | 66.6% |
| 4 | 7.55 | 76.0% | 81.5% | 81.3% | 74.4% | 82.0% | 80.4% | 65.1% |
| 8 | 12.17 | 75.8% | 81.5% | 81.1% | 73.4% | 82.0% | 80.7% | 62.7% |

## 6. Key Scientific Findings

1. **Capacity x Sleep Phase Transition (`s2_cmu_sleep` vs `s2_hope_dg_sleep`):**
   This is the sharpest mechanistic finding of Stage-2. On `ood_supercap_24` (312 facts > `d_k=256`):
   - Single-matrix `s2_cmu_sleep` (`128 KB`) starts higher at `N=0` (`72.0%`, `Ret 86.9%`), then **degrades monotonically by `-22.9 pp`** as sleep cycles climb (`72.0% -> 64.4% -> 58.0% -> 52.0% -> 49.1%`, `Ret 86.9% -> 40.1%`). Repeatedly sharpening overloaded facts inside one sub-capacity matrix amplifies overwrite crosstalk and erases Day-0 memories.
   - 8-expert DG-MoE `s2_hope_dg_sleep` (`600.1 KB`, `1,024` effective key dims) flips the sign completely: **`+55.3 pp` monotonic gain** across `N=0..8` (`36.5% -> 86.7% -> 90.4% -> 91.4% -> 91.8%`, `Ret 22.9% -> 98.6%`, `Upd 77.4% -> 99.8%`, `XHop 15.7% -> 80.8%`), plus **`mUpd_ov 74.8% -> 99.5%`** (`st_all 4.0% -> 0.2%`) and **`vargap_oodH 75.1% -> 98.7%`**. Sleep-time compute only pays off monotonically when Neocortex has spare orthogonal capacity (sparse DG-MoE) to separate consolidated traces.

2. **Exact-Slot Precision vs. Hard Capacity Cliff (`s2_sleepgate_cavity`):**
   `s2_sleepgate_cavity` (`0.55M`, `321.9 KB`) posted the **highest `ood_3hop_d12` score of all 7 models (`87.6%`, `ov 90.8%`)**, beating even `s2_hope_dg_sleep` (`74.4%`), because exact FHRR slot storage incurs zero linear-superposition crosstalk on long 3-hop chains. Yet on `ood_supercap_24` (`312` facts vs `K_fac=160` slots), it collapsed to **`26.8%` overall (`Ret 1.2%`, `Upd 63.1%`)**: once the slot bank overflows, Day-0 facts are evicted outright while recent updates survive (`sc24` degrades slightly from `28.5%` to `25.3%` as `N=0->8`).

3. **Variable-Gap Binding Breaks Full-Context Attention (`ctrl1_fullctx`):**
   On `MultiDay-VarGap`, `ctrl1_fullctx` dropped from `val_id 73.8% -> 34.1%`, `ood_unseen_ent 25.4% -> 1.6%`, and `OOD_3Hop 9.4%` (`tr_loss=2.349`, `stale=36.1%`) even though it ran `2,620` steps (`1.3x-2.5x` more steps than the `s2_*` models). Variable `0..2` internal BG gaps completely break fixed-offset `LocalContextStem(k=4)` tuple binding, whereas `NeuralTupleBindStem(max_window=12)` + `BochnerFHRRBinder` achieved near-perfect zero-shot accuracy (`s2_titans_delta`: `100.0% / 95.5% / 100.0% / 99.9%`; `s2_hope_dg_sleep`: `99.9% / 98.3% / 99.7% / 99.6%`).

4. **Linear Delta Beats Nonlinear MLP Memory Under Equal Wall-Clock (`s2_titans_delta` vs `s2_titans_mlp`):**
   `s2_titans_mlp` (`896.0 KB`, `4,057.4 MB` VRAM, `958` steps) matched `s2_titans_delta` on `val_id` (`100.0%`) but trailed it on every torture split (`oodH 85.6% vs 87.7%`, `sc24 49.0% vs 55.8%`, `3h4 90.3% vs 92.6%`, `3h12 36.7% vs 40.9%`) at `3.2x` the VRAM and `7x` the memory state. When keys are already lifted into Bochner-FHRR phase space, a linear delta-rule associative matrix beats a 2-layer MLP memory on both speed and generalization.

5. **`s2_brain_hybrid` Variance / Optimization Diagnosis:**
   On Stage-2A (`seed=42`, `1,111` steps), `s2_brain_hybrid` stayed in an under-trained saddle (`tr_loss=3.585`, `val_id 36.4%`, `val stale 24.8%`, `sc24 32.6%`). On Stage-2B VarGap (exact same code and hyperparameters, `1,054` steps), it broke out sharply to **`val_id 76.3%`, `oodH 75.1%`, `oodE 75.6%`, `OOD_3Hop 64.8%` (`ov 73.6%`)** - `+42.2 pp` above `ctrl1_fullctx` - with sleep scaling jumping **`vargap_oodH: 25.2% -> 75.6%` (`+50.4 pp`, `Ret 4.6% -> 82.3%`)** from a single sleep cycle.
   - *Verified fact:* the architecture itself is capable of `>75%` VarGap generalization and strong sleep-driven transfer from Hippocampus to Neocortex.
   - *Hypothesis (needs multi-seed ablation):* jointly optimizing a discrete top-16 slot-bank Hippocampus (with `0.15` train-only slot dropout), a `conf_hip` blend gate, and a DG-MoE Neocortex from pure query CE creates a fragile early-training saddle within `~1,100` steps - unlike `s2_hope_dg_sleep`, whose smooth matrix Hippocampus (`M_hip`) converged cleanly on both arenas (`tr_loss 0.001 / 0.003`).

## 7. Stage-2 Limitations & Stage-3 Next Steps

- **Single seed (`seed=42`):** run `3-5` seeds on `s2_hope_dg_sleep`, `s2_sleepgate_cavity`, and `s2_brain_hybrid` to quantify optimization variance (especially `s2_brain_hybrid`).
- **Push past `D=24` and harder semantics:** `s2_hope_dg_sleep` has `1,024` effective key dims across `E=8` experts, so test `D=48..100` (`600-1,300` facts/ep), natural-language or ambiguous token syntax, and noisy/irrelevant multi-entity relations.
- **Next hybrid architecture:** pair **`s2_hope_dg_sleep`**'s smooth matrix Hippocampus + DG-MoE Neocortex (for `100%` reliability and `+55.3 pp` super-capacity sleep scaling) with **`s2_sleepgate_cavity`**'s zero-crosstalk hollow-cavity readout or higher expert count (`E=16`, `d_k=128`) to close the last gap on `ood_3hop_d12` (`74.4% -> 90%+`) without inheriting the slot-bank capacity cliff.
