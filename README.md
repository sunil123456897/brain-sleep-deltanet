# Continual Brain Architecture Elimination Tournament (Stages 1-3)

Benchmarking continual, fast-weight, and offline-sleeping `O(1)` memory architectures under identical wall-clock budgets, frozen entity-codebook zero-shot evaluation, and zero-cheat invariants across `MultiDay-MemoryWorld` (Stage 1-2A), `MultiDay-VarGap` (Stage 2B), and raw natural-English `ContinualProseWorld` (Stage 3).

## Headline Stage-3 Result (`ContinualProseWorld`)

Full Stage-3 analysis, sub-metrics, H-Net boundary telemetry, and sleep-scaling curves live in [STAGE3_REPORT.md](file:///e:/эксперименты/Мозг/STAGE3_REPORT.md), backed verbatim by [stage3_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage3_scoreboard.json) (RTX 5060, `150s`, `batch_size=48`, `lr=3e-3`, `seed=42`, zero structural tags, zero OOV words, strict `O(1)` memory):

| Stage-3 Model | Params | Steps | VRAM (MB) | `m512/1536/2560` (KB) | `val_id` | `long` | `scap` | `oodE` | `syn` | `3Hop` (`ov`) | H-Net `sep` (`val / syn`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s3_ctrl0_swa` | 1.05M | 8678 | 317.8 | 0.0 / 0.0 / 0.0 | 32.4% | 12.1% | 6.7% | 2.6% | 15.2% | 25.3% (25.1%) | - |
| `s3_ctrl1_fullctx` (`O(D)`) | 1.05M | 3601 | 1172.3 | 4.0 / 12.0 / 20.0 | 54.9% | 19.2% | 8.1% | 16.0% | 32.8% | 45.6% (46.6%) | - |
| `s3_titans_delta` | 0.89M | 1977 | 1810.5 | 128.0 / 128.0 / 128.0 | 79.5% | 36.5% | 20.0% | 79.9% | 38.6% | 59.6% (70.3%) | - |
| `s3_hope_dg_fixed` | 0.89M | 1350 | 3011.9 | 608.2 / 608.2 / 608.2 | 82.8% | 64.1% | 46.9% | 83.6% | 8.8% | 29.2% (68.6%) | - |
| `s3_hope_dg_hnet` | 0.99M | 941 | 4212.2 | 608.4 / 608.4 / 608.4 | 84.4% | 67.5% | 56.0% | 84.6% | 25.4% | 51.7% (75.2%) | 3.17x / 3.21x |
| `s3_brain_e16` | 1.03M | 488 | 1489.3 | 1136.7 / 1136.7 / 1136.7 | 83.2% | 64.2% | 47.9% | 81.2% | 36.0% | 58.9% (75.7%) | 3.00x / 5.68x |

```powershell
# Reproduce Stage-3 invariants and sequential GPU tournament
$env:REQUIRE_ALL_S3_MODELS = "1"; pytest -q tests/test_stage3_invariants.py
python runner_s3.py --models s3_ctrl0_swa s3_ctrl1_fullctx s3_titans_delta s3_hope_dg_fixed s3_hope_dg_hnet `
  --budget-sec 150 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
python runner_s3.py --models s3_brain_e16 `
  --budget-sec 150 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
```

---

## Headline Stage-2 Breakthrough

Full Stage-2 analysis, sub-metrics, and sleep-scaling curves live in [STAGE2_REPORT.md](file:///e:/эксперименты/Мозг/STAGE2_REPORT.md), backed verbatim by [stage2_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage2_scoreboard.json) and [stage2b_vargap_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage2b_vargap_scoreboard.json) (RTX 5060, `120s` budget, `batch_size=64`, `lr=3e-3`, `seed=42`, zero `FACT_ID` hardcoding, strict `O(1)` memory):

| Stage-2A Model | Params | `m4/12/24` (KB) | `val_id` | `oodH` | `sc24` | `mUpd` (`Upd/ov`) | `oodE` | `3h4` | `3h12` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_fullctx` (`O(D)`) | 0.98M | 2.5 / 7.5 / 15.0 | 73.8% | 43.6% | 30.0% | 100.0% / 55.7% | 25.4% | 6.4% | 7.3% |
| `s2_titans_delta` | 0.57M | 128.0 / 128.0 / 128.0 | 100.0% | 87.7% | 55.8% | 100.0% / 94.8% | 100.0% | 92.6% | 40.9% |
| `s2_titans_mlp` | 0.57M | 896.0 / 896.0 / 896.0 | 100.0% | 85.6% | 49.0% | 100.0% / 93.9% | 99.9% | 90.3% | 36.7% |
| `s2_cmu_sleep` | 0.62M | 128.0 / 128.0 / 128.0 | 100.0% | 88.2% | 58.0% | 99.9% / 94.4% | 100.0% | 93.4% | 45.6% |
| `s2_hope_dg_sleep` | 0.57M | 600.1 / 600.1 / 600.1 | 100.0% | 98.0% | 90.4% | 100.0% / 99.1% | 100.0% | 98.1% | 74.4% |
| `s2_sleepgate_cavity` | 0.55M | 321.9 / 321.9 / 321.9 | 92.4% | 93.1% | 26.8% | 93.9% / 92.9% | 92.7% | 88.3% | 87.6% |
| `s2_brain_hybrid` | 0.62M | 608.8 / 608.8 / 608.8 | 36.4% | 33.4% | 32.6% | 40.2% / 34.5% | 36.1% | 18.9% | 17.3% |

| Stage-2B `MultiDay-VarGap` (`L=112`) | Params | `m4/12` (KB) | `val_id` | `oodH` | `oodE` | `3Hop` (`ov`) |
|---|---:|---:|---:|---:|---:|---:|
| `ctrl1_fullctx` (`O(D)`) | 0.98M | 3.5 / 10.5 | 34.1% | 22.7% | 1.6% | 9.4% (23.1%) |
| `s2_titans_delta` | 0.57M | 128.0 / 128.0 | 100.0% | 95.5% | 100.0% | 99.9% (99.8%) |
| `s2_hope_dg_sleep` | 0.57M | 600.1 / 600.1 | 99.9% | 98.3% | 99.7% | 99.6% (99.9%) |
| `s2_brain_hybrid` | 0.62M | 608.8 / 608.8 | 76.3% | 75.1% | 75.6% | 64.8% (73.6%) |

```powershell
# Reproduce Stage-2 invariants, Stage-2A (standard + torture), and Stage-2B (VarGap)
$env:REQUIRE_ALL_S2_MODELS = "1"
pytest -q tests/test_stage2_invariants.py
python runner_s2.py --arena standard --models ctrl1_fullctx s2_titans_delta s2_titans_mlp s2_cmu_sleep s2_hope_dg_sleep s2_sleepgate_cavity s2_brain_hybrid `
  --budget-sec 120 --batch-size 64 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
python runner_s2.py --arena vargap --models ctrl1_fullctx s2_titans_delta s2_hope_dg_sleep s2_brain_hybrid `
  --budget-sec 120 --batch-size 64 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
```

---

## Stage-1 Elimination Archive

Benchmarking 10 Stage-1 architectures (3 controls + 7 continual/sleeping memory candidates) under identical wall-clock budget (`120s`, `batch_size=64`, `lr=2e-3`, `seed=42`).

## Environment & Exact Commands

- Hardware: NVIDIA GeForce RTX 5060 (8 GB Windows WDDM; hard cap `--vram-cap-mb 5500`)
- Software: Python `3.12.10`, `torch 2.11.0.dev20260112+cu130`, `numpy 2.2.6`, `pytest 9.0.2`
- Source of truth for all reported metrics: [stage1_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage1_scoreboard.json) (updated `2026-12-25T20:05:31.942215+00:00`)

```powershell
# 1. Zero-cheat, O(1) memory, Day-0 gradient, and syntax-purity invariant suite
$env:REQUIRE_ALL_MODELS = "1"
pytest -q tests/test_invariants.py

# 2. Wave-1 (controls + Titans/LaCT + CMU Sleep), strictly sequential
python runner.py --models ctrl0_swa ctrl1_fullctx ctrl2_online_lora cand1_lact_titans cand3_cmu_sleep `
  --budget-sec 120 --batch-size 64 --lr 2e-3 --vram-cap-mb 5500 --seed 42 --out-dir results

# 3. Wave-2 (HOPE CMS + SleepGate + Google Sleep/HiCL + CMM-BDH + Path-B Energy), strictly sequential
python runner.py --models cand2_hope_cms cand4_sleepgate cand5_google_sleep_hicl cand6_cmm_bdh cand7_pathb_energy `
  --budget-sec 120 --batch-size 64 --lr 2e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
```

Invariant test result (v2): `30 passed, 1 skipped in 10.98s` (all 10 models present, zero `FACT_ID` syntax parsing, Day-0 pure-CE gradient flow verified on all non-`ctrl0_swa` models, exact `O(1)` state size verified on all 9 non-`ctrl1_fullctx` models).

## Methodology (`MultiDay-MemoryWorld`)

Implemented across [arena.py](file:///e:/эксперименты/Мозг/arena.py), [common.py](file:///e:/эксперименты/Мозг/common.py), [runner.py](file:///e:/эксперименты/Мозг/runner.py), and [models/__init__.py](file:///e:/эксперименты/Мозг/models/__init__.py):

- **Pure integer vocabulary (`VOCAB_SIZE = 312`, zero task-ID or `UPDATE` token leaks):**
  - Special `0..15`: `PAD=0, DAY_START=1, DAY_END=2, FACT=3, Q_1HOP=4, Q_2HOP=5, Q_3HOP=6` (`7..15` reserved).
  - Relations `16..23` (`N_REL=8`), background fillers `24..55` (`N_BG=32`), entities `56..311` (`V_ENT=256`).
  - Disjoint entity pools: seen `0..191` (`train`, `val_id`, `ood_horizon`, `ood_3hop`) vs. unseen `192..255` (`ood_unseen_ent`).
- **Day layout (identical across all days and splits):** `FACTS_PER_DAY=13` atomic `[FACT, s, r, o]` tuples randomly interleaved with `BG_PER_DAY=26` filler tokens inside `[DAY_START, ..., DAY_END]` (`L_DAY=80`, `N_ACTIVE_ENT=24`, zero unintended `(s, r)` collisions even at `D=12`).
- **Query types (shuffled per episode, `q_types` used for metrics only):**
  - `Ret` (3): Day-0 fact, never overwritten (`[Q_1HOP, s, r, 0, 0]`).
  - `Upd` (3 + `stale_target`): Day-0 fact overwritten once (2 on days `1..D-2`, 1 on day `D-1`).
  - `XHop` (3): 2-hop `(a, r1)->m` (Day 0) + `(m, r2)->c` (2 on `D-2`, 1 on `D-1`).
  - `XHop_Upd` (1 + `stale_target`): `(a, r1)->m_old` (Day 0) -> `m_new` (Day 1), both hop-2 branches on day `2` (`D=3`) or `D-2` (`D>=4`).
  - `OOD_3Hop` (3, `ood_3hop` only): 3-hop chain across Days `0, 2, 4` of `D=6`.
- **Splits:**
  - `train`: pre-generated pool (`16,000` episodes per `D in {3, 4, 5}`, `TRAIN_SEED=1001`), sampled uniformly by `D` and `batch_size=64` using `rng(seed+1000)`.
  - `val_id`: `1,000` episodes (`seed=2001`, `D=4`, seen `0..191`).
  - `ood_horizon`: `500` episodes (`seed=3001`, `D=12`, seen `0..191`).
  - `ood_unseen_ent`: `500` episodes (`seed=4001`, `D=4`, unseen `192..255`).
  - `ood_3hop`: `500` episodes (`seed=5001`, `D=6`, seen `0..191`, `Q=13`).
- **Shared embedding & training contract:** `D_MODEL=128`, `N_HEADS=4`, `SharedTokenEmbedder` (trainable `0..55`, frozen unit-norm Gaussian `ent_codebook[256, 128]` seeded `20260401`), eye-initialized cosine `TiedEntityHead`, BF16 autocast on CUDA (FP32 internal fast-weight states), AdamW (`lr=2e-3`, weight decay `0.01`, betas `(0.9, 0.95)`, wall-clock cosine to `0.1*lr`, `5%` warmup, grad clip `1.0`), `train_sleep_steps=2`, `eval_sleep_steps=2`, `eval_batch_size=64`. State bytes (`mem_kb_d4`, `mem_kb_d12`) measured at `B=1` with `data_ptr` deduplication.

## Full Stage-1 v2 Scoreboard

| Model | Params | Steps | VRAM (MB) | `mem4 / mem12` (KB) | `wake / sleep / day` (ms) | `Ret` | `Upd` | `stale` | `XHop` | `XUpd` | `val_id` | `oodH` | `oodE` | `3Hop` (ov / 3h) | `tr / val` loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl0_swa` | 0.98M | 9285 | 198.8 | 0.0 / 0.0 | 0.005 / 0.000 / 0.005 | 3.4% | 36.0% | 2.7% | 15.7% | 5.1% | 17.0% | 17.1% | 1.1% | 13.4% / 3.1% | 2.86 / 4.74 |
| `ctrl1_fullctx` | 0.98M | 4375 | 797.8 | 2.5 / 7.5 | 0.018 / 0.000 / 0.018 | 100.0% | 99.7% | 8.7% | 37.3% | 30.6% | 74.2% | 41.0% | 65.2% | 55.2% / 0.6% | 0.46 / 0.69 |
| `ctrl2_online_lora` | 1.42M | 1240 | 1065.4 | 32.0 / 32.0 | 4.912 / 0.000 / 4.912 | 12.8% | 7.6% | 12.1% | 12.3% | 12.3% | 11.0% | 7.8% | 10.7% | 10.7% / 11.9% | 3.72 / 3.77 |
| `cand1_lact_titans` | 1.97M | 1224 | 2166.6 | 512.0 / 512.0 | 3.908 / 0.000 / 3.908 | 13.7% | 7.1% | 12.4% | 11.4% | 11.3% | 10.8% | 6.7% | 8.6% | 7.9% / 6.0% | 3.65 / 3.83 |
| `cand2_hope_cms` | 1.68M | 922 | 1082.3 | 240.0 / 240.0 | 6.096 / 0.000 / 6.096 | 3.8% | 5.2% | 4.1% | 5.2% | 3.9% | 4.7% | 4.0% | 0.0% | 3.7% / 3.4% | 4.89 / 5.00 |
| `cand3_cmu_sleep` | 2.25M | 776 | 2704.1 | 32.0 / 32.0 | 2.955 / 4.857 / 7.813 | 10.3% | 8.5% | 9.1% | 8.0% | 7.9% | 8.8% | 5.6% | 3.9% | 6.4% / 5.7% | 4.09 / 4.30 |
| `cand4_sleepgate` | 1.87M | 982 | 997.6 | 64.4 / 64.4 | 3.408 / 2.901 / 6.309 | 6.8% | 8.8% | 6.4% | 7.5% | 5.8% | 7.5% | 6.3% | 0.0% | 6.1% / 6.5% | 4.17 / 4.29 |
| `cand5_google_sleep_hicl` | 1.98M | 650 | 2441.1 | 152.2 / 152.2 | 3.456 / 7.825 / 11.281 | 6.3% | 6.5% | 5.5% | 6.9% | 4.9% | 6.4% | 5.3% | 0.0% | 5.8% / 5.4% | 4.51 / 4.60 |
| `cand6_cmm_bdh` | 2.29M | 760 | 3063.2 | 96.0 / 96.0 | 4.259 / 3.689 / 7.947 | 5.4% | 6.0% | 5.0% | 5.9% | 4.8% | 5.7% | 3.9% | 0.0% | 4.6% / 4.1% | 4.72 / 4.80 |
| `cand7_pathb_energy` | 1.50M | 1060 | 909.0 | 72.6 / 72.6 | 4.439 / 1.569 / 6.008 | 6.3% | 7.1% | 5.9% | 8.0% | 5.7% | 7.0% | 5.3% | 0.0% | 6.2% / 7.1% | 4.33 / 4.42 |

Note: `cand4_sleepgate` and `cand7_pathb_energy` raw `ood_unseen_ent` overall accuracies are `0.0004` (`0.04%`) and `0.0002` (`0.02%`), rounding to `0.0%`.

### Stale-Rate & OOD Sub-Metric Breakdown

| Model | `val stale_upd` | `val stale_xupd` | `oodH Ret` | `oodH Upd` | `oodH XHop` | `oodH XUpd` | `oodE Ret` | `oodE Upd` | `oodE XHop` | `oodE XUpd` | `OOD_3Hop` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl0_swa` | 2.0% | 4.7% | 4.1% | 35.6% | 15.9% | 4.4% | 0.0% | 3.0% | 0.7% | 0.2% | 3.1% |
| `ctrl1_fullctx` | 0.3% | 33.7% | 15.1% | 75.7% | 35.9% | 29.6% | 86.7% | 92.1% | 31.1% | 22.4% | 0.6% |
| `ctrl2_online_lora` | 12.0% | 12.3% | 10.3% | 5.1% | 7.5% | 9.4% | 11.5% | 9.0% | 11.7% | 10.0% | 11.9% |
| `cand1_lact_titans` | 13.3% | 10.0% | 7.0% | 6.5% | 6.9% | 6.2% | 11.5% | 5.7% | 8.8% | 8.0% | 6.0% |
| `cand2_hope_cms` | 3.8% | 5.0% | 3.4% | 3.7% | 4.9% | 4.4% | 0.0% | 0.0% | 0.0% | 0.0% | 3.4% |
| `cand3_cmu_sleep` | 9.4% | 8.0% | 7.7% | 3.9% | 5.7% | 4.4% | 4.4% | 3.4% | 3.8% | 4.4% | 5.7% |
| `cand4_sleepgate` | 5.9% | 7.9% | 4.9% | 6.4% | 7.7% | 5.6% | 0.1% | 0.1% | 0.0% | 0.0% | 6.5% |
| `cand5_google_sleep_hicl` | 5.6% | 5.4% | 4.3% | 6.1% | 6.2% | 3.8% | 0.0% | 0.0% | 0.0% | 0.0% | 5.4% |
| `cand6_cmm_bdh` | 4.6% | 6.1% | 2.9% | 4.1% | 4.9% | 3.4% | 0.0% | 0.0% | 0.0% | 0.0% | 4.1% |
| `cand7_pathb_energy` | 5.4% | 7.3% | 4.2% | 5.5% | 6.1% | 5.8% | 0.0% | 0.1% | 0.0% | 0.0% | 7.1% |

## Sleep-Time Compute Scaling Curves (`sleep_steps = 0, 1, 2, 4, 8`)

### `cand3_cmu_sleep`
| `N` | `day_ms` | `val_id` | `val Ret` | `val Upd` | `val stale_upd` | `val XHop` | `val XUpd` | `oodH` | `oodH Ret` | `oodH Upd` | `oodH XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.94 | 6.1% | 5.9% | 5.8% | 5.5% | 6.6% | 6.3% | 5.2% | 3.9% | 5.5% | 6.5% |
| 1 | 5.42 | 7.7% | 4.6% | 8.3% | 4.2% | 9.7% | 9.2% | 6.8% | 4.9% | 5.9% | 9.1% |
| 2 | 7.77 | 8.8% | 10.3% | 8.5% | 9.4% | 8.0% | 7.9% | 5.6% | 7.7% | 3.9% | 5.7% |
| 4 | 12.57 | 8.1% | 15.3% | 4.0% | 15.2% | 5.5% | 6.7% | 4.4% | 3.0% | 4.3% | 6.3% |
| 8 | 22.13 | 8.3% | 15.6% | 4.0% | 15.4% | 5.7% | 6.8% | 4.5% | 3.5% | 3.9% | 6.2% |

### `cand4_sleepgate`
| `N` | `day_ms` | `val_id` | `val Ret` | `val Upd` | `val stale_upd` | `val XHop` | `val XUpd` | `oodH` | `oodH Ret` | `oodH Upd` | `oodH XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.41 | 7.4% | 5.9% | 8.9% | 5.4% | 7.7% | 6.5% | 6.2% | 4.3% | 6.5% | 7.8% |
| 1 | 4.83 | 7.4% | 6.7% | 8.8% | 6.0% | 7.3% | 5.9% | 6.1% | 4.8% | 6.1% | 7.4% |
| 2 | 6.42 | 7.5% | 6.8% | 8.8% | 5.9% | 7.5% | 5.8% | 6.3% | 4.9% | 6.4% | 7.7% |
| 4 | 9.25 | 7.4% | 6.9% | 8.7% | 5.9% | 7.3% | 5.7% | 5.9% | 4.7% | 6.0% | 7.5% |
| 8 | 14.98 | 7.5% | 6.9% | 8.6% | 6.3% | 7.6% | 5.9% | 5.8% | 4.7% | 6.1% | 7.1% |

### `cand5_google_sleep_hicl`
| `N` | `day_ms` | `val_id` | `val Ret` | `val Upd` | `val stale_upd` | `val XHop` | `val XUpd` | `oodH` | `oodH Ret` | `oodH Upd` | `oodH XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.44 | 6.4% | 6.3% | 6.5% | 5.6% | 6.9% | 4.9% | 5.2% | 3.9% | 6.5% | 5.7% |
| 1 | 7.47 | 6.4% | 6.3% | 6.5% | 5.6% | 6.9% | 5.0% | 5.3% | 4.2% | 6.1% | 6.0% |
| 2 | 11.81 | 6.4% | 6.3% | 6.5% | 5.6% | 6.9% | 4.9% | 5.3% | 4.3% | 6.1% | 6.2% |
| 4 | 19.21 | 6.4% | 6.3% | 6.3% | 5.6% | 7.0% | 4.9% | 5.0% | 3.9% | 5.9% | 5.8% |
| 8 | 35.36 | 6.5% | 6.4% | 6.3% | 5.7% | 7.0% | 5.3% | 5.1% | 3.9% | 6.0% | 5.7% |

### `cand6_cmm_bdh`
| `N` | `day_ms` | `val_id` | `val Ret` | `val Upd` | `val stale_upd` | `val XHop` | `val XUpd` | `oodH` | `oodH Ret` | `oodH Upd` | `oodH XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.25 | 5.8% | 5.6% | 5.9% | 4.7% | 6.0% | 5.0% | 4.1% | 3.1% | 4.5% | 4.7% |
| 1 | 6.04 | 5.8% | 5.6% | 6.0% | 4.6% | 6.1% | 5.0% | 4.0% | 2.8% | 4.2% | 4.9% |
| 2 | 7.91 | 5.7% | 5.4% | 6.0% | 4.6% | 5.9% | 4.8% | 3.9% | 2.9% | 4.1% | 4.9% |
| 4 | 12.24 | 5.7% | 5.4% | 6.0% | 4.7% | 6.0% | 4.6% | 3.8% | 2.9% | 4.1% | 4.5% |
| 8 | 18.97 | 5.5% | 4.9% | 6.1% | 4.6% | 5.9% | 4.3% | 3.7% | 3.2% | 4.0% | 4.1% |

### `cand7_pathb_energy`
| `N` | `day_ms` | `val_id` | `val Ret` | `val Upd` | `val stale_upd` | `val XHop` | `val XUpd` | `oodH` | `oodH Ret` | `oodH Upd` | `oodH XHop` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.42 | 7.0% | 6.6% | 6.9% | 5.8% | 8.0% | 5.3% | 5.1% | 4.9% | 5.3% | 5.5% |
| 1 | 5.25 | 7.0% | 7.2% | 6.6% | 6.0% | 7.6% | 5.7% | 5.1% | 3.7% | 5.4% | 6.1% |
| 2 | 6.04 | 7.0% | 6.3% | 7.1% | 5.4% | 8.0% | 5.7% | 5.3% | 4.2% | 5.5% | 6.1% |
| 4 | 7.45 | 7.0% | 5.8% | 7.3% | 4.9% | 8.3% | 5.7% | 5.7% | 4.0% | 5.8% | 7.3% |
| 8 | 10.32 | 7.1% | 5.6% | 7.8% | 4.9% | 8.4% | 6.1% | 5.8% | 3.9% | 6.1% | 7.4% |

## Summary & Next Step

See [hypotheses.md](file:///e:/эксперименты/Мозг/hypotheses.md) for the full v1 -> v2 calibration record, hypothesis verdicts, per-model keep/hold/eliminate calls, and the Stage-2 synthesis plan combining codebook-aligned predictive writes (`cand1` / `ctrl2`), sleep consolidation (`cand3`), and low-cost hollow-cavity erasure (`cand7`) alongside self-supervised day objectives and longer compute budgets.

## Repository Layout

- [arena.py](file:///e:/эксперименты/Мозг/arena.py) - Stage-1 `MultiDay-MemoryWorld` generator and collision/integrity verifier
- [arena_s2.py](file:///e:/эксперименты/Мозг/arena_s2.py) - Stage-2A torture splits (`ood_supercap_24`, `ood_multi_upd`, `ood_3hop_d12`) + Stage-2B `MultiDay-VarGap`
- [arena_s3.py](file:///e:/эксперименты/Мозг/arena_s3.py) - Stage-3 `ContinualProseWorld` natural-English generator & integrity verifier
- [common.py](file:///e:/эксперименты/Мозг/common.py) - Stage-1/2/3 contracts & blocks (`BaseBrainModel`, `BaseProseBrainModel`, `ProseTokenEmbedder`, `HNetBoundaryRouter`, `ChunkBidirectionalProseBinder`, `PointerWalkQuestionReader`, `NeuralTupleBindStem`, `BochnerFHRRBinder`, `measure_state_bytes`)
- [runner.py](file:///e:/эксперименты/Мозг/runner.py) - Stage-1 sequential runner and atomic scoreboard writer
- [runner_s2.py](file:///e:/эксперименты/Мозг/runner_s2.py) - Stage-2A / Stage-2B sequential runner and atomic scoreboard writer
- [runner_s3.py](file:///e:/эксперименты/Мозг/runner_s3.py) - Stage-3 sequential runner, H-Net telemetry, and atomic scoreboard writer
- [models/](file:///e:/эксперименты/Мозг/models) - `__init__.py` (`MODEL_KEYS`, `S2_MODEL_KEYS`, `S3_MODEL_KEYS`) + Stage-1/2/3 models
- [tests/test_invariants.py](file:///e:/эксперименты/Мозг/tests/test_invariants.py) - Stage-1 invariant suite
- [tests/test_stage2_invariants.py](file:///e:/эксперименты/Мозг/tests/test_stage2_invariants.py) - Stage-2 torture & VarGap invariant suite
- [tests/test_stage3_invariants.py](file:///e:/эксперименты/Мозг/tests/test_stage3_invariants.py) - Stage-3 prose, H-Net, and early-stream gradient invariant suite
- [results/stage1_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage1_scoreboard.json) - Stage-1 canonical JSON results
- [results/stage2_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage2_scoreboard.json) - Stage-2A canonical JSON results
- [results/stage2b_vargap_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage2b_vargap_scoreboard.json) - Stage-2B VarGap canonical JSON results
- [results/stage3_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage3_scoreboard.json) - Stage-3 canonical JSON results
- [hypotheses.md](file:///e:/эксперименты/Мозг/hypotheses.md) - Stage-1 hypotheses, verdicts, and Stage-2 synthesis plan
- [STAGE2_REPORT.md](file:///e:/эксперименты/Мозг/STAGE2_REPORT.md) - Stage-2A + Stage-2B report, sleep-scaling curves, capacity x sleep analysis
- [STAGE3_REPORT.md](file:///e:/эксперименты/Мозг/STAGE3_REPORT.md) - Stage-3 prose report, H-Net telemetry, sleep-scaling curves, and Stage-4 next steps
