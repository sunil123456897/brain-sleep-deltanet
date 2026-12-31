# Brain Sleep DeltaNet (`BrainV2` / `BrainV3` / `DualProcessBrain` / `BrainV4-LastKV`, Stages 1-16)

Research laboratory exploring brain-inspired continual architectures combining **Titans**, **HOPE**, **LastKV top-down recurrent feedback**, and **offline SWS/REM sleep consolidation** with strict zero-cheat benchmarks and falsification-first ablations.

- **Stage 16 (`brain_v4/lastkv_gdn.py`, Hybrid `3:1 Gated DeltaNet + LastKV` - `L1, L2, L3 = GO`; `L4 = KILL`):** Single-axis iso-parameter ablation (`~22.3M`, `25.0M` tokens, `L=1024`, `C=256`, `seed=42`) adding a **single shared top-layer `NoPE` donor KV cache (`L7 -> L3` differentiable deep -> shallow feedback)** with zero-KV-overhead `DualSubspaceAdapter(M_k, M_v)` and shift-invariant local `RoPE(256)` window on top of our `3:1 HybridGatedDeltaNet`. Cuts `L=4096` state **`6.54x`** vs `Transformer++` (`6,262.5 KB` vs `40,960 KB`) and **`1.82x`** vs a 2-layer independent global KV control (`v4_gdn_global2`, `11,382.5 KB`), while **beating `v4_gdn_global2` on every prose metric & 2-hop 4K** and setting new all-time repository records on **`ood_fw4096_late` (`172.15` PPL, `-7.24` vs GDN, `-57.14` vs TF++)**, **`ood_fw8192_late` (`193.34` PPL, `-6.51` vs GDN, `-117.39` vs TF++)**, `val_fw1024` (`172.69`, `-8.72` vs GDN), `ood_lambada` (`200.55`, matching TF++ `199.97`), and `ruler_2hop_4096` (`7.009` NLL). Telemetry proves SGD suppresses shallow-to-shallow global attention in `global2` (`L3_far_gain = 0.73..0.81`) but amplifies deep-to-shallow `L7 -> L3` feedback on all 5 heads in `lastkv` (`1.01..1.07`). Honest tradeoff (`L4 = KILL`): `v4_gdn_global2` keeps a slight edge on verbatim single-hop `mt4k` (`6.894` vs `7.088`, mean 4K RULER `6.973` vs `7.037`).
- **Stage 15 (`brain_dual/closed_loop.py` + `dual_brain_chat.py`, Closed-Loop Dual-Process Brain - `P1, P2 = GO`; `P3`: `4/5` sub-criteria passed, `584.9x` Day-3 continual transfer):** Completes the bidirectional `System 1 <-> System 2` loop strictly from raw English text without mutating frozen System-1 weights (`0.0000` prose PPL drift, constant `1,142.5 KB` `O(1)` state, `98.03%` 3-way routing, `0.00%` prose FPR -> **`P1 = GO`**). Offline Night-1 replay into a `140,624`-param `ProceduralCortex` (`50%` lexical-modality dropout) transfers Day-1 `train_id` skills zero-shot to lexically disjoint `s_paraphrase` at **`96.67%`** habit hit rate, **`98.33%`** acc, and **`23.46x`** eval speedup (`47.70 -> 2.03` evals -> **`P2 = GO`**). Inside Day 2, `<= 1` Epistemic Unused-Evidence Active Query lifts OOD accuracy **`+4.17 pp`** (McNemar `5:0`, `p = 0.0308`; Seed 101 `T15`: `37.5% -> 100.0%`), and a biological Night-2 consolidation gate delivers **`100.0%`** Day-3 former-OOD habit dispatch (`98.21%` acc, **`584.9x`** speedup `584.9 -> 1.0` evals) with **`100.0%`** Day-1 habit retention (`95.83%` acc) and **`1.67%`** `s_noise` FAR inside **`1,490 MB`** real GPU VRAM (`P3 = KILL` strictly on the pre-registered `65%` raw Day-2 `@1200` floor due to Seed 202 `lib_3` branching at `1231`/`1456` evals). Live interactive CLI (`dual_brain_chat.py --demo`) verified end-to-end (`62 -> 1` evals after live `/sleep`, `1,294 MB` VRAM).
- **Stage 14 (`brain_dual/clutrr_*`, External Human-Prose Stress-Test on `tasksource/clutrr` - `E1, E3, E4 = GO`; `E2 = +27.52 pp` vs `NoSleep`):** Evaluates our zero-regex `DualProcessBrain` on third-party crowdsourced English kinship stories (`train k=2..4` -> ALL `1,048` official `CLUTRR test` stories including `826` OOD `k=5..10`, ZERO hardcoded kinship rules, ZERO gold intermediate edge labels). Using **Confidence-Gated Bottleneck Tropical Floyd-Warshall + Verified Monotonic Sleep EM**, it discovers **45/45 (`100%`)** exact kinship laws across 3 seeds, routes unseen external prose vs `CLUTRR OOD` at **`96.09%`** (`417` lexicon-blind System-1 params, `FW FPR = 0.0%`), beats iso-backbone `ModernBERT NoSleep` by **`+27.52 pp`** (`47.54%` vs `20.02%`, McNemar `910:228`, `p = 0.00010`; `k=10`: `49.2%` vs `21.3%`; honest `2.46 pp` near-miss on `50%` pre-registered floor), beats **`Qwen2.5-3B-Instruct` 4-bit CoT** by **`+30.67 pp`** (`48.00%` vs `17.33%`, `p = 0.00010`), and refuses unsolvable cross-family splices at **`1.00%` FAR** (vs `35.0%` FAR for `Qwen2.5-3B`).
- **Stage 13 (`brain_dual/`, Unified Dual-Process Brain - `D1..D4 = GO`):** Couples **System 1** (`HybridGatedDeltaNet`, `22.28M`, strictly constant `1,142.5 KB` `O(1)` recurrent state, `-111` PPL over `Transformer++` at `L=8192`) + a **`417`-parameter lexicon-blind `MetacognitiveRouter`** (11 pure System-1 surprisal/entropy/state-volatility scalars, `98.25%` OOD routing, `0.00%` prose FPR including adversarial prose-with-question) + **System 2** (zero-regex `ModernBERT-NLI-NegCal` `RawTextGrounder` + discrete MDL Wake-Sleep + `Hollow-Cavity` / `Tropical` / `BrickBV2` solvers). Achieves **`100.00%`** unseen-paraphrase raw-text grounding (`240/240` decoys rejected), **`+29.17 pp`** 3-seed paired raw-text OOD sleep gain (`65.00%` vs `35.83%`, McNemar `40:5`, `p = 0.00010`, `7.98x` ID search speedup), and **`1.67%` FAR** on UNSAT contradictions inside **`1,283 MB` real GPU VRAM**.
- **Stages 7-12 (`brain_v2/`, scalable real-prose LM `22M -> 59M`, `32,768` ByteLevel BPE):** Chunkwise parallel WY `GatedDeltaNet` (`3:1` hybrid with `SWA=256`, exact FP32 PyTorch & Triton 3.6+ kernels), real `FineWeb-Edu` + `LAMBADA` + 3-way-interference multi-token RULER (`gap >= 512 / 1024`), external-sidecar falsification (`BrainV2 v2`), native in-layer sleep (`BrainV3`), Colab T4 `59M` scaling run, `4x1024` TBPTT forensic dissection, and Stage 12 confounder control (`v3_multiscale_deltanet`) + `BrainV3.5` (`v35_residual_sleep_deltanet`) closing in-layer linear matrix sleep with a definitive `KILL` verdict.
- **Stages 1-6 (`models/s1..s6*`, continual memory elimination tournament):** From `MultiDay-MemoryWorld` (Stages 1-2) and `ContinualProseWorld` (Stages 3-5, `95.25%` unseen-syntax accuracy, `L=5120`) to Stage-6 `BrainLM` (`5.51M`, `brain_chat.py`).

---

## Headline Result: Stage 16 Hybrid `3:1 Gated DeltaNet + LastKV` (`brain_v4/`, `25.0M` tokens)

Full analysis: [STAGE16_GDN_LASTKV_REPORT.md](STAGE16_GDN_LASTKV_REPORT.md) | Raw JSON: [results/stage16_gdn_lastkv_scoreboard.json](results/stage16_gdn_lastkv_scoreboard.json) | Invariants: **53/53** passing across [tests/test_lastkv_gdn_invariants.py](tests/test_lastkv_gdn_invariants.py) (`7/7`) + Stages 7-15 (`46/46`).

| Model (`tier_s`, `25.0M` tok, `L=1024`, `seed=42`) | Params | State @ `4K` | `val_fw1024` | `ood_fw4096` (`late`) | `ood_fw8192` (`late`) | `lambada` | `id1k` NLL | `mt4k` / `upd4k` / `2h4k` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_transformer_pp` (8L RoPE KV) | 22.12M | 40,960 KB | **163.91** | 200.89 (229.29) | 258.42 (310.73) | **199.97** | 0.637 | 7.075 / 7.028 / 7.420 |
| `v2_gated_deltanet` (6 GDN + 2 SWA) | 22.28M | **1,142.5 KB** | 181.41 | 181.03 (179.39) | 197.74 (199.85) | 209.54 | 0.627 | 6.935 / **6.884** / 7.182 |
| `v4_gdn_global2` (6 GDN + 2L NoPE KV) | 22.28M | 11,382.5 KB | 179.06 | 180.48 (180.26) | 201.08 (205.48) | 207.53 | **0.621** | **6.894** / 6.910 / 7.114 |
| **`v4_gdn_lastkv` (6 GDN + 1L LastKV)** | 22.32M | **6,262.5 KB** | 172.69 | **172.45 (172.15)** | **189.96 (193.34)** | 200.55 | 0.622 | 7.088 / 7.013 / **7.009** |

```bash
# Run all 53 invariants (Stages 7-16)
python -m pytest tests/test_lastkv_gdn_invariants.py tests/test_closed_loop_invariants.py tests/test_clutrr_invariants.py tests/test_brain_dual_invariants.py tests/test_brain_v2_invariants.py -q

# Reproduce Stage 16 25M-token iso-parameter showdown (v4_gdn_lastkv vs v4_gdn_global2)
python -u runner_lastkv.py --models v4_gdn_lastkv v4_gdn_global2 --tier tier_s --backend wy_pytorch --chunk-size 256 --total-tokens 25000000 --micro-bsz 4 --grad-accum 4 --seq-len 1024 --lr 6e-4 --needle-frac 0.20 --seed 42 --out results/stage16_gdn_lastkv_scoreboard.json
```

---

## Headline Result: Stage 15 Closed-Loop Dual-Process Brain (`System 2 -> System 1` Proceduralization + Active Query + Live CLI)

Full analysis: [STAGE15_CLOSED_LOOP_REPORT.md](STAGE15_CLOSED_LOOP_REPORT.md) | Raw JSON: [results/stage15_closed_loop_scoreboard.json](results/stage15_closed_loop_scoreboard.json) | Invariants: **46/46** passing across [tests/test_closed_loop_invariants.py](tests/test_closed_loop_invariants.py) (`4/4`) + [tests/test_clutrr_invariants.py](tests/test_clutrr_invariants.py) (`4/4`) + [tests/test_brain_dual_invariants.py](tests/test_brain_dual_invariants.py) (`5/5`) + [tests/test_brain_v2_invariants.py](tests/test_brain_v2_invariants.py) (`33/33`).

| Pre-Registered Gate (`seeds = 42, 101, 202`, `@1200`) | Observed Result (`nvidia-smi = 1,490 MB`) | Verdict |
|---|---|:---:|
| **P1 (Zero-Forgetting S1 + 3-Way Routing)** | `ood_fw4096` / `ood_lambada` PPL drift **`0.0000`**, `O(1)` **`1,142.5 KB`**, prose FPR **`0.00%`**, 3-way routing **`98.03%`** | **GO** |
| **P2 (Night-1 `S2 -> S1` Proceduralization)** | `val_id`: **`96.67%`** habit, **`97.50%`** acc (`3.10x`). Unseen `s_paraphrase`: **`96.67%`** habit, **`98.33%`** acc, evals `47.70 -> 2.03` (**`23.46x`**) | **GO** |
| **P3 (`<= 1` Active Query + Night-2 Continual Transfer)** | 4/5 passed: `1-AQ` **`+4.17 pp`** (McNemar `5:0`, `p=0.0308`), Day-3 former-OOD **`100.0%`** habit / **`98.21%`** acc / **`584.9x`** (`1.0` eval), Day-1 retain **`95.83%`** (`100%` habit), FAR **`1.67%`**; raw OOD `@1200` `55.83% < 65%` (Seed 202 `1231`/`1456`) | **KILL** (1/5 sub-criterion) |

```bash
# Run all 46 invariants (Stages 7-15, including live CLI --demo)
python -m pytest tests/test_closed_loop_invariants.py tests/test_clutrr_invariants.py tests/test_brain_dual_invariants.py tests/test_brain_v2_invariants.py -v

# Run 5-turn live closed-loop CLI demo (or omit --demo for interactive /sleep REPL)
python -X utf8 dual_brain_chat.py --demo

# Reproduce full 3-seed Stage 15 Closed-Loop 3-Day / 2-Night benchmark
python -u runner_closed_loop.py --seeds 42,101,202 --budget 1200 --out results/stage15_closed_loop_scoreboard.json
```

---

## Headline Result: Stage 14 External Human-Prose Stress-Test (`tasksource/clutrr`, `k=2..4` -> OOD `k=5..10`)

Full analysis: [STAGE14_CLUTRR_EXTERNAL_REPORT.md](STAGE14_CLUTRR_EXTERNAL_REPORT.md) | Raw JSON: [results/stage14_clutrr_scoreboard.json](results/stage14_clutrr_scoreboard.json) | Invariants: **42/42** passing across [tests/test_clutrr_invariants.py](tests/test_clutrr_invariants.py) (`4/4`) + [tests/test_brain_dual_invariants.py](tests/test_brain_dual_invariants.py) (`5/5`) + [tests/test_brain_v2_invariants.py](tests/test_brain_v2_invariants.py) (`33/33`).

| Method (Trained strictly on `CLUTRR train k=2..4`, 18-way chance = `5.56%`) | `ID (k=2..4)` | **`OOD (k=5..10)`** | **`k=10`** | `E4` Unsolvable FAR | Peak `nvidia-smi` |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-3B-Instruct` 4-bit (4-shot CoT, `n=180` paired slice) | `13.33%` | `17.33%` | `20.0%` | `35.0%` (`14/40`) | `2,693 MB` |
| `DualBrain_NoSleep` (3-seed E2E `ModernBERT`, `n=1,048`) | **`82.28%`** | `20.02%` | `21.3%` | - | `~2,500 MB` |
| **`DualBrain_WithSleep` (3-seed Bottleneck Tropical FW + Sleep EM)** | `63.66%` | **`47.54%`** (`+27.52 pp`, `p=0.0001`) | **`49.2%`** | **`1.00%`** (`3/300`) | `3,432 MB` |

```bash
# Run all 42 invariants (Stages 7-14)
python -m pytest tests/test_clutrr_invariants.py tests/test_brain_dual_invariants.py tests/test_brain_v2_invariants.py -v

# Reproduce full 3-seed Stage 14 External CLUTRR benchmark (E1..E4 vs NoSleep & Qwen2.5-3B)
python -u runner_clutrr.py --seeds 42,101,202 --n-train-per-k 1500 --epochs 5 --out results/stage14_clutrr_scoreboard.json
```

---

## Headline Result: Stage 13 Dual-Process Brain (`brain_dual/`, 100% Raw English Text)

Full analysis: [STAGE13_DUAL_PROCESS_REPORT.md](STAGE13_DUAL_PROCESS_REPORT.md) | Raw JSON: [results/stage13_dual_process_scoreboard.json](results/stage13_dual_process_scoreboard.json) | Invariants: **38/38** passing across [tests/test_brain_dual_invariants.py](tests/test_brain_dual_invariants.py) (`5/5`) + [tests/test_brain_v2_invariants.py](tests/test_brain_v2_invariants.py) (`33/33`).

| Pre-Registered Gate | Observed Result (RTX 5060, `nvidia-smi = 1,283 MB`) | Verdict |
|---|---|:---:|
| **D1 (Zero-Regex Raw-Text Grounding)** | `val_id = 98.33%`, unseen `s_paraphrase = 100.00%`, `s_noise = 96.67%` (`FAR = 3.85%`), `240/240` decoys rejected per split | **GO** |
| **D2 (Lexicon-Blind Metacognitive Routing)** | `98.25%` OOD routing (`417` params, 11 System-1 uncertainty scalars), `FW = 100%`, `LB = 100%`, `AdvProseQ = 100%`, `FPR = 0.00%` | **GO** |
| **D3 (3-Seed Raw-Text OOD Sleep Gain `@1200`)** | `DualBrain_WithSleep = 65.00%` vs `NoSleep = 35.83%` vs `System1_Only = 0.00%` (**`+29.17 pp`**, McNemar `40:5`, `p = 0.00010`, `7.98x` ID speedup `48.4 -> 6.1` evals) | **GO** |
| **D4 (Raw-Text UNSAT Refusal)** | `DualBrain_WithSleep` `s_noise FAR = 1.67%` (`1/60`; `0/20` on seeds `101` and `202`) | **GO** |

```bash
# Run all 38 invariants (Stage 13 Dual-Process + Stages 7-12 BrainV2/V3/V3.5)
python -m pytest tests/test_brain_dual_invariants.py tests/test_brain_v2_invariants.py -v

# Reproduce full 3-seed Stage 13 Dual-Process raw-text benchmark (D1..D4)
python -u runner_dual.py --budget 1200 --seeds 42,101,202 --out results/stage13_dual_process_scoreboard.json
```

---

## Headline Results: `BrainV3` Scalable Architecture (Stages 7-11)

All Stage 7-12 code lives in [brain_v2/](brain_v2) + [runner_v2.py](runner_v2.py), verified by **33/33** invariant tests in [tests/test_brain_v2_invariants.py](tests/test_brain_v2_invariants.py) (exact WY/Triton FP32 parity `< 1e-4`, exact WY pre-write residual `return_err` `< 1e-4`, strict causality `0.0`, `O(1)` vs `O(L)` state bytes, `4x` TBPTT streaming parity `< 1e-4`, bounded SHY homeostasis, zero dead BF16 grads).

### Stage 9 (`tier_s` ~22.3M, `25.0M` tokens, `L=1024`, RTX 5060 BF16)

Full analysis: [STAGE9_V3_REPORT.md](STAGE9_V3_REPORT.md) | Raw JSON: [results/stage9_v3_tier_s_scoreboard.json](results/stage9_v3_tier_s_scoreboard.json)

| Model | Params | `tok/s` | State @ `L=4096` | `val_fw1024` | `ood_fw4096` (`late`) | `ood_fw8192` (`late`) | `lambada` | `mt4k` NLL | `upd4k` NLL (`Beats`) | `2hop 1k/4k` NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_transformer_pp` | 22.12M | 61,561 | 40.0 MB (`O(L)`) | **163.91** | 200.89 (229.29) | 258.42 (310.73) | **199.97** | 7.075 | 7.028 (**0.750**) | 7.151 / 7.420 |
| `v2_gated_deltanet` | 22.28M | 21,999 | **1.12 MB** (`O(1)`) | 181.41 | **181.03** (179.39) | **197.74** (199.85) | 209.54 | **6.935** | **6.884** (0.688) | 7.113 / 7.182 |
| **`v3_native_sleep_deltanet`** | 22.29M | 19,188 | 1.70 MB (`O(1)`) | 180.41 | 181.17 (**178.62**) | 198.10 (**199.12**) | 205.34 | 6.940 | 6.893 (0.719) | **6.747 / 6.885** |

### Stage 10 (`tier_m` ~59.0M, `10.0M` tokens, `L=1024`, Google Colab Tesla T4 native FP16)

Full analysis: [STAGE10_SCALING_REPORT.md](STAGE10_SCALING_REPORT.md) | Raw JSON: [results/stage10_tier_m_scoreboard.json](results/stage10_tier_m_scoreboard.json)

| Model | Params (`non-emb`) | `tok/s` | Peak VRAM | State @ `L=4096` | `val_fw1024` | `ood_fw4096` (`late`) | `ood_fw8192` (`late`) | `lambada` | `mt 1k/4k` NLL | `2hop 4k` NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_transformer_pp` | 58.86M (42.09M) | 17,513 | 2,953 MB | 96.0 MB (`O(L)`) | **287.95** | **295.51** (**301.00**) | **343.74** (361.10) | **308.50** | **7.065 / 6.860** | 7.201 |
| `v2_gated_deltanet` | 58.96M (42.18M) | 8,180 | 5,010 MB | **2.68 MB** (`O(1)`) | 318.00 | 311.45 (308.77) | 349.96 (352.18) | 323.15 | 7.476 / 7.195 | **6.562** |
| **`v3_native_sleep_deltanet`** | 58.99M (42.22M) | 7,079 (`1.155x`) | 5,196 MB | 3.93 MB (`O(1)`) | 315.27 | 310.07 (307.35) | 348.27 (**350.96**) | 329.47 | 7.259 / 7.094 | 6.665 |

### Stages 11-12 (`tier_s` ~22.3M, `4x1024` TBPTT, `25.0M` tokens, RTX 5060 BF16 + Final `KILL` Verdict)

Full analysis: [STAGE11_TBPTT4_V3_REPORT.md](STAGE11_TBPTT4_V3_REPORT.md), [STAGE12_V35_VERDICT_REPORT.md](STAGE12_V35_VERDICT_REPORT.md) | Raw JSON: [results/stage8a_tbptt4_tier_s_scoreboard.json](results/stage8a_tbptt4_tier_s_scoreboard.json), [results/stage11_v3_tbptt4_tier_s_scoreboard.json](results/stage11_v3_tbptt4_tier_s_scoreboard.json), [results/stage12_v35_tbptt4_tier_s_scoreboard.json](results/stage12_v35_tbptt4_tier_s_scoreboard.json)

| Model (`4x1024` TBPTT, identical 1,525 batches) | Params | `tok/s` | State | `val_fw1024` | `ood_fw4096` (`late`) | `ood_fw8192` (`late`) | `lambada` | `mt4k` NLL | `upd4k` NLL | `2hop 1k/4k` NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_gated_deltanet` (Stage 8A) | 22.28M | **25,121** | **1.12 MB** | **197.81** | **198.88** (**196.85**) | **218.00** (**220.10**) | 219.29 | 7.086 | 7.038 | 6.772 / 6.858 |
| `v3_multiscale_deltanet` (Stage 12 ctrl) | 22.28M | 20,901 | **1.12 MB** | 198.08 | 200.58 (198.42) | 219.31 (221.86) | 217.73 | 7.010 | 6.985 | 6.731 / 6.815 |
| `v2_brain_sleep` (Stage 8A sidecar) | 22.18M | 18,125 | 2.32 MB | 198.25 | 200.47 (198.52) | 218.99 (221.03) | 212.50 | 7.108 | 6.982 | 6.338 / 6.401 |
| `v3_native_sleep` (Stage 11 convex) | 22.29M | 19,077 | 1.70 MB | 198.28 | 200.12 (197.67) | 219.48 (221.31) | 209.58 | **6.976** | **6.928** | **6.133 / 6.176** |
| `v35_residual_sleep` (Stage 12 WY-res) | 22.35M | 9,610 | 1.70 MB | 198.61 | 200.41 (198.11) | 220.11 (221.77) | **208.42** | 7.104 | 7.031 | 6.245 / 6.293 |

**Key Honest Findings (Stages 7-12):**
- **Proven System-1 Backbone:** `3:1` WY `HybridGatedDeltaNet` + `SWA(256)` scales smoothly from `22M -> 59M`, beating `Transformer++` by `-111` PPL on `ood_fw8192_late` at `22M` (`25M` tokens) and `-10.1` PPL even under-trained at `59M` (`10M` tokens) using `24.4x` less state memory (`2.68-3.93 MB` vs `96.0 MB`).
- **Definitive `KILL` on In-Layer Matrix Sleep:** Across 4 architectures (`BrainV2 v1/v2`, `BrainV3`, `BrainV3.5`), even after fixing salience contrast (`5.5x` via exact WY `return_err`), orthogonality (`cos 0.76 -> 0.25..0.50`), zero-dilution additive readout, and verified monotonic rollback (`accept = 1.000`), SGD still pushed `mix_gate` to `4.5-5.7%` (`||dH||/||H|| = 0.12-0.34%`), yielding only `-0.02..-0.18` PPL test-time sleep gain. Meanwhile, all 3 sleep-trained models acted as training-time regularizers extending `L0` half-life (`265-301 -> 518-581` tok) and gaining `-6.8..-10.9` PPL on LAMBADA and `-0.43..-0.68` NLL on 2-hop (refuted as decay-only by `v3_multiscale_deltanet`). Next step: **Dual-Process System 1 (`HybridGatedDeltaNet`) + System 2 (discrete verified Wake-Sleep)**.

### Quick Start (`brain_v2` / `BrainV3`)

```bash
# 1. Run all 24 BrainV2 / BrainV3 invariants (WY/Triton parity, causality, O(1), 4x TBPTT, SHY homeostasis)
python -m pytest tests/test_brain_v2_invariants.py -v

# 2. Benchmark WY kernels and throughput
python runner_v2.py --bench-kernels --tier tier_s

# 3. Train BrainV3 (tier_s, L=1024 or 4x1024 TBPTT; requires local FineWeb-Edu & LAMBADA parquet cache or prebuilt data_v2/*.bin)
python -u runner_v2.py --train --tier tier_s --backend wy_pytorch \
  --models v3_native_sleep_deltanet --micro-bsz 4 --grad-accum 1 \
  --seq-len 1024 --tbptt-chunks 4 --total-tokens 25000000 --lr 6e-4 --needle-frac 0.20 --seed 42
```

---

## Continual Brain Architecture Elimination Tournament Archive (Stages 1-6)

Benchmarking continual, fast-weight, and offline-sleeping `O(1)` memory architectures under identical wall-clock/step budgets, frozen codebook zero-shot evaluation, and zero-cheat invariants across `MultiDay-MemoryWorld` (Stages 1-2A), `MultiDay-VarGap` (Stage 2B), raw natural-English `ContinualProseWorld` (Stages 3-5, up to `L=5120`), and real-world autoregressive `BrainLM` on `fineweb-edu` + `lambada_openai` (Stage 6).

## Headline Stage-6 Result (`BrainLM` on Real `fineweb-edu` Prose + `brain_chat.py`)

Full Stage-6 analysis, sleep-scaling curves, H-Net real-prose telemetry, Counterfactual `A - B` norms, and honest `brain_chat.py --demo` limitations live in [STAGE6_REPORT.md](STAGE6_REPORT.md), backed verbatim by [results/stage6_scoreboard.json](results/stage6_scoreboard.json) (`23,900 B`; trained `.pt` checkpoints are gitignored).

**Stage-6 RTX 5060 benchmark (`BPE-4096`, `L_train=512`, `W=128` causal SWA cortex, `bsz=16`, `lr=2.5e-3`, `seed=42`):**

| Model | Params | State `512 / 4096` (KB) | `val_fw512` | `ood_fw2048` (`late`) | `ood_fw4096` (`late`) | `lambada` | `id512 R/U EM` | `unseen512 R/U EM (Top5)` | `u2560 U EM (Beats)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s6_ctrl0_swa_lm` | 3.43M | 1.0 / 1.0 (`O(1)`) | 60.28 | 63.83 (63.28) | 69.75 (69.73) | 88.69 | 0.0% / 1.0% | 0.0% / 0.0% (22.9/16.7%) | 0.0% (45.8%) |
| `s6_ctrl1_fullctx_lm` | 3.43M | 4.0 / 32.0 (`O(L)`) | 56.45 | 111.32 (136.79) | 143.19 (160.62) | **84.59** | 21.4% / 46.9% | 0.0% / 0.0% (53.1/47.9%) | 0.0% (45.8%) |
| `s6_titans_lm` | 4.98M | 81.0 / 81.0 (`O(1)`) | 60.08 | 63.43 (62.87) | 69.00 (69.17) | 86.68 | 0.0% / 1.0% | 0.0% / 0.0% (19.8/16.7%) | 0.0% (50.0%) |
| **`s6_brain_lm`** | 5.51M | **785.3 / 785.3 (`O(1)`)** | **54.11** | **52.60 (51.31)** | **58.96 (58.65)** | 85.76 | **69.3% / 91.7%** | **15.1% / 11.5% (72.4/96.9%)** | **16.7% (89.6%)** |

Note: At `L=4096` (`8x` train length), `s6_brain_lm` beats `fullctx` by **`2.43x`** on PPL and `SWA`/`Titans` by **`-10.0..-10.8` PPL** under strict `O(1)` `785.29 KB` state. Sleep `N=0 -> N=1` cuts `ood_fineweb_4096` PPL from `66.86 -> 58.00` (`-8.86 PPL`), and `N=0 -> N=4` lifts `needle_unseen_2560 Upd_EM` from `0.0% -> 18.8%` (`0.0%` stale). Known gaps: unseen-name greedy EM trails ID EM (`15.1% / 11.5%` vs `69.3% / 91.7%`), H-Net inverts on real punctuation (`0.52-0.53x`), and `N=8` over-sleeps long prose PPL (`58.00 -> 69.11`).

```powershell
# All 6 invariant suites (Stages 1..6), Stage-6 GPU benchmark, and interactive CLI demo
$env:REQUIRE_ALL_MODELS = "1"; $env:REQUIRE_ALL_S2_MODELS = "1"; $env:REQUIRE_ALL_S3_MODELS = "1"
$env:REQUIRE_ALL_S4_MODELS = "1"; $env:REQUIRE_ALL_S5_MODELS = "1"; $env:REQUIRE_ALL_S6_MODELS = "1"
pytest -q tests/test_invariants.py tests/test_stage2_invariants.py tests/test_stage3_invariants.py tests/test_stage4_invariants.py tests/test_stage5_invariants.py tests/test_stage6_invariants.py
python -X utf8 runner_s6.py --models s6_ctrl0_swa_lm s6_ctrl1_fullctx_lm s6_titans_lm s6_brain_lm --max-steps 1800 --budget-sec 420 --batch-size 16 --lr 2.5e-3 --seed 42 --vram-cap-mb 5500 --out-dir results
python -X utf8 brain_chat.py --demo --ckpt results/s6_brain_lm_ckpt.pt
```

---

## Headline Stage-5 Result (Syntax-Invariant `95.25%` + Extreme Horizon `L=5120`)

Full Stage-5 analysis, `SyntaxInvariantProseBinder` + decoupled `HopfieldLateralScanReaderV2` fixes, Galen `STC` negative ablation, sleep scaling curves, and per-template `tpl0..tpl3` diagnostics live in [STAGE5_REPORT.md](STAGE5_REPORT.md), backed verbatim by [stage5_scoreboard.json](results/stage5_scoreboard.json) (`76,763 B`) and [stage5b_multiseed_scoreboard.json](results/stage5b_multiseed_scoreboard.json) (`117,217 B`).

**Stage-5B step-matched 3-seed showdown (`1,200` steps x seeds `42, 137, 2026`, `mean ± std_sample (ddof=1)`, strict `O(1)` memory `L=512..5120`):**

| Finalist | State (KB) | VRAM (MB) | `val_id` | `long` (`1536`) | `scap` (`2560`) | `x5120` (`500` facts) | `x5120` (`beta32`) | `oodE` | `syn` | `OOD_3Hop` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s5_hope_dg_hnet` (`0.76M`) | **608.4** | 4219.3 | 99.99%±0.01 | 99.05%±0.31 | 84.18%±2.28 | 65.80%±3.87 | 68.53%±2.66 | **99.99%±0.02** | 82.75%±22.44 | **100.00%±0.00** |
| **`s5_brain_e16` (`0.80M`)** | 1136.7 | **3021.1** | **99.99%±0.01** | **99.25%±0.28** | **89.00%±1.54** | **71.90%±4.92** | **75.47%±4.88** | 99.95%±0.02 | **95.25%±2.28** | **100.00%±0.00** |

Note: `s5_brain_e16` jumps `ood_unseen_syntax` from `47.37%` -> **`95.25%`** (`+47.88 pp` zero-shot!), scales `L=5120` from `39.0%` (`N=0`) -> **`74.9%`** (`N=8`, Stage-5A), and keeps H-Net separation at `4.99x / 4.64x`. Galen `STC` (`s5_hope_dg_hnet_stc`) verified `m_hip` unloading (`d_hip=0.555/0.937`) yet degraded `scap -4.35 pp / x5120 -7.50 pp / syn -29.24 pp` and was rejected.

```powershell
# Reproduce Stage-5 invariants (all 5 suites), Stage-5A, and Stage-5B
$env:REQUIRE_ALL_S5_MODELS = "1"
pytest -q tests/test_invariants.py tests/test_stage2_invariants.py tests/test_stage3_invariants.py tests/test_stage4_invariants.py tests/test_stage5_invariants.py
python -X utf8 runner_s5.py --mode wallclock --budget-sec 210 --batch-size 48 --lr 3e-3 --seeds 42 --models s5_hope_dg_fixed s5_hope_dg_hnet s5_hope_dg_hnet_stc s5_brain_e16
python -X utf8 runner_s5.py --mode multiseed --max-steps 1200 --budget-sec 900 --batch-size 48 --lr 3e-3 --seeds 42 137 2026 --models s5_hope_dg_hnet s5_brain_e16
```

---

## Headline Stage-4 Result (Multi-Hop Prose Solved + 3-Seed Finalist Showdown)

Full Stage-4 analysis, Stage-4A v1->v2 ablation, Hopfield cleanup tables, sleep curves, and H-Net telemetry live in [STAGE4_REPORT.md](STAGE4_REPORT.md), backed verbatim by [stage4_v1_pointer_ablation.json](results/stage4_v1_pointer_ablation.json), [stage4_scoreboard.json](results/stage4_scoreboard.json), and [stage4b_multiseed_scoreboard.json](results/stage4b_multiseed_scoreboard.json).

**Stage-4B step-matched 3-seed showdown (`1,200` steps x seeds `42, 137, 2026`, `mean ± std_sample (ddof=1)`, strict `O(1)` memory, zero tags, zero OOV words):**

| Finalist | State (KB) | Time (s) | VRAM (MB) | `val_id` | `XHop_Upd` | `long` (`1536`) | `scap` (`2560`) | `scap` (`beta32`) | `oodE` | `syn` | `OOD_3Hop` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s4_hope_dg_hnet` (`0.83M`) | **608.4** | **199.0** | 4050.0 | **99.93%±0.01** | 99.75%±0.25 | 98.41%±0.16 | 83.60%±1.58 | 87.98%±0.58 | **99.93%±0.08** | **51.61%±7.63** | 99.82%±0.08 |
| `s4_brain_e16` (`0.87M`) | 1136.7 | 333.8 | **2850.9** | 99.92%±0.09 | **99.92%±0.14** | **98.48%±0.17** | **84.75%±1.01** | **88.60%±1.47** | 99.67%±0.06 | 47.37%±1.30 | **99.96%±0.08** |

Note: `s4_brain_e16`'s `+1.15 pp` `supercap` edge lies inside `n=3` sample variance; `s4_hope_dg_hnet` delivers virtually identical quality at `1.87x` smaller state (`608.4 KB`) and `1.68x` faster training (`199.0s`). Zero-retrain Hopfield cleanup (`off -> beta32`) boosts `supercap` by `+14.98 pp` / `+16.32 pp`. Only open frontier: `ood_unseen_syntax` (`47.4%-51.6%`).

```powershell
# Reproduce Stage-4 invariants, Stage-4A wall-clock, and Stage-4B 3-seed finalist showdown
$env:REQUIRE_ALL_S4_MODELS = "1"; pytest -q tests/test_stage4_invariants.py
python runner_s4.py --mode wallclock --models s4_titans_delta s4_hope_dg_fixed s4_hope_dg_hnet s4_brain_e16 `
  --budget-sec 210 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --seed 42 --out-dir results
python runner_s4.py --mode multiseed --models s4_hope_dg_hnet s4_brain_e16 `
  --max-steps 1200 --budget-sec 600 --seeds 42 137 2026 --batch-size 48 --eval-batch-size 32 --lr 3e-3 --vram-cap-mb 5500 --out-dir results
```

---

## Headline Stage-3 Result (`ContinualProseWorld`)

Full Stage-3 analysis, sub-metrics, H-Net boundary telemetry, and sleep-scaling curves live in [STAGE3_REPORT.md](STAGE3_REPORT.md), backed verbatim by [stage3_scoreboard.json](results/stage3_scoreboard.json) (RTX 5060, `150s`, `batch_size=48`, `lr=3e-3`, `seed=42`, zero structural tags, zero OOV words, strict `O(1)` memory):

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

Full Stage-2 analysis, sub-metrics, and sleep-scaling curves live in [STAGE2_REPORT.md](STAGE2_REPORT.md), backed verbatim by [stage2_scoreboard.json](results/stage2_scoreboard.json) and [stage2b_vargap_scoreboard.json](results/stage2b_vargap_scoreboard.json) (RTX 5060, `120s` budget, `batch_size=64`, `lr=3e-3`, `seed=42`, zero `FACT_ID` hardcoding, strict `O(1)` memory):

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
- Source of truth for all reported metrics: [stage1_scoreboard.json](results/stage1_scoreboard.json) (updated `2026-12-25T20:05:31.942215+00:00`)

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

Implemented across [arena.py](arena.py), [common.py](common.py), [runner.py](runner.py), and [models/__init__.py](models/__init__.py):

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

See [hypotheses.md](hypotheses.md) for the full v1 -> v2 calibration record, hypothesis verdicts, per-model keep/hold/eliminate calls, and the Stage-2 synthesis plan combining codebook-aligned predictive writes (`cand1` / `ctrl2`), sleep consolidation (`cand3`), and low-cost hollow-cavity erasure (`cand7`) alongside self-supervised day objectives and longer compute budgets.

## Repository Layout

### Unified Dual-Process Brain (Stages 13-14)
- [brain_dual/](brain_dual) - `raw_text_arena.py` (lexically disjoint raw-text prose renderer + numeric decoys + reversed passive routes), `grounder.py` (zero-regex `ModernBERT-NLI-NegCal` `RawTextGrounder`), `dual_brain.py` (`System1Cortex`, `417`-param `MetacognitiveRouter`, `DualProcessBrain`), `clutrr_grounder.py` (zero-regex external CLUTRR entity-graph extractor + `NeuralEdgeGrounder`), `clutrr_wake_sleep.py` (Confidence-Gated Bottleneck Tropical Floyd-Warshall + Verified Monotonic MDL/EM Sleep)
- [runner_dual.py](runner_dual.py) - Stage 13 `D1..D4` 3-seed end-to-end raw-text benchmark runner
- [runner_clutrr.py](runner_clutrr.py) - Stage 14 `E1..E4` 3-seed external CLUTRR benchmark runner (`NoSleep` + `Qwen2.5-3B` 4-bit CoT)
- [tests/test_brain_dual_invariants.py](tests/test_brain_dual_invariants.py), [tests/test_clutrr_invariants.py](tests/test_clutrr_invariants.py) - 9 Stage 13-14 anti-cheat & mathematical invariants
- [STAGE13_DUAL_PROCESS_REPORT.md](STAGE13_DUAL_PROCESS_REPORT.md), [STAGE14_CLUTRR_EXTERNAL_REPORT.md](STAGE14_CLUTRR_EXTERNAL_REPORT.md), [results/stage13_dual_process_scoreboard.json](results/stage13_dual_process_scoreboard.json), [results/stage14_clutrr_scoreboard.json](results/stage14_clutrr_scoreboard.json) - Stage 13-14 reports & verbatim JSON scoreboards

### Scalable `BrainV2` / `BrainV3` Package (Stages 7-12)
- [brain_v2/](brain_v2) - `config.py` (iso-param `tier_s/m/l`), `kernels.py` (chunkwise WY GatedDeltaNet PyTorch/Triton + `return_err` + chunked CE), `layers.py` (`GatedDeltaNetLayer`, `SleepGatedDeltaNetLayer`, `ResidualSleepGatedDeltaNetLayer`, `SleepNeocortexModule`), `models.py` (`TransformerPP`, `HybridGatedDeltaNet`, `BrainV2SleepDeltaNet`, `BrainV3NativeSleepDeltaNet`, `BrainV35ResidualSleepDeltaNet`), `data.py` (`32k` BPE, disjoint 3-way-interference multi-token RULER)
- [runner_v2.py](runner_v2.py) - Kernel benchmark, smoke-train, TBPTT training, sleep sweep & counterfactual AB runner (auto BF16/FP16)
- [data_v2/bpe_32k.json](data_v2/bpe_32k.json) - `32,768` ByteLevel BPE tokenizer trained strictly on `FineWeb-Edu rg 0..15`
- [tests/test_brain_v2_invariants.py](tests/test_brain_v2_invariants.py) - 33 invariant tests (WY/Triton & `return_err` exactness, causality, `O(1)` vs `O(L)`, `4x` TBPTT streaming parity, SHY homeostasis, `tier_s/m` iso-param)
- [STAGE7_REPORT.md](STAGE7_REPORT.md), [STAGE8A_REPORT.md](STAGE8A_REPORT.md), [STAGE9_V3_REPORT.md](STAGE9_V3_REPORT.md), [STAGE10_SCALING_REPORT.md](STAGE10_SCALING_REPORT.md), [STAGE11_TBPTT4_V3_REPORT.md](STAGE11_TBPTT4_V3_REPORT.md), [STAGE12_V35_VERDICT_REPORT.md](STAGE12_V35_VERDICT_REPORT.md) - Stage 7-12 experimental & forensic reports
- [results/stage7b_tier_s_scoreboard.json](results/stage7b_tier_s_scoreboard.json), [results/stage7c_tier_s_scoreboard.json](results/stage7c_tier_s_scoreboard.json), [results/stage8a_tbptt4_tier_s_scoreboard.json](results/stage8a_tbptt4_tier_s_scoreboard.json), [results/stage9_v3_tier_s_scoreboard.json](results/stage9_v3_tier_s_scoreboard.json), [results/stage10_tier_m_scoreboard.json](results/stage10_tier_m_scoreboard.json), [results/stage11_v3_tbptt4_tier_s_scoreboard.json](results/stage11_v3_tbptt4_tier_s_scoreboard.json), [results/stage12_v35_tbptt4_tier_s_scoreboard.json](results/stage12_v35_tbptt4_tier_s_scoreboard.json) - Canonical Stage 7-12 JSON scoreboards

### Elimination Tournament Archive (Stages 1-6)
- [arena.py](arena.py) - Stage-1 `MultiDay-MemoryWorld` generator and collision/integrity verifier
- [arena_s2.py](arena_s2.py) - Stage-2A torture splits (`ood_supercap_24`, `ood_multi_upd`, `ood_3hop_d12`) + Stage-2B `MultiDay-VarGap`
- [arena_s3.py](arena_s3.py) - Stage-3 `ContinualProseWorld` natural-English generator & integrity verifier
- [arena_s6_lm.py](arena_s6_lm.py) - Stage-6 `fineweb-edu` + `lambada_openai` BPE-4096 continual LM arena & integrity verifier
- [brain_chat.py](brain_chat.py) - Stage-6 interactive CLI & `--demo` zero-backprop continual memory showcase
- [common.py](common.py) - Stage-1..6 contracts & blocks (`BaseBrainModel`, `BaseProseBrainModel`, `BaseLMBrainModel`, `CausalSWABlock`, `MultiScaleEntorhinalEncoder`, `DirectionalEntityALiBiBlock`, `SyntaxInvariantProseBinder`, `HopfieldLateralScanReaderV2`, `HNetBoundaryRouter`, `BochnerFHRRBinder`, `measure_state_bytes`)
- [runner.py](runner.py) - Stage-1 sequential runner and atomic scoreboard writer
- [runner_s2.py](runner_s2.py) - Stage-2A / Stage-2B sequential runner and atomic scoreboard writer
- [runner_s3.py](runner_s3.py) - Stage-3 sequential runner, H-Net telemetry, and atomic scoreboard writer
- [runner_s4.py](runner_s4.py) - Stage-4A wall-clock & Stage-4B step-matched multi-seed runner with Hopfield ablations
- [runner_s5.py](runner_s5.py) - Stage-5A/5B runner (`L=5120`, sleep sweep, Hopfield ablation, `tpl0..tpl3`, `total_rel`, Counterfactual `A - B`)
- [runner_s6.py](runner_s6.py) - Stage-6 sequential real-prose LM runner, checkpoint saver & sleep sweep
- [models/](models) - `__init__.py` (`MODEL_KEYS`, `S2_MODEL_KEYS`, `S3_MODEL_KEYS`, `S4_MODEL_KEYS`, `S5_MODEL_KEYS`, `S6_MODEL_KEYS`) + Stage-1..6 models
- [tests/test_invariants.py](tests/test_invariants.py) .. [tests/test_stage6_invariants.py](tests/test_stage6_invariants.py) - Stage 1-6 invariant suites
- [results/stage1_scoreboard.json](results/stage1_scoreboard.json) .. [results/stage6_scoreboard.json](results/stage6_scoreboard.json) - Stage 1-6 canonical JSON results
- [hypotheses.md](hypotheses.md), [STAGE2_REPORT.md](STAGE2_REPORT.md), [STAGE3_REPORT.md](STAGE3_REPORT.md), [STAGE4_REPORT.md](STAGE4_REPORT.md), [STAGE5_REPORT.md](STAGE5_REPORT.md), [STAGE6_REPORT.md](STAGE6_REPORT.md) - Stage 1-6 reports
