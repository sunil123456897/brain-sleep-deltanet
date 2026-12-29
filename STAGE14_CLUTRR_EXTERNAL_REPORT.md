# Stage 14: External Academic Benchmark Stress-Test (`tasksource/clutrr`, Real Human Prose `k=2..4` -> OOD `k=5..10`)

## 1. Executive Summary

To test whether our Stage 13 `DualProcessBrain` architecture survives **third-party, crowdsourced human-written prose** (zero templates written by us, zero regexes, zero hardcoded kinship rules, zero gold intermediate edge labels), Stage 14 evaluates the full dual-process pipeline on the official **`tasksource/clutrr`** benchmark (Sinha et al., EMNLP 2019), training strictly on shallow `k in {2, 3, 4}` stories (`4,500` per seed) and testing on ALL **`1,048` official `CLUTRR test` stories** including **`826` unseen OOD-depth chains (`k = 5, 6, 7, 8, 9, 10`)**, plus **`100` unsolvable cross-family spliced stories** (`E4`) and a paired head-to-head comparison against local **`Qwen2.5-3B-Instruct` 4-bit (4-shot CoT)** (`E3`).

**Result: 3/4 Pre-Registered Gates `GO`, 1 Strict-Floor Near-Miss (`E2`: `+27.52 pp` over `NoSleep` at `p = 0.00010`, `47.54%` vs `50.0%` absolute floor).**

| Hypothesis | Pre-Registered Gate | Observed 3-Seed Result (`seeds = 42, 101, 202`) | Verdict |
|---|---|---|:---:|
| **E1 (External Lexicon-Blind Routing)** | OOD routing `>= 90%`, FineWeb FPR `<= 5%`, `CLUTRR OOD -> S2 >= 90%` | **`96.09%`** (`417` params, 11 System-1 scalars), `FW = 100.0%` (`FPR = 0.0%`), `LB = 93.8%`, `AdvLB+Q = 87.5%`, **`CLUTRR OOD -> S2 = 98.18%`** | **GO** |
| **E2 (OOD Depth `k=5..10` vs Iso-Backbone `NoSleep`)** | `WithSleep` beats `NoSleep` by `>= +20 pp` (`p < 0.001`) AND `>= 50.0%` absolute OOD | **`47.54%` vs `20.02%`** (**`+27.52 pp`**, `2.37x`, McNemar **`910:228`**, **`p = 0.00010`**; `k=10`: `49.2%` vs `21.3%`; misses `50.0%` floor by `2.46 pp` due to `122-207` false refusals) | **KILL** (strict floor) |
| **E3 (Paired Head-to-Head vs `Qwen2.5-3B` 4-bit CoT)** | `WithSleep` beats `Qwen2.5-3B` on OOD `k=5..10` by `>= +20 pp` (`p < 0.001`) | **`48.00%` vs `17.33%`** (**`+30.67 pp`**, `2.77x`, McNemar **`166:28`**, **`p = 0.00010`**) on `150` stratified OOD stories (`25`/hop) | **GO** |
| **E4 (Unsolvable Cross-Family Refusal)** | `DualBrain_WithSleep` `FAR <= 10%` on disjoint-family spliced stories | **`FAR = 1.00%` (`3/300`**, `99.0%` honest refusal; Seed `202 = 0.00%`) vs **`Qwen2.5-3B FAR = 35.0%` (`14/40`)** | **GO** |

Peak real GPU memory (`RTX 5060 8 GB`, hard process cap `0.65`, zero WDDM swap):
- System 1 (`HybridGatedDeltaNet`, `22.28M`, `O(1)` state = **`1,142.5 KB`** at `L = 512 / 2048 / 4096`): `1,094 MB nvidia-smi`.
- Dual-Process Training/Eval Peak: `3,432 MB nvidia-smi` (`4,582.7 MB` PyTorch alloc peak).
- `Qwen2.5-3B-Instruct` 4-bit CoT: `2,693 MB nvidia-smi` (`411.8s` for `180 + 40` stories).

---

## 2. Method: Confidence-Gated Bottleneck Tropical Floyd-Warshall + Wake-Sleep

1. **Zero-Regex Entity & Graph Extraction (`brain_dual/clutrr_grounder.py`):** AST-verified zero `re` imports and zero hardcoded kinship rules or stopword lists. Extracts proper entities via distributional training-corpus capitalization statistics and builds the full directed candidate graph (`same-sentence` + `1-entity` pronoun bridges) rather than a brittle greedy shortest path.
2. **Cycle-0 Zero-Shot NLI Anchoring:** Frozen `ModernBERT-NLI-NegCal` scores ~`260` `train k=2` stories to anchor the `20` atomic kinship symbols (`18` CLUTRR classes + `husband`, `wife`) and seed empirical 2-hop composition counts without any gold intermediate edge labels.
3. **Confidence-Gated Bottleneck Tropical Floyd-Warshall (`brain_dual/clutrr_wake_sleep.py`):**
   - Replaces exponential edge-product existence (`0.9^10 -> 0.35`, which falsely refused 37% of long chains) with the **length-invariant bottleneck semiring** `min(exist[u, w], exist[w, v])`.
   - Routes triangle reductions `(u -> w -> v)` by `min(exist[u, w], exist[w, v]) * rule_certainty(G[u, w], G[w, v], T)` across 4 parallel doublings (`2^4 = 16` hops), automatically finding valid non-overflow CYK tree splits without hardcoding kinship algebra.
4. **Offline Monotonic Sleep Consolidation:** MDL crystallization + low-confidence rule masking (`rule_conf_mask`) + 1 Sleep EM edge-sharpening pass with frozen crystallized `T`, strictly validated with monotonic rollback on `CLUTRR validation (k = 2..4)`. Kept on **3/3 seeds** (`val`: `87.3% -> 90.2%`, `84.8% -> 85.7%`, `88.2% -> 88.2%`).

---

## 3. Full 3-Seed Breakdown (`CLUTRR test`, `N = 1,048` Stories, 18-Way Chance = `5.56%`)

| Method | `ID (k=2..4)` (`n=222`) | **`OOD (k=5..10)` (`n=826`)** | `k=2` | `k=4` | `k=5` | `k=6` | `k=7` | `k=8` | `k=9` | **`k=10`** | `E4 FAR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B` 4-bit CoT (`n=180` slice) | `13.33%` | `17.33%` | `0.0%` | `30.0%` | `28.0%` | `20.0%` | `12.0%` | `8.0%` | `16.0%` | `20.0%` | `35.0%` |
| `DualBrain_NoSleep` (3-seed E2E `ModernBERT`) | **`82.28%`** | `20.02%` | `99.1%` | `84.8%` | `23.6%` | `14.9%` | `24.3%` | `16.5%` | `17.5%` | `21.3%` | - |
| **`DualBrain_WithSleep` (3-seed End-to-End)** | `63.66%` | **`47.54%`** (`+27.52 pp`) | `94.7%` | `60.6%` | **`56.9%`** | **`50.2%`** | **`45.8%`** | **`50.4%`** | **`36.8%`** | **`49.2%`** | **`1.00%`** |

Per-seed `DualBrain_WithSleep` OOD (`k=5..10`) end-to-end / raw System 2 accuracy:
- **Seed `42`:** **`50.48%`** e2e (`51.82%` raw, `ref = 122`, `E4 FAR = 2.00%`) vs `NoSleep = 18.89%` (`+31.59 pp`)
- **Seed `101`:** **`48.43%`** e2e (`49.76%` raw, `ref = 123`, `E4 FAR = 1.00%`) vs `NoSleep = 21.07%` (`+27.36 pp`)
- **Seed `202`:** **`43.70%`** e2e (`44.67%` raw, `ref = 207`, `E4 FAR = 0.00%`) vs `NoSleep = 20.10%` (`+23.60 pp`)

### Discovered Symbolic Kinship Algebra (Zero Hardcoded Rules, Zero Gold Edges)

Across all 3 seeds independently, Wake-Sleep discovered **45/45 (`100.0%`)** exact human kinship laws among the top-15 highest-support induced rules (`p = 0.98..1.00`), including:
- `mother o sister -> aunt (p=1.00)`, `father o brother -> uncle (p=1.00)`, `father o mother -> grandmother (p=1.00)`, `father o father -> grandfather (p=1.00)`
- `daughter o brother -> son (p=1.00)`, `son o sister -> daughter (p=1.00)`, `daughter o son -> grandson (p=1.00)`, `son o daughter -> granddaughter (p=1.00)`
- `sister o son -> nephew (p=1.00)`, `brother o daughter -> niece (p=1.00)`, `husband o mother -> mother-in-law (p=1.00)`, `husband o son -> son (p=1.00)`, `son o aunt -> sister (p=1.00)`

---

## 4. Honest Limitations & Root Causes of the `47.54%` vs `50.0%` Floor Gap

1. **Over-Refusal on Valid Test Stories (`ref = 122 / 123 / 207`):** On Seed `202`, `207` valid stories were marked `None` (`exist < 0.15`), pulling the 3-seed mean down from `50.48%` (Seed 42) to `47.54%` (`-2.46 pp` shy of the `50%` pre-registered floor). Root cause: `allow_fallback_bridge=False` leaves `17` genuine multi-sentence coreference stories disconnected, and `0.55` `NONE`-class weight still over-penalizes rare pronoun-bridge contexts.
2. **Crowdsourced Missing-Period Run-Ons (`43.4%` at `k = 10`):** In `tasksource/clutrr`, `43.4%` of `k = 10` stories contain missing periods that concatenate two unrelated sentences into a single `>= 4`-person clause, injecting noisy shortcut candidates into the graph.
3. **ID Trade-Off vs End-to-End Memorizer:** `DualBrain_NoSleep` beats `DualBrain_WithSleep` on shallow ID depths (`82.28%` vs `63.66%` at `k = 2..4`) because end-to-end attention reads merged sentences holistically, before collapsing catastrophically to `20.02%` once depth crosses `k >= 5`.

---

## 5. Artifacts & Verification

- Scoreboard JSON: [`results/stage14_clutrr_scoreboard.json`](results/stage14_clutrr_scoreboard.json) (`total_sec = 2922.7s`, 3 seeds x `1,048` external test stories + `180` paired `Qwen2.5-3B` stories + `300` `E4` unsolvable trials)
- Stage 14 Modules: [`brain_dual/clutrr_grounder.py`](brain_dual/clutrr_grounder.py), [`brain_dual/clutrr_wake_sleep.py`](brain_dual/clutrr_wake_sleep.py), [`runner_clutrr.py`](runner_clutrr.py)
- Invariants: [`tests/test_clutrr_invariants.py`](tests/test_clutrr_invariants.py) (`4/4`) + [`tests/test_brain_dual_invariants.py`](tests/test_brain_dual_invariants.py) (`5/5`) + [`tests/test_brain_v2_invariants.py`](tests/test_brain_v2_invariants.py) (`33/33`) = **`42/42 passed`**.
