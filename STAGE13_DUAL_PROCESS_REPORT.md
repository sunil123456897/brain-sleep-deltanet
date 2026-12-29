# Stage 13: Dual-Process Brain (System 1 `HybridGatedDeltaNet` + System 2 Raw-Text Grounded Wake-Sleep)

## 1. Executive Summary

Following the Stage 12 falsification of continuous in-layer linear-matrix sleep (`BrainV3.5`, **KILL** on `N=0 -> N=4` sleep replay), Stage 13 validates **Track B: True Dual-Process Brain (`brain_dual/`)**, coupling:

- **System 1 (`System1Cortex`):** Trained `HybridGatedDeltaNet` (`v2_gated_deltanet_tier_s.pt`, `22.28M` params, `32,768` BPE, strictly constant **`1,142.5 KB`** `O(1)` recurrent state at `L = 512 / 2048 / 4096`, `-111` PPL over `Transformer++` at `L = 8192`).
- **Metacognitive Escalation Gate (`MetacognitiveRouter`):** A **`417`-parameter lexicon-blind MLP** reading **only 11 scalar uncertainty/volatility signals** from System 1 (sequence NLL mean/std/p90, predictive entropy mean/std, hidden-state step jump norm `||h_t - h_{t-1}||`, trailing window NLL/entropy, high/low-surprisal fractions) with zero token IDs, zero keyword rules, and zero formatting headers.
- **System 2 (`RawTextGrounder` + Discrete Wake-Sleep Engine):** Zero-regex (`re` strictly forbidden by AST test), zero-hardcoded-entity NLI semantic grounder powered by `ModernBERT-NLI-NegCal` that converts **100% raw English documents** `(document: str, question: str)` into typed `World` states, eliminating every pre-parsed numeric crutch (`dist_matrix`, `node_weights`, `slot_caps`, `slot_costs`, `src/dst/top_k`, `edit1/edit2`), and runs full Wake-Sleep consolidation (`Library` MDL anti-unification + `PolicyNet` `2.1M` + REM dreaming + held-out anti-bloat pruning + `Hollow-Cavity` / `Tropical` / `BrickBV2` CSP).

All four pre-registered Stage 13 hypotheses (**D1, D2, D3, D4**) passed with **GO** on a single consumer RTX 5060 (`8 GB`) with **`1,283.0 MB` real `nvidia-smi` VRAM** (`peak_allocated = 1,727.2 MB`, `peak_reserved = 4,314.0 MB`, zero swap).

| Hypothesis | Pre-Registered Gate | Observed Result | Verdict |
|---|---|---|:---:|
| **D1 (Raw-Text Grounding Oracle)** | `val_id >= 85%`, `s_paraphrase >= 80%`, `s_noise FAR <= 10%`, zero regex | `val_id = 98.33%`, `s_paraphrase = 100.00%`, `s_noise = 96.67%` (`FAR = 3.85%`), `240/240` decoys rejected per split | **GO** |
| **D2 (Metacognitive Routing)** | OOD routing `>= 95%`, prose FPR `<= 5%`, zero OOD exposure | **`98.25%`** OOD accuracy (`417` params), `FW = 100.0%`, `LB = 100.0%`, **`AdvProseQ = 100.0%`**, **`FPR = 0.00%`** | **GO** |
| **D3 (3-Seed Raw-Text Sleep Gain)** | `WithSleep` beats `NoSleep` by `>= +15 pp` (`p < 0.01`) and `>= 50%` on OOD `@1200` | **`65.00%` vs `35.83%`** (**`+29.17 pp`**, McNemar **`40:5`**, **`p = 0.00010`**), `7.98x` ID speedup (`48.4 -> 6.1` evals) | **GO** |
| **D4 (Raw-Text Refusal)** | `DualBrain_WithSleep` `s_noise FAR <= 10%` | **`FAR = 1.67%`** (`1/60`; `0/20` on seeds `101` and `202`) | **GO** |

---

## 2. Phase 1 (D1): Zero-Regex Raw-Text Grounding (`All-15` Tasks)

Every episode exposes only plain English prose `(document: str, question: str)` plus `return_type`. `RAW_TPL_ID` (`49` content words) and `RAW_TPL_PARA` (`79` content words) have **zero shared content words** (`overlap = []`, verified by AST/unit invariant). Each document also injects 4 numerical decoy distractors (hours, birds, banners, visits / minutes, coins, chairs, days), and OOD documents mix active and reversed passive directed routes plus index-free counterfactual retractions (including double negations).

| Split (60 raw docs, 15 tasks) | All-15 Acc | ID-10 Acc | OOD-5 Acc | Decoys Rejected | `s_noise` FAR | Time |
|---|---:|---:|---:|---:|---:|---:|
| `val_id` | `98.33%` | `97.50%` | `100.00%` | `240 / 240` | - | `8.67 s` |
| `s_paraphrase` (unseen lexicon + passive routes) | **`100.00%`** | **`100.00%`** | **`100.00%`** | `240 / 240` | - | `8.07 s` |
| `s_noise` (unsolvable contradictions / UNSAT) | `96.67%` | `97.50%` | `95.00%` | `240 / 240` | **`3.85%`** (`2/52`) | `4.43 s` |

---

## 3. Phase 2 (D2): Lexicon-Blind System 1 -> System 2 Metacognitive Routing

Trained strictly on ID FineWeb-Edu prose (`200` chunks) vs ID raw-text reasoning (`140` `train_id` + `60` `s_noise_id`, zero OOD lexicon, zero `Question:` formatting header). Evaluated strictly out-of-distribution on `228` documents plus `32` adversarial prose-with-question controls (`AdvProseQ`: FineWeb prose appended with `"Determine what the author concludes from this passage."`):

| Evaluation Split (Strictly OOD) | Target System | Accuracy | Notes |
|---|---:|---:|---|
| Unseen `ood_fw4096` prose (`64` docs) | System 1 (`O(1)`) | **`100.0%`** | `0` false escalations |
| Unseen `ood_lambada` narrative (`64` docs) | System 1 (`O(1)`) | **`100.0%`** | `0` false escalations |
| Adversarial `AdvProseQ` (`32` prose + question) | System 1 (`O(1)`) | **`100.0%`** | Proves zero question-format shortcut |
| Unseen `OOD_para` (`T11..T15`, `60` docs) | System 2 | **`98.33%`** | `59 / 60` escalated to System 2 |
| Unseen `s_noise` (`All-15`, `40` docs) | System 2 | **`92.50%`** | `37 / 40` escalated to System 2 |
| **Overall OOD Routing (`228` docs)** | - | **`98.25%`** | **Prose FPR = `0.00%`**, router = **`417` params** |

System 1 recurrent state footprint verified strictly constant across context length: `L512 = 1142.5 KB`, `L2048 = 1142.5 KB`, `L4096 = 1142.5 KB`.

---

## 4. Phase 3 (D3 / D4): 3-Seed End-to-End Raw-Text Wake-Sleep Tournament

Both `DualBrain_NoSleep` and `DualBrain_WithSleep` train on identical raw-text `train_id` bundles (`4` Wake-Sleep cycles, `wake_budget = 5000`, zero OOD exposure) and are evaluated end-to-end (`System 1 -> MetacognitiveRouter -> RawTextGrounder -> System 2`) on identical paired OOD `s_paraphrase` tasks (`T11..T15`, `8` test episodes each, `N = 120` paired episodes across `seeds = 42, 101, 202`) under the strict OOD synthesis budget **`1200`** plus raw-text `s_noise` refusal (`60` UNSAT episodes).

| Seed | Method | OOD `s_paraphrase` Acc (`@1200`) | OOD Tasks Solved | OOD Med Evals | ID Final Avg Evals | Sleep Macros | `s_noise` FAR |
|---|---|---:|---:|---:|---:|---:|---:|
| `42` | `DualBrain_NoSleep` | `47.5%` | `3 / 5` | `488` | `49.7` | `0` | `5.00%` (`1/20`) |
| `42` | **`DualBrain_WithSleep`** | **`67.5%`** (`+20.0 pp`) | **`4 / 5`** | `480` | **`6.8`** (`7.3x`) | `6` | `5.00%` (`1/20`) |
| `101` | `DualBrain_NoSleep` | `40.0%` | `2 / 5` | `1200` | `47.3` | `0` | `0.00%` (`0/20`) |
| `101` | **`DualBrain_WithSleep`** | **`47.5%`** (`+7.5 pp`) | **`3 / 5`** | `933` | **`5.8`** (`8.2x`) | `5` | `0.00%` (`0/20`) |
| `202` | `DualBrain_NoSleep` | `20.0%` | `1 / 5` | `1200` | `48.3` | `0` | `0.00%` (`0/20`) |
| `202` | **`DualBrain_WithSleep`** | **`80.0%`** (`+60.0 pp`) | **`4 / 5`** | `1073` | **`5.6`** (`8.6x`) | `6` | `0.00%` (`0/20`) |
| **3-Seed Total** | `System1_Only` | `0.00%` | `0 / 15` | - | - | `0` | - |
| **3-Seed Total** | `DualBrain_NoSleep` | `35.83%` | `6 / 15` | `1200` | `48.4` | `0` | `1.67%` (`1/60`) |
| **3-Seed Total** | **`DualBrain_WithSleep`** | **`65.00%`** (**`+29.17 pp`**) | **`11 / 15`** | **`915`** | **`6.1`** (**`7.98x`**) | `5-6` | **`1.67%`** (`1/60`) |

- **Exact Paired Significance:** McNemar **`40:5`**, paired sign-flip permutation **`p = 0.00010 < 0.01`**.
- **Consistent Cross-Seed Abstraction Discovery (from 100% raw English prose):** On all 3 seeds independently, MDL Sleep discovered the same 5 core reusable primitives strictly from `train_id` text:
  1. `argmin_set(dist_add(tropical_sp($VAR_0, SRC_MASK), tropical_sp(transpose($VAR_0), DST_MASK)))` (directed shortest-path kernel)
  2. `gate_pos(WORLD_DIST, sem_rel(WORLD_TEXT))` (ally-gated graph)
  3. `remove_nodes(WORLD_DIST, sem_hostile(WORLD_TEXT))` (hostile-node filter)
  4. `cavity_spins(sem_rel($VAR_0), SRC_PIN)` (parametric Hollow-Cavity faction solver - enabled `T11_ood_counterfactual_safe_path` to jump from **`0/3 (0%)`** without sleep to **`3/3 (100.0%)`** with sleep!)
  5. `conflict_adj(sem_rel(WORLD_TEXT))` (CSP conflict graph)

---

## 5. Honest Limitations & Engineering Boundaries

1. **Deepest OOD Task (`T14_ood_double_filter_mediators`) at `@1200`:** Remained `0/3` inside the tight `1200`-evaluation raw-text budget (consistent with `nss`, where `T14` typically requires `@2500`).
2. **4-Example Support Underdetermination:** On 2 of 15 OOD bundles (`T13` on seed `42` and `T15` on seed `101`), a shorter approximation passed all `4 support + 2 check` examples but dropped to `37.5%` on the 8 held-out test episodes. Active disambiguating example queries would close this gap.
3. **Modular Coupling vs Monolithic Backbone:** System 1 (`HybridGatedDeltaNet`, `22.28M`) and System 2 (`ModernBERT-NLI-NegCal` + `PolicyNet` `2.1M` + discrete/energy solvers) are intentionally decoupled behind the `417`-parameter metacognitive gate, because Stage 12 proved that linear-matrix in-layer sleep cannot compress nonlinear compositional algorithms without destroying fast `O(1)` prose weights.
4. **Domain Boundary of `RawTextGrounder`:** Currently covers multi-entity relational, directed weighted-graph, capacity/cost CSP, and counterfactual revision prose; open-domain arbitrary tabular/math text would require expanding the semantic schema or pairing with a small learned extractor.

---

## 6. Verification & Artifacts

- Scoreboard JSON: [`results/stage13_dual_process_scoreboard.json`](results/stage13_dual_process_scoreboard.json) (`total_sec = 669.5s`, `nvidia-smi = 1283.0 MB`)
- Core Stage 13 modules: [`brain_dual/raw_text_arena.py`](brain_dual/raw_text_arena.py), [`brain_dual/grounder.py`](brain_dual/grounder.py), [`brain_dual/dual_brain.py`](brain_dual/dual_brain.py), [`runner_dual.py`](runner_dual.py)
- Invariant test suites: [`tests/test_brain_dual_invariants.py`](tests/test_brain_dual_invariants.py) (`5/5 passed`) + [`tests/test_brain_v2_invariants.py`](tests/test_brain_v2_invariants.py) (`33/33 passed`) = **`38/38 passed`**.
