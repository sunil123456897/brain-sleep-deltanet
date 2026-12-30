# Stage 15 Report: Closed-Loop Dual-Process Brain (`System 2 -> System 1` Nocturnal Proceduralization + Active Disambiguating Query)

**Date:** 2026-12-30  
**Scope:** Complete the bidirectional human-brain cognitive cycle strictly from raw English prose and constraint documents (zero regexes, zero task-ID hardcoding, zero modifications to `brain_v2/` or `neuro_symbolic_sleep/`):
1. **System 1 -> System 2 (Bottom-Up Escalation):** Frozen `System1Cortex` (`HybridGatedDeltaNet`, `22.28M`, constant `1,142.5 KB` `O(1)` state) + `417`-param lexicon-blind `MetacognitiveRouter`.
2. **System 2 -> System 1 Nocturnal Proceduralization (`ProceduralCortex`, `140,624` params):** Offline Night-1 and Night-2 replay of verified System-2 episodic traces on top of frozen System-1 hidden states plus a `24`-d paraphrase-invariant grounded-world signature (trained with `50%` lexical-modality dropout).
3. **Active Disambiguating Query (`<= 1` query, Query-by-Committee):** Epistemic Unused-Evidence Probe inside System 2 detects ignored document revisions or relational evidence, generates candidate alternatives strictly within the `1200`-eval budget, and queries at most 1 maximally disagreeing unlabeled example (zero test-label peeking).
4. **Live Interactive Dual-Brain CLI:** [`dual_brain_chat.py`](dual_brain_chat.py) (`--demo` 5-turn closed-loop showcase + REPL with `/status`, `/sleep`, `/quit`).

---

## 1. Pre-Registered Stage 15 Gates (`seeds = 42, 101, 202`, `@1200` budget)

| Gate | Criterion | Observed Result | Verdict |
|---|---|---|---|
| **P1** (Zero-Forgetting S1 + 3-Way Routing) | `0.000` prose PPL drift, constant `O(1)` state, 3-way routing `>= 95%` | `ood_fw4096` drift **`0.0000`** (`170.6206`), `ood_lambada` drift **`0.0000`** (`219.8454`), `O(1)` **`1,142.5 KB`** (`L=512..4096`), prose FPR **`0.00%`** (`FW/LB/AdvProseQ = 100.0%`), 3-way routing **`98.03%`** | **GO** |
| **P2** (Night-1 `S2 -> S1` Proceduralization) | Familiar `T01..T10` on `val_id` & unseen `s_paraphrase`: habit `>= 90%`, acc `>= 95%`, speedup `>= 3x` | `val_id`: habit **`96.67%`** (`29/30`), acc **`97.50%`**, evals `6.40 -> 2.07` (**`3.10x`**). Unseen `s_paraphrase`: habit **`96.67%`** (`29/30`), acc **`98.33%`**, evals `47.70 -> 2.03` (**`23.46x`**) | **GO** |
| **P3** (Active Query `<= 1` + Night-2 Continual Transfer) | `1-AQ >= 0-AQ`, `1-AQ >= 65%`, Day-3 OOD speedup `>= 50x`, Day-1 retain `>= 95%`, `s_noise` FAR `<= 10%` | 4/5 sub-criteria passed cleanly: Active Query `51.67% -> 55.83%` (**`+4.17 pp`**, McNemar **`5:0`**, `p = 0.0308`, `0.067` avg queries); Day-3 former-OOD habit **`100.0%`** (`7/7`), acc **`98.21%`**, evals `584.9 -> 1.0` (**`584.9x`**); Day-1 retain habit **`100.0%`** (`30/30`), acc **`95.83%`**; `s_noise` FAR **`1.67%`**. Raw Day-2 OOD floor at `@1200` missed `65%` (`55.83%`, see Sec. 3). | **KILL** (1/5 sub-criterion near-miss) |

**Resource Footprint:** Peak GPU allocated `1,737.7 MB`, real `nvidia-smi` **`1,490.0 MB`** (benchmark) / **`1,294 MB`** (live CLI demo).

---

## 2. Per-Seed Closed-Loop Breakdown

| Seed | Day 2A `val_id` (Habit / Acc / Evals) | Day 2A Unseen `s_para` (Habit / Acc / Evals) | Day 2B OOD `0-AQ -> <=1-AQ` (Queries / Consolidated) | Day 3A Day-1 Retain `s_para` (Habit / Acc) | Day 3B Former-OOD (Habit / Acc / Evals) |
|---:|---:|---:|---:|---:|---:|
| `42` | `10/10` / `95.0%` / `5.6 -> 1.0` | `10/10` / `100.0%` / `5.6 -> 1.0` | `67.5% -> 67.5%` (`q=0`, `3/5` consol.) | `10/10` / `95.0%` | `3/3` / `100.0%` / **`1.0`** |
| `101` | `9/10` / `97.5%` / `8.0 -> 4.2` | `9/10` / `95.0%` / `12.3 -> 4.1` | `47.5% -> 60.0%` (`q=1`, **`T15: 37.5% -> 100.0%`**, `3/5` consol.) | `10/10` / `95.0%` | `3/3` / `95.8%` / **`1.0`** |
| `202` | `10/10` / `100.0%` / `5.6 -> 1.0` | `10/10` / `100.0%` / `125.2 -> 1.0` | `40.0% -> 40.0%` (`q=0`, `1/5` consol.) | `10/10` / `97.5%` | `1/1` / `100.0%` / **`1.0`** |
| **Mean** | **`96.7%` / `97.5%` / `3.1x`** | **`96.7%` / `98.3%` / `23.5x`** | **`51.67% -> 55.83%` (`+4.17 pp`, `5:0`)** | **`100.0%` / `95.8%`** | **`100.0%` / `98.2%` / `584.9x`** |

### Key Mechanistic Findings
1. **Zero-Shot Paraphrase Proceduralization Works Without Touching System-1 Weights:** Training `ProceduralCortex` (`140,624` params) strictly on Day-1 `train_id` traces with `50%` lexical-modality dropout transferred at `96.67%` habit hit rate and `98.33%` accuracy onto lexically disjoint `s_paraphrase` tasks while holding System-1 prose perplexity drift at exact `0.0000`.
2. **Epistemic Unused-Evidence Active Query Eliminates Real Version-Space Shortcuts:** On Seed 101 `T15_ood_incremental_csp`, System 2 initially produced a shortcut (`37.5%`) that ignored `EDIT1`/`EDIT2` on the conflict graph. Detecting the unused revision evidence, System 2 synthesized the edit-aware alternative inside `@1200`, selected a single disambiguating unlabeled candidate, and with `1` active query lifted `T15` from `37.5%` to `100.0%` (`McNemar 5:0`, `p = 0.0308`), which then consolidated cleanly into Day 3 (`1.0` eval).
3. **Biological Night-2 Consolidation Gate Prevents Habit Pollution:** Re-verifying newly discovered Day-2 OOD skills on an independent Day-2 bundle before Night-2 replay blocked Seed 42's brittle `37.5%` `T13` shortcut from entering `ProceduralCortex`, lifting Day-3 former-OOD transfer from `4.7x` (`134.2` evals) to **`584.9x` (`1.0` eval, `100%` habit hit rate, `98.2%` accuracy)**.
4. **Live Interactive End-to-End Closed Loop (`dual_brain_chat.py --demo`):** Verified live on GPU (`1,294 MB` VRAM): Turn 1 open prose -> `SYSTEM1_PROSE`; Turn 2 unseen paraphrase safe-route + 4 decoys rejected -> `SYSTEM1_HABIT` exact match (`387.5 ms`); Turn 3 counterfactual update -> `SYSTEM1_HABIT` exact match (`295.1 ms`); Turn 4 contradictory UNSAT puzzle -> honest `None` refusal (`249.3 ms`); Turn 5A novel OOD `T12` -> `SYSTEM2_SYNTH` (`62` evals) -> live `/sleep` (`11` skills) -> Turn 5B fresh unseen `T12` -> `SYSTEM1_HABIT` in **`1` eval (`62.0x` faster!)**.

---

## 3. Honest Failure Modes & Boundaries

1. **Why P3 Missed the Pre-Registered `65%` OOD Floor at `@1200` (`55.83%`):**
   - Improving contrastive hostile grounding (`DualBrainNLIBackend`) fixed `T06` on `s_paraphrase` (`2/2` seeds), which caused `seed 202` Wake-Sleep to retain a 6th `NODE_VEC` macro (`lib_3 = cavity_frust(sem_rel(WORLD_TEXT), $VAR_0)`). That extra recursive `NODE_VEC -> NODE_VEC` branching pushed `seed 202` `T11` from `1147` to `1231` evals (`+31` evals past the fixed `1200` cap) and `T13` from `1162` to `1456` evals (both still solve at `100%` right above `1200`), dropping `seed 202` `@1200` OOD from `80.0%` to `40.0%`.
   - On `seed 42` `T13`, `sr1` hit a `37.5%` `sem_anchor` shortcut at `566..655` evals; our Epistemic Unused-Evidence Probe DID find the exact `100%`-accurate depth-5 program, but it required `1191` additional evals (exceeding the remaining `545` evals inside the fixed `1200` budget).
   - We kept the pre-registered `@1200` budget and `65%` floor untouched rather than moving goalposts; accordingly `P3` stays honestly marked **`KILL`** despite `4/5` sub-criteria passing strongly.
2. **System-1 Small-LM Prose Quality:** The `22.28M` `HybridGatedDeltaNet` (`ood_fw4096 PPL = 170.6`) provides accurate `O(1)` metacognitive routing and embeddings, but greedy prose continuations remain repetitive (as seen in CLI Turn 1) due to the `tier_s` training scale.
3. **Structured Habit Noise Tolerance Scope:** Tier-1 habit dispatch checks strict `100%` (`6/6` or `7/7`) verification first across all top-5 candidates, and only permits `>= 5/6` (`<= 1` perceptual NLI glitch) for high-entropy `NODE_SET`/`EDGE` tasks at `prob >= 0.80` (keeping strict `100%` for `BOOL` and `ASSIGN` where accidental overlap is possible).

---

## 4. Verification & Reproducibility

- **Invariant Suite (Stages 11-15):** `python -m pytest tests/test_closed_loop_invariants.py tests/test_clutrr_invariants.py tests/test_brain_dual_invariants.py tests/test_brain_v2_invariants.py -q` -> **`46 passed in 51.19s`**.
- **Directed Edge & Question Orientation Audit (`train_id`, `val_id`, `s_paraphrase`):** **`0/977`** edge errors (`100.0%`) and **`0/135`** question errors (`100.0%`).
- **3-Seed Benchmark Artifact:** [`results/stage15_closed_loop_scoreboard.json`](results/stage15_closed_loop_scoreboard.json) (command: `python -u runner_closed_loop.py --seeds 42,101,202 --budget 1200 --out results/stage15_closed_loop_scoreboard.json`).
- **Live Interactive Demo:** `python -X utf8 dual_brain_chat.py --demo` -> `DEMO PASSED ALL CLOSED-LOOP CHECKS` (`1,294 MB` VRAM).
