# Stage-1 Hypotheses, Empirical Verdicts, and Stage-2 Synthesis

All metrics in this report come verbatim from [stage1_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage1_scoreboard.json) (v2 locked run: `--budget-sec 120 --batch-size 64 --lr 2e-3 --vram-cap-mb 5500 --seed 42`, NVIDIA GeForce RTX 5060, `torch 2.11.0.dev20260112+cu130`, BF16 autocast with FP32 internal memory states). Zero fabricated or interpolated numbers are used.

## 1. Testable Stage-1 Hypotheses

- **H1 (Sliding-window control ceiling):** A 1-day sliding-window Transformer (`ctrl0_swa`, `mem_state=None`) cannot solve `Ret` or `XHop` (`< 25%`) and should cap near its theoretical Day `D-1` ceiling (`Upd ~33%`, `XHop` r2-heuristic `~19.1%`).
- **H2 (Full-context oracle vs. horizon shift):** An architectural twin given all `D` days (`ctrl1_fullctx`, `O(D)` state) should master 1-hop retention/overwrites in-distribution (`val_id >= 80%` initial target), while degrading under 3x horizon shift (`D=12`) if it leans on seen RoPE distances.
- **H3 (Unprotected fast-weight plasticity vs. proactive interference):** Online fast-weight updates without explicit erasure/sleep (`ctrl2_online_lora`, `cand1_lact_titans`, `cand2_hope_cms`) can capture Day-0 facts in `O(1)` memory, but will show elevated `stale_rate` on overwritten keys (`Upd`, `XHop_Upd`).
- **H4 (Sleep-time compute scaling):** Models exposing `supports_sleep_scaling=True` (`cand3_cmu_sleep`, `cand4_sleepgate`, `cand5_google_sleep_hicl`, `cand6_cmm_bdh`, `cand7_pathb_energy`) should improve consolidation or conflict resolution monotonically as `sleep_steps` scales across `[0, 1, 2, 4, 8]`.
- **H5 (Zero-shot unseen-entity transfer):** With a frozen unit-norm Gaussian entity codebook (`0..191` seen, `192..255` unseen) and cosine-tied head, architectures whose fast writes preserve codebook geometry should transfer zero-shot to `ood_unseen_ent`, whereas models collapsing into learned entity priors will score near `0%`.

## 2. Calibration History (v1 -> v2)

The initial Wave-1 v1 run (`--batch-size 32 --lr 1e-3`, random-init `TiedEntityHead`, no local conv stem, detached day-to-day memory carries) **failed calibration**: `ctrl1_fullctx` plateaued at `val_id=5.9%` (`oodE=0.1%`) despite overfitting a single fixed batch to `acc=1.000` in 50 steps. The lone v1 streaming signal came from `ctrl2_online_lora` (which then used an explicit `[FACT, s, r]->o` auxiliary loss), reaching `val_id=21.0%` / `oodE=16.1%` in `1,584` steps.

The v2 protocol applied four structural fixes before re-running all 10 models on identical rules:
1. Added causal residual `LocalContextStem(d_model=128, kernel_size=4)` in [common.py](file:///e:/эксперименты/Мозг/common.py) to bind local `[FACT, s, r, o]` tuples without hardcoded syntax parsing.
2. Eye-initialized `TiedEntityHead.out_proj` in [common.py](file:///e:/эксперименты/Мозг/common.py) (Step-0 identity alignment `1.000`).
3. Upgraded `ctrl0_swa` / `ctrl1_fullctx` to joint attention over `[ctx; q_vec]` (`ctx` bidirectional within `ctx`; each query attends `ctx` + itself only) and removed all `.detach()` calls on day-to-day `mem_state` carries across all `O(1)` candidates (verified by `test_day0_gradient_flow`).
4. Removed `FACT_ID` syntax parsing completely from all model files (verified by `test_no_privileged_syntax_parsing`), pre-generated deterministic CPU `train_pool` (`16,000` episodes per `D in {3,4,5}`) in [runner.py](file:///e:/эксперименты/Мозг/runner.py), and locked `--batch-size 64 --lr 2e-3`.

Wave-1 v2 calibration was approved under Option A: `ctrl0_swa` hit `Ret=3.4% / Upd=36.0% / XHop=15.7%`, and `ctrl1_fullctx` reached `Ret=100.0% / Upd=99.7% / val_id=74.2% / oodE=65.2%` (-5.8 pp short of the strict `80%` initial bar only because 2-hop composition was still climbing at 120s).

During Wave-2 execution, `cand2`, `cand4`, and `cand5` hit CUDA BF16/FP32 dtype mismatches inside `_fp32_ctx`; all three were fixed to cast incoming activations to FP32 before `nn.Linear` calls inside `autocast(enabled=False)` and re-verified before producing the final scoreboard.

## 3. Verdicts by Hypothesis

| Hypothesis | Verdict | Evidence from `results/stage1_scoreboard.json` |
|---|---|---|
| H1 (`ctrl0_swa` ceiling) | **CONFIRMED** | `Ret=3.4%`, `XHop=15.7%` (below `25%` gate and `19.1%` r2-heuristic ceiling), `Upd=36.0%` (right at `33.3%` Day `D-1` ceiling + chance), `val_id=17.0%`, `ood_horizon=17.1%`. |
| H2 (`ctrl1_fullctx` oracle & RoPE shift) | **PARTIALLY CONFIRMED** | `Ret=100.0%`, `Upd=99.7%` (`stale_rate_upd=0.3%`), `ood_unseen_ent=65.2%` (`Ret=86.7%`, `Upd=92.1%`), but `XHop=37.3%` / `XHop_Upd=30.6%` kept `val_id` at `74.2%` (below initial `80%` target). Horizon shift `D=12` crushed `Ret` from `100.0%` to `15.1%` while leaving `Upd` at `75.7%` (strong RoPE length sensitivity). |
| H3 (Unprotected plasticity & interference) | **PARTIALLY CONFIRMED (step-limited)** | `ctrl2_online_lora` (`11.0%`) and `cand1_lact_titans` (`10.8%`) both scored higher on `Ret` (`12.8%`, `13.7%`) than `Upd` (`7.6%`, `7.1%`), with `stale_rate_upd` (`12.0%`, `13.3%`) exceeding `Upd`. However, neither beat `ctrl0_swa` (`17.0%`) overall in 120s (`1,224-1,240` steps vs `9,285`). `cand2_hope_cms` stayed near floor (`4.7%`). |
| H4 (Sleep-time scaling) | **MIXED (2 directional, 3 flat/negative)** | `cand3_cmu_sleep` strongly increased `Ret` (`5.9% -> 15.6%`) across `N=0..8`, but proactive interference drove `stale_rate_upd` `5.5% -> 15.4%` and `Upd` fell `8.5% -> 4.0%` (`oodH` peaked at `N=1: 6.8%`). `cand7_pathb_energy` showed the cleanest directional erasure/composition slope (`Upd 6.9% -> 7.8%`, `stale_upd 5.8% -> 4.9%`, `XHop 8.0% -> 8.4%`, `XHop_Upd 5.3% -> 6.1%`, `oodH 5.1% -> 5.8%`) at `1.57 ms` sleep cost. `cand4` was nearly flat (`7.4% -> 7.5%`), `cand5` was flat (`6.4% -> 6.5%` at `35.36 ms` for `N=8`), and `cand6` declined slightly (`5.8% -> 5.5%`, `oodH 4.1% -> 3.7%`). |
| H5 (Zero-shot unseen entities) | **CONFIRMED** | Sharp bimodal split: codebook-aligned predictive writers transferred (`ctrl2_online_lora 10.7%`, `cand1_lact_titans 8.6%`, `cand3_cmu_sleep 3.9%`), whereas unaligned slot/expert/phase/Hebbian bottlenecks collapsed to seen-entity priors (`cand2, cand4, cand5, cand6, cand7` all `0.0%` rounded; raw `0.0000-0.0004`, `oodE loss 5.99-6.31`). |

> **Metric trap warning (`OOD_3Hop`):** `ctrl2_online_lora` (`11.9%`) and `cand7_pathb_energy` (`7.1%`) show higher `OOD_3Hop` numbers than `ctrl1_fullctx` (`0.6%`). This does **not** mean they solved 3-hop reasoning: `ctrl1_fullctx` emits confident wrong predictions on an unseen query tag (`Q_3HOP_ID`), whereas under-trained streaming models spread probability over active seen entities (`~4-12%` overlap). Always read `OOD_3Hop` jointly with `val_id` and `ood_3hop` loss.

## 4. Per-Model Verdicts

| Model | Ref | `val_id` | `oodE` | `oodH` | Sleep Slope | Verdict | Reason |
|---|---|---:|---:|---:|---|---|---|
| `ctrl0_swa` | baseline | `17.0%` | `1.1%` | `17.1%` | n/a | **Keep (Control)** | Exact Day `D-1` ceiling (`Ret 3.4%`, `Upd 36.0%`, `XHop 15.7%`). |
| `ctrl1_fullctx` | oracle (`O(D)`) | `74.2%` | `65.2%` | `41.0%` | n/a | **Keep (Control)** | `Ret 100.0%`, `Upd 99.7%`, strong `oodE`; exposes RoPE `D=12` drop (`Ret 15.1%`). |
| `ctrl2_online_lora` | online LoRA baseline | `11.0%` | `10.7%` | `7.8%` | n/a | **Keep (Baseline)** | Highest `O(1)` `val_id` and `oodE`, compact `32.0 KB` state, fast `1,240` steps. |
| `cand1_lact_titans` | `arXiv:2501.00663 + 2505.23735 + 2505.23884` | `10.8%` | `8.6%` | `6.7%` | n/a | **Advance (Stage-2 #1)** | Top neural memory candidate (`Ret 13.7%`, `oodE 8.6%`, `3.91 ms/day`, `1,224` steps). |
| `cand3_cmu_sleep` | `arXiv:2605.26099` | `8.8%` | `3.9%` | `5.6%` | `Ret +9.7 pp (0->8), Upd -4.5 pp (2->8)` | **Advance (Sleep Testbed)** | Broke `oodE` and proved offline consolidation amplifies `Ret`; needs erasure gate against `stale_upd 15.4%`. |
| `cand7_pathb_energy` | `ebt-jepa` + `path-b-lab` | `7.0%` | `0.0%` | `5.3%` | `Upd +0.9 pp`, `oodH +0.7 pp` | **Advance (Erasure/Bridge Testbed)** | Lowest sleep cost (`1.57 ms`) and only monotonic `Upd`/`stale_upd`/`XHop`/`oodH` gain; needs codebook-aligned write path to break `oodE=0%`. |
| `cand4_sleepgate` | `arXiv:2603.14517` | `7.5%` | `0.0%` | `6.3%` | flat (`7.4%->7.5%`) | **Hold / Redesign** | Mild `Ret +1.0 pp` at `N=0..4`, zero `oodE` transfer; conflict gate did not beat FIFO meaningfully. |
| `cand5_google_sleep_hicl` | `arXiv:2606.03979 + HiCL` | `6.4%` | `0.0%` | `5.3%` | flat (`6.4%->6.5%`) | **Eliminate (Stage-1)** | Slowest training (`650` steps), heaviest sleep (`7.83 ms` at `N=2`, `35.36 ms` at `N=8`), zero `oodE`, zero sleep gain. |
| `cand6_cmm_bdh` | `arXiv:2610.07907 + 2509.26507` | `5.7%` | `0.0%` | `3.9%` | negative (`5.8%->5.5%`) | **Eliminate (Stage-1)** | Highest VRAM (`3,063.2 MB`), zero `oodE`, regressed with more controller ticks. |
| `cand2_hope_cms` | `arXiv:2512.24695` | `4.7%` | `0.0%` | `4.0%` | n/a | **Eliminate (Stage-1)** | Lowest `val_id` (`4.7%`), highest `val_id` loss (`5.00`), zero `oodE`, `240.0 KB` state, `6.10 ms` wake. |

**Bottom-line caveat:** No `O(1)` streaming model surpassed `ctrl0_swa` (`17.0%`) within the 120s cold-start pure-query-CE budget. Advancing `cand1`, `cand3`, `cand7` (with `ctrl2` as baseline) means advancing the *most informative mechanisms*, not declaring Stage-1 solved.

## 5. Stage-2 Takeaways & Synthesis Plan

1. **Fix the step-deficit & supervision bottleneck first.** Streaming models executed only `650-1,240` steps in 120s (`3.5x-14.3x` fewer than `ctrl1`/`ctrl0`) with only `10` query targets per episode. The v1 vs v2 `ctrl2_online_lora` comparison (`21.0% / 16.1% oodE` with explicit auxiliary write supervision vs `11.0% / 10.7% oodE` with pure query CE) suggests self-supervised day-token prediction is the highest-leverage lever. Stage-2 should run **both** (a) a longer budget (e.g. `300-600s` + step-matched control curve) and (b) a clean label-free auxiliary next-token/masked objective on `day_tokens` (still zero `FACT_ID` hardcoding).
2. **Enforce codebook-aligned value paths.** Every model that broke `ood_unseen_ent` (`ctrl2`, `cand1`, `cand3`) wrote predictive targets directly aligned with `SharedTokenEmbedder`; every model that compressed writes solely through learned latent slots/experts/phase projections collapsed to `0.0%`. Stage-2 architectures should pass residual identity-aligned entity values into memory.
3. **Synthesize `cand1` + `cand3` + `cand7`:**
   - Fast chunk-parallel predictive memory (`cand1_lact_titans` / `ctrl2_online_lora`) for high throughput and zero-shot `oodE`.
   - Offline sleep consolidation (`cand3_cmu_sleep`) to amplify `Ret` (`+9.7 pp` observed across `N=0..8`).
   - Low-cost hollow-cavity conflict suppression (`cand7_pathb_energy`, `1.57 ms`) to counter `cand3`'s stale-memory spike (`stale_upd 5.5% -> 15.4%`) and boost `Upd`/`oodH`.
4. **Add truncated/chunked BPTT ablation.** Un-detached day-to-day BPTT solved zero-gradient Day-0 starvation (`test_day0_gradient_flow`), but pushed VRAM from `0.47-0.55 GB` (v1) to `2.17-3.06 GB` (v2) and cut throughput ~30-35%. Test local-window BPTT or straight-through detached carries once an auxiliary day loss is active.
5. **Fix `ctrl1_fullctx` baseline calibration on 2-hop & horizon.** Train `ctrl1_fullctx` past `val_id >= 90%` (longer budget or 2-hop curriculum) and evaluate ALiBi / relative-window or NoPE variants so the oracle isn't handicapped by RoPE length extrapolation at `D=12`.
