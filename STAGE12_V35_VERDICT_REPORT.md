# Stage 12 Report: Confounder Control (`v3_multiscale_deltanet`), `BrainV3.5` (`v35_residual_sleep_deltanet`), and Final `KILL` Verdict on In-Layer Matrix Sleep

## Executive Summary

Stage 12 executed the pre-registered **Track A** `GO / KILL` experiment on RTX 5060 BF16 across the exact same `1,525` `4x1024` TBPTT batches (`24,985,600` tokens, `lr=6e-4`, `needle_frac=0.20`, `seed=42`) as Stage 8A and Stage 11:

1. **Pre-Registered `KILL` Verdict on In-Layer Continuous Matrix Sleep:**
   `BrainV3.5` (`v35_residual_sleep_deltanet`, `22.35M`) mechanically fixed ALL THREE Stage-11 forensic bottlenecks:
   - Exact WY pre-write residual salience (`return_err=True`, verified `< 1e-4` FP32 against exact `v_t - alpha_t * k_t S_{t-1}`) raised salience contrast **`5.5x`** (`sal_std: 0.043 -> 0.251..0.253`).
   - Consolidating normalized WY innovations `e_unit` + per-head read adapter `slow_read_w` cut fast-vs-slow cosine redundancy from `0.38 / 0.58 / 0.76` down to **`0.32 / 0.25 / 0.50`**.
   - Verified sleep rollback achieved `100%` accepted monotonic error reduction (`0.79 -> 0.48`, `max_head_norm = 5.76 < 6.0`), and additive readout (`o_fast + mix * o_slow`) removed convex dilution.
   - **Yet the optimizer STILL pushed `mix_gate` down from `0.269` to `0.045..0.057` (`||dH||/||H|| = 0.12%..0.34%`), and test-time sleep `N=0 -> N=2/4` produced only `-0.02` PPL (`fw4096: 200.42 -> 200.40`, `fw8192: 220.11 -> 220.11`, `2hop4k: 6.293 -> 6.292`) while slowing training `2.2x` (`9,610` vs `20,901 tok/s`).**
   - Pre-registered GO threshold (`>= -1.0` PPL or `>= -0.10` RULER NLL from `N=0 -> N=2/4`) was decisively missed. **In-layer linear matrix sleep (`S_slow` outer-product superposition) is officially closed (`KILL`) after 4 architectures (`BrainV2 v1`, `BrainV2 v2`, `BrainV3`, `BrainV3.5`).**

2. **Confounder Control (`v3_multiscale_deltanet`) Refuted the Decay-Only Explanation:**
   Surprisingly, initializing upper DeltaNet layers with faster decay (`a_proj.bias = -1.2`, `A_log = linspace(-1.8, -0.2)`) **without** sleep did **NOT** reproduce Stage 11's massive `ood_lambada` (`-9.71`) or `ruler_2hop` (`-0.68`) wins:
   - `v3_multiscale_deltanet` achieved only `lambada = 217.73` (`-1.56` vs `219.29`) and `2hop 1k/4k = 6.731 / 6.815` (`-0.04`), while collapsing upper layers to `4-62` tok and keeping `L0` at `265` tok (note: it did boost `id_mt_4096 EM` from `0.0%` to **`9.4%`**).
   - By contrast, **all three** sleep-trained models (`v2_brain_sleep`, `v3_native_sleep`, `v35_residual_sleep`) independently extended `L0` half-life to **`518-581` tokens** and gained **`-6.79` to `-10.87` PPL on `ood_lambada`** (`v35` hit **`208.42`**, best of all 5 models!) and **`-0.43` to `-0.68` NLL on `ruler_2hop`** - even at `N=0` (`mem_off`)! Thus the slow-memory pathway acted purely as a **training-time representation regularizer** shifting long-context retention into early layers (`L0..L2`), NOT as an effective test-time memory readout.

---

## 1. Exact 5-Way `4x1024` TBPTT Scoreboard (`tier_s`, `25.0M` Tokens, Identical `1,525` Batches)

Sources: [stage8a_tbptt4_tier_s_scoreboard.json](results/stage8a_tbptt4_tier_s_scoreboard.json), [stage11_v3_tbptt4_tier_s_scoreboard.json](results/stage11_v3_tbptt4_tier_s_scoreboard.json), and [stage12_v35_tbptt4_tier_s_scoreboard.json](results/stage12_v35_tbptt4_tier_s_scoreboard.json).
All 5 models trained on RTX 5060 BF16, `wy_pytorch`, `micro_bsz=4`, `grad_accum=1`, `tbptt=4x1024`, `1,525` steps (`24,985,600` tok), `lr=6e-4`, `needle_frac=0.20`, `seed=42`.

### 1.1 Speed, State & Prose Perplexity (lower is better)

| Model (`4x1024` TBPTT) | Params | `tok/s` (`train_sec`) | `O(1)` State | Train CE | `val_fw1024` | `ood_fw4096` (late) | `ood_fw8192` (late) | `ood_lambada` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_gated_deltanet` (8A, `-2.0`) | `22.28M` | **`25,121`** (`995s`) | **`1,142.5 KB`** | **`5.366`** | **`197.81`** | **`198.88`** (**`196.85`**) | **`218.00`** (**`220.10`**) | `219.29` |
| `v3_multiscale_deltanet` (12, `-1.2` ctrl) | `22.28M` | `20,901` (`1,195s`) | **`1,142.5 KB`** | `5.371` | `198.08` | `200.58` (`198.42`) | `219.31` (`221.86`) | `217.73` |
| `v2_brain_sleep` (8A, sidecar) | `22.18M` | `18,125` (`1,378s`) | `2,376.0 KB` | `5.372` | `198.25` | `200.47` (`198.52`) | `218.99` (`221.03`) | `212.50` |
| `v3_native_sleep` (11, convex) | `22.29M` | `19,077` (`1,310s`) | `1,745.3 KB` | `5.373` | `198.28` | `200.12` (`197.67`) | `219.48` (`221.31`) | `209.58` |
| `v35_residual_sleep` (12, WY-res) | `22.35M` | `9,610` (`2,600s`) | `1,745.3 KB` | `5.376` | `198.61` | `200.41` (`198.11`) | `220.11` (`221.77`) | **`208.42`** (`-10.87`) |

### 1.2 Multi-Token RULER (3-Way Interference, `gap >= 512 / 1024`)

| Model (`4x1024` TBPTT) | `mt_1024` NLL | `mt_4096` NLL | `upd_1024` NLL (`beats`) | `upd_4096` NLL (`beats`) | `2hop_1024` NLL | `2hop_4096` NLL | `id_mt_1024` EM (NLL) | `id_mt_4096` EM (NLL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_gated_deltanet` (8A) | `7.341` | `7.086` | `7.166` (`0.469`) | `7.038` (**`0.656`**) | `6.772` | `6.858` | `0.0%` (`1.644`) | `0.0%` (**`1.622`**) |
| `v3_multiscale_deltanet` (12) | `7.300` | `7.010` | `7.112` (`0.484`) | `6.985` (**`0.656`**) | `6.731` | `6.815` | `1.6%` (**`1.621`**) | **`9.4%`** (`1.627`) |
| `v2_brain_sleep` (8A) | `7.291` | `7.108` | `7.122` (**`0.500`**) | `6.982` (**`0.656`**) | `6.338` | `6.401` | `0.0%` (`1.825`) | `3.1%` (`1.908`) |
| `v3_native_sleep` (11) | **`7.226`** | **`6.976`** | **`7.063`** (`0.484`) | **`6.928`** (`0.625`) | **`6.133`** | **`6.176`** | `1.6%` (`2.006`) | `3.1%` (`2.078`) |
| `v35_residual_sleep` (12) | `7.326` | `7.104` | `7.144` (**`0.500`**) | `7.031` (**`0.656`**) | `6.245` | `6.293` | **`3.1%`** (`2.017`) | `0.0%` (`2.137`) |

---

## 2. `BrainV3.5` Sleep Sweep & Forensic Checkpoint Dissection

| Mode (`v35_residual_sleep`, 12) | `fw4096` PPL | `fw8192` PPL | `mt_4096` NLL | `upd_4096` NLL (`beats`) | `2hop_4096` NLL |
|---|---:|---:|---:|---:|---:|
| `mem_off` / `N=0` | `200.42` | `220.11` | `7.103` | **`7.029`** (`0.656`) | `6.293` |
| `N=1` | `200.41` | `220.11` | `7.104` | `7.031` (`0.656`) | `6.293` |
| `N=2` | `200.41` | `220.11` | `7.104` | `7.031` (`0.656`) | `6.293` |
| `N=4` | **`200.40`** | `220.11` | `7.103` | `7.030` (`0.656`) | **`6.292`** |
| `N=8` | `200.41` | `220.11` | **`7.102`** | `7.029` (`0.656`) | `6.293` |

Forensic layer comparison on `ood_fw4096[:4]` (`B=4, L=4096`):

| Layer | `v3_multiscale_deltanet` `S_fast` HL (tok) | `v35_residual_sleep` `S_fast` HL (tok) | `v35` `sal_std` | `v35` `accept` | `v35` `mix` / `norm_w` | `||dH|| / ||H||` | `cos(o_fast, o_slow)` |
|---|---|---|---:|---:|---:|---:|---:|
| `L0` | `[264.5, 226.2, 174.5, 10.8, 2.2]` | `[518.0, 69.0, 9.1, 5.2, 2.2]` | - | - | - | - | - |
| `L1` | `[220.0, 53.6, 4.5, 12.7, 1.8]` | `[213.9, 151.0, 22.4, 3.2, 3.6]` | - | - | - | - | - |
| `L2` | `[308.3, 174.5, 151.1, 10.8, 5.4]` | `[339.9, 63.3, 23.1, 4.3, 6.2]` | - | - | - | - | - |
| `L4` | `[61.7, 6.7, 4.6, 4.1, 1.9]` | `[63.9, 9.4, 13.6, 2.5, 2.3]` | `0.251` | `1.000` | `0.057 / 0.310` | `0.34%` | `0.320` |
| `L5` | `[16.1, 15.8, 5.2, 5.1, 3.0]` | `[142.3, 18.6, 3.7, 3.6, 2.7]` | `0.253` | `1.000` | `0.045 / 0.306` | `0.17%` | `0.246` |
| `L6` | `[4.1, 20.9, 7.1, 6.0, 2.6]` | `[66.8, 40.5, 8.7, 11.6, 3.1]` | `0.253` | `1.000` | `0.047 / 0.308` | `0.12%` | `0.502` |

---

## 3. Synthesis Across Both Labs (`Мозг` + `neuro_symbolic_sleep`) & Clean Next Direction

We now have two clean, complementary empirical theorems backed by 12 stages in `Мозг` and 3 stages (`H1..H5 = GO`) in `neuro_symbolic_sleep`:

1. **What works for System 1 (fast open-domain language cortex):**
   `3:1` Chunkwise WY `HybridGatedDeltaNet` + `SWA(256)` (`1.12 MB` `O(1)` state at `22M`, `2.68 MB` at `59M`, beating `Transformer++` by `-111` PPL at `L=8192`). **Do NOT put ephemeral outer-product sleep matrices inside its layers** - SGD consistently rejects them (`< 0.5%` residual norm, `<= 0.18` PPL).
2. **What works for Sleep & System 2 (verified continual consolidation):**
   Discrete, lossless, verification-gated Wake-Sleep (`MDL` abstraction + `PolicyNet` REM dreaming + `UNSAT` rejection) proved `+35.83 pp` (`43:0 / 97:0` McNemar), `7.11x` ID speedup, and `0.51%` FAR in `neuro_symbolic_sleep` (`c3cc6b0`).
3. **Next Architectural Step (Track B - True Dual-Process Brain):**
   Build the clean **System 1 + System 2** bridge: keep lean `HybridGatedDeltaNet` as the fast `O(1)` language cortex, and connect discrete/verified Wake-Sleep (`neuro_symbolic_sleep` or between-session weight/adapter consolidation with held-out rollback) as the slow System-2 reasoning & continual-consolidation engine.
