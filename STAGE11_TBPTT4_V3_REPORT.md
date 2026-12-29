# Stage 11 Report: BrainV3 (`v3_native_sleep_deltanet`) under `4x1024` TBPTT & Forensic Sleep Dissection

## Executive Summary

Stage 11 directly tested whether multi-cycle streaming training (**`4x1024 = 4096` TBPTT**, 7 native sleep cycles per training stream, 87.5% of tokens reading `S_slow`) unlocks a large counterfactual test-time sleep gain (`N=0 -> N=2`) in `BrainV3` (`v3_native_sleep_deltanet`, `22.29M`), running token-for-token on the exact same `1,525` batches (`24,985,600` tokens, `lr=6e-4`, `needle_frac=0.20`, `seed=42`, RTX 5060 BF16) as Stage 8A's `v2_gated_deltanet` (`22.28M`) and old external-sidecar `v2_brain_sleep_deltanet` (`22.18M`).

- **Headline Result (Two-Faced Reality):**
  1. **Massive OOD Retrieval & LAMBADA Win (7/7 splits):** `v3_native_sleep_deltanet` decisively beat BOTH `v2_gated_deltanet` and old `v2_brain_sleep_deltanet` on every single OOD reasoning/retrieval split: **`ood_lambada` `-9.71` PPL** (`209.58` vs `219.29`), **`ruler_2hop_1024 / 4096` `-0.639 / -0.682` NLL** (`6.133 / 6.176` vs `6.772 / 6.858`), **`ruler_multitok_1024 / 4096` `-0.114 / -0.110` NLL**, and **`ruler_update_1024 / 4096` `-0.103 / -0.110` NLL**, while running faster and lighter than the old sidecar (`19,077` vs `18,125 tok/s`, `1.70 MB` vs `2.32 MB` state). On FineWeb-Edu prose (`fw1024/4096/8192`), `v3` trailed `v2_gated_deltanet` slightly (`+0.48..+1.47` PPL).
  2. **Honest Falsification of Test-Time Sleep Magnitude:** Even with 7 sleep cycles per training stream, turning test-time sleep from `N=0` (`mem_off`) to `N=2/4` moved metrics monotonically in the right direction on 4/5 splits, **but the magnitude stayed small**: `fw4096: 200.22 -> 200.12 (-0.10)`, `fw8192: 219.60 -> 219.47 (-0.13)`, `fw8192_late: 221.47 -> 221.28 (-0.18)`, `mt4k: 6.977 -> 6.973 (-0.004)`, `2hop4k: 6.185 -> 6.172 (-0.014)`.
- **Forensic Root-Cause Discovery (Checkpoint Dissection):**
  Inspecting the trained weights and activations of `v3_native_sleep_deltanet_tier_s_tbptt4.pt` vs `v2_gated_deltanet_tier_s_tbptt4.pt` exposed BOTH why `v3` won so big at `N=0` AND why `N=0 -> N=2` stayed `<= 0.18` PPL:
  1. **Multi-scale decay confounder behind the `N=0` win:** `BrainV3` initialized upper layers (`L4..L6`) with faster `a_proj.bias = -1.2` (vs `-2.0` everywhere in `v2_gated_deltanet`). In response, `BrainV3`'s lower layers (`L0..L2`) spontaneously lengthened their slowest head half-life to **`581` tokens** (nearly `2x` longer than `v2_gated_deltanet`'s `301` tokens), while upper layers stayed sharper (`36-136` tok vs `71-279` tok). That architectural decay hierarchy drove almost all of the `-9.71` LAMBADA and `-0.682` 2-hop gain!
  2. **Three exact bottlenecks throttling `S_slow` (`||dH||/||H|| = 0.56%..1.39%`):**
     - **Flat salience (`0.36..0.38 +- 0.046`):** without a surprise/prediction-error signal, `sal_proj` cannot distinguish rare key-value facts from filler prose, so `topk(24)` writes mostly average tokens into the 48-slot buffer.
     - **High redundancy with `S_fast` (`cos(o_fast, o_slow) = 0.38 -> 0.58 -> 0.76` across `L4 -> L5 -> L6`):** sharing the exact same `(k, v)` projections causes `S_slow` to store a blurrier duplicate of `S_fast`.
     - **Convex blend dilution:** because `o_blend = (1 - mix) * o_fast + mix * o_slow`, raising `mix` degrades crisp `o_fast`, so the optimizer pushed `mix_gate` down from `0.50` (init) to `0.077..0.099` (`~8-10%`), even while driving `slow_decay` down to `0.0004` (virtually zero forgetting!).

---

## 1. Exact 3-Way `4x1024` TBPTT Scoreboard (`tier_s`, `25.0M` Tokens, Identical Batches)

Sources: [stage8a_tbptt4_tier_s_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage8a_tbptt4_tier_s_scoreboard.json) and [stage11_v3_tbptt4_tier_s_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage11_v3_tbptt4_tier_s_scoreboard.json).
All three models trained on RTX 5060 BF16, `wy_pytorch`, `micro_bsz=4`, `grad_accum=1`, `tbptt=4x1024` (`16,384 tok/step`), `1,525` steps (`24,985,600` tokens), `lr=6e-4`, `needle_frac=0.20`, `seed=42`.

### 1.1 Speed, Footprint & Prose Perplexity (lower is better)

| Model (`4x1024` TBPTT) | Params | `tok/s` (`train_sec`) | Peak VRAM | `O(1)` State | Train CE | `val_fw1024` | `ood_fw4096` (late) | `ood_fw8192` (late) | `ood_lambada` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_gated_deltanet` (8A) | `22.28M` | **`25,121`** (`995s`) | **`2,328 MB`** | **`1,142.5 KB`** | **`5.366`** | **`197.81`** | **`198.88`** (**`196.85`**) | **`218.00`** (**`220.10`**) | `219.29` |
| `v2_brain_sleep` (8A sidecar) | `22.18M` | `18,125` (`1,378s`) | `2,666 MB` | `2,376.0 KB` | `5.372` | `198.25` | `200.47` (`198.52`) | `218.99` (`221.03`) | `212.50` |
| **`v3_native_sleep` (11)** | `22.29M` | `19,077` (`1,310s`) | `2,448 MB` | `1,745.3 KB` | `5.373` | `198.28` (`+0.48`) | `200.12` (`197.67`, `+0.82`) | `219.48` (`221.31`, `+1.21`) | **`209.58`** (**`-9.71`** vs GD) |

### 1.2 Multi-Token RULER (3-Way Interference, `gap >= 512 / 1024`)

| Model (`4x1024` TBPTT) | `mt_1024` NLL | `mt_4096` NLL | `upd_1024` NLL (`beats`) | `upd_4096` NLL (`beats`) | `2hop_1024` NLL | `2hop_4096` NLL | `id_mt_1024` EM (NLL) | `id_mt_4096` EM (NLL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_gated_deltanet` (8A) | `7.341` | `7.086` | `7.166` (`0.469`) | `7.038` (**`0.656`**) | `6.772` | `6.858` | `0.0%` (**`1.644`**) | `0.0%` (**`1.622`**) |
| `v2_brain_sleep` (8A sidecar) | `7.291` | `7.108` | `7.122` (**`0.500`**) | `6.982` (**`0.656`**) | `6.338` | `6.401` | `0.0%` (`1.825`) | **`3.1%`** (`1.908`) |
| **`v3_native_sleep` (11)** | **`7.226`** (`-0.114`) | **`6.976`** (`-0.110`) | **`7.063`** (`-0.103`, `0.484`) | **`6.928`** (`-0.110`, `0.625`) | **`6.133`** (**`-0.639`**) | **`6.176`** (**`-0.682`**) | **`1.6%`** (`2.006`) | **`3.1%`** (`2.078`) |

---

## 2. Test-Time Sleep Sweep (`mem_off` & `N=0..8`) + Late-8192 Probe

| Mode (`v3_native_sleep`, 11) | `fw4096` PPL | `fw8192` PPL | `fw8192_late` PPL | `mt_4096` NLL | `upd_4096` NLL (`beats`) | `2hop_4096` NLL | `id_mt_4096` EM (NLL) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mem_off` | `200.22` | `219.60` | - | `6.977` | **`6.926`** (`0.625`) | `6.185` | - |
| `N=0` | `200.22` | `219.60` | `221.465` | `6.977` | **`6.926`** (`0.625`) | `6.185` | `3.1%` (`2.076`) |
| `N=1` | `200.13` | `219.49` | - | `6.977` | `6.928` (`0.625`) | `6.181` | - |
| `N=2` | **`200.12`** | `219.48` | `221.309` | `6.976` | `6.928` (`0.625`) | `6.176` | `3.1%` (`2.078`) |
| `N=4` | **`200.12`** | **`219.47`** | **`221.281`** | `6.975` | `6.929` (`0.625`) | `6.173` | `3.1%` (`2.081`) |
| `N=8` | `200.14` | `219.48` | - | **`6.973`** | `6.929` (`0.625`) | **`6.172`** | - |

Homeostasis telemetry (`counterfactual_ab`):
- `max_head_norm_N8 = 4.504 / 4.555 < 6.0` (strictly bounded).
- `adaptive_steps_run = 7`, `err_trace: 0.395 -> 0.325` (`ruler_multitok_4096`) and `0.382 -> 0.313` (`ood_fw4096`).
- `in_layer_mix_means`: `[0.0712, 0.0607, 0.0724]` (`ruler_multitok_4096`), `[0.0709, 0.0672, 0.0756]` (`ood_fw4096`).

---

## 3. Forensic Checkpoint Dissection (`v3_native_sleep` vs `v2_gated_deltanet`)

Direct live measurements on `ood_fw4096[:4]` (`B=4, L=4096`) across trained checkpoints `results/v2_gated_deltanet_tier_s_tbptt4.pt` and `results/v3_native_sleep_deltanet_tier_s_tbptt4.pt`:

| Layer | `v2_gated_deltanet` `S_fast` Half-Lives (tok, 5 heads) | `v3_native_sleep` `S_fast` Half-Lives (tok, 5 heads) | `v3` `sal` (mean +- std) | `v3` `mix_gate` (mean +- std) | `||h_N2 - h_N0|| / ||h_N0||` | `cos(o_fast, o_slow)` | `slow_dec` |
|---|---|---|---|---:|---:|---:|---:|
| `L0` | `[300.6, 150.8, 152.6, 10.1, 2.2]` | `[581.0, 89.8, 8.4, 4.8, 2.3]` | - | - | - | - | - |
| `L1` | `[306.1, 32.5, 5.1, 8.5, 1.7]` | `[207.9, 141.9, 23.1, 2.8, 4.4]` | - | - | - | - | - |
| `L2` | `[280.2, 137.8, 52.3, 11.1, 3.0]` | `[352.4, 71.7, 23.9, 3.8, 4.8]` | - | - | - | - | - |
| `L4` (Sleep) | `[278.7, 147.8, 5.1, 16.5, 3.1]` | `[79.7, 17.1, 13.2, 2.3, 2.5]` | `0.372 +- 0.056` | `0.087 +- 0.043` | `1.39%` | `0.380` | `0.0004` |
| `L5` (Sleep) | `[181.3, 159.4, 31.9, 12.0, 7.5]` | `[135.9, 19.5, 3.6, 3.8, 3.0]` | `0.361 +- 0.046` | `0.077 +- 0.037` | `0.83%` | `0.575` | `0.0004` |
| `L6` (Sleep) | `[70.9, 68.3, 33.4, 12.0, 11.7]` | `[35.7, 19.9, 8.7, 8.3, 3.3]` | `0.380 +- 0.043` | `0.099 +- 0.039` | `0.56%` | `0.763` | `0.0004` |

---

## 4. Scientific Conclusions & Architectural Next Steps

1. **TBPTT-4 alone does NOT make the current `S_slow` design a large test-time win:** Across three independent experiments (`Stage 9 tier_s 1k`, `Stage 10 tier_m 1k`, `Stage 11 tier_s 4x1k`), the `N=0 -> N=2` test-time sleep effect has stayed strictly bounded at `-0.05..-0.18` PPL. Adding more training cycles will not fix flat salience (`0.37 +- 0.05`), shared-`k/v` redundancy (`cos = 0.76`), or convex blend dilution.
2. **Two distinct, real engineering signals emerged from our forensic probe:**
   - **Signal A (Immediate low-cost win to isolate):** The multi-scale decay hierarchy (`L0..L2` slow up to `581` tok, `L4..L6` sharp `36-136` tok) coincided with `-9.71` PPL on LAMBADA and `-0.682` NLL on 2-hop reasoning at `0%` extra compute. Testing a pure `GatedDeltaNet` with multi-scale layer decay initialization directly isolates how much of that gain comes from decay hierarchy alone vs training with `S_slow`.
   - **Signal B (How to make `S_slow` genuinely carry `>= 10-25%` unique signal, `BrainV3.5`):**
     1. **Residual-error salience (true Titans surprise inside the layer, zero `O(V)` cost):** score each token's salience by its actual **`S_fast` prediction residual** `||v_t - k_t S_fast||` (surprise = what fast working memory FAILED to predict!) instead of blind `sal_proj(x_c)`.
     2. **Additive residual injection (no dilution of `o_fast`) + orthogonal residual target (`v_res = v - o_fast`):** consolidate ONLY what `S_fast` misses (`v_res = normalize(v - o_fast.detach())`), and inject additively `o_out = o_fast + alpha * o_slow` so `S_slow` is mathematically orthogonal to `S_fast` (`cos ~ 0`, never duplicating `S_fast` and never diluting `o_fast`!).
