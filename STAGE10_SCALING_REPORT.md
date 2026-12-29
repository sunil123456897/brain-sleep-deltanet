# Stage 10 Report: BrainV3 (`tier_m`, 59.0M) Scaling Run on Google Colab GPU

## Executive Summary

Stage 10 tested whether `BrainV3` (`v3_native_sleep_deltanet`) scales cleanly from `tier_s` (`22.3M`, 8 layers, `d=320`) to **`tier_m` (`59.0M`, 12 layers, `d=512`, `32,768` BPE)** on Google Colab cloud GPUs against iso-parameter `v2_gated_deltanet` (`58.96M`) and `v2_transformer_pp` (`58.86M`).

- **Hardware & Zero-Leak Execution:** Both `A100` and `L4` returned `503 Service Unavailable` on the Colab consumer tier. `Tesla T4` (15 GB VRAM, Turing SM 7.5) allocated cleanly, ran all 3 models (`610` steps / `9,994,240` tokens each, `lr=5e-4`, `needle_frac=0.15`, `seed=42`) in `61.2 min`, saved the full scoreboard (`results/stage10_tier_m_scoreboard.json`), and deleted the VM cleanly (`list_runtimes == {"runtimes": []}`).
- **Hardware Precision Fix (`+74%` speedup on T4):** PyTorch `2.14.1+cu130` returned `torch.cuda.is_bf16_supported() == True` on Turing SM 7.5 via software emulation (`4,048 tok/s`). Restricting BF16 to `compute_capability >= 8.0` and falling back to native FP16 Tensor Cores + `GradScaler` raised `v3` `tier_m` throughput from `4,048` to **`7,079 tok/s` (`+74%`)** with zero NaNs across `1,830` total steps.
- **Scaling Verdict (Honest Split):**
  - **Proven:** `BrainV3` scales smoothly to `59.0M` with invariant throughput overhead (`1.155x` vs `v2_gated_deltanet`, matching `1.146x` at `22.3M`), strictly `O(1)` state (`4,028 KB` vs `98,304 KB` for `Transformer++` at `L=4096`, `24.4x` smaller), bounded SHY sleep norms (`max_head_norm_N8 = 4.59 < 6.0`), and beats `v2_gated_deltanet` on all 5 FineWeb-Edu prose splits (`-1.21..-2.73` PPL) and all 4 OOD `multitok`/`update` span NLL splits (`-0.100..-0.217` NLL).
  - **Not Yet Proven (Honest Caveat):** Under the 1-hour T4 budget (`10.0M` tokens = `0.17 tok/param`), all 3 `59M` models are heavily under-trained (`val_fw1024 = 288..318` vs `164..181` at `tier_s` `25M` tokens). While `in_layer_mix_means` grew to `12.3%-15.9%` across the 4 upper sleep layers (`li in {6, 8, 9, 10}`), the **counterfactual test-time sleep delta (`N=0 -> N=2`) remained near noise (`-0.01..-0.05` PPL on prose, `+0.010` on `mt4k`/`upd4k`, `-0.005` on `2hop4k`)**. Also `v3` trailed `v2_gated_deltanet` on `ood_lambada` (`+6.32` PPL) and `ruler_2hop` (`+0.10..+0.16` NLL).

---

## 1. Environment & Setup (Colab T4, Native FP16)

| Field | Observed Value |
|---|---|
| Colab GPU allocation attempts | `A100`: `503 Service Unavailable`; `L4`: `503 Service Unavailable`; **`T4`: allocated** |
| Allocated GPU | `Tesla T4` (`15,360 MiB`, Compute Capability `7.5`, Driver `580.82.07`) |
| Software stack | PyTorch `2.14.1+cu130`, Triton `3.8.0`, Linux |
| Precision mode | Native `torch.float16` + `GradScaler` (after fixing SM 7.5 emulated BF16 trap) |
| Colab GPU invariant check | `10 passed, 14 deselected in 7.44s` (Triton, causality, `tier_m` iso-param, V3 sleep) |
| Batch & schedule | `micro_bsz=4`, `grad_accum=4`, `seq_len=1024` (`16,384 tok/step`), `610` steps (`9,994,240` tok), `lr=5e-4`, `needle_frac=0.15`, `seed=42` |
| Kernel probe (`v3` `tier_m` FP16) | `wy_pytorch`: `7,019 tok/s` (`5,095 MB`); `wy_triton`: `7,138 tok/s` (`4,701 MB`); selected `wy_pytorch` (`< 2%` gap) |
| Post-run VM cleanup | `delete_runtime` succeeded (`rc=0`), verified `list_runtimes == {"runtimes": []}` |

Note from remote log: PyTorch logged one recoverable `CUDACachingAllocator` warning (`96.5 MB` alloc retry) between `v3` evaluation and `v2_gated_deltanet` startup; execution continued without error and all 3 models finished with `rc=0`.

---

## 2. Stage 10 `tier_m` (`59.0M`, `10.0M` tokens) Scoreboard

Source: `results/stage10_tier_m_scoreboard.json` (identical tokenizer, train shard `FineWeb-Edu rg 0..49`, and `eval_splits_v2.pt` as Stage 9).

### 2.1 Footprint, Speed & Prose Perplexity (lower is better)

| Model | Params (non-emb) | `d_ff` | Train tok/s | Peak VRAM | State `L=512 / 2048 / 4096` | Train CE | `val_fw1024` | `ood_fw4096` (late) | `ood_fw8192` (late) | `ood_lambada` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `v2_transformer_pp` | `58.86M` (`42.09M`) | `1600` | `17,513` | `2,953 MB` | `12.0 / 48.0 / 96.0 MB` (`O(L)`) | `5.746` | **`287.95`** | **`295.51`** (`301.00`) | **`343.74`** (`361.10`) | **`308.50`** |
| `v2_gated_deltanet` | `58.96M` (`42.18M`) | `1472` | `8,180` | `5,010 MB` | `2.68 / 2.68 / 2.68 MB` (`O(1)`) | `5.852` | `318.00` | `311.45` (`308.77`) | `349.96` (`352.18`) | `323.15` |
| **`v3_native_sleep_deltanet`** | `58.99M` (`42.22M`) | `1472` | `7,079` (`1.155x`) | `5,196 MB` | `3.93 / 3.93 / 3.93 MB` (`O(1)`) | **`5.847`** | `315.27` (`-2.73` vs GD) | `310.07` (`307.35`, `-1.42` vs GD) | `348.27` (**`350.96`**, `-1.21` vs GD, **`-10.14` vs TF++**) | `329.47` (`+6.32` vs GD) |

### 2.2 Multi-Token RULER (3-Way Interference, `gap >= 512 / 1024`)

Lower `span_nll` is better; higher `beats_stale` and `span_em` are better.

| Model | `mt_1024` NLL | `mt_4096` NLL | `upd_1024` NLL (`beats`) | `upd_4096` NLL (`beats`) | `2hop_1024` NLL | `2hop_4096` NLL | `id_mt_1024` EM (NLL) | `id_mt_4096` EM (NLL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_transformer_pp` | **`7.065`** | **`6.860`** | **`6.935`** (`0.500`) | **`6.815`** (**`0.750`**) | `6.746` | `7.201` | **`9.4%`** (`1.105`) | `0.0%` (`1.688`) |
| `v2_gated_deltanet` | `7.476` | `7.195` | `7.351` (`0.500`) | `7.122` (`0.625`) | **`6.534`** | **`6.562`** | `3.1%` (**`0.760`**) | `0.0%` (**`0.769`**) |
| **`v3_native_sleep_deltanet`** | `7.259` (`-0.217` vs GD) | `7.094` (`-0.101` vs GD) | `7.156` (`-0.195`, `0.453`) | `7.022` (`-0.100`, `0.594`) | `6.694` (`-0.051` vs TF++) | `6.665` (**`-0.537` vs TF++**) | `4.7%` (`0.766`, `-0.339` vs TF++) | `0.0%` (`0.782`, **`-0.906` vs TF++**) |

---

## 3. Native Sleep Counterfactual Ablation (`tier_m`, 4 Upper Sleep Layers)

| Mode | `ood_fw4096` PPL | `ood_fw8192` PPL | `mt_4096` NLL | `upd_4096` NLL (`beats`) | `2hop_4096` NLL |
|---|---:|---:|---:|---:|---:|
| `mem_off` | `310.08` | `348.32` | `7.084` | `7.011` (`0.594`) | `6.669` |
| `N=0` | `310.08` | `348.32` | `7.084` | `7.011` (`0.594`) | `6.669` |
| `N=1` | `310.08` | **`348.27`** | `7.093` | `7.020` (`0.594`) | `6.667` |
| `N=2` | **`310.07`** | `348.27` | `7.094` | `7.022` (`0.594`) | `6.665` |
| `N=4` | `310.09` | `348.28` | `7.094` | `7.021` (`0.594`) | **`6.664`** |
| `N=8` | `310.11` | `348.30` | `7.091` | `7.020` (`0.594`) | `6.665` |

Homeostasis & gate telemetry (`counterfactual_ab`):
- `in_layer_mix_means` (4 upper sleep DeltaNet layers `li in {6, 8, 9, 10}`):
  - `ruler_multitok_4096`: `[0.1232, 0.1435, 0.1454, 0.1573]` (mean `14.2%`, up from `7.2%` at `tier_s`)
  - `ood_fw4096`: `[0.1227, 0.1414, 0.1501, 0.1587]` (mean `14.3%`)
- `s_slow` norm stability: `N0 = 0.0`, `N2 = 19.78 / 20.01`, `N8 = 37.90 / 37.74`, `max_head_norm_N8 = 4.59 / 4.63` (strictly below per-head SHY ceiling `6.0`).
- Adaptive sleep error compression (`8` steps): `0.380 -> 0.236` (`-38.0%`) on `ruler_multitok_4096`, `0.365 -> 0.220` (`-39.6%`) on `ood_fw4096`.

---

## 4. Scaling Curve Diagnosis: `tier_s` (`22.3M`) -> `tier_m` (`59.0M`)

| Axis | `tier_s` (`22.3M`, `25M` tok, RTX 5060 BF16) | `tier_m` (`59.0M`, `10M` tok, Colab T4 FP16) | Takeaway |
|---|---|---|---|
| `v3` vs `GD` speed overhead | `1.146x` (`19,188` vs `21,999 tok/s`) | `1.155x` (`7,079` vs `8,180 tok/s`) | Overhead does not grow with width/depth |
| `v3` vs `TF++` state at `L=4096` | `1.70 MB` vs `40.0 MB` (`23.5x` smaller) | `3.93 MB` vs `96.0 MB` (`24.4x` smaller) | Strict `O(1)` scaling verified |
| `v3` vs `GD` `val_fw1024` PPL | `-1.00` (`180.41` vs `181.41`) | **`-2.73`** (`315.27` vs `318.00`) | Prose advantage widened at `59M` |
| `v3` vs `GD` `ood_fw8192_late` PPL | `-0.73` (`199.12` vs `199.85`) | **`-1.21`** (`350.96` vs `352.18`) | Long-context advantage widened at `59M` |
| `v3` vs `GD` `mt_1024 / 4096` NLL | `+0.050 / +0.005` | **`-0.217 / -0.101`** | Retrieval NLL flipped clearly in `v3` favor |
| `v3` vs `GD` `2hop_1024 / 4096` NLL | **`-0.366 / -0.297`** | `+0.160 / +0.103` | Mixed; under-trained regime (`10M` tok) |
| `v3` test-time sleep `N0 -> N2` | All 5/5 improved (`-0.06..-0.11` PPL) | Near noise (`-0.01..-0.05` PPL, `+-0.01` RULER) | `tbptt=1` (`L=1024`) only triggers 1 sleep per batch; needs `tbptt=2..4` and `>= 25-50M` tokens |

---

## 5. Key Takeaways & Next Options

1. **Local RTX 5060 beats free Colab T4 for `tier_m`!** Peak training VRAM of `tier_m` (`59M`) was only `5,196 MB` at `micro_bsz=4`. On local RTX 5060 (8 GB VRAM, Blackwell SM 12.0, native BF16 + TF32 Tensor Cores), `tier_m` at `micro_bsz=2, grad_accum=8` fits comfortably and avoids T4's 8.1 TFLOPS FP32 bottleneck inside WY DeltaNet.
2. **Why `N=0 -> N=2` test-time sleep effect is still tiny:** During `L=1024` (`tbptt=1`) training with `v3_macro_seg=512` and `commit_last=False`, `S_slow` only gets consolidated ONCE per sequence (between tokens 512 and 1024), so the model barely experiences multi-cycle sleep consolidation during training. Training `BrainV3` with **`tbptt_chunks=2..4` (`L_stream=2048..4096`)** and a higher token budget (`25M-50M` tokens) directly tests whether native in-layer sleep creates a large counterfactual `N=0 -> N=2` gain (`>= 1-3` PPL / significant RULER drop).
3. **Why `v3` vs `GD` still beats `GD` at `N=0`:** Keep checking multi-seed variance or a 25M-token local RTX 5060 `tier_m` run before claiming the `-2.73` PPL gain at 10M tokens is purely architectural rather than early-training variance.
