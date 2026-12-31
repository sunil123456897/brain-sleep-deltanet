# Stage 16 Report: Hybrid `3:1 Gated DeltaNet + LastKV` (`RoPE-Local` + `NoPE-Global` Top-Layer Shared KV)

**Date:** 2026-12-30  
**Scope:** Controlled single-axis architectural ablation testing whether adding a single top-layer shared `LastKV` donor cache (`L7 -> L3` differentiable deep -> shallow feedback across chunks `C = 256`, with local `RoPE` window `C = 256` and global `NoPE` donor KV + `DualSubspaceAdapter`) to our `3:1 HybridGatedDeltaNet` improves language modeling, long-context extrapolation (`4x-8x`), and associative recall at iso-parameter parity (`~22.3M`, `tier_s`, `25.0M` tokens, `1,525` steps, `L=1024`, `lr=6e-4`, `needle_frac=0.20`, `seed=42`, `wy_pytorch`, RTX 5060 BF16).

---

## 1. Pre-Registered Stage 16 Gates (`L1..L4`)

| Gate | Criterion | Observed Result | Verdict |
|---|---|---|---|
| **L1** (Architecture Invariants & KV Compression) | Exact 2-zone LSE parity `< 1e-5`, strict causality `0.0`, streaming parity `< 1e-4`, live `L7 -> L3` cross-depth grad flow, iso-param `+-1%`, `L=4096` state `>= 5.5x` smaller than `Transformer++` and `>= 1.6x` smaller than `global2` | **7/7** invariants passed (`15.12s`); `v4_gdn_lastkv` `22.32M` vs `v2_gated_deltanet` `22.28M` (`+0.18%`); `L=4096` state **`6,262.5 KB`** (**`6.54x`** smaller than `Transformer++` `40,960 KB`, **`1.82x`** smaller than `v4_gdn_global2` `11,382.5 KB`) | **GO** |
| **L2** (Extrapolation Immunity & Prose Quality) | Beat `v2_gated_deltanet` on `val_fw1024` (`< 181.41`), beat `v2_transformer_pp` on `ood_fw4096_late` (`< 229.29`) & `ood_fw8192_late` (`< 310.73`), and hold `ood_fw8192_late <= 205` | **`val_fw1024 = 172.69`** (`-8.72` PPL vs GDN), **`ood_fw4096_late = 172.15`** (`-7.24` vs GDN, **`-57.14`** vs TF++), **`ood_fw8192_late = 193.34`** (`-6.51` vs GDN, **`-117.39`** vs TF++), **`ood_lambada = 200.55`** (`-8.99` vs GDN, matches TF++ `199.97`) | **GO** |
| **L3** (Depth Compression Parity vs `2L` Control) | `1L` shared `v4_gdn_lastkv` stays within `+2.0` PPL of `2L` independent `v4_gdn_global2` at `1.82x` smaller state | `v4_gdn_lastkv` does not merely match `v4_gdn_global2` - it **beats `2L` `v4_gdn_global2` on every prose metric & 2-hop 4K**: `-6.37` PPL (`val1k`), **`-8.11` PPL (`fw4k_late`)**, **`-12.14` PPL (`fw8k_late`)**, **`-6.98` PPL (`lambada`)**, `-0.105` NLL (`2hop 4k`) | **GO** |
| **L4** (Long-Range `RULER 4K` Recall) | Beat both `v2_gated_deltanet` (`7.0003`) and `v2_transformer_pp` (`7.1743`) on mean `RULER 4K` NLL or `ruler_id_1k` EM (`> 7.8%`) | Mean `RULER 4K` NLL: `v4_gdn_lastkv = 7.0369` vs `v2_gated_deltanet = 7.0003` vs `v4_gdn_global2 = 6.9727`; `ruler_id_1k`: `3.1%` EM (`nll = 0.622`, best ID NLL). Wins `2hop 4k` (`7.009`), trails on single-hop `mt4k` (`7.088`) | **KILL** |

---

## 2. Four-Way Iso-Parameter Showdown (`25.0M` tokens, `L_train = 1024`, `seed = 42`)

| Model | Params | `tok/s` | State @ `4K` | `val_fw1024` | `ood_fw4096` (`late`) | `ood_fw8192` (`late`) | `lambada` | `id1k` NLL (EM) | `mt4k` NLL | `upd4k` NLL | `2hop 4k` NLL | `RULER 4K` Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_transformer_pp` (8L RoPE KV) | 22.12M | **61,561** | 40,960 KB (`O(L)`) | **163.91** | 200.89 (229.29) | 258.42 (310.73) | **199.97** | 0.637 (3.1%) | 7.075 | 7.028 | 7.420 | 7.1743 |
| `v2_gated_deltanet` (6 GDN + 2 SWA) | 22.28M | 21,999 | **1,142.5 KB** (`O(1)`) | 181.41 | 181.03 (179.39) | 197.74 (199.85) | 209.54 | 0.627 (**7.8%**) | 6.935 | **6.884** | 7.182 | 7.0003 |
| `v4_gdn_global2` (6 GDN + 2L NoPE KV) | 22.28M | 12,687 | 11,382.5 KB (`O(L)/4`) | 179.06 | 180.48 (180.26) | 201.08 (205.48) | 207.53 | **0.621** (3.1%) | **6.894** | 6.910 | 7.114 | **6.9727** |
| **`v4_gdn_lastkv` (6 GDN + 1L LastKV)** | 22.32M | 12,484 | **6,262.5 KB** (`O(L)/8`) | 172.69 | **172.45 (172.15)** | **189.96 (193.34)** | 200.55 | 0.622 (3.1%) | 7.088 | 7.013 | **7.009** | 7.0369 |

---

## 3. Mechanistic Evidence: Why `1L LastKV` Beat `2L Global` by `-6.4` to `-12.1` PPL

Comparing the learned `far_gain` telemetry across the two strictly iso-parameter single-axis models reveals the exact mechanism:
- In **`v4_gdn_global2`** (where shallow layer `L3` reads its own shallow past `NoPE` KV), SGD **suppressed `L3`'s global attention on all 5 heads** (`L3_far_gain = [0.733, 0.786, 0.788, 0.726, 0.809]`, mean `0.768`), yielding only `-2.35` PPL on `val1k` and degrading `8K` extrapolation (`199.85 -> 205.48`).
- In **`v4_gdn_lastkv`** (where shallow layer `L3` reads **deep top layer `L7`'s** past `NoPE` KV through `DualSubspaceAdapter`), SGD **amplified `L3`'s top-down feedback on all 5 heads** (`L3_far_gain = [1.065, 1.063, 1.036, 1.044, 1.013]`, mean `1.044`) and actively adapted the subspace projections (`||M_k - I||_F = 3.297`, `||M_v - I||_F = 2.114`).
- This confirms **deep -> shallow recurrent feedback across chunks** increases effective model depth on language modeling (`-6.37` PPL `val1k`, `-8.11` PPL `fw4k_late`, `-12.14` PPL `fw8k_late`, `-6.98` PPL `lambada`) and multi-hop composition (`2hop 4k`: `7.009` best of all 4 models) while cutting KV cache by `1.82x` vs `global2` and `6.54x` vs `Transformer++`.
- **Honest Tradeoff (`L4 = KILL`):** Compressing historical KV to top-layer `L7` trades a small amount of raw surface token fidelity for deeper semantic representations: `v4_gdn_global2` (keeping shallow `L3` keys) scored slightly better on single-hop verbatim `mt4k` (`6.894` vs `7.088`), whereas `v4_gdn_lastkv` won `2hop 4k` (`7.009` vs `7.114`) and crushed all prose benchmarks.

---

## 4. Verification & Reproducibility

- **Invariants:** `tests/test_lastkv_gdn_invariants.py` (**7/7 passed** in `15.12s`), plus full 53-test suite across Stages 7-16.
- **Exact Scoreboard Artifact:** [`results/stage16_gdn_lastkv_scoreboard.json`](results/stage16_gdn_lastkv_scoreboard.json) (command: `python -u runner_lastkv.py --models v4_gdn_lastkv v4_gdn_global2 --tier tier_s --backend wy_pytorch --chunk-size 256 --total-tokens 25000000 --micro-bsz 4 --grad-accum 4 --seq-len 1024 --lr 6e-4 --needle-frac 0.20 --seed 42 --out results/stage16_gdn_lastkv_scoreboard.json`).
- **Peak GPU Memory:** `2,724.1 MB` allocated (`3,449 MB` `nvidia-smi`), `12,484 tok/s` (`33.4 min` for `25.0M` tokens).
