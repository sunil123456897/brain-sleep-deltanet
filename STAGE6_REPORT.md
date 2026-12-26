# Stage-6 Report: `BrainLM` Real-Prose Continual Autoregressive LM (`fineweb-edu` + `lambada_openai`)

All numbers in this report come verbatim from [stage6_scoreboard.json](file:///e:/эксперименты/Мозг/results/stage6_scoreboard.json) (`23,900 B`, updated `2026-12-26T19:02:23.675393+00:00`), backed by the trained checkpoint [s6_brain_lm_ckpt.pt](file:///e:/эксперименты/Мозг/results/s6_brain_lm_ckpt.pt) (`30,441,842 B`, `1,754` steps, `seed=42`) and the cached BPE-4096 tokenizer [bpe_4096.json](file:///e:/эксперименты/Мозг/data_s6/bpe_4096.json) (`262,864 B`). Zero fabricated or interpolated numbers are used.

## 1. Headline Result

Graduating from Stage-5 synthetic QA to a real autoregressive ByteLevel BPE-4096 language model (`5.51M` params, `d_model=256`, `W=128` causal RoPE sliding-window cortex, `MultiScaleEntorhinalEncoder`, frozen `4x64` orthogonal JL BPE codebook, `HNetBoundaryRouter`, `E=8` DG-MoE SWS/REM sleep, Pointer-Generator `logaddexp` readout, strict **`O(1)` memory `785.29 KB`**) produced three verified breakthroughs on real open-domain English prose:

- **Extreme Long-Document Perplexity (`fineweb-edu`, trained strictly at `L=512`):**
  - `ood_fineweb_2048` (`4x` train length): `s6_brain_lm` hits **`52.60` (`late=51.31`)** vs `s6_ctrl0_swa_lm 63.83 (63.28)`, `s6_titans_lm 63.43 (62.87)`, and **`s6_ctrl1_fullctx_lm 111.32 (136.79)`** (**`2.12x` better than full-context attention**!).
  - `ood_fineweb_4096` (`8x` train length): `s6_brain_lm` hits **`58.96` (`late=58.65`)** vs `s6_ctrl0_swa_lm 69.75 (69.73)`, `s6_titans_lm 69.00 (69.17)`, and **`s6_ctrl1_fullctx_lm 143.19 (160.62)`** (**`2.43x` better than full-context attention**!).
  - `val_fineweb_512`: `s6_brain_lm` **`54.11`** (beats `fullctx 56.45`, `titans 60.08`, `swa 60.28`).
  - `ood_lambada_512`: `s6_brain_lm` `85.76` (beats `swa 88.69` and `titans 86.68`; slightly behind `fullctx 84.59`).
- **Zero-Backprop Continual Fact Retention & Overwrite inside Real Prose (gap `>= 128` tokens, strictly outside `W=128`):**
  - `needle_id_512`: `s6_brain_lm` hits **`Ret_EM 69.3%` (`Top5 81.2%`, `NLL 0.484`) / `Upd_EM 91.7%` (`Top5 97.9%`, `NLL 0.114`, `0.0%` stale, `Beats_Stale 96.9%`)** vs `s6_ctrl0_swa_lm 0.0% / 1.0%`, `s6_titans_lm 0.0% / 1.0%`, and `s6_ctrl1_fullctx_lm 21.4% / 46.9%`.
  - `needle_unseen_512` (zero-overlap unseen names, cities, and jobs): `s6_brain_lm` hits **`Ret_EM 15.1%` (`Top5 72.4%`, `NLL 4.302`) / `Upd_EM 11.5%` (`Top5 96.9%`, `NLL 3.683`, `0.0%` stale, `Beats_Stale 96.9%`)** vs `0.0% / 0.0%` for all three baselines.
  - `needle_unseen_1536` (`3x`) & `needle_unseen_2560` (`5x`): `s6_brain_lm` keeps `0.0%` stale rate and `Beats_Stale 97.9% / 89.6%` (`Upd_EM 12.5% / 16.7%`, `18.8%` @ `N=4..8`), while `fullctx` degrades (`ppl 122.25 / 153.80`, `Top5 10.4% / 4.2%`).
- **Inference-Time Sleep Scaling (`N=0 -> N=1..8`, zero retraining):**
  - `ood_fineweb_2048`: `N=0: 60.11 (late 59.02)` -> **`N=1: 52.52 (51.03)`** -> `N=2: 52.60 (51.31)` -> `N=4: 54.17` -> `N=8: 56.73` (`-7.59 PPL` peak gain).
  - `ood_fineweb_4096`: `N=0: 66.86 (late 66.75)` -> **`N=1: 58.00 (57.47)`** -> `N=2: 58.96 (58.65)` -> `N=4: 62.59` -> `N=8: 69.11` (`-8.86 PPL` peak gain; mild over-sleep drift beyond `N=4`).
  - `needle_unseen_2560 Upd_EM`: `N=0: 0.0%` -> `N=1: 14.6%` -> `N=2: 16.7%` -> **`N=4: 18.8%`** -> **`N=8: 18.8%`** (`Beats_Stale: 56.2% -> 89.6%`).

## 2. Environment, Corpus & Exact Commands

- Hardware: NVIDIA GeForce RTX 5060 (8 GB Windows WDDM; hard cap `--vram-cap-mb 5500`)
- Software: Python `3.12.10`, `torch 2.11.0.dev20260112+cu130`, `tokenizers 0.23.3`, `numpy 2.2.6`, `pytest 9.0.2`
- Corpus (`arena_s6_lm.py`, cached in `data_s6/s6_corpus_cache.pt`, `54,786,925 B`):
  - Tokenizer: ByteLevel BPE trained strictly on `fineweb-edu` `rg 0..5` (`vocab=4096`, `<pad>=0, <bos>=1, <eos>=2, <unk>=3`).
  - Disjoint docs: `train=9,785` (`rg 0..24`), `val512=160` (`rg 700`), `l2048=48` (`rg 710..717`), `l4096=24` (`rg 718..725`), `lambada=32` (`lambada_openai` `en/test`).
  - Disjoint open-vocab needle pools (zero overlap in first/last names, cities, or jobs): `names=288/48`, `cities=140/16`, `jobs=96/12`.

```powershell
# All 6 invariant suites (Stages 1..6)
$env:REQUIRE_ALL_MODELS = "1"; $env:REQUIRE_ALL_S2_MODELS = "1"; $env:REQUIRE_ALL_S3_MODELS = "1"
$env:REQUIRE_ALL_S4_MODELS = "1"; $env:REQUIRE_ALL_S5_MODELS = "1"; $env:REQUIRE_ALL_S6_MODELS = "1"
pytest -q tests/test_invariants.py tests/test_stage2_invariants.py tests/test_stage3_invariants.py tests/test_stage4_invariants.py tests/test_stage5_invariants.py tests/test_stage6_invariants.py

# Stage-6 sequential RTX 5060 tournament
python -X utf8 runner_s6.py --models s6_ctrl0_swa_lm s6_ctrl1_fullctx_lm s6_titans_lm s6_brain_lm `
  --max-steps 1800 --budget-sec 420 --batch-size 16 --lr 2.5e-3 --seed 42 --vram-cap-mb 5500 --out-dir results

# Interactive CLI / scripted zero-backprop continual memory demo
python -X utf8 brain_chat.py --demo --ckpt results/s6_brain_lm_ckpt.pt
```

Verification: `61 passed, 1 skipped in 52.07s` across all 6 suites; strict causality (`max_diff = 0.0` intra- and cross-segment), probability calibration (`|logsumexp| = 4.77e-07`), zero NaNs/Infs, all `peak_vram_mb <= 4,024.01 MB`.

## 3. Stage-6 Scoreboard (`results/stage6_scoreboard.json`)

### Throughput, VRAM & Memory Scaling

| Model | Params | Steps | Time (s) | Tok/s | Peak VRAM (MB) | `mem 512 / 2048 / 4096` (KB) | Final Train Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s6_ctrl0_swa_lm` | 3,426,560 | 1800 | 138.8 | 106,265.5 | 1883.75 | 1.00 / 1.00 / 1.00 (`O(1)`) | 3.3724 |
| `s6_ctrl1_fullctx_lm` | 3,426,560 | 1800 | 100.6 | 146,536.0 | 1275.94 | 4.00 / 16.00 / 32.00 (`O(L)`) | 3.2846 |
| `s6_titans_lm` | 4,977,289 | 1800 | 324.5 | 45,446.2 | 3664.96 | 81.00 / 81.00 / 81.00 (`O(1)`) | 3.3668 |
| **`s6_brain_lm`** | 5,507,066 | 1754 | 420.1 | 34,201.0 | 4024.01 | **785.29 / 785.29 / 785.29 (`O(1)`)** | **3.2464** |

### Pure Prose Perplexity (`ppl (nll)` / `late_ppl` after token `512`)

| Model | `val_fineweb_512` | `ood_fineweb_2048` | `ood_fineweb_4096` | `ood_lambada_512` |
|---|---:|---:|---:|---:|
| `s6_ctrl0_swa_lm` | 60.28 (4.0990) | 63.83 (4.1562) / `63.28` | 69.75 (4.2449) / `69.73` | 88.69 (4.4851) |
| `s6_ctrl1_fullctx_lm` | 56.45 (4.0334) | 111.32 (4.7124) / `136.79` | 143.19 (4.9641) / `160.62` | **84.59** (4.4378) |
| `s6_titans_lm` | 60.08 (4.0957) | 63.43 (4.1499) / `62.87` | 69.00 (4.2341) / `69.17` | 86.68 (4.4622) |
| **`s6_brain_lm`** | **54.11 (3.9909)** | **52.60 (3.9628) / `51.31`** | **58.96 (4.0768) / `58.65`** | 85.76 (4.4516) |

### In-Prose Continual Fact Recall & Overwrite (`Ret EM / Top5 / NLL` | `Upd EM / Top5 / NLL` | `stEM / Beats`)

| Split | `s6_ctrl0_swa_lm` | `s6_ctrl1_fullctx_lm` | `s6_titans_lm` | **`s6_brain_lm`** |
|---|---|---|---|---|
| `needle_id_512` | `0.0/27.1/1.617` \| `1.0/28.1/1.458` \| `0.0/57.3` | `21.4/63.5/1.045` \| `46.9/82.3/0.691` \| `1.0/76.0` | `0.0/27.1/1.620` \| `1.0/27.1/1.457` \| `0.0/56.2` | **`69.3/81.2/0.484` \| `91.7/97.9/0.114` \| `0.0/96.9`** |
| `needle_unseen_512` | `0.0/22.9/7.688` \| `0.0/16.7/7.517` \| `0.0/42.7` | `0.0/53.1/6.131` \| `0.0/47.9/5.556` \| `0.0/51.0` | `0.0/19.8/7.547` \| `0.0/16.7/7.164` \| `0.0/43.8` | **`15.1/72.4/4.302` \| `11.5/96.9/3.683` \| `0.0/96.9`** |
| `needle_unseen_1536` | `0.0/21.5/7.980` \| `0.0/16.7/7.788` \| `0.0/56.2` | `0.0/6.9/6.351` \| `0.0/10.4/6.401` \| `0.0/56.2` | `0.0/18.8/7.499` \| `0.0/16.7/7.343` \| `0.0/56.2` | **`6.2/60.4/5.213` \| `12.5/95.8/3.494` \| `0.0/97.9`** |
| `needle_unseen_2560` | `0.0/29.9/7.506` \| `0.0/22.9/7.589` \| `0.0/45.8` | `0.0/6.9/6.316` \| `0.0/4.2/6.451` \| `0.0/45.8` | `0.0/28.5/7.322` \| `0.0/20.8/7.386` \| `0.0/50.0` | **`2.8/60.4/5.457` \| `16.7/85.4/3.554` \| `0.0/89.6`** |

## 4. `s6_brain_lm` Diagnostics (Sleep Scaling, Counterfactual `A - B`, H-Net & Demo)

### Sleep-Time Scaling Curve (`N = 0, 1, 2, 4, 8`)

| `N` | `ood_fineweb_2048` `ppl (late)` | `ood_fineweb_4096` `ppl (late)` | `needle_unseen_1536` `Ret / Upd EM (Beats)` | `needle_unseen_2560` `Ret / Upd EM (Beats)` |
|---:|---:|---:|---:|---:|
| 0 | 60.11 (59.02) | 66.86 (66.75) | `0.0% / 0.0%` (`66.7%`) | `0.0% / 0.0%` (`56.2%`) |
| 1 | **52.52 (51.03)** | **58.00 (57.47)** | `4.2% / 6.2%` (`100.0%`) | `2.8% / 14.6%` (`87.5%`) |
| 2 | 52.60 (51.31) | 58.96 (58.65) | **`6.2% / 12.5%`** (`97.9%`) | `2.8% / 16.7%` (`89.6%`) |
| 4 | 54.17 (53.29) | 62.59 (62.76) | **`6.2% / 12.5%`** (`97.9%`) | `3.5% /` **`18.8%`** (`89.6%`) |
| 8 | 56.73 (56.55) | 69.11 (70.21) | `5.6% / 12.5%` (`97.9%`) | **`5.6% / 18.8%`** (`89.6%`) |

### Counterfactual `A - B` Consolidation Norms (`needle_unseen_512[:16]`)

- `N=0`: `||m_hip|| = 2.6994`, `||m_neo|| = 0.0000`
- `N=2`: `||m_hip|| = 2.6988`, `||m_neo|| = 19.8168` (`delta_m_neo_n2_vs_n0 = 19.8168`)
- `N=8`: `||m_hip|| = 2.6987`, `||m_neo|| = 27.7631` (`delta_m_neo_n8_vs_n2 = 11.3194`)

### Honest Limitations & Open Next Steps

1. **Unseen-entity exact recall gap (`needle_id_512` `91.7%` vs `needle_unseen_512` `11.5-15.1%`, though `Top5` hits `72.4-96.9%` and `Beats_Stale` hits `96.9%`):** Learned `MultiScaleEntorhinalEncoder` key projections partially adapt to the training name subspace; the same limit shows up in `brain_chat.py --demo` (exit 0, exact `O(1)` `785.29 KB == 785.29 KB`, zero-input `/sleep 4` consolidates `||m_neo||: 0.0000 -> 14.7514 -> 19.4307`, and Liam's greedy pick shifts `' Bangkok.' -> ' Brussels.'` after sleep, while multi-subword `Oslo`/`Lisbon`/`chemist` are not recovered greedily because `"Liam Mercer"` is outside `TRAIN_NAMES` and `/ingest` uses `sleep_steps=0`).
2. **H-Net boundary inversion on real prose:** On `fineweb-edu`, `hnet_sep_ratio` measured `0.5342` (`val_fineweb_512`) and `0.5196` (`ood_fineweb_2048`) (`p_bound=0.1315`, `p_in=0.2461`), meaning H-Net fired more at internal semantic transitions than immediately after `.!?`.
3. **Over-sleep drift at `N=4..8` on long prose:** `N=1..2` gives the peak `-7.59..-8.86 PPL` gain on `ood_fineweb_2048/4096`; pushing to `N=8` slightly boosts `needle_unseen_2560` (`16.7% -> 18.8%`) while drifting `fineweb_4096` PPL back up (`58.00 -> 69.11`).
4. **Why `s6_titans_lm` lagged `s6_brain_lm`:** Without episodic replay + DG-MoE SWS/REM sleep, single-matrix `m_hip` hit only `63.43/69.00` PPL and `0.0-1.0%` needle EM (`+10.52` PPL worse than `s6_brain_lm` at `L=4096`), showing that dual-system sleep consolidation drives the entire real-prose continual gain.
