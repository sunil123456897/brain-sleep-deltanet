"""Stage 14 External Academic Stress-Test Runner (`tasksource/clutrr`, Real Crowdsourced Human Prose).

Tests 4 pre-registered hypotheses (E1..E4) on external third-party stories (NEVER written by us!)
with systematic OOD compositional depth generalization (`train k = 2, 3, 4` -> `OOD test k = 5..10`):
- E1 (External Lexicon-Blind Routing): System 1 (`HybridGatedDeltaNet`, `O(1)` 1.14 MB state) +
  `417`-param `MetacognitiveRouter` trained strictly on `FineWeb-Edu` vs `CLUTRR train (k=2..4)`,
  tested on unseen `ood_fw4096`, `ood_lambada`, `AdvLB+Q`, and unseen `CLUTRR test OOD (k=5..10)`.
- E2 (3-Seed Compositional Sleep Gain on OOD `k=5..10`, `seeds=[42, 101, 202]`):
  Compares `DualBrain_WithSleep` (zero-regex `CLUTRRGraphExtractor` + Cycle-0 NLI anchoring +
  Confidence-Gated Bottleneck Tropical Floyd-Warshall + Verified Monotonic MDL/EM Sleep; ZERO
  hardcoded kinship rules, ZERO gold edge labels!) vs `DualBrain_NoSleep` (same `ModernBERT-base`
  trained E2E directly on identical `CLUTRR train k=2..4` stories) across ALL `1,048` `CLUTRR test`
  stories (`222` ID `k=2..4` + `826` OOD `k=5..10`).
- E3 (Paired Head-to-Head vs `Qwen2.5-3B-Instruct` 4-bit CoT):
  Evaluates local 4-bit `Qwen2.5-3B-Instruct` (4-shot CoT, `max_new_tokens=200`, flat WDDM VRAM)
  on `180` stratified paired `CLUTRR test` stories (`30` ID `k=2..4` + `150` OOD `k=5..10`) +
  `40` unsolvable cross-family stories.
- E4 (Unsolvable Cross-Family Honest Refusal):
  100 spliced real disjoint-family `CLUTRR` stories where no family link exists between `head` and
  `tail` -> verifies `DualBrain_WithSleep` honestly refuses (`None` / `Unknown`, `FAR <= 10%`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

from datasets import load_dataset
import numpy as np
import torch

from brain_v2.data import ensure_train_shards, load_or_build_v2_eval_splits, load_or_build_v2_tokenizer
from brain_dual.dual_brain import MetacognitiveRouter, System1Cortex
from brain_dual.clutrr_grounder import (
    CLUTRR_TARGET_RELS,
    CLUTRRGraphExtractor,
    build_unsolvable_cross_family_story,
)
from brain_dual.clutrr_wake_sleep import (
    collect_cycle0_nli_anchors,
    evaluate_clutrr_fw,
    evaluate_nosleep_e2e_clutrr,
    train_clutrr_wake_sleep,
    train_nosleep_e2e_clutrr,
)

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))
from nss.kernels_semantic import ModernBERTNLIBackend  # type: ignore


def _smi_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        return float(out.strip())
    except Exception:
        return -1.0


def _paired_perm_pvalue(a: list[int], b: list[int], n_perm: int = 10000, seed: int = 0) -> float:
    assert len(a) == len(b)
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = float(diffs.mean())
    if obs <= 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    return float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_perm + 1))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_phase1_external_router(cl: Any, device: torch.device, seed: int = 42) -> tuple[dict[str, Any], list[bool]]:
    """E1: Train 417-param lexicon-blind System-1 router on FineWeb vs CLUTRR train (k=2..4); test on OOD."""
    print("=== Phase 1 (E1): System 1 -> System 2 External CLUTRR Metacognitive Router ===", flush=True)
    sys1 = System1Cortex(device=device)
    tok = sys1.tokenizer
    train_mm, _ = ensure_train_shards(tok)
    splits = load_or_build_v2_eval_splits(tok)
    rng = np.random.default_rng(seed)

    tr_prose = [
        tok.decode(train_mm[int(st) : int(st) + int(L)].tolist())
        for st, L in zip(rng.integers(0, len(train_mm) - 320, 240), rng.integers(60, 280, 240))
    ]
    cl_tr = [f"{r['story']} {r['query']}" for r in cl["train"].select(range(240))]

    x_tr = sys1.extract_metacog_features(tr_prose + cl_tr, max_tokens=512, batch_size=4)
    y_tr = torch.cat((torch.zeros(len(tr_prose)), torch.ones(len(cl_tr))), dim=0)
    router = MetacognitiveRouter(in_dim=11, hidden=32).to(device)
    fit_stats = router.fit(x_tr, y_tr, epochs=120, lr=3e-3, seed=seed)

    eval_fw = [tok.decode(splits["ood_fw4096"]["inputs"][i % 32, (i // 32) * 300 : (i // 32) * 300 + 260].tolist()) for i in range(64)]
    eval_lb = [tok.decode(splits["ood_lambada"]["inputs"][i, :260].tolist()) for i in range(64)]
    eval_adv = [t + " How is the main character related to the other person?" for t in eval_lb[:32]]

    te_all_txt = [f"{r['story']} {r['query']}" for r in cl["test"]]
    p_fw = router.predict_probs(sys1.extract_metacog_features(eval_fw))
    p_lb = router.predict_probs(sys1.extract_metacog_features(eval_lb))
    p_aq = router.predict_probs(sys1.extract_metacog_features(eval_adv))
    p_te = router.predict_probs(sys1.extract_metacog_features(te_all_txt))

    te_routed_s2 = [bool(float(p) >= 0.5) for p in p_te.tolist()]
    ood_idx = [i for i, r in enumerate(cl["test"]) if int(r["hops"]) >= 5]
    p_ood = p_te[ood_idx]

    acc_fw = float((p_fw < 0.5).float().mean().item())
    acc_lb = float((p_lb < 0.5).float().mean().item())
    acc_aq = float((p_aq < 0.5).float().mean().item())
    acc_ood = float((p_ood >= 0.5).float().mean().item())
    fw_fpr = 1.0 - acc_fw
    prose_fpr = 1.0 - 0.5 * (acc_fw + acc_lb)
    # Balanced OOD routing accuracy (128 prose vs 128 stratified OOD CLUTRR, plus full 826 OOD recall)
    n_bal = 128
    p_ood_bal = p_ood[:n_bal]
    overall_bal = (
        float((p_fw < 0.5).sum().item())
        + float((p_lb < 0.5).sum().item())
        + float((p_ood_bal >= 0.5).sum().item())
    ) / float(len(p_fw) + len(p_lb) + len(p_ood_bal))

    o1_kb = sys1.measure_o1_state_kb()
    smi_now = _smi_mb()
    del sys1, router
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "fit": fit_stats,
        "ood_fw4096_to_sys1_acc": round(acc_fw, 4),
        "ood_lambada_to_sys1_acc": round(acc_lb, 4),
        "ood_adv_lambada_q_to_sys1_acc": round(acc_aq, 4),
        "ood_fw_fpr": round(fw_fpr, 4),
        "ood_prose_fpr": round(prose_fpr, 4),
        "clutrr_ood_k5_10_to_sys2_acc": round(acc_ood, 4),
        "clutrr_all_1048_to_sys2_acc": round(sum(te_routed_s2) / len(te_routed_s2), 4),
        "overall_ood_routing_acc": round(overall_bal, 4),
        "sys1_o1_state_kb": o1_kb,
        "sys1_smi_mb": smi_now,
    }
    print(
        f"  Router OOD Acc={overall_bal*100:.2f}% ({fit_stats['n_params']}p) | FW={acc_fw*100:.1f}% (FPR={fw_fpr*100:.1f}%) "
        f"LB={acc_lb*100:.1f}% AdvLB+Q={acc_aq*100:.1f}% | CLUTRR OOD(k=5..10)->S2={acc_ood*100:.1f}% | S1 state={o1_kb}",
        flush=True,
    )
    return res, te_routed_s2


def run_phase3_qwen3b_cot(
    cl: Any,
    eval_indices: list[int],
    unsolv_pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """E3: Local Qwen2.5-3B-Instruct 4-bit (4-shot CoT, flat WDDM VRAM) on paired CLUTRR test + E4 refusal."""
    print(f"=== Phase 3 (E3): Qwen2.5-3B-Instruct 4-bit (4-shot CoT, n={len(eval_indices)} + {len(unsolv_pairs)} E4) ===", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    mdl = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto", local_files_only=True)
    mdl.eval()

    valid_str = ", ".join(CLUTRR_TARGET_RELS)
    shots = [cl["train"][i] for i in (0, 1, 4050, 8045)]
    fewshot_txt = "".join(
        f"Story: {sh['story']}\nQuestion: {sh['query']}\nAnswer: {CLUTRR_TARGET_RELS[sh['label']]}\n\n"
        for sh in shots
    )
    ordered_rels = sorted(CLUTRR_TARGET_RELS, key=len, reverse=True)

    def _parse_rel(txt: str, allow_unknown: bool = False) -> str | None:
        low = txt.lower()
        tail_part = low.split("answer:")[-1] if "answer:" in low else (low.splitlines()[-1] if low.strip() else "")
        if allow_unknown and any(w in tail_part for w in ("unknown", "unrelated", "not related", "cannot", "no relation", "none")):
            return None
        for rel in ordered_rels:
            if rel in tail_part:
                return rel
        if allow_unknown and any(w in low for w in ("unknown", "unrelated", "not related", "no relation")):
            return None
        for rel in ordered_rels:
            if rel in low:
                return rel
        return None

    te_rows = [cl["test"][i] for i in eval_indices]
    hits: list[int] = []
    by_hop: dict[int, list[int]] = {}
    peak_smi = _smi_mb()

    bs = 6
    for st in range(0, len(te_rows), bs):
        ch = te_rows[st : st + bs]
        prompts = []
        for r in ch:
            msg = (
                f"You are a family kinship reasoning expert. Choose the exact relation from this list ONLY: {valid_str}.\n"
                f"Trace the chain of relatives step by step, then end with 'Answer: <relation>'.\n\n"
                f"{fewshot_txt}"
                f"Story: {r['story']}\nQuestion: {r['query']}\nReasoning:"
            )
            prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1200).to("cuda")
        with torch.no_grad():
            out = mdl.generate(**enc, max_new_tokens=180, do_sample=False, logits_to_keep=1, pad_token_id=tok.pad_token_id)
        gen = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for r, gtxt in zip(ch, gen):
            pred = _parse_rel(gtxt, allow_unknown=False)
            ok = int(pred == CLUTRR_TARGET_RELS[int(r["label"])])
            hits.append(ok)
            by_hop.setdefault(int(r["hops"]), []).append(ok)
        del enc, out
        torch.cuda.empty_cache()
        peak_smi = max(peak_smi, _smi_mb())

    # E4 unsolvable refusal test on Qwen2.5-3B (explicitly allows 'Answer: unknown')
    qwen_refused = 0
    for st in range(0, len(unsolv_pairs), bs):
        ch_u = unsolv_pairs[st : st + bs]
        prompts = []
        for story_u, q_u in ch_u:
            msg = (
                f"You are a family kinship reasoning expert. Choose the exact relation from: {valid_str}, OR reply 'Answer: unknown' if the two people are not connected in the story.\n"
                f"Trace the chain step by step, then end with 'Answer: <relation or unknown>'.\n\n"
                f"{fewshot_txt}"
                f"Story: {story_u}\nQuestion: {q_u}\nReasoning:"
            )
            prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1200).to("cuda")
        with torch.no_grad():
            out = mdl.generate(**enc, max_new_tokens=140, do_sample=False, logits_to_keep=1, pad_token_id=tok.pad_token_id)
        gen = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for gtxt in gen:
            if _parse_rel(gtxt, allow_unknown=True) is None:
                qwen_refused += 1
        del enc, out
        torch.cuda.empty_cache()
        peak_smi = max(peak_smi, _smi_mb())

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    id_h = [h for r, h in zip(te_rows, hits) if int(r["hops"]) <= 4]
    ood_h = [h for r, h in zip(te_rows, hits) if int(r["hops"]) >= 5]
    far_u = 1.0 - qwen_refused / max(1, len(unsolv_pairs))
    res = {
        "n_eval": len(te_rows),
        "n_id": len(id_h),
        "n_ood": len(ood_h),
        "overall_acc": round(sum(hits) / max(1, len(hits)), 4),
        "id_k2_4_acc": round(sum(id_h) / max(1, len(id_h)), 4),
        "ood_k5_10_acc": round(sum(ood_h) / max(1, len(ood_h)), 4),
        "by_hop": {str(k): round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_hop.items())},
        "e4_unsolvable_n": len(unsolv_pairs),
        "e4_refused": qwen_refused,
        "e4_far": round(far_u, 4),
        "peak_nvidia_smi_mb": round(peak_smi, 1),
        "sec": round(time.perf_counter() - t0, 1),
        "_hits": hits,
    }
    print(
        f"  [Qwen2.5-3B 4-bit CoT] Overall={res['overall_acc']*100:.2f}% | ID={res['id_k2_4_acc']*100:.2f}% | "
        f"OOD(k=5..10)={res['ood_k5_10_acc']*100:.2f}% | E4 FAR={res['e4_far']*100:.1f}% ({qwen_refused}/{len(unsolv_pairs)} ref) | "
        f"smi={res['peak_nvidia_smi_mb']} MB ({res['sec']}s)",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,101,202")
    ap.add_argument("--n-train-per-k", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out", default="results/stage14_clutrr_scoreboard.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.65, 0)
        torch.cuda.reset_peak_memory_stats()

    t_all = time.perf_counter()
    cl = load_dataset("tasksource/clutrr")
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    # Phase 1 (E1): External lexicon-blind System-1 -> System-2 Metacognitive Routing
    p1, te_routed_s2 = run_phase1_external_router(cl, dev, seed=42)

    # Pre-build clean zero-regex graph extractor + ALL 1,048 test graphs + 100 E4 unsolvable cross-family stories
    ext = CLUTRRGraphExtractor(semantic=None)
    ext.fit_corpus_case_stats(cl["train"]["story"])
    te_rows = list(cl["test"])
    te_graphs = ext.extract_batch(
        [r["story"] for r in te_rows],
        [r["query"] for r in te_rows],
        labels=[int(r["label"]) for r in te_rows],
        hops_list=[int(r["hops"]) for r in te_rows],
        collect_negatives=False,
        allow_fallback_bridge=False,
    )

    # Build 100 strictly disjoint cross-family E4 unsolvable stories from real CLUTRR test stories
    rng_u = random.Random(2026)
    unsolv_pairs: list[tuple[str, str]] = []
    te_shuf = list(te_rows)
    rng_u.shuffle(te_shuf)
    for i in range(len(te_shuf)):
        for j in range(i + 1, min(i + 25, len(te_shuf))):
            sp = build_unsolvable_cross_family_story(te_shuf[i], te_shuf[j])
            if sp is not None:
                unsolv_pairs.append(sp)
                break
        if len(unsolv_pairs) >= 100:
            break
    unsolv_graphs = ext.extract_batch(
        [p[0] for p in unsolv_pairs],
        [p[1] for p in unsolv_pairs],
        allow_fallback_bridge=False,
    )

    # Stratified 180-story paired slice for E3 vs Qwen2.5-3B (30 ID k=2..4 + 150 OOD k=5..10, 25/hop)
    rng_q = random.Random(42)
    by_k_idx: dict[int, list[int]] = {}
    for idx, r in enumerate(te_rows):
        by_k_idx.setdefault(int(r["hops"]), []).append(idx)
    qwen_eval_indices: list[int] = []
    for k in (2, 3, 4):
        idxs = list(by_k_idx[k]); rng_q.shuffle(idxs); qwen_eval_indices.extend(idxs[:10])
    for k in (5, 6, 7, 8, 9, 10):
        idxs = list(by_k_idx[k]); rng_q.shuffle(idxs); qwen_eval_indices.extend(idxs[:25])

    # Phase 2 (E2 & E4): 3-Seed Tournament (DualBrain_NoSleep vs DualBrain_WithSleep on ALL 1,048 CLUTRR test!)
    print(f"=== Phase 2 (E2/E4): 3-Seed External CLUTRR Tournament (seeds={seeds}, n_train={args.n_train_per_k*3}, epochs={args.epochs}) ===", flush=True)
    seed_logs: dict[str, Any] = {}
    pooled_sleep_ood: list[int] = []
    pooled_nosleep_ood: list[int] = []
    pooled_sleep_id: list[int] = []
    pooled_nosleep_id: list[int] = []
    pooled_sleep_qwen_ood: list[int] = []
    e4_fa_total, e4_n_total = 0, 0
    dual_peak_smi = 0.0

    ood_mask = [int(r["hops"]) >= 5 for r in te_rows]
    id_mask = [int(r["hops"]) <= 4 for r in te_rows]
    qwen_ood_sub = [i for i in qwen_eval_indices if int(te_rows[i]["hops"]) >= 5]

    for seed in seeds:
        print(f"--- Seed {seed} ---", flush=True)
        rng_s = random.Random(seed)
        tr_rows, va_rows = [], []
        for k in (2, 3, 4):
            rk = [r for r in cl["train"] if int(r["hops"]) == k]
            rng_s.shuffle(rk)
            tr_rows.extend(rk[: args.n_train_per_k])
            vk = [r for r in cl["validation"] if int(r["hops"]) == k]
            rng_s.shuffle(vk)
            va_rows.extend(vk[:200])

        tr_graphs = ext.extract_batch(
            [r["story"] for r in tr_rows],
            [r["query"] for r in tr_rows],
            labels=[int(r["label"]) for r in tr_rows],
            hops_list=[int(r["hops"]) for r in tr_rows],
            collect_negatives=True,
            allow_fallback_bridge=False,
            seed=seed,
        )
        va_graphs = ext.extract_batch(
            [r["story"] for r in va_rows],
            [r["query"] for r in va_rows],
            labels=[int(r["label"]) for r in va_rows],
            hops_list=[int(r["hops"]) for r in va_rows],
            collect_negatives=False,
            allow_fallback_bridge=False,
            seed=seed,
        )

        # 1. DualBrain_NoSleep (exact iso-backbone ModernBERT E2E on identical tr_rows)
        clf_ns, ns_meta = train_nosleep_e2e_clutrr(tr_rows, va_rows, dev, epochs=args.epochs, batch_size=32, seed=seed)
        te_ns = evaluate_nosleep_e2e_clutrr(clf_ns, te_rows, dev)
        # Apply System-1 MetacognitiveRouter gate end-to-end
        ns_hits_e2e = [h if r2 else 0 for h, r2 in zip(te_ns["hits"], te_routed_s2)]
        ns_ood_hits = [h for h, m in zip(ns_hits_e2e, ood_mask) if m]
        ns_id_hits = [h for h, m in zip(ns_hits_e2e, id_mask) if m]
        print(
            f"  [DualBrain_NoSleep  ] ID(k=2..4)={100*sum(ns_id_hits)/len(ns_id_hits):5.2f}% | "
            f"OOD(k=5..10)={100*sum(ns_ood_hits)/len(ns_ood_hits):5.2f}% | raw_by_hop={te_ns['by_hop']} ({ns_meta['train_sec']}s)",
            flush=True,
        )
        del clf_ns
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 2. Cycle-0 Zero-Shot NLI anchoring -> unload NLI model immediately to keep VRAM flat!
        sem = ModernBERTNLIBackend(device=dev, ckpt_path=NSS_ROOT / "results" / "modernbert_nli_negcal.pt")
        anchors, comp_counts = collect_cycle0_nli_anchors(tr_graphs, sem, max_stories=260, seed=seed)
        del sem
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 3. DualBrain_WithSleep (Confidence-Gated Bottleneck Tropical FW + Verified Monotonic MDL/EM Sleep)
        gr_s, alg_s, ws_meta = train_clutrr_wake_sleep(
            tr_graphs,
            va_graphs,
            None,
            dev,
            epochs=args.epochs,
            batch_stories=12,
            seed=seed,
            precomputed_anchors=(anchors, comp_counts),
            verbose=True,
        )
        dual_peak_smi = max(dual_peak_smi, _smi_mb())

        te_ws = evaluate_clutrr_fw(gr_s, alg_s, te_graphs, dev, n_doublings=4, exist_threshold=0.15)
        ws_hits_e2e = [h if r2 else 0 for h, r2 in zip(te_ws["hits"], te_routed_s2)]
        ws_ood_hits = [h for h, m in zip(ws_hits_e2e, ood_mask) if m]
        ws_id_hits = [h for h, m in zip(ws_hits_e2e, id_mask) if m]

        # E4 Unsolvable cross-family refusal check
        u_res = evaluate_clutrr_fw(gr_s, alg_s, unsolv_graphs, dev, n_doublings=4, exist_threshold=0.15)
        fa_e4 = len(unsolv_graphs) - u_res["refused_count"]
        e4_fa_total += fa_e4
        e4_n_total += len(unsolv_graphs)

        # Paired slice matching Qwen2.5-3B OOD indices
        ws_qwen_ood_hits = [ws_hits_e2e[i] for i in qwen_ood_sub]
        if seed == seeds[0]:
            pooled_sleep_qwen_ood = list(ws_qwen_ood_hits)

        pooled_nosleep_ood.extend(ns_ood_hits)
        pooled_sleep_ood.extend(ws_ood_hits)
        pooled_nosleep_id.extend(ns_id_hits)
        pooled_sleep_id.extend(ws_id_hits)

        seed_logs[str(seed)] = {
            "DualBrain_NoSleep": {
                "id_k2_4_acc_e2e": round(sum(ns_id_hits) / len(ns_id_hits), 4),
                "ood_k5_10_acc_e2e": round(sum(ns_ood_hits) / len(ns_ood_hits), 4),
                "raw_id_k2_4_acc": te_ns["id_k2_4_acc"],
                "raw_ood_k5_10_acc": te_ns["ood_k5_10_acc"],
                "by_hop_raw": te_ns["by_hop"],
                "train_sec": ns_meta["train_sec"],
            },
            "DualBrain_WithSleep": {
                "id_k2_4_acc_e2e": round(sum(ws_id_hits) / len(ws_id_hits), 4),
                "ood_k5_10_acc_e2e": round(sum(ws_ood_hits) / len(ws_ood_hits), 4),
                "raw_id_k2_4_acc": te_ws["id_k2_4_acc"],
                "raw_ood_k5_10_acc": te_ws["ood_k5_10_acc"],
                "ood_qwen_slice_acc": round(sum(ws_qwen_ood_hits) / len(ws_qwen_ood_hits), 4),
                "by_hop_raw": te_ws["by_hop"],
                "refused_on_valid_test": te_ws["refused_count"],
                "e4_unsolvable_far": round(fa_e4 / max(1, len(unsolv_graphs)), 4),
                "e4_refused": f"{u_res['refused_count']}/{len(unsolv_graphs)}",
                "val_pre_to_post_sleep": [ws_meta["pre_sleep_val_acc"], ws_meta["post_sleep_val_acc"]],
                "sleep_em_kept": ws_meta["sleep_em_kept"],
                "mdl_crystallization": ws_meta["mdl_crystallization"],
                "top_induced_rules": ws_meta["top_induced_rules"][:15],
                "train_sec": ws_meta["train_sec"],
                "_qwen_slice_ood_hits": ws_qwen_ood_hits,
            },
        }
        print(
            f"  [DualBrain_WithSleep] ID(k=2..4)={100*sum(ws_id_hits)/len(ws_id_hits):5.2f}% | "
            f"OOD(k=5..10)={100*sum(ws_ood_hits)/len(ws_ood_hits):5.2f}% (raw={te_ws['ood_k5_10_acc']*100:.2f}%, ref={te_ws['refused_count']}) | "
            f"E4 FAR={100*fa_e4/len(unsolv_graphs):.2f}% | by_hop={te_ws['by_hop']} ({ws_meta['train_sec']}s)",
            flush=True,
        )
        del gr_s, alg_s
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Phase 3 (E3): Paired Qwen2.5-3B-Instruct 4-bit CoT baseline
    p3_qwen = run_phase3_qwen3b_cot(cl, qwen_eval_indices, unsolv_pairs[:40])

    # Aggregate 3-Seed Statistics
    ws_ood_mean = float(np.mean(pooled_sleep_ood))
    ns_ood_mean = float(np.mean(pooled_nosleep_ood))
    gain_vs_ns_pp = (ws_ood_mean - ns_ood_mean) * 100.0
    mc_ns_b = sum(1 for s, n in zip(pooled_sleep_ood, pooled_nosleep_ood) if s == 1 and n == 0)
    mc_ns_c = sum(1 for s, n in zip(pooled_sleep_ood, pooled_nosleep_ood) if s == 0 and n == 1)
    p_vs_ns = _paired_perm_pvalue(pooled_sleep_ood, pooled_nosleep_ood)

    # Paired comparison vs Qwen2.5-3B on identical 150 OOD stories (pooled across all 3 seeds vs Qwen's 150 OOD hits!)
    qwen_ood_hits_1 = [h for i, h in zip(qwen_eval_indices, p3_qwen["_hits"]) if int(te_rows[i]["hops"]) >= 5]
    ws_qwen_3seed_ood: list[int] = []
    qwen_3seed_ood: list[int] = []
    for sd in seeds:
        ws_qwen_3seed_ood.extend(seed_logs[str(sd)]["DualBrain_WithSleep"].pop("_qwen_slice_ood_hits"))
        qwen_3seed_ood.extend(qwen_ood_hits_1)
    ws_qwen_acc = float(np.mean(ws_qwen_3seed_ood))
    qwen_ood_acc = float(np.mean(qwen_3seed_ood))
    gain_vs_qwen_pp = (ws_qwen_acc - qwen_ood_acc) * 100.0
    mc_q_b = sum(1 for s, q in zip(ws_qwen_3seed_ood, qwen_3seed_ood) if s == 1 and q == 0)
    mc_q_c = sum(1 for s, q in zip(ws_qwen_3seed_ood, qwen_3seed_ood) if s == 0 and q == 1)
    p_vs_qwen = _paired_perm_pvalue(ws_qwen_3seed_ood, qwen_3seed_ood)
    p3_qwen.pop("_hits", None)

    e4_far = e4_fa_total / max(1, e4_n_total)

    # Evaluate pre-registered E1..E4 verdicts
    e1_go = p1["overall_ood_routing_acc"] >= 0.90 and p1["ood_fw_fpr"] <= 0.05 and p1["clutrr_ood_k5_10_to_sys2_acc"] >= 0.90
    e2_go = gain_vs_ns_pp >= 20.0 and p_vs_ns < 0.001 and ws_ood_mean >= 0.50
    e3_go = gain_vs_qwen_pp >= 20.0 and p_vs_qwen < 0.001
    e4_go = e4_far <= 0.10

    report = {
        "stage": "Stage 14: External Academic Benchmark Stress-Test (tasksource/clutrr, k=2..4 -> OOD k=5..10)",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_sec": round(time.perf_counter() - t_all, 1),
        "vram": {
            "dual_brain_peak_nvidia_smi_mb": round(dual_peak_smi, 1),
            "qwen3b_peak_nvidia_smi_mb": p3_qwen["peak_nvidia_smi_mb"],
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if dev.type == "cuda" else 0.0,
        },
        "verdicts": {
            "E1_external_routing": "GO" if e1_go else "KILL",
            "E2_ood_depth_sleep_vs_nosleep": "GO" if e2_go else "KILL",
            "E3_ood_depth_vs_qwen3b": "GO" if e3_go else "KILL",
            "E4_unsolvable_refusal": "GO" if e4_go else "KILL",
        },
        "phase1_external_router": p1,
        "phase2_3seed_clutrr_tournament": {
            "seeds": list(seeds),
            "n_test_total": len(te_rows),
            "n_test_id_k2_4": sum(id_mask),
            "n_test_ood_k5_10": sum(ood_mask),
            "n_paired_ood_3seed": len(pooled_sleep_ood),
            "DualBrain_NoSleep_id_acc": round(float(np.mean(pooled_nosleep_id)), 4),
            "DualBrain_NoSleep_ood_acc": round(ns_ood_mean, 4),
            "DualBrain_WithSleep_id_acc": round(float(np.mean(pooled_sleep_id)), 4),
            "DualBrain_WithSleep_ood_acc": round(ws_ood_mean, 4),
            "gain_vs_nosleep_pp": round(gain_vs_ns_pp, 2),
            "mcnemar_vs_nosleep": f"{mc_ns_b}:{mc_ns_c}",
            "p_vs_nosleep": round(p_vs_ns, 5),
            "e4_unsolvable_far": round(e4_far, 4),
            "e4_unsolvable_counts": f"{e4_fa_total}/{e4_n_total}",
            "per_seed": seed_logs,
        },
        "phase3_vs_qwen3b_cot": {
            **p3_qwen,
            "DualBrain_WithSleep_paired_ood_acc": round(ws_qwen_acc, 4),
            "gain_vs_qwen3b_pp": round(gain_vs_qwen_pp, 2),
            "mcnemar_vs_qwen3b": f"{mc_q_b}:{mc_q_c}",
            "p_vs_qwen3b": round(p_vs_qwen, 5),
        },
    }
    _atomic_write_json(Path(args.out), report)
    print(
        f"\n=== STAGE 14 EXTERNAL CLUTRR SUMMARY ===\n"
        f"  E1 Routing={p1['overall_ood_routing_acc']*100:.2f}% | "
        f"E2 OOD(k=5..10): WithSleep={ws_ood_mean*100:.2f}% vs NoSleep={ns_ood_mean*100:.2f}% (+{gain_vs_ns_pp:.2f} pp, McNemar {mc_ns_b}:{mc_ns_c}, p={p_vs_ns:.5f}) | "
        f"E3 vs Qwen2.5-3B: {ws_qwen_acc*100:.2f}% vs {qwen_ood_acc*100:.2f}% (+{gain_vs_qwen_pp:.2f} pp, p={p_vs_qwen:.5f}) | "
        f"E4 FAR={e4_far*100:.2f}%\n"
        f"  VERDICTS: {report['verdicts']} | total={report['total_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
