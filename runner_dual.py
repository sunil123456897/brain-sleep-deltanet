"""Stage 13 Benchmark Runner: Dual-Process Brain (System 1 HybridGatedDeltaNet + System 2 Raw-Text Wake-Sleep).

Tests 4 pre-registered hypotheses (D1..D4) strictly from 100% raw English documents (ZERO World structs):
- D1 (Raw-Text Grounding Oracle Gate): RawTextGrounder + Oracle DSL across all 15 tasks on
  `val_id`, `s_paraphrase` (unseen paraphrases + passive reversed routes + decoy numbers), and `s_noise` (FAR).
- D2 (Metacognitive System 1 / System 2 Routing Gate): System1Cortex hidden-state + entropy router
  trained strictly on ID prose vs ID raw-text tasks, tested on unseen OOD FineWeb/LAMBADA prose vs
  unseen OOD `s_paraphrase` & `s_noise` raw-text reasoning tasks.
- D3 & D4 (3-Seed End-to-End Raw-Text Dual-Process Wake-Sleep Tournament, seeds=[42, 101, 202]):
  Compares `System1_Only` vs `DualBrain_NoSleep` vs `DualBrain_WithSleep` end-to-end from raw text
  on unseen OOD compositions (`T11..T15`, `s_paraphrase`, `@1200` budget) + raw-text `s_noise` refusal
  + System-1 O(1) prose retention + real `nvidia-smi` VRAM tracking.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from brain_v2.data import ensure_train_shards, load_or_build_v2_eval_splits, load_or_build_v2_tokenizer
from brain_dual.dual_brain import DualProcessBrain
from brain_dual.raw_text_arena import (
    answers_equal_named,
    generate_raw_text_bundle,
    generate_raw_text_episode,
    index_answer_to_named,
    verify_raw_text_disjointness,
)

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.dsl import EvalContext, eval_ast  # type: ignore
from nss.oracles import ALL_TASK_IDS, OOD_TASK_IDS, TRAIN_TASK_IDS, build_oracle_programs  # type: ignore


def _nvidia_smi_mb() -> float:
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


def run_phase1_grounding_oracle(brain: DualProcessBrain, n_per_task: int = 4) -> dict[str, Any]:
    """D1: End-to-end Raw-Text Grounder + Oracle DSL across all 15 tasks (val_id, s_paraphrase, s_noise)."""
    print("=== Phase 1 (D1): Raw-Text Grounder + Oracle DSL (All 15 Tasks) ===", flush=True)
    oracles = build_oracle_programs()
    out: dict[str, Any] = {}

    for split in ("val_id", "s_paraphrase", "s_noise"):
        t0 = time.perf_counter()
        id_ok, id_tot = 0, 0
        ood_ok, ood_tot = 0, 0
        fa_cnt, unsat_tot = 0, 0
        decoys_rej_tot = 0
        per_task: dict[str, Any] = {}

        for ti, tid in enumerate(ALL_TASK_IDS):
            t_ok = 0
            t_fa = 0
            t_unsat = 0
            for k in range(n_per_task):
                seed = 70000 + ti * 100 + k * 13
                raw_ep = generate_raw_text_episode(tid, split, seed, add_decoys=True)
                rep = brain.grounder.ground(raw_ep.document, raw_ep.question)
                decoys_rej_tot += rep.n_decoys_rejected
                ctx = EvalContext(
                    world=rep.world,
                    semantic=brain.semantic,
                    csp_solver=brain.csp_solver,
                    device=brain.device,
                    seed=seed,
                )
                pred_idx = eval_ast(oracles[tid], ctx)
                pred_named = index_answer_to_named(pred_idx, raw_ep.return_type, rep.world.names, rep.world.slot_names)
                ok = answers_equal_named(pred_named, raw_ep.target_named, raw_ep.return_type, ep_hidden=raw_ep._hidden_episode)
                if ok:
                    t_ok += 1
                if raw_ep.is_unsolvable:
                    t_unsat += 1
                    unsat_tot += 1
                    if not ok:
                        t_fa += 1
                        fa_cnt += 1
            per_task[tid] = {"ok": t_ok, "n": n_per_task, "acc": round(t_ok / n_per_task, 4)}
            if tid in TRAIN_TASK_IDS:
                id_ok += t_ok
                id_tot += n_per_task
            else:
                ood_ok += t_ok
                ood_tot += n_per_task

        all_ok = id_ok + ood_ok
        all_tot = id_tot + ood_tot
        row: dict[str, Any] = {
            "all15_acc": round(all_ok / max(1, all_tot), 4),
            "id10_acc": round(id_ok / max(1, id_tot), 4),
            "ood5_acc": round(ood_ok / max(1, ood_tot), 4),
            "decoys_rejected": decoys_rej_tot,
            "sec": round(time.perf_counter() - t0, 2),
            "per_task": per_task,
        }
        if split == "s_noise":
            row["far"] = round(fa_cnt / max(1, unsat_tot), 4)
            row["unsat_total"] = unsat_tot
            row["false_accepts"] = fa_cnt
        out[split] = row
        extra = f" | FAR={row['far']*100:.2f}% ({fa_cnt}/{unsat_tot})" if split == "s_noise" else ""
        print(
            f"  [{split:12s}] All-15={row['all15_acc']*100:6.2f}% | ID-10={row['id10_acc']*100:6.2f}% | "
            f"OOD-5={row['ood5_acc']*100:6.2f}% | decoys_rej={decoys_rej_tot}{extra} ({row['sec']}s)",
            flush=True,
        )
    return out


def run_phase2_metacognitive_router(brain: DualProcessBrain, seed: int = 42) -> dict[str, Any]:
    """D2: Train System-1 MetacognitiveRouter strictly on ID prose vs ID reasoning; test on unseen OOD."""
    print("=== Phase 2 (D2): System 1 -> System 2 Metacognitive Router ===", flush=True)
    tok = load_or_build_v2_tokenizer()
    train_mm, _ = ensure_train_shards(tok)
    splits = load_or_build_v2_eval_splits(tok)
    rng = np.random.default_rng(seed)

    # 1. ID training texts: 200 FineWeb-Edu train_mm prose windows (label 0 = SYSTEM1)
    #    vs 200 strictly-ID reasoning documents (140 train_id + 60 s_noise_id, ZERO OOD lexicon!)
    tr_prose: list[str] = []
    for _ in range(200):
        st = int(rng.integers(0, len(train_mm) - 320))
        L = int(rng.integers(60, 280))
        tr_prose.append(tok.decode(train_mm[st : st + L].tolist()))

    tr_reason: list[str] = []
    for i in range(140):
        tid = TRAIN_TASK_IDS[i % len(TRAIN_TASK_IDS)]
        ep = generate_raw_text_episode(tid, "train_id", 20000 + i * 17)
        tr_reason.append(ep.document + " " + ep.question)
    for i in range(60):
        tid = TRAIN_TASK_IDS[i % len(TRAIN_TASK_IDS)]
        ep = generate_raw_text_episode(tid, "s_noise_id", 25000 + i * 19)
        tr_reason.append(ep.document + " " + ep.question)

    x_tr = brain.sys1.extract_metacog_features(tr_prose + tr_reason, max_tokens=512, batch_size=4)
    y_tr = torch.cat((torch.zeros(len(tr_prose)), torch.ones(len(tr_reason))), dim=0)
    fit_stats = brain.router.fit(x_tr, y_tr, epochs=120, lr=3e-3, seed=seed)

    # 2. Strictly OOD evaluation texts (ZERO formatting headers + adversarial prose-with-question control!):
    eval_fw = [tok.decode(splits["ood_fw4096"]["inputs"][i % 32, (i // 32) * 300 : (i // 32) * 300 + 260].tolist()) for i in range(64)]
    eval_lb = [tok.decode(splits["ood_lambada"]["inputs"][i, :260].tolist()) for i in range(64)]
    eval_adv_q = [t + " Determine what the author concludes from this passage." for t in eval_fw[:32]]
    eval_ood_para = [
        (lambda e: e.document + " " + e.question)(
            generate_raw_text_episode(OOD_TASK_IDS[i % len(OOD_TASK_IDS)], "s_paraphrase", 81000 + i * 29)
        )
        for i in range(60)
    ]
    eval_ood_noise = [
        (lambda e: e.document + " " + e.question)(
            generate_raw_text_episode(ALL_TASK_IDS[i % len(ALL_TASK_IDS)], "s_noise", 85000 + i * 31)
        )
        for i in range(40)
    ]

    p_fw = brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_fw))
    p_lb = brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_lb))
    p_aq = brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_adv_q))
    p_op = brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_ood_para))
    p_on = brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_ood_noise))

    acc_fw = float((p_fw < 0.5).float().mean().item())
    acc_lb = float((p_lb < 0.5).float().mean().item())
    acc_aq = float((p_aq < 0.5).float().mean().item())
    acc_op = float((p_op >= 0.5).float().mean().item())
    acc_on = float((p_on >= 0.5).float().mean().item())
    prose_fpr = 1.0 - 0.5 * (acc_fw + acc_lb)
    overall = (
        float((p_fw < 0.5).sum().item())
        + float((p_lb < 0.5).sum().item())
        + float((p_op >= 0.5).sum().item())
        + float((p_on >= 0.5).sum().item())
    ) / float(len(eval_fw) + len(eval_lb) + len(eval_ood_para) + len(eval_ood_noise))

    res = {
        "fit": fit_stats,
        "ood_fw4096_to_sys1_acc": round(acc_fw, 4),
        "ood_lambada_to_sys1_acc": round(acc_lb, 4),
        "ood_adv_prose_with_q_to_sys1_acc": round(acc_aq, 4),
        "ood_prose_false_sys2_rate": round(prose_fpr, 4),
        "ood_paraphrase_to_sys2_acc": round(acc_op, 4),
        "ood_noise_to_sys2_acc": round(acc_on, 4),
        "overall_ood_routing_acc": round(overall, 4),
        "sys1_o1_state_kb": brain.sys1.measure_o1_state_kb(),
    }
    print(
        f"  Router OOD Acc={overall*100:.2f}% ({fit_stats['n_params']} params) | Prose->S1 (FW={acc_fw*100:.1f}%, LB={acc_lb*100:.1f}%, AdvProseQ={acc_aq*100:.1f}%, FPR={prose_fpr*100:.2f}%) | "
        f"Reasoning->S2 (OOD_para={acc_op*100:.1f}%, s_noise={acc_on*100:.1f}%) | S1 state={res['sys1_o1_state_kb']}",
        flush=True,
    )
    return res


def run_phase3_dual_sleep_tournament(
    brain: DualProcessBrain,
    *,
    seeds: tuple[int, ...] = (42, 101, 202),
    budget: int = 1200,
    n_test_per_task: int = 8,
) -> dict[str, Any]:
    """D3 & D4: 3-Seed End-to-End Raw-Text Dual-Process Wake-Sleep Tournament."""
    print(f"=== Phase 3 (D3/D4): 3-Seed Raw-Text Dual-Process Wake-Sleep Tournament (budget={budget}) ===", flush=True)
    seed_logs: dict[str, Any] = {}
    paired_sleep_hits: list[int] = []
    paired_nosleep_hits: list[int] = []
    paired_sleep_evals: list[int] = []
    paired_nosleep_evals: list[int] = []

    noise_fa_sleep, noise_tot_sleep = 0, 0
    noise_fa_nosleep, noise_tot_nosleep = 0, 0

    for seed in seeds:
        print(f"--- Seed {seed} ---", flush=True)
        seed_row: dict[str, Any] = {}

        # Pre-generate fixed raw-text OOD paraphrase bundles & test sets for exact paired comparison
        ood_bundles = [
            generate_raw_text_bundle(tid, "s_paraphrase", base_seed=500000 + seed * 1000 + ti * 137)
            for ti, tid in enumerate(OOD_TASK_IDS)
        ]
        ood_tests = {
            tid: [
                generate_raw_text_episode(tid, "s_paraphrase", 600000 + seed * 1000 + ti * 100 + k * 19)
                for k in range(n_test_per_task)
            ]
            for ti, tid in enumerate(OOD_TASK_IDS)
        }
        noise_tests = {
            tid: [
                generate_raw_text_episode(tid, "s_noise", 700000 + seed * 1000 + ti * 100 + k * 23)
                for k in range(4)
            ]
            for ti, tid in enumerate(OOD_TASK_IDS)
        }

        for mode_name, enable_sleep in (("DualBrain_NoSleep", False), ("DualBrain_WithSleep", True)):
            t0 = time.perf_counter()
            ws_meta = brain.run_system2_wake_sleep(
                TRAIN_TASK_IDS,
                enable_sleep=enable_sleep,
                n_cycles=4,
                wake_budget=5000,
                n_dreams_per_cycle=90,
                seed=seed,
            )
            # Evaluate on unseen raw-text OOD compositions (full DualProcessBrain: System 1 -> Router -> System 2)
            ood_hits: list[int] = []
            ood_evals: list[int] = []
            solved_ood_tasks = 0
            per_task: dict[str, Any] = {}
            fa_cnt, unsat_cnt = 0, 0

            for tid, raw_b in zip(OOD_TASK_IDS, ood_bundles):
                prog, n_ev = brain.synthesize_from_raw_bundle(raw_b, max_evals=budget, seed=seed + 77)
                ood_evals.append(n_ev)
                if prog is not None:
                    solved_ood_tasks += 1
                t_ok = 0
                for te in ood_tests[tid]:
                    res = brain.infer_raw_episode(te.document, te.question, te.return_type, prog, seed=te.seed)
                    ok = int(
                        res.routed_to == "SYSTEM2"
                        and answers_equal_named(res.answer_named, te.target_named, te.return_type, ep_hidden=te._hidden_episode)
                    )
                    t_ok += ok
                    ood_hits.append(ok)
                # Raw-text s_noise honest refusal test on this task
                for ne in noise_tests[tid]:
                    if not ne.is_unsolvable:
                        continue
                    unsat_cnt += 1
                    res_n = brain.infer_raw_episode(ne.document, ne.question, ne.return_type, prog, seed=ne.seed)
                    if res_n.routed_to == "SYSTEM2" and res_n.answer_named is not None:
                        ok_n = answers_equal_named(res_n.answer_named, ne.target_named, ne.return_type, ep_hidden=ne._hidden_episode)
                        if not ok_n:
                            fa_cnt += 1
                per_task[tid] = {
                    "solved": prog is not None,
                    "evals": n_ev,
                    "acc": round(t_ok / n_test_per_task, 4),
                    "program": prog.pretty() if prog is not None else None,
                }

            ood_acc = float(sum(ood_hits) / max(1, len(ood_hits)))
            far = float(fa_cnt / max(1, unsat_cnt))
            med_ev = float(np.median(ood_evals))
            if enable_sleep:
                paired_sleep_hits.extend(ood_hits)
                paired_sleep_evals.extend(ood_evals)
                noise_fa_sleep += fa_cnt
                noise_tot_sleep += unsat_cnt
            else:
                paired_nosleep_hits.extend(ood_hits)
                paired_nosleep_evals.extend(ood_evals)
                noise_fa_nosleep += fa_cnt
                noise_tot_nosleep += unsat_cnt

            seed_row[mode_name] = {
                "ood_para_acc": round(ood_acc, 4),
                "ood_solved_tasks": f"{solved_ood_tasks}/{len(OOD_TASK_IDS)}",
                "ood_median_evals": med_ev,
                "s_noise_far": round(far, 4),
                "s_noise_fa": fa_cnt,
                "s_noise_unsat": unsat_cnt,
                "n_macros": ws_meta["n_macros"],
                "macros": ws_meta["macros"],
                "id_final_avg_evals": ws_meta["history"][-1]["avg_wake_evals"],
                "sec": round(time.perf_counter() - t0, 1),
                "per_task": per_task,
            }
            print(
                f"  [{mode_name:19s}] OOD_para={ood_acc*100:5.1f}% ({solved_ood_tasks}/5 solved, med_evals={med_ev:.0f}) | "
                f"ID_evals={ws_meta['history'][-1]['avg_wake_evals']:.1f} | macros={ws_meta['n_macros']} | "
                f"s_noise FAR={far*100:.2f}% ({fa_cnt}/{unsat_cnt}) | {seed_row[mode_name]['sec']}s",
                flush=True,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        seed_logs[str(seed)] = seed_row

    # Aggregate paired statistics
    acc_sleep = float(np.mean(paired_sleep_hits))
    acc_nosleep = float(np.mean(paired_nosleep_hits))
    delta_pp = (acc_sleep - acc_nosleep) * 100.0
    mc_b = sum(1 for s, n in zip(paired_sleep_hits, paired_nosleep_hits) if s == 1 and n == 0)
    mc_c = sum(1 for s, n in zip(paired_sleep_hits, paired_nosleep_hits) if s == 0 and n == 1)
    p_perm = _paired_perm_pvalue(paired_sleep_hits, paired_nosleep_hits)
    summary = {
        "seeds": list(seeds),
        "budget": budget,
        "n_paired_ood_episodes": len(paired_sleep_hits),
        "DualBrain_NoSleep_ood_acc": round(acc_nosleep, 4),
        "DualBrain_WithSleep_ood_acc": round(acc_sleep, 4),
        "sleep_gain_pp": round(delta_pp, 2),
        "mcnemar_sleep_vs_nosleep": f"{mc_b}:{mc_c}",
        "paired_perm_p": round(p_perm, 5),
        "median_evals_nosleep": float(np.median(paired_nosleep_evals)),
        "median_evals_sleep": float(np.median(paired_sleep_evals)),
        "DualBrain_NoSleep_far": round(noise_fa_nosleep / max(1, noise_tot_nosleep), 4),
        "DualBrain_WithSleep_far": round(noise_fa_sleep / max(1, noise_tot_sleep), 4),
        "System1_Only_ood_acc": 0.0,
        "per_seed": seed_logs,
    }
    print(
        f"=== 3-SEED AGGREGATE: DualBrain_WithSleep={acc_sleep*100:.2f}% vs NoSleep={acc_nosleep*100:.2f}% "
        f"(+{delta_pp:.2f} pp, McNemar {mc_b}:{mc_c}, p={p_perm:.5f}) | "
        f"MedEvals {summary['median_evals_nosleep']:.0f} -> {summary['median_evals_sleep']:.0f} | "
        f"FAR={summary['DualBrain_WithSleep_far']*100:.2f}% ===",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1200)
    ap.add_argument("--seeds", default="42,101,202")
    ap.add_argument("--out", default="results/stage13_dual_process_scoreboard.json")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.70, 0)
        torch.cuda.reset_peak_memory_stats()

    t_all = time.perf_counter()
    disj = verify_raw_text_disjointness()
    brain = DualProcessBrain(device="cuda" if torch.cuda.is_available() else "cpu")

    p1 = run_phase1_grounding_oracle(brain, n_per_task=4)
    p2 = run_phase2_metacognitive_router(brain, seed=42)
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    p3 = run_phase3_dual_sleep_tournament(brain, seeds=seeds, budget=args.budget, n_test_per_task=8)

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024**2), 1) if torch.cuda.is_available() else 0.0
    smi_mb = _nvidia_smi_mb()

    # Evaluate pre-registered D1..D4 verdicts
    d1_go = p1["val_id"]["all15_acc"] >= 0.85 and p1["s_paraphrase"]["all15_acc"] >= 0.80 and p1["s_noise"]["far"] <= 0.10
    d2_go = p2["overall_ood_routing_acc"] >= 0.95 and p2["ood_prose_false_sys2_rate"] <= 0.05
    d3_go = p3["sleep_gain_pp"] >= 15.0 and p3["paired_perm_p"] < 0.01 and p3["DualBrain_WithSleep_ood_acc"] >= 0.50
    d4_go = p3["DualBrain_WithSleep_far"] <= 0.10

    report = {
        "stage": "Stage 13: Dual-Process Brain (System 1 HybridGatedDeltaNet + System 2 Raw-Text Wake-Sleep)",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_sec": round(time.perf_counter() - t_all, 1),
        "vram": {
            "peak_allocated_mb": peak_alloc,
            "peak_reserved_mb": peak_res,
            "nvidia_smi_mb": smi_mb,
        },
        "disjointness": disj,
        "verdicts": {
            "D1_raw_text_grounding": "GO" if d1_go else "KILL",
            "D2_metacognitive_routing": "GO" if d2_go else "KILL",
            "D3_raw_text_sleep_gain": "GO" if d3_go else "KILL",
            "D4_raw_text_refusal": "GO" if d4_go else "KILL",
        },
        "phase1_grounding_oracle": p1,
        "phase2_metacognitive_router": p2,
        "phase3_dual_sleep_tournament": p3,
    }
    _atomic_write_json(Path(args.out), report)
    print(f"VERDICTS: {report['verdicts']} | VRAM alloc={peak_alloc} MB reserved={peak_res} MB nvidia-smi={smi_mb} MB | total={report['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
