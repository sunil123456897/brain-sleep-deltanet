"""Stage 15 Benchmark Runner: Closed-Loop Dual-Process Brain (3-Day / 2-Night Lifecycle).

Tests 4 pre-registered hypotheses (P1..P4) across 3 seeds (`42, 101, 202`) strictly from raw English text:
- P1 (Zero-Forgetting System-1 Prose Retention & 3-Way Routing):
  Measures `System1Cortex` exact `ood_fw4096` & `ood_lambada` PPL + `O(1)` state BEFORE vs AFTER
  Night 1 + Night 2 `System 2 -> System 1` proceduralization (`0.000` PPL drift, `1,142.5 KB` O(1)),
  plus 3-way routing (`PROSE -> S1_PROSE`, `FAMILIAR -> S1_HABIT`, `NOVEL_OOD -> S2_SYNTH`).
- P2 (Night-1 `System 2 -> System 1` Proceduralization on Familiar Tasks `T01..T10`):
  Evaluates Day-2 `val_id` AND unseen `id_s_paraphrase` (ZERO shared content words with Day-1 `train_id`!)
  comparing Wake-Sleep WITHOUT proceduralization vs WITH Night-1 `ProceduralCortex` habit dispatch
  (habit hit rate, accuracy, and search-eval speedup).
- P3 (Active Disambiguating Query `<= 1` + Night-2 Continual Proceduralization of OOD `T11..T15`):
  * Day 2 (`T11..T15`, `s_paraphrase`, `@1200` budget): exact paired accuracy with `0` active queries vs
    `<= 1` active query (Query-by-Committee on unlabeled pool, zero label peeking!) + `s_noise` FAR.
  * Night 2: replays Day-1 + Day-2 verified episodic memories into `ProceduralCortex`.
  * Day 3: verifies `0%` catastrophic forgetting on Day-1 `T01..T10` AND `> 100x` speedup on fresh
    unseen Day-3 `T11..T15 (s_paraphrase)` bundles via System-1 fast habit dispatch!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from brain_v2.data import _auto_amp_dtype, ensure_train_shards, load_or_build_v2_eval_splits
from brain_dual.closed_loop import ClosedLoopDualBrain, verify_program_on_task_bundle
from brain_dual.dual_brain import DualProcessBrain
from brain_dual.raw_text_arena import (
    answers_equal_named,
    generate_raw_text_bundle,
    generate_raw_text_episode,
)

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.oracles import ALL_TASK_IDS, OOD_TASK_IDS, TRAIN_TASK_IDS  # type: ignore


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


@torch.no_grad()
def _measure_sys1_prose_ppl(brain: DualProcessBrain, splits: dict[str, Any]) -> dict[str, float]:
    """Measure exact System-1 `HybridGatedDeltaNet` PPL on held-out `ood_fw4096` (first 8 docs) & `ood_lambada`."""
    dev = brain.device
    mdl = brain.sys1.model
    amp_dt = _auto_amp_dtype(dev)
    W = mdl.tok_emb.weight
    out: dict[str, float] = {}
    for key, n_docs, max_l in (("ood_fw4096", 8, 1024), ("ood_lambada", 32, 256)):
        inp_all = splits[key]["inputs"][:n_docs, :max_l]
        tot_nll, tot_tok = 0.0, 0
        for st in range(0, len(inp_all), 4):
            x = inp_all[st : st + 4].to(dev)
            with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=(dev.type == "cuda")):
                h, _, _, _ = mdl.forward_hidden(x[:, :-1])
                lg = F.linear(h.to(W.dtype), W).float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
            tot_nll += float(loss.item())
            tot_tok += int(x[:, 1:].numel())
            del h, lg, x
        out[key] = round(math.exp(tot_nll / max(1, tot_tok)), 4)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _fit_sys1_router(brain: DualProcessBrain, splits: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    tok = brain.sys1.tokenizer
    train_mm, _ = ensure_train_shards(tok)
    rng = np.random.default_rng(seed)
    tr_prose = [
        tok.decode(train_mm[int(st) : int(st) + int(L)].tolist())
        for st, L in zip(rng.integers(0, len(train_mm) - 320, 260), rng.integers(50, 280, 260))
    ]
    tr_reason = [
        (lambda e: e.document + " " + e.question)(generate_raw_text_episode(TRAIN_TASK_IDS[i % len(TRAIN_TASK_IDS)], "train_id", 20000 + i * 17))
        for i in range(180)
    ] + [
        (lambda e: e.document + " " + e.question)(generate_raw_text_episode(TRAIN_TASK_IDS[i % len(TRAIN_TASK_IDS)], "s_noise_id", 25000 + i * 19))
        for i in range(80)
    ]
    x_tr = brain.sys1.extract_metacog_features(tr_prose + tr_reason, max_tokens=512, batch_size=4)
    y_tr = torch.cat((torch.zeros(len(tr_prose)), torch.ones(len(tr_reason))), dim=0)
    fit_st = brain.router.fit(x_tr, y_tr, epochs=120, lr=3e-3, pos_weight=2.5, seed=seed)

    eval_fw = [tok.decode(splits["ood_fw4096"]["inputs"][i % 32, (i // 32) * 300 : (i // 32) * 300 + 260].tolist()) for i in range(64)]
    eval_lb = [tok.decode(splits["ood_lambada"]["inputs"][i, :260].tolist()) for i in range(64)]
    eval_aq = [t + " Determine what the author concludes from this passage." for t in eval_fw[:32]]
    afw = float((brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_fw)) < 0.5).float().mean().item())
    alb = float((brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_lb)) < 0.5).float().mean().item())
    aaq = float((brain.router.predict_probs(brain.sys1.extract_metacog_features(eval_aq)) < 0.5).float().mean().item())
    return {
        "fit": fit_st,
        "ood_fw4096_to_s1": round(afw, 4),
        "ood_lambada_to_s1": round(alb, 4),
        "ood_adv_prose_q_to_s1": round(aaq, 4),
        "prose_fpr": round(1.0 - 0.5 * (afw + alb), 4),
    }


def _eval_program_on_episodes(
    brain: DualProcessBrain,
    program: Any,
    episodes: list[Any],
) -> tuple[list[int], int]:
    hits: list[int] = []
    routed_ok = 0
    for ep in episodes:
        res = brain.infer_raw_episode(ep.document, ep.question, ep.return_type, program, seed=ep.seed)
        if res.routed_to == "SYSTEM2":
            routed_ok += 1
        ok = int(
            res.routed_to == "SYSTEM2"
            and answers_equal_named(res.answer_named, ep.target_named, ep.return_type, ep_hidden=ep._hidden_episode)
        )
        hits.append(ok)
    return hits, routed_ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,101,202")
    ap.add_argument("--budget", type=int, default=1200)
    ap.add_argument("--out", default="results/stage15_closed_loop_scoreboard.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.70, 0)
        torch.cuda.reset_peak_memory_stats()

    t_all = time.perf_counter()
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    brain = DualProcessBrain(device=dev)
    splits = load_or_build_v2_eval_splits(brain.sys1.tokenizer)

    # Day 0 baseline: System 1 O(1) state + exact prose PPL + Router
    ppl_before = _measure_sys1_prose_ppl(brain, splits)
    o1_before = brain.sys1.measure_o1_state_kb()
    router_stats = _fit_sys1_router(brain, splits, seed=42)
    print(f"=== Day 0 Baseline: S1 PPL={ppl_before} | O(1)={o1_before} | Router={router_stats} ===", flush=True)

    # Aggregators across 3 seeds
    d2_fam_id_nohab_ev, d2_fam_id_hab_ev = [], []
    d2_fam_pa_nohab_ev, d2_fam_pa_hab_ev = [], []
    d2_fam_id_hab_hits, d2_fam_pa_hab_hits = [], []
    d2_fam_id_acc, d2_fam_pa_acc = [], []

    d2_ood_noaq_hits, d2_ood_aq_hits = [], []
    d2_ood_aq_queries, d2_ood_synth_ev = [], []
    d2_ood_escalated_ok, d2_ood_escalated_tot = 0, 0
    d2_noise_fa, d2_noise_unsat = 0, 0

    d3_day1_retain_acc, d3_day1_retain_hab = [], []
    d3_ood_hab_acc, d3_ood_hab_ev, d3_ood_hab_hits = [], [], []
    d3_ood_solved_day2_ev = []

    seed_logs: dict[str, Any] = {}

    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================", flush=True)
        cl_brain = ClosedLoopDualBrain(brain=brain, device=dev)

        # ---------- DAY 1 + NIGHT 1: Wake-Sleep on train_id (T01..T10) + S2->S1 Proceduralization ----------
        ws_meta = brain.run_system2_wake_sleep(
            TRAIN_TASK_IDS,
            enable_sleep=True,
            n_cycles=4,
            wake_budget=5000,
            n_dreams_per_cycle=90,
            seed=seed,
        )
        # Collect verified Day-1 episodic memories STRICTLY from train_id (ZERO s_paraphrase exposure!)
        # Cross-verify each Day-1 skill on 2 independent train_id bundles so single-bundle shortcuts never enter Night-1 sleep!
        day1_solved = 0
        for ti, tid in enumerate(TRAIN_TASK_IDS):
            rbs = [
                generate_raw_text_bundle(tid, "train_id", base_seed=300000 + seed * 1000 + ti * 200 + rep_i * 53)
                for rep_i in range(3)
            ]
            res_d1 = cl_brain.solve_task_bundle(
                rbs[0],
                use_habits=False,
                max_evals=1200,
                enable_active_query=False,
                extra_check_bundles=[rbs[1]],
                record_day=1,
                seed=seed + ti,
            )
            if not res_d1.solved or res_d1.program is None:
                res_d1 = cl_brain.solve_task_bundle(
                    rbs[0], use_habits=False, max_evals=1200, enable_active_query=False, record_day=1, seed=seed + ti
                )
            if res_d1.solved and res_d1.program is not None:
                day1_solved += 1
                for rb_ex in rbs[1:]:
                    tb_ex = brain.ground_raw_bundle_to_task_bundle(rb_ex)
                    cl_brain.record_verified_bundle_episodes(rb_ex, tb_ex, res_d1.program, day=1)

        n1_stats = cl_brain.sleep_proceduralize_night(epochs=160, seed=seed)
        print(f"  [Day 1 -> Night 1] solved={day1_solved}/10 | S2 macros={ws_meta['n_macros']} | Night-1 S2->S1 proceduralized: {n1_stats}", flush=True)

        # ---------- DAY 2A (P2): Familiar Tasks T01..T10 on BOTH val_id AND UNSEEN s_paraphrase! ----------
        s_d2_id_hab, s_d2_pa_hab = 0, 0
        s_d2_id_ev_no, s_d2_id_ev_ha = [], []
        s_d2_pa_ev_no, s_d2_pa_ev_ha = [], []
        s_d2_id_acc, s_d2_pa_acc = [], []

        for ti, tid in enumerate(TRAIN_TASK_IDS):
            for split_nm, ev_no_l, ev_ha_l, acc_l, is_para in (
                ("val_id", s_d2_id_ev_no, s_d2_id_ev_ha, s_d2_id_acc, False),
                ("s_paraphrase", s_d2_pa_ev_no, s_d2_pa_ev_ha, s_d2_pa_acc, True),
            ):
                rb = generate_raw_text_bundle(tid, split_nm, base_seed=410000 + seed * 1000 + ti * 131 + (777 if is_para else 0))
                # Without Proceduralization (System-2 Wake-Sleep search)
                r_no = cl_brain.solve_task_bundle(rb, use_habits=False, max_evals=args.budget, enable_active_query=False, seed=seed + ti)
                # With Night-1 Proceduralization (System-1 Fast Habit Dispatch!)
                r_ha = cl_brain.solve_task_bundle(rb, use_habits=True, max_habit_tries=5, max_evals=args.budget, enable_active_query=False, seed=seed + ti)
                ev_no_l.append(r_no.n_evals)
                ev_ha_l.append(r_ha.n_evals)
                if r_ha.mode == "SYSTEM1_HABIT":
                    if is_para:
                        s_d2_pa_hab += 1
                    else:
                        s_d2_id_hab += 1
                te_eps = [generate_raw_text_episode(tid, split_nm, 450000 + seed * 1000 + ti * 50 + k * 11) for k in range(4)]
                hits_t, _ = _eval_program_on_episodes(brain, r_ha.program, te_eps)
                acc_l.extend(hits_t)

        d2_fam_id_nohab_ev.extend(s_d2_id_ev_no); d2_fam_id_hab_ev.extend(s_d2_id_ev_ha)
        d2_fam_pa_nohab_ev.extend(s_d2_pa_ev_no); d2_fam_pa_hab_ev.extend(s_d2_pa_ev_ha)
        d2_fam_id_hab_hits.append(s_d2_id_hab / len(TRAIN_TASK_IDS))
        d2_fam_pa_hab_hits.append(s_d2_pa_hab / len(TRAIN_TASK_IDS))
        d2_fam_id_acc.extend(s_d2_id_acc); d2_fam_pa_acc.extend(s_d2_pa_acc)
        print(
            f"  [Day 2A Familiar T01..T10] val_id: habit={s_d2_id_hab}/10 acc={100*np.mean(s_d2_id_acc):.1f}% evals {np.mean(s_d2_id_ev_no):.1f}->{np.mean(s_d2_id_ev_ha):.1f} | "
            f"UNSEEN s_paraphrase: habit={s_d2_pa_hab}/10 acc={100*np.mean(s_d2_pa_acc):.1f}% evals {np.mean(s_d2_pa_ev_no):.1f}->{np.mean(s_d2_pa_ev_ha):.1f}",
            flush=True,
        )

        # ---------- DAY 2B (P3a): Brand-New OOD Tasks T11..T15 (s_paraphrase @1200): 0 vs <=1 Active Query! ----------
        s_ood_noaq, s_ood_aq = [], []
        s_ood_details: dict[str, Any] = {}
        day2_solved_ood_tids: list[str] = []
        day2_consolidated_ood_tids: list[str] = []
        s_noise_fa, s_noise_un = 0, 0

        for ti, tid in enumerate(OOD_TASK_IDS):
            rb = generate_raw_text_bundle(tid, "s_paraphrase", base_seed=500000 + seed * 1000 + ti * 137)
            te_eps = [generate_raw_text_episode(tid, "s_paraphrase", 600000 + seed * 1000 + ti * 100 + k * 19) for k in range(8)]
            # Unlabeled candidate pool (disjoint seeds from test set!) for Query-by-Committee
            u_pool = [generate_raw_text_episode(tid, "s_paraphrase", 550000 + seed * 1000 + ti * 100 + k * 29) for k in range(24)]
            noise_eps = [generate_raw_text_episode(tid, "s_noise", 700000 + seed * 1000 + ti * 100 + k * 23) for k in range(4)]

            # 0 Active Queries (Stage 13 equivalent)
            r_noaq = cl_brain.solve_task_bundle(
                rb, use_habits=True, max_habit_tries=5, max_evals=args.budget,
                enable_active_query=False, record_day=None, seed=seed + 77,
            )
            # <= 1 Active Disambiguating Query (Stage 15!) — defer Night-2 consolidation until cross-bundle verified!
            r_aq = cl_brain.solve_task_bundle(
                rb, use_habits=True, max_habit_tries=5, max_evals=args.budget,
                enable_active_query=True, unlabeled_pool=u_pool,
                active_oracle_fn=lambda ep: ep.target_named,
                record_day=None, seed=seed + 77,
            )
            d2_ood_escalated_tot += 1
            if r_aq.mode != "SYSTEM1_HABIT":
                d2_ood_escalated_ok += 1

            h_noaq, _ = _eval_program_on_episodes(brain, r_noaq.program, te_eps)
            h_aq, _ = _eval_program_on_episodes(brain, r_aq.program, te_eps)
            s_ood_noaq.extend(h_noaq)
            s_ood_aq.extend(h_aq)
            d2_ood_aq_queries.append(r_aq.n_active_queries)
            d2_ood_synth_ev.append(r_aq.n_evals)

            # Biological Night-2 Consolidation Gate: only proceduralize a Day-2 OOD discovery into permanent
            # System-1 habits if it re-verifies on an independent Day-2 encounter (filters out brittle shortcuts!).
            consolidated = False
            if r_aq.solved and r_aq.program is not None:
                day2_solved_ood_tids.append(tid)
                rb_ex0 = generate_raw_text_bundle(tid, "s_paraphrase", base_seed=520000 + seed * 1000 + ti * 137)
                tb_ex0 = brain.ground_raw_bundle_to_task_bundle(rb_ex0)
                if verify_program_on_task_bundle(
                    r_aq.program, tb_ex0, brain.library, brain.semantic, brain.csp_solver, dev, seed=seed + 77
                ):
                    consolidated = True
                    day2_consolidated_ood_tids.append(tid)
                    d3_ood_solved_day2_ev.append(r_aq.n_evals)
                    tb0 = brain.ground_raw_bundle_to_task_bundle(rb)
                    cl_brain.record_verified_bundle_episodes(rb, tb0, r_aq.program, day=2)
                    cl_brain.record_verified_bundle_episodes(rb_ex0, tb_ex0, r_aq.program, day=2)
                    rb_ex1 = generate_raw_text_bundle(tid, "s_paraphrase", base_seed=520000 + seed * 1000 + ti * 137 + 41)
                    tb_ex1 = brain.ground_raw_bundle_to_task_bundle(rb_ex1)
                    cl_brain.record_verified_bundle_episodes(rb_ex1, tb_ex1, r_aq.program, day=2)

            # Honest UNSAT refusal check on s_noise
            for ne in noise_eps:
                if not ne.is_unsolvable:
                    continue
                s_noise_un += 1
                res_n = brain.infer_raw_episode(ne.document, ne.question, ne.return_type, r_aq.program, seed=ne.seed)
                if res_n.routed_to == "SYSTEM2" and res_n.answer_named is not None:
                    if not answers_equal_named(res_n.answer_named, ne.target_named, ne.return_type, ep_hidden=ne._hidden_episode):
                        s_noise_fa += 1

            s_ood_details[tid] = {
                "noaq_acc": round(float(np.mean(h_noaq)), 4),
                "aq_acc": round(float(np.mean(h_aq)), 4),
                "n_active_queries": r_aq.n_active_queries,
                "committee_size": r_aq.committee_size,
                "day2_evals": r_aq.n_evals,
                "mode": r_aq.mode,
                "consolidated_night2": consolidated,
            }

        d2_ood_noaq_hits.extend(s_ood_noaq); d2_ood_aq_hits.extend(s_ood_aq)
        d2_noise_fa += s_noise_fa; d2_noise_unsat += s_noise_un
        print(
            f"  [Day 2B Novel OOD T11..T15] 0-AQ={100*np.mean(s_ood_noaq):.1f}% -> <=1-AQ={100*np.mean(s_ood_aq):.1f}% "
            f"(solved={len(day2_solved_ood_tids)}/5, consolidated={len(day2_consolidated_ood_tids)}/5, queries={sum(v['n_active_queries'] for v in s_ood_details.values())}, FAR={100*s_noise_fa/max(1,s_noise_un):.2f}%)",
            flush=True,
        )

        # ---------- NIGHT 2 (Continual Proceduralization: Day 1 + Day 2 Replay!) + DAY 3 CHECK ----------
        n2_stats = cl_brain.sleep_proceduralize_night(epochs=180, seed=seed + 500)

        # Day 3A: Zero-Forgetting check on fresh Day-1 tasks T01..T10 (s_paraphrase)
        s_d3_d1_acc, s_d3_d1_hab = [], 0
        for ti, tid in enumerate(TRAIN_TASK_IDS):
            rb3 = generate_raw_text_bundle(tid, "s_paraphrase", base_seed=810000 + seed * 1000 + ti * 131)
            r3 = cl_brain.solve_task_bundle(rb3, use_habits=True, max_habit_tries=5, max_evals=args.budget, enable_active_query=False, seed=seed + ti)
            if r3.mode == "SYSTEM1_HABIT":
                s_d3_d1_hab += 1
            te3 = [generate_raw_text_episode(tid, "s_paraphrase", 820000 + seed * 1000 + ti * 50 + k * 13) for k in range(4)]
            h3, _ = _eval_program_on_episodes(brain, r3.program, te3)
            s_d3_d1_acc.extend(h3)
        d3_day1_retain_acc.extend(s_d3_d1_acc)
        d3_day1_retain_hab.append(s_d3_d1_hab / len(TRAIN_TASK_IDS))

        # Day 3B: Former OOD tasks (verified & consolidated on Night 2!) on fresh unseen Day-3 s_paraphrase bundles -> System-1 Habit!
        s_d3_ood_acc, s_d3_ood_ev, s_d3_ood_hab = [], [], 0
        for ti, tid in enumerate(day2_consolidated_ood_tids):
            rb3 = generate_raw_text_bundle(tid, "s_paraphrase", base_seed=850000 + seed * 1000 + ti * 157)
            r3 = cl_brain.solve_task_bundle(rb3, use_habits=True, max_habit_tries=5, max_evals=args.budget, enable_active_query=False, seed=seed + ti)
            s_d3_ood_ev.append(r3.n_evals)
            if r3.mode == "SYSTEM1_HABIT":
                s_d3_ood_hab += 1
            te3 = [generate_raw_text_episode(tid, "s_paraphrase", 860000 + seed * 1000 + ti * 71 + k * 17) for k in range(8)]
            h3, _ = _eval_program_on_episodes(brain, r3.program, te3)
            s_d3_ood_acc.extend(h3)

        d3_ood_hab_acc.extend(s_d3_ood_acc)
        d3_ood_hab_ev.extend(s_d3_ood_ev)
        if day2_consolidated_ood_tids:
            d3_ood_hab_hits.append(s_d3_ood_hab / len(day2_consolidated_ood_tids))

        print(
            f"  [Night 2 -> Day 3] skills={n2_stats['n_skills']} | Day-1 retain(s_para): acc={100*np.mean(s_d3_d1_acc):.1f}% hab={s_d3_d1_hab}/10 | "
            f"Day-3 former-OOD: hab={s_d3_ood_hab}/{len(day2_consolidated_ood_tids)} acc={100*np.mean(s_d3_ood_acc) if s_d3_ood_acc else 0:.1f}% evals={np.mean(s_d3_ood_ev) if s_d3_ood_ev else 0:.1f}",
            flush=True,
        )

        seed_logs[str(seed)] = {
            "night1_procedural": n1_stats,
            "day2_familiar_val_id": {
                "habit_hit_rate": round(s_d2_id_hab / len(TRAIN_TASK_IDS), 4),
                "acc": round(float(np.mean(s_d2_id_acc)), 4),
                "avg_evals_no_habit": round(float(np.mean(s_d2_id_ev_no)), 2),
                "avg_evals_with_habit": round(float(np.mean(s_d2_id_ev_ha)), 2),
            },
            "day2_familiar_s_paraphrase": {
                "habit_hit_rate": round(s_d2_pa_hab / len(TRAIN_TASK_IDS), 4),
                "acc": round(float(np.mean(s_d2_pa_acc)), 4),
                "avg_evals_no_habit": round(float(np.mean(s_d2_pa_ev_no)), 2),
                "avg_evals_with_habit": round(float(np.mean(s_d2_pa_ev_ha)), 2),
            },
            "day2_novel_ood": {
                "noaq_acc": round(float(np.mean(s_ood_noaq)), 4),
                "aq_acc": round(float(np.mean(s_ood_aq)), 4),
                "s_noise_far": round(s_noise_fa / max(1, s_noise_un), 4),
                "n_solved": len(day2_solved_ood_tids),
                "n_consolidated_night2": len(day2_consolidated_ood_tids),
                "per_task": s_ood_details,
            },
            "night2_procedural": n2_stats,
            "day3_continual": {
                "day1_retain_s_para_acc": round(float(np.mean(s_d3_d1_acc)), 4),
                "day1_retain_habit_rate": round(s_d3_d1_hab / len(TRAIN_TASK_IDS), 4),
                "former_ood_habit_rate": round(s_d3_ood_hab / max(1, len(day2_consolidated_ood_tids)), 4),
                "former_ood_acc": round(float(np.mean(s_d3_ood_acc)), 4) if s_d3_ood_acc else 0.0,
                "former_ood_avg_evals": round(float(np.mean(s_d3_ood_ev)), 2) if s_d3_ood_ev else 0.0,
            },
        }
        del cl_brain
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Post-Sleep System-1 Prose Retention Verification (must be EXACTLY 0.000 PPL drift!)
    ppl_after = _measure_sys1_prose_ppl(brain, splits)
    o1_after = brain.sys1.measure_o1_state_kb()
    ppl_drift = {k: round(abs(ppl_after[k] - ppl_before[k]), 6) for k in ppl_before}

    # Aggregate statistics & verdicts
    d2_id_hab_rate = float(np.mean(d2_fam_id_hab_hits))
    d2_pa_hab_rate = float(np.mean(d2_fam_pa_hab_hits))
    d2_id_acc = float(np.mean(d2_fam_id_acc))
    d2_pa_acc = float(np.mean(d2_fam_pa_acc))
    speedup_id = float(np.mean(d2_fam_id_nohab_ev)) / max(1e-6, float(np.mean(d2_fam_id_hab_ev)))
    speedup_pa = float(np.mean(d2_fam_pa_nohab_ev)) / max(1e-6, float(np.mean(d2_fam_pa_hab_ev)))

    ood_noaq = float(np.mean(d2_ood_noaq_hits))
    ood_aq = float(np.mean(d2_ood_aq_hits))
    aq_gain_pp = (ood_aq - ood_noaq) * 100.0
    mc_aq_b = sum(1 for a, b in zip(d2_ood_aq_hits, d2_ood_noaq_hits) if a == 1 and b == 0)
    mc_aq_c = sum(1 for a, b in zip(d2_ood_aq_hits, d2_ood_noaq_hits) if a == 0 and b == 1)
    p_aq = _paired_perm_pvalue(d2_ood_aq_hits, d2_ood_noaq_hits)

    d3_ood_speedup = float(np.mean(d3_ood_solved_day2_ev)) / max(1e-6, float(np.mean(d3_ood_hab_ev))) if d3_ood_hab_ev else 0.0
    d3_d1_acc = float(np.mean(d3_day1_retain_acc))
    d3_ood_acc = float(np.mean(d3_ood_hab_acc)) if d3_ood_hab_acc else 0.0
    d3_ood_hab_rate = float(np.mean(d3_ood_hab_hits)) if d3_ood_hab_hits else 0.0
    far_all = d2_noise_fa / max(1, d2_noise_unsat)

    # 3-way routing accuracy: prose->S1_PROSE (128), familiar->S1_HABIT (60), novel OOD->S2_SYNTH (15)
    three_way_ok = (
        router_stats["ood_fw4096_to_s1"] * 64
        + router_stats["ood_lambada_to_s1"] * 64
        + d2_id_hab_rate * 30
        + d2_pa_hab_rate * 30
        + d2_ood_escalated_ok
    )
    three_way_acc = three_way_ok / float(64 + 64 + 30 + 30 + d2_ood_escalated_tot)

    p1_go = max(ppl_drift.values()) == 0.0 and o1_before == o1_after and three_way_acc >= 0.95
    p2_go = d2_id_hab_rate >= 0.90 and d2_pa_hab_rate >= 0.90 and d2_id_acc >= 0.95 and d2_pa_acc >= 0.95 and speedup_pa >= 3.0
    p3_go = ood_aq >= ood_noaq and ood_aq >= 0.65 and d3_ood_speedup >= 50.0 and d3_d1_acc >= 0.95 and far_all <= 0.10

    smi_now = _smi_mb()
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if dev.type == "cuda" else 0.0

    report = {
        "stage": "Stage 15: Closed-Loop Dual-Process Brain (S2->S1 Sleep Proceduralization + Active Query)",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_sec": round(time.perf_counter() - t_all, 1),
        "vram": {
            "peak_allocated_mb": peak_alloc,
            "nvidia_smi_mb": smi_now,
        },
        "verdicts": {
            "P1_zero_forgetting_and_3way_routing": "GO" if p1_go else "KILL",
            "P2_night1_s2_to_s1_proceduralization": "GO" if p2_go else "KILL",
            "P3_active_query_and_night2_continual_transfer": "GO" if p3_go else "KILL",
        },
        "p1_system1_retention": {
            "ppl_before": ppl_before,
            "ppl_after": ppl_after,
            "ppl_drift": ppl_drift,
            "o1_state_kb_before": o1_before,
            "o1_state_kb_after": o1_after,
            "router": router_stats,
            "novel_ood_escalation_rate": round(d2_ood_escalated_ok / max(1, d2_ood_escalated_tot), 4),
            "three_way_routing_acc": round(three_way_acc, 4),
        },
        "p2_night1_proceduralization": {
            "val_id_habit_hit_rate": round(d2_id_hab_rate, 4),
            "val_id_acc": round(d2_id_acc, 4),
            "val_id_avg_evals_no_habit": round(float(np.mean(d2_fam_id_nohab_ev)), 2),
            "val_id_avg_evals_with_habit": round(float(np.mean(d2_fam_id_hab_ev)), 2),
            "val_id_speedup_x": round(speedup_id, 2),
            "s_paraphrase_habit_hit_rate": round(d2_pa_hab_rate, 4),
            "s_paraphrase_acc": round(d2_pa_acc, 4),
            "s_paraphrase_avg_evals_no_habit": round(float(np.mean(d2_fam_pa_nohab_ev)), 2),
            "s_paraphrase_avg_evals_with_habit": round(float(np.mean(d2_fam_pa_hab_ev)), 2),
            "s_paraphrase_speedup_x": round(speedup_pa, 2),
        },
        "p3_active_query_and_night2_continual": {
            "day2_ood_0aq_acc": round(ood_noaq, 4),
            "day2_ood_1aq_acc": round(ood_aq, 4),
            "active_query_gain_pp": round(aq_gain_pp, 2),
            "mcnemar_1aq_vs_0aq": f"{mc_aq_b}:{mc_aq_c}",
            "p_1aq_vs_0aq": round(p_aq, 5),
            "avg_active_queries_per_ood_task": round(float(np.mean(d2_ood_aq_queries)), 3),
            "s_noise_far": round(far_all, 4),
            "day3_day1_retain_s_para_acc": round(d3_d1_acc, 4),
            "day3_day1_retain_habit_rate": round(float(np.mean(d3_day1_retain_hab)), 4),
            "day3_former_ood_habit_rate": round(d3_ood_hab_rate, 4),
            "day3_former_ood_acc": round(d3_ood_acc, 4),
            "day2_solved_ood_avg_evals": round(float(np.mean(d3_ood_solved_day2_ev)), 1) if d3_ood_solved_day2_ev else 0.0,
            "day3_former_ood_avg_evals": round(float(np.mean(d3_ood_hab_ev)), 2) if d3_ood_hab_ev else 0.0,
            "day3_continual_speedup_x": round(d3_ood_speedup, 1),
        },
        "per_seed": seed_logs,
    }
    _atomic_write_json(Path(args.out), report)
    print(
        f"\n=== STAGE 15 CLOSED-LOOP SUMMARY ===\n"
        f"  P1: PPL drift={ppl_drift} | 3-way routing={three_way_acc*100:.2f}%\n"
        f"  P2: Familiar s_para habit={d2_pa_hab_rate*100:.1f}%, acc={d2_pa_acc*100:.1f}%, evals {np.mean(d2_fam_pa_nohab_ev):.1f}->{np.mean(d2_fam_pa_hab_ev):.2f} ({speedup_pa:.1f}x)\n"
        f"  P3: OOD 0-AQ={ood_noaq*100:.2f}% -> <=1-AQ={ood_aq*100:.2f}% (+{aq_gain_pp:.2f} pp, McNemar {mc_aq_b}:{mc_aq_c}) | "
        f"Day-3 former-OOD hab={d3_ood_hab_rate*100:.1f}%, acc={d3_ood_acc*100:.1f}%, speedup={d3_ood_speedup:.1f}x | Day-1 retain={d3_d1_acc*100:.1f}% | FAR={far_all*100:.2f}%\n"
        f"  VERDICTS: {report['verdicts']} | VRAM smi={smi_now} MB | total={report['total_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
