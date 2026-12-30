"""Interactive Closed-Loop Dual-Process Brain CLI (`dual_brain_chat.py`).

Demonstrates the complete live lifecycle on a single consumer GPU (~1.3 GB VRAM):
  - System 1 (`HybridGatedDeltaNet`, O(1) 1.14 MB state) handles open natural-English prose directly.
  - 417-parameter lexicon-blind `MetacognitiveRouter` detects multi-entity logical/constraint streams.
  - System 2 (`RawTextGrounder` + discrete Wake-Sleep) grounds raw prose (zero regexes), synthesizes
    or dispatches verified programs, and refuses contradictions honestly (`UNSAT`).
  - `/sleep` triggers live nocturnal proceduralization (`System 2 -> System 1`), turning solved tasks
    into instant `O(1)` System-1 habits for subsequent turns!

Usage:
  python -X utf8 dual_brain_chat.py --demo
  python -X utf8 dual_brain_chat.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from brain_v2.data import ensure_train_shards
from brain_dual.closed_loop import ClosedLoopDualBrain
from brain_dual.dual_brain import DualProcessBrain
from brain_dual.raw_text_arena import generate_raw_text_bundle, generate_raw_text_episode

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.oracles import TRAIN_TASK_IDS, build_oracle_programs  # type: ignore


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


def bootstrap_brain(device: torch.device, seed: int = 42) -> ClosedLoopDualBrain:
    """Load System 1 + System 2, fit 417-param router on ID data, and load Day-1 base skills."""
    t0 = time.perf_counter()
    brain = DualProcessBrain(device=device)
    cl = ClosedLoopDualBrain(brain=brain, device=device)

    # Fit 417-param lexicon-blind MetacognitiveRouter strictly on ID prose vs ID reasoning
    tok = brain.sys1.tokenizer
    train_mm, _ = ensure_train_shards(tok)
    rng = np.random.default_rng(seed)
    tr_prose = [
        tok.decode(train_mm[int(st) : int(st) + int(L)].tolist())
        for st, L in zip(rng.integers(0, len(train_mm) - 320, 160), rng.integers(30, 260, 160))
    ]
    tr_reason = [
        (lambda e: e.document + " " + e.question)(generate_raw_text_episode(TRAIN_TASK_IDS[i % len(TRAIN_TASK_IDS)], "train_id", 20000 + i * 17))
        for i in range(90)
    ] + [
        (lambda e: e.document + " " + e.question)(generate_raw_text_episode(TRAIN_TASK_IDS[i % len(TRAIN_TASK_IDS)], "s_noise_id", 25000 + i * 19))
        for i in range(30)
    ]
    x_tr = brain.sys1.extract_metacog_features(tr_prose + tr_reason, max_tokens=512, batch_size=4)
    y_tr = torch.cat((torch.zeros(len(tr_prose)), torch.ones(len(tr_reason))), dim=0)
    brain.router.fit(x_tr, y_tr, epochs=100, lr=3e-3, seed=seed)

    # Populate initial Day-1 verified episodic memories (train_id ONLY) and run Night-1 proceduralization
    oracles = build_oracle_programs()
    for ti, tid in enumerate(TRAIN_TASK_IDS):
        rb = generate_raw_text_bundle(tid, "train_id", base_seed=310000 + ti * 131, n_support=3, n_check=1)
        tb = brain.ground_raw_bundle_to_task_bundle(rb)
        cl.record_verified_bundle_episodes(rb, tb, oracles[tid], day=1)
    n1 = cl.sleep_proceduralize_night(epochs=140, seed=seed)
    o1_kb = brain.sys1.measure_o1_state_kb((512, 2048))
    print(
        f"[DualBrain Ready in {time.perf_counter()-t0:.1f}s] "
        f"S1 O(1) state={o1_kb['L2048']} KB | Router=417 params | Proceduralized skills={n1['n_skills']} | "
        f"VRAM={_smi_mb():.0f} MB",
        flush=True,
    )
    return cl


def run_demo(cl: ClosedLoopDualBrain) -> None:
    print("\n================ STAGE 15 CLOSED-LOOP DUAL-PROCESS BRAIN DEMO ================", flush=True)

    # Turn 1: Ordinary open English prose -> System 1 fast O(1) cortex!
    prose = (
        "The history of oceanography shows how early maritime explorers mapped major surface currents "
        "by recording drift times and wind patterns across long transatlantic voyages. Over several "
        "centuries, these systematic logbooks grew into detailed seasonal charts that helped ships "
        "navigate safely and laid the groundwork for modern climate science."
    )
    r1 = cl.infer_single_turn(prose)
    print(f"\n[Turn 1: Open Prose]\n  Route={r1['route']} (p_s2={r1['p_s2']}, {r1['ms']} ms)\n  System 1 continuation: {r1['answer']}", flush=True)
    assert r1["route"] == "SYSTEM1_PROSE", f"Expected SYSTEM1_PROSE, got {r1}"

    # Turn 2: Unseen OOD paraphrase safe-route puzzle with reversed passive edges + 4 decoy numbers!
    ep_route = generate_raw_text_episode("T03_safe_shortest_path", "s_paraphrase", 900101)
    r2 = cl.infer_single_turn(ep_route.document, ep_route.question, return_type=ep_route.return_type)
    print(
        f"\n[Turn 2: Unseen Paraphrase Safe-Route + Decoys]\n"
        f"  Q: {ep_route.question}\n"
        f"  Route={r2['route']} (p_s2={r2['p_s2']}, habit_p={r2.get('habit_prob')}, {r2['ms']} ms)\n"
        f"  Grounding={r2.get('grounding')}\n"
        f"  Predicted={r2['answer']} | GroundTruth={ep_route.target_named} | Match={r2['answer'] == ep_route.target_named}",
        flush=True,
    )
    assert r2["route"] in ("SYSTEM1_HABIT", "SYSTEM2_FALLBACK")
    assert r2["answer"] == ep_route.target_named, f"Mismatch on Turn 2: {r2['answer']} vs {ep_route.target_named}"

    # Turn 3: Unseen paraphrase counterfactual update puzzle
    ep_cf = generate_raw_text_episode("T07_counterfactual_sign", "s_paraphrase", 900202)
    r3 = cl.infer_single_turn(ep_cf.document, ep_cf.question, return_type=ep_cf.return_type)
    print(
        f"\n[Turn 3: Unseen Paraphrase Counterfactual Update]\n"
        f"  Q: {ep_cf.question}\n"
        f"  Route={r3['route']} (p_s2={r3['p_s2']}, habit_p={r3.get('habit_prob')}, {r3['ms']} ms)\n"
        f"  Predicted={r3['answer']} | GroundTruth={ep_cf.target_named} | Match={r3['answer'] == ep_cf.target_named}",
        flush=True,
    )
    assert r3["answer"] == ep_cf.target_named, f"Mismatch on Turn 3: {r3['answer']} vs {ep_cf.target_named}"

    # Turn 4: Contradictory UNSAT s_noise riddle -> honest refusal!
    ep_unsat = generate_raw_text_episode("T10_capacity_csp", "s_noise", 900303)
    r4 = cl.infer_single_turn(ep_unsat.document, ep_unsat.question, return_type=ep_unsat.return_type)
    print(
        f"\n[Turn 4: Contradictory UNSAT Puzzle (Honest Refusal)]\n"
        f"  Q: {ep_unsat.question}\n"
        f"  Route={r4['route']} (p_s2={r4['p_s2']}, {r4['ms']} ms)\n"
        f"  Predicted={r4['answer']} | Refused(UNSAT)={r4.get('refused_unsat')} | ExpectedNone={ep_unsat.is_unsolvable}",
        flush=True,
    )
    assert r4["answer"] is None, f"Expected honest UNSAT refusal (None), got {r4['answer']}"

    # Turn 5: Novel OOD Task (T12_ood_cleanup_partition) -> System 2 learns -> Live /sleep -> Instant Day-2 Habit!
    rb_ood = generate_raw_text_bundle("T12_ood_cleanup_partition", "s_paraphrase", base_seed=910000)
    r_day2 = cl.solve_task_bundle(rb_ood, use_habits=True, max_evals=600, enable_active_query=False, record_day=2, seed=42)
    print(
        f"\n[Turn 5A: Brand-New OOD Task (T12_ood_cleanup_partition) BEFORE Night Sleep]\n"
        f"  Mode={r_day2.mode} | Solved={r_day2.solved} | Evals={r_day2.n_evals} | Time={r_day2.elapsed_ms} ms",
        flush=True,
    )
    assert r_day2.solved and r_day2.mode == "SYSTEM2_SYNTH"

    # Live /sleep nocturnal proceduralization!
    sl_st = cl.sleep_proceduralize_night(epochs=140, seed=43)
    rb_ood_day3 = generate_raw_text_bundle("T12_ood_cleanup_partition", "s_paraphrase", base_seed=920000)
    r_day3 = cl.solve_task_bundle(rb_ood_day3, use_habits=True, max_evals=600, enable_active_query=False, record_day=None, seed=42)
    print(
        f"\n[Turn 5B: Live /sleep -> Same OOD Family on Fresh Unseen Story AFTER Sleep]\n"
        f"  Sleep replay: {sl_st}\n"
        f"  Mode={r_day3.mode} | Solved={r_day3.solved} | Evals: {r_day2.n_evals} -> {r_day3.n_evals} "
        f"({r_day2.n_evals / max(1, r_day3.n_evals):.1f}x faster!) | VRAM={_smi_mb():.0f} MB",
        flush=True,
    )
    assert r_day3.solved and r_day3.mode == "SYSTEM1_HABIT" and r_day3.n_evals <= 3
    print("\n================ DEMO PASSED ALL CLOSED-LOOP CHECKS ================", flush=True)


def run_interactive(cl: ClosedLoopDualBrain) -> None:
    print("\nInteractive Dual-Process Brain CLI. Commands: /status, /sleep, /quit")
    print("Enter prose directly, or separate document and question with ' || '.\n")
    while True:
        try:
            line = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/status":
            print(
                f"  S1 O(1) state={cl.brain.sys1.measure_o1_state_kb((512, 2048))} | "
                f"Skills={len(cl.procedural.skills)} | EpisodicTraces={len(cl.episodic_memory)} | VRAM={_smi_mb():.0f} MB"
            )
            continue
        if line == "/sleep":
            st = cl.sleep_proceduralize_night(epochs=140, seed=42)
            print(f"  [Night Sleep Complete] {st}")
            continue
        if "||" in line:
            doc, q = [x.strip() for x in line.split("||", 1)]
        else:
            doc, q = line, None
        res = cl.infer_single_turn(doc, q)
        print(f"Brain [{res['route']}, p_s2={res['p_s2']}, {res['ms']} ms]> {res['answer']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Run automated 5-turn closed-loop demo")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cl = bootstrap_brain(dev)
    if args.demo:
        run_demo(cl)
    else:
        run_interactive(cl)


if __name__ == "__main__":
    main()
