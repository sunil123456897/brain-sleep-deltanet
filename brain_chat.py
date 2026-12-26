"""Interactive continual-memory CLI and zero-backprop demo for Stage-6 s6_brain_lm."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

from tokenizers import Tokenizer
import torch

from arena_s6_lm import (
    S6_EOS_ID,
    S6_TOKENIZER_PATH,
    load_or_build_s6_tokenizer,
)
from common import measure_state_bytes
from models import load_s6_model

_DEMO_DISTRACTOR_PROSE = (
    " In the early morning, ocean tides retreat across the rocky harbor while gulls circle "
    "above the wooden pier. Scientists measure water temperature, salinity, and oxygen "
    "levels every hour to monitor seasonal shifts along the continental shelf. Meanwhile, "
    "engineers inspect coastal bridges and calibrate tide gauges before winter storms arrive. "
    "Archivists catalog historic maps, shipping ledgers, and weather diaries written over "
    "several decades in nearby municipal libraries. Students compare modern satellite records "
    "with nineteenth-century harbor notes to understand how currents redistribute sediment "
    "between estuaries and barrier islands. Across the inland valley, farmers rotate wheat, "
    "barley, and clover to keep topsoil fertile after autumn harvests and heavy rain."
)

_DEMO_DISTRACTOR_PROSE_2 = (
    " Throughout the afternoon, astronomers align dome shutters and check spectrometer "
    "mirrors ahead of clear evening skies. Observatories share calibration curves with "
    "university laboratories so distant galaxies can be compared reliably across bands. "
    "Down in the town museum, curators restore bronze compasses, glass lenses, and faded "
    "botanical sketches sealed inside cedar drawers. Librarians organize periodicals by "
    "subject and prepare reading tables for researchers visiting from regional institutes. "
    "By dusk, wind turbines along the ridge turn steadily as regional power grids balance "
    "demand across residential neighborhoods, workshops, rail stations, and public schools."
)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _load_tokenizer(tok_path: Path) -> Tokenizer:
    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))
    return load_or_build_s6_tokenizer()


def _encode(tok: Tokenizer, text: str, device: torch.device) -> torch.Tensor:
    ids = tok.encode(text).ids
    if not ids:
        raise ValueError("Input text encoded to zero tokens.")
    return torch.tensor([ids], dtype=torch.long, device=device)


def _state_stats(mem_state: Any) -> Dict[str, float]:
    kb = measure_state_bytes(mem_state) / 1024.0
    m_hip_n = float(mem_state.m_hip.float().flatten(1).norm(dim=1).mean().item())
    m_neo_n = float(mem_state.m_neo.float().flatten(1).norm(dim=1).mean().item())
    active_slots = float((mem_state.hip_sal.float() > 1e-3).sum().item())
    neo_pop = float(mem_state.neo_pop.float().sum().item())
    return {
        "kb": kb,
        "m_hip_norm": m_hip_n,
        "m_neo_norm": m_neo_n,
        "active_slots": active_slots,
        "neo_pop": neo_pop,
    }


def _print_state(mem_state: Any, label: str = "state") -> Dict[str, float]:
    st = _state_stats(mem_state)
    print(
        f"[{label}] size={st['kb']:.2f} KB (B=1) | "
        f"||m_hip||={st['m_hip_norm']:.4f} | ||m_neo||={st['m_neo_norm']:.4f} | "
        f"active_hip_slots={int(st['active_slots'])}/{mem_state.hip_sal.shape[1]} | "
        f"neo_pop_sum={st['neo_pop']:.3f}"
    )
    return st


def _top5_and_greedy(
    model: Any,
    tok: Tokenizer,
    prompt_ids: torch.Tensor,
    mem_state: Any,
    *,
    max_new: int,
    memory_enabled: bool,
) -> Tuple[str, list[Tuple[str, float]]]:
    with torch.no_grad():
        lp, _, _, _ = model.step_stream(
            prompt_ids, mem_state, sleep_steps=0, commit=False, memory_enabled=memory_enabled
        )
        probs = lp[0, -1].float().exp()
        top_p, top_i = torch.topk(probs, k=min(5, probs.shape[-1]))
        top5 = [(tok.decode([int(idx)]), float(prob)) for prob, idx in zip(top_p.tolist(), top_i.tolist())]
        gen_ids, _ = model.generate(
            prompt_ids,
            mem_state,
            max_new_tokens=max_new,
            temperature=0.0,
            eos_id=S6_EOS_ID,
            sleep_steps=0,
            memory_enabled=memory_enabled,
        )
    text = tok.decode(gen_ids[0].tolist())
    return text, top5


def _fmt_top5(top5: list[Tuple[str, float]]) -> str:
    return ", ".join(f"{repr(t)}:{p*100:.1f}%" for t, p in top5)


def _cmd_ingest(
    model: Any,
    tok: Tokenizer,
    device: torch.device,
    mem_state: Any,
    text: str,
) -> Any:
    ids = _encode(tok, text, device)
    before = _state_stats(mem_state)
    with torch.no_grad():
        _, _, new_state, info = model.step_stream(ids, mem_state, sleep_steps=0, commit=True)
    after = _state_stats(new_state)
    hnet_msg = ""
    hp = info.get("hnet_probs")
    if hp is not None:
        hnet_msg = f" | hnet p_b mean={hp.float().mean().item():.3f} max={hp.float().max().item():.3f}"
    print(
        f"[/ingest] tokens={ids.shape[1]}{hnet_msg} | "
        f"||m_hip||: {before['m_hip_norm']:.4f} -> {after['m_hip_norm']:.4f} | "
        f"state={after['kb']:.2f} KB"
    )
    return new_state


def _cmd_sleep(model: Any, mem_state: Any, n_steps: int) -> Any:
    before = _state_stats(mem_state)
    with torch.no_grad():
        new_state = model.sleep_consolidate(mem_state, sleep_steps=n_steps)
    after = _state_stats(new_state)
    d_neo = float(
        (new_state.m_neo.float() - mem_state.m_neo.float()).flatten(1).norm(dim=1).mean().item()
    )
    print(
        f"[/sleep {n_steps}] zero-input offline consolidation | "
        f"||m_neo||: {before['m_neo_norm']:.4f} -> {after['m_neo_norm']:.4f} | "
        f"||delta_m_neo||={d_neo:.4f} | ||m_hip||={after['m_hip_norm']:.4f}"
    )
    return new_state


def _cmd_compare(
    model: Any,
    tok: Tokenizer,
    device: torch.device,
    mem_state: Any,
    awake_state: Any | None,
    prompt: str,
    max_new: int,
) -> None:
    prompt_ids = _encode(tok, prompt, device)
    print(f"[/compare] prompt={repr(prompt)} ({prompt_ids.shape[1]} toks)")
    txt_off, top_off = _top5_and_greedy(
        model, tok, prompt_ids, mem_state, max_new=max_new, memory_enabled=False
    )
    print(f"  1) Memory OFF      : {repr(txt_off)} | top5=[{_fmt_top5(top_off)}]")
    if awake_state is not None:
        txt_aw, top_aw = _top5_and_greedy(
            model, tok, prompt_ids, awake_state, max_new=max_new, memory_enabled=True
        )
        print(f"  2) Awake (m_hip)   : {repr(txt_aw)} | top5=[{_fmt_top5(top_aw)}]")
    else:
        print("  2) Awake (m_hip)   : (no pre-sleep snapshot; run /ingest before /sleep)")
    txt_cur, top_cur = _top5_and_greedy(
        model, tok, prompt_ids, mem_state, max_new=max_new, memory_enabled=True
    )
    print(f"  3) Current (h+neo) : {repr(txt_cur)} | top5=[{_fmt_top5(top_cur)}]")


def _ensure_min_tokens(tok: Tokenizer, base_text: str, min_tokens: int = 160) -> str:
    text = base_text
    while len(tok.encode(text).ids) < min_tokens:
        text = text + base_text
    return text


def run_demo(model: Any, tok: Tokenizer, device: torch.device, max_new: int) -> None:
    print("=== s6_brain_lm Zero-Backprop Continual Memory Demo ===")
    mem_state = model.init_memory(1, device)
    awake_state = None
    st0 = _print_state(mem_state, "reset")

    bio_notes = " Note: Liam Mercer lives in Oslo. Note: Nora Sato works as a chemist."
    dist1 = _ensure_min_tokens(tok, _DEMO_DISTRACTOR_PROSE, min_tokens=160)
    print(f"\n-- Step 1: Ingest biographical notes + distractor prose (>=160 toks, evicts beyond W=128) --")
    mem_state = _cmd_ingest(model, tok, device, mem_state, bio_notes + dist1)
    awake_state = mem_state

    print("\n-- Step 2: Standalone offline /sleep 4 (zero input tokens, zero backprop) --")
    mem_state = _cmd_sleep(model, mem_state, 4)

    print("\n-- Step 3: Compare recall across OFF / Awake(m_hip) / Post-Sleep(m_hip+m_neo) --")
    _cmd_compare(model, tok, device, mem_state, awake_state, " Recall: Liam Mercer lives in", max_new)
    _cmd_compare(model, tok, device, mem_state, awake_state, " Recall: Nora Sato works as a", max_new)

    upd_note = " Update: Liam Mercer lives in Lisbon."
    dist2 = _ensure_min_tokens(tok, _DEMO_DISTRACTOR_PROSE_2, min_tokens=160)
    print("\n-- Step 4: Ingest overwrite (Liam -> Lisbon) + distractor prose (>=160 toks) --")
    mem_state = _cmd_ingest(model, tok, device, mem_state, upd_note + dist2)
    awake_state = mem_state

    print("\n-- Step 5: Standalone offline /sleep 4 after overwrite --")
    mem_state = _cmd_sleep(model, mem_state, 4)
    _cmd_compare(model, tok, device, mem_state, awake_state, " Recall: Liam Mercer lives in", max_new)

    print("\n-- Step 6: Verify constant O(1) memory footprint --")
    st_end = _print_state(mem_state, "final")
    assert abs(st_end["kb"] - st0["kb"]) < 1e-3, f"State grew: {st0['kb']} -> {st_end['kb']}"
    print(f"[demo PASS] Exact O(1) state verified: {st0['kb']:.2f} KB == {st_end['kb']:.2f} KB")


def run_repl(model: Any, tok: Tokenizer, device: torch.device, max_new: int) -> None:
    mem_state = model.init_memory(1, device)
    awake_state: Any | None = None
    print(
        "s6_brain_lm interactive CLI ready. Commands: "
        "/ingest <text>, /sleep [N], /ask <prompt>, /compare <prompt>, /state, /reset, /quit"
    )
    _print_state(mem_state, "init")

    while True:
        try:
            line = input("\nbrain> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/reset":
            mem_state = model.init_memory(1, device)
            awake_state = None
            _print_state(mem_state, "reset")
            continue
        if line == "/state":
            _print_state(mem_state, "state")
            continue
        if line.startswith("/ingest "):
            text = line[len("/ingest ") :]
            if not text.strip():
                print("Usage: /ingest <text>")
                continue
            mem_state = _cmd_ingest(model, tok, device, mem_state, " " + text.lstrip())
            awake_state = mem_state
            continue
        if line == "/sleep" or line.startswith("/sleep "):
            parts = line.split()
            n_steps = int(parts[1]) if len(parts) > 1 else 2
            if n_steps < 0:
                print("N must be >= 0")
                continue
            mem_state = _cmd_sleep(model, mem_state, n_steps)
            continue
        if line.startswith("/ask "):
            prompt = line[len("/ask ") :]
            if not prompt.strip():
                print("Usage: /ask <prompt>")
                continue
            prompt_ids = _encode(tok, " " + prompt.lstrip(), device)
            txt, _ = _top5_and_greedy(
                model, tok, prompt_ids, mem_state, max_new=max_new, memory_enabled=True
            )
            print(f"[/ask] {prompt}{txt}")
            continue
        if line.startswith("/compare "):
            prompt = line[len("/compare ") :]
            if not prompt.strip():
                print("Usage: /compare <prompt>")
                continue
            _cmd_compare(model, tok, device, mem_state, awake_state, " " + prompt.lstrip(), max_new)
            continue
        print("Unknown command. Use /ingest, /sleep [N], /ask, /compare, /state, /reset, or /quit.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive continual-memory CLI for s6_brain_lm")
    p.add_argument("--ckpt", type=str, default="results/s6_brain_lm_ckpt.pt")
    p.add_argument("--tokenizer", type=str, default=str(S6_TOKENIZER_PATH))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--demo", action="store_true", help="Run scripted zero-backprop continual demo")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(
            f"[brain_chat] Checkpoint not found: {ckpt_path}\n"
            "Train Stage-6 s6_brain_lm first via:\n"
            "  python -X utf8 runner_s6.py --models s6_brain_lm --max-steps 1800 --budget-sec 420 "
            "--batch-size 16 --lr 2.5e-3 --seed 42 --out-dir results",
            file=sys.stderr,
        )
        return 1

    device = _resolve_device(args.device)
    tok = _load_tokenizer(Path(args.tokenizer))
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = load_s6_model(
        "s6_brain_lm",
        d_model=int(cfg.get("d_model", 256)),
        vocab_size=int(cfg.get("vocab_size", 4096)),
        pad_id=int(cfg.get("pad_id", 0)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    print(
        f"[brain_chat] Loaded {ckpt_path} on {device} "
        f"(steps={ckpt.get('steps', '?')}, seed={ckpt.get('seed', '?')})"
    )

    if args.demo:
        run_demo(model, tok, device, args.max_new)
    else:
        run_repl(model, tok, device, args.max_new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
