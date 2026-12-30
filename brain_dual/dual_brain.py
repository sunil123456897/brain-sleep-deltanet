"""Unified Dual-Process Brain: System 1 (`HybridGatedDeltaNet` O(1) Cortex) + System 2 (Raw-Text Wake-Sleep).

Architecture:
- System 1 (`System1Cortex`): loads trained `v2_gated_deltanet` (`22.28M`, `1.12 MB` O(1) state,
  `32,768` BPE), processes EVERY raw text stream in O(1) memory, and outputs both fluent
  language-model logits and a metacognitive feature vector (pooled hidden state + token entropy +
  top-1 confidence + length stats).
- `MetacognitiveRouter`: compact 2-layer MLP (~42K params) trained strictly on ID prose vs ID
  raw-text reasoning prompts (zero OOD exposure, zero keyword rules). Routes open prose directly
  to System 1 (0 ms System-2 overhead) and multi-entity constraint/reasoning streams to System 2.
- System 2 (`RawTextGrounder` + `nss` Wake-Sleep Engine): grounds raw English documents into
  typed `World` states with zero regexes, executes learned MDL library programs + `PolicyNet`
  synthesis + `Hollow-Cavity` / `Tropical` / `BrickBV2` solvers, and returns verified named answers
  or honest `None` (UNSAT/Refusal).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_v2.data import V2_PAD_ID, _auto_amp_dtype, load_or_build_v2_tokenizer
from brain_v2.layers import measure_state_bytes
from brain_v2.models import build_v2_model

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.dsl import EvalContext  # type: ignore
from nss.kernels_energy import BrickBV2CSPSolver  # type: ignore
from nss.kernels_semantic import ModernBERTNLIBackend, find_mentioned_items  # type: ignore
from nss.types import ASTNode, DSLType, TextState, World  # type: ignore
from nss.library import Library, compress_library_mdl  # type: ignore
from nss.policy import (  # type: ignore
    PolicyNet,
    ast_bigram_edges,
    ast_op_targets,
    extract_task_features,
)
from nss.search import synthesize_program  # type: ignore
from nss.sleep import (  # type: ignore
    TaskBundle,
    generate_sleep_dreams,
    prune_library_on_heldout,
    train_policy_net,
)

from brain_dual.grounder import RawTextGrounder
from brain_dual.raw_text_arena import (
    RawTextBundle,
    RawTextEpisode,
    generate_raw_text_bundle,
    index_answer_to_named,
)

DEFAULT_SYS1_CKPT = Path(__file__).resolve().parent.parent / "results" / "v2_gated_deltanet_tier_s.pt"
DEFAULT_NLI_CKPT = NSS_ROOT / "results" / "modernbert_nli_negcal.pt"


class System1Cortex:
    """Fast O(1)-memory language cortex (`HybridGatedDeltaNet`, 22.28M, 1.12 MB state)."""

    def __init__(
        self,
        ckpt_path: Path | str = DEFAULT_SYS1_CKPT,
        device: str | torch.device = "cuda",
        tier: str = "tier_s",
        model_key: str = "v2_gated_deltanet",
    ) -> None:
        self.device = torch.device(device)
        self.tokenizer = load_or_build_v2_tokenizer()
        self.model = build_v2_model(model_key, tier=tier, kernel_backend="wy_pytorch").to(self.device)
        ck_p = Path(ckpt_path)
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.d_model = int(self.model.cfg.d_model)
        self.feat_dim = 11  # Pure System-1 metacognitive scalars (NLL, entropy, state-jump volatility)

    def encode_text(self, text: str, max_tokens: int = 512) -> torch.Tensor:
        ids = self.tokenizer.encode(text).ids[:max_tokens]
        if not ids:
            ids = [1]
        return torch.tensor([ids], dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def extract_metacog_features(self, texts: list[str], max_tokens: int = 512, batch_size: int = 4) -> torch.Tensor:
        """Run System 1 in O(1) memory and extract 11 lexicon-blind metacognitive scalars."""
        amp_dt = _auto_amp_dtype(self.device)
        W = self.model.tok_emb.weight
        all_feats: list[torch.Tensor] = []
        for st in range(0, len(texts), batch_size):
            chunk = texts[st : st + batch_size]
            enc_list = [self.tokenizer.encode(t).ids[:max_tokens] or [1] for t in chunk]
            max_l = max(len(x) for x in enc_list)
            inp = torch.full((len(chunk), max_l), V2_PAD_ID, dtype=torch.int64, device=self.device)
            for i, ids in enumerate(enc_list):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.int64, device=self.device)

            with torch.amp.autocast(self.device.type, dtype=amp_dt, enabled=(self.device.type == "cuda")):
                h, _, _, _ = self.model.forward_hidden(inp)
                logits = F.linear(h.to(W.dtype), W).float()

            lp = F.log_softmax(logits[:, :-1], dim=-1)
            probs = lp.exp()
            ent = -(probs * lp).sum(dim=-1)
            tgt = inp[:, 1:]
            vm = (tgt != V2_PAD_ID) & (inp[:, :-1] != V2_PAD_ID)
            nll = -lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            hf = h.float()
            dh = (hf[:, 1:] - hf[:, :-1]).norm(dim=-1)

            rows: list[list[float]] = []
            for i in range(len(chunk)):
                m = vm[i]
                if m.any():
                    ni, ei, di = nll[i][m], ent[i][m], dh[i][m]
                    rows.append([
                        float(ni.mean().item()),
                        float(ni.std().item()) if ni.numel() > 1 else 0.0,
                        float(torch.quantile(ni, 0.9).item()),
                        float(ei.mean().item()),
                        float(ei.std().item()) if ei.numel() > 1 else 0.0,
                        float(di.mean().item()),
                        float(di.std().item()) if di.numel() > 1 else 0.0,
                        float(ni[-16:].mean().item()),
                        float(ei[-16:].mean().item()),
                        float((ni > 6.0).float().mean().item()),
                        float((ni < 1.5).float().mean().item()),
                    ])
                else:
                    rows.append([0.0] * 11)
            all_feats.append(torch.tensor(rows, dtype=torch.float32))
            del h, logits, lp, probs, ent, nll, hf, dh
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return torch.cat(all_feats, dim=0)

    @torch.no_grad()
    def measure_o1_state_kb(self, lengths: tuple[int, ...] = (512, 2048, 4096)) -> dict[str, float]:
        amp_dt = _auto_amp_dtype(self.device)
        out: dict[str, float] = {}
        for L in lengths:
            x = torch.randint(4, self.model.cfg.vocab_size, (1, L), device=self.device, dtype=torch.int64)
            with torch.amp.autocast(self.device.type, dtype=amp_dt, enabled=(self.device.type == "cuda")):
                _, _, st, _ = self.model.forward_hidden(x)
            out[f"L{L}"] = round(measure_state_bytes(st) / 1024.0, 2)
        return out


class MetacognitiveRouter(nn.Module):
    """Lexicon-blind System-1 -> System-2 metacognitive gate (417 params over 11 uncertainty scalars)."""

    def __init__(self, in_dim: int = 11, hidden: int = 32) -> None:
        super().__init__()
        self.register_buffer("feat_mu", torch.zeros(1, in_dim))
        self.register_buffer("feat_sd", torch.ones(1, in_dim))
        self.net = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.feat_mu) / self.feat_sd
        return self.net(z).squeeze(-1)

    def fit(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        *,
        epochs: int = 120,
        lr: float = 3e-3,
        pos_weight: float = 1.0,
        seed: int = 42,
    ) -> dict[str, float]:
        torch.manual_seed(seed)
        dev = next(self.parameters()).device
        xt = x_train.to(dev)
        yt = y_train.float().to(dev)
        self.feat_mu.copy_(xt.mean(dim=0, keepdim=True))
        self.feat_sd.copy_(xt.std(dim=0, keepdim=True).clamp_min(1e-5))
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=0.2)
        pw_t = torch.tensor([float(pos_weight)], device=dev) if pos_weight != 1.0 else None
        self.train()
        loss_val = 0.0
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            logits = self(xt)
            loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pw_t)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        self.eval()
        with torch.no_grad():
            preds = (torch.sigmoid(self(xt)) >= 0.5).float()
            acc = float((preds == yt).float().mean().item())
        n_params = sum(p.numel() for p in self.parameters())
        return {"train_loss": round(loss_val, 4), "train_acc": round(acc, 4), "n_params": n_params}

    @torch.no_grad()
    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        dev = next(self.parameters()).device
        return torch.sigmoid(self(x.to(dev))).cpu()


def _named_target_to_world_index(target_named: Any, return_type: DSLType, world: World) -> Any:
    """Align a named answer onto the grounded world's discovered entity/slot indices."""
    if target_named is None:
        return None
    if return_type == DSLType.BOOL:
        return bool(target_named)
    name_to_idx = {nm.lower(): i for i, nm in enumerate(world.names)}
    slot_to_idx = {sl.lower(): i for i, sl in enumerate(world.slot_names)}
    if return_type == DSLType.NODE_SET:
        return frozenset(name_to_idx[x] for x in target_named if x in name_to_idx)
    if return_type == DSLType.EDGE:
        a, b = target_named
        if a not in name_to_idx or b not in name_to_idx:
            return None
        u, v = name_to_idx[a], name_to_idx[b]
        return (u, v) if u <= v else (v, u)
    if return_type == DSLType.ASSIGN:
        if not isinstance(target_named, dict):
            return None
        out: list[int] = []
        for nm in world.names:
            sv = target_named.get(nm.lower())
            if sv not in slot_to_idx:
                return None
            out.append(slot_to_idx[sv])
        return out
    return target_named


@dataclass
class DualSolveResult:
    routed_to: str  # "SYSTEM1" | "SYSTEM2"
    route_prob_s2: float
    answer_named: Any
    evals_used: int
    solved_program: str | None


class DualBrainNLIBackend(ModernBERTNLIBackend):
    """Thin subclass improving contrastive hostile polarity without mutating `neuro_symbolic_sleep/`."""

    def extract_hostile(self, text: TextState, device: torch.device) -> torch.Tensor:
        N = len(text.names)
        mask = torch.zeros((N,), dtype=torch.float32, device=device)
        items: list[tuple[int, str, str, str]] = []
        for s in text.sentences:
            ents = find_mentioned_items(s, text.names)
            slots = find_mentioned_items(s, text.slot_names)
            if len(ents) == 1 and len(slots) == 0:
                u = ents[0]
                na = text.names[u]
                items.append((
                    u,
                    s,
                    f"{na} is hostile, dangerous, or forbidden.",
                    f"{na} is safe, harmless, and allowed.",
                ))
        if not items:
            return mask
        scores = self._contrastive_polarity(
            [x[1] for x in items],
            [x[2] for x in items],
            [x[3] for x in items],
        )
        for (u, _, _, _), sc in zip(items, scores):
            if sc >= self.score_threshold:
                mask[u] = 1.0
        return mask


class DualProcessBrain:
    """Unified System 1 (O(1) HybridGatedDeltaNet) + System 2 (Raw-Text Grounded Wake-Sleep)."""

    def __init__(
        self,
        *,
        sys1_ckpt: Path | str = DEFAULT_SYS1_CKPT,
        nli_ckpt: Path | str = DEFAULT_NLI_CKPT,
        device: str | torch.device = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.sys1 = System1Cortex(ckpt_path=sys1_ckpt, device=self.device)
        self.router = MetacognitiveRouter(in_dim=self.sys1.feat_dim).to(self.device)
        self.semantic = DualBrainNLIBackend(device=self.device, ckpt_path=nli_ckpt)
        self.grounder = RawTextGrounder(self.semantic)
        self.csp_solver = BrickBV2CSPSolver()
        self.library = Library()
        self.policy = PolicyNet(d_model=256, d_ff=768, n_layers=3).to(self.device)

    def ground_raw_bundle_to_task_bundle(self, raw_bundle: RawTextBundle) -> TaskBundle:
        """Convert a raw-text bundle into a grounded `nss.TaskBundle` strictly from raw strings."""
        sup_worlds: list[World] = []
        sup_targets: list[Any] = []
        for ep in raw_bundle.support_episodes:
            gw = self.grounder.ground(ep.document, ep.question).world
            sup_worlds.append(gw)
            sup_targets.append(_named_target_to_world_index(ep.target_named, raw_bundle.return_type, gw))

        chk_worlds: list[World] = []
        chk_targets: list[Any] = []
        for ep in raw_bundle.check_episodes:
            gw = self.grounder.ground(ep.document, ep.question).world
            chk_worlds.append(gw)
            chk_targets.append(_named_target_to_world_index(ep.target_named, raw_bundle.return_type, gw))

        return TaskBundle(
            task_id=raw_bundle.task_id,
            return_type=raw_bundle.return_type,
            support_worlds=sup_worlds,
            support_targets=sup_targets,
            check_world=chk_worlds[0],
            check_target=chk_targets[0],
            check_worlds=chk_worlds,
            check_targets=chk_targets,
        )

    def run_system2_wake_sleep(
        self,
        train_task_ids: tuple[str, ...],
        *,
        enable_sleep: bool = True,
        n_cycles: int = 3,
        wake_budget: int = 1200,
        n_dreams_per_cycle: int = 90,
        max_total_macros: int = 8,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train System 2 Wake-Sleep (MDL Library + PolicyNet + REM Dreams) strictly from 100% raw text!"""
        import time

        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        library = Library()
        policy = PolicyNet(d_model=256, d_ff=768, n_layers=3).to(self.device)
        solved_bank: dict[str, ASTNode] = {}
        history: list[dict[str, Any]] = []

        # Fixed held-out raw-text validation bundles for Sleep anti-bloat pruning
        val_bundles = [
            self.ground_raw_bundle_to_task_bundle(
                generate_raw_text_bundle(tid, "val_id", base_seed=900000 + seed * 1000 + i * 500)
            )
            for i, tid in enumerate(train_task_ids)
        ]

        for cycle in range(n_cycles):
            t_cyc = time.perf_counter()
            train_bundles = [
                self.ground_raw_bundle_to_task_bundle(
                    generate_raw_text_bundle(tid, "train_id", base_seed=100000 + seed * 5000 + cycle * 10000 + i * 400)
                )
                for i, tid in enumerate(train_task_ids)
            ]

            wake_solved = 0
            wake_evals: list[int] = []
            wake_ast_sizes: list[int] = []
            wake_train_pairs: list[tuple[torch.Tensor, torch.Tensor, list[tuple[str, int, str]]]] = []

            for bi, b in enumerate(train_bundles):
                feat = extract_task_features(b.support_worlds, b.support_targets, b.return_type, self.semantic, self.device)
                if cycle == 0:
                    op_costs, bg_costs = None, None
                else:
                    op_costs, bg_costs = policy.predict_grammar_costs(feat, library, self.device)
                sr = synthesize_program(
                    b.support_worlds,
                    b.support_targets,
                    b.return_type,
                    library,
                    self.semantic,
                    self.csp_solver,
                    self.device,
                    op_costs=op_costs,
                    bigram_costs=bg_costs,
                    max_evals=wake_budget,
                    check_worlds=b.check_worlds,
                    check_targets=b.check_targets,
                    seed=seed + cycle * 100 + bi,
                )
                wake_evals.append(sr.n_evals)
                if sr.solved and sr.program is not None:
                    wake_solved += 1
                    wake_ast_sizes.append(sr.program_size)
                    base_p = library.expand_to_base(sr.program)
                    if b.task_id not in solved_bank or base_p.size() <= solved_bank[b.task_id].size():
                        solved_bank[b.task_id] = base_p
                    wake_train_pairs.append((feat, ast_op_targets(sr.program, library), ast_bigram_edges(sr.program)))

            added_macros: list[dict[str, Any]] = []
            pruned_macros: list[str] = []
            dream_pairs: list[tuple[torch.Tensor, torch.Tensor, list[tuple[str, int, str]]]] = []

            if enable_sleep and len(solved_bank) >= 2:
                library, added_macros = compress_library_mdl(
                    library,
                    solved_bank,
                    max_new_macros=5,
                    min_task_support=2,
                    min_mdl_gain=1,
                    max_total_macros=max_total_macros,
                )
                wake_train_pairs = []
                op_usage: dict[str, float] = {}
                for b in train_bundles:
                    if b.task_id in solved_bank:
                        feat = extract_task_features(b.support_worlds, b.support_targets, b.return_type, self.semantic, self.device)
                        rw_prog = library.rewrite(solved_bank[b.task_id])
                        wake_train_pairs.append((feat, ast_op_targets(rw_prog, library), ast_bigram_edges(rw_prog)))

                        def _count_ops(n: ASTNode) -> None:
                            op_usage[n.op] = op_usage.get(n.op, 0.0) + 1.0
                            for ch in n.args:
                                _count_ops(ch)

                        _count_ops(rw_prog)

                dream_pairs = generate_sleep_dreams(
                    library,
                    train_bundles,
                    self.semantic,
                    self.csp_solver,
                    self.device,
                    n_dreams=n_dreams_per_cycle,
                    op_usage_weights=op_usage,
                    seed=seed * 100 + cycle,
                )

            train_stats = train_policy_net(
                policy,
                library,
                wake_train_pairs,
                dream_pairs if enable_sleep else [],
                self.device,
                steps=260,
                seed=seed * 100 + cycle,
            )

            if enable_sleep and added_macros:
                library, pruned_macros = prune_library_on_heldout(
                    library,
                    val_bundles,
                    policy,
                    self.semantic,
                    self.csp_solver,
                    self.device,
                    eval_budget=min(600, wake_budget),
                    seed=seed * 100 + cycle,
                )
                if pruned_macros:
                    wake_sync = []
                    for b in train_bundles:
                        if b.task_id in solved_bank:
                            feat = extract_task_features(b.support_worlds, b.support_targets, b.return_type, self.semantic, self.device)
                            rw_p = library.rewrite(solved_bank[b.task_id])
                            wake_sync.append((feat, ast_op_targets(rw_p, library), ast_bigram_edges(rw_p)))
                    train_policy_net(policy, library, wake_sync, [], self.device, steps=120, seed=seed * 100 + cycle + 50)

            history.append({
                "cycle": cycle,
                "wake_solved": wake_solved,
                "wake_total": len(train_bundles),
                "bank_size": len(solved_bank),
                "avg_wake_evals": round(sum(wake_evals) / max(1, len(wake_evals)), 1),
                "avg_ast_size": round(sum(wake_ast_sizes) / max(1, len(wake_ast_sizes)), 2) if wake_ast_sizes else 0.0,
                "n_macros": len(library.macros),
                "added_macros": added_macros,
                "pruned_macros": pruned_macros,
                "policy_train": train_stats,
                "cycle_s": round(time.perf_counter() - t_cyc, 2),
            })

        self.library = library
        self.policy = policy
        return {
            "enable_sleep": enable_sleep,
            "seed": seed,
            "n_macros": len(self.library.macros),
            "macros": [f"{m.name}({', '.join(t.value for t in m.param_types)}) -> {m.out_type.value}: {m.body.pretty()}" for m in self.library.macros],
            "solved_train": len(solved_bank),
            "history": history,
        }

    def synthesize_from_raw_bundle(
        self,
        raw_bundle: RawTextBundle,
        *,
        max_evals: int = 1200,
        seed: int = 42,
    ) -> tuple[ASTNode | None, int]:
        """Synthesize a verified program strictly from raw English support + check documents."""
        tb = self.ground_raw_bundle_to_task_bundle(raw_bundle)
        feat = extract_task_features(tb.support_worlds, tb.support_targets, tb.return_type, self.semantic, self.device)
        op_costs, bg_costs = self.policy.predict_grammar_costs(feat, self.library, self.device)
        sr = synthesize_program(
            tb.support_worlds,
            tb.support_targets,
            tb.return_type,
            self.library,
            self.semantic,
            self.csp_solver,
            self.device,
            op_costs=op_costs,
            bigram_costs=bg_costs,
            max_evals=max_evals,
            check_worlds=tb.check_worlds,
            check_targets=tb.check_targets,
            seed=seed,
        )
        return sr.program, int(sr.n_evals)

    def infer_raw_episode(
        self,
        document: str,
        question: str,
        return_type: DSLType,
        program: ASTNode | None,
        *,
        seed: int = 42,
        route_threshold: float = 0.5,
    ) -> DualSolveResult:
        """Full Dual-Process inference: System 1 reads raw text -> MetacognitiveRouter -> System 2 if needed."""
        combined = document + " " + question
        feat = self.sys1.extract_metacog_features([combined], max_tokens=512, batch_size=1)
        p_s2 = float(self.router.predict_probs(feat)[0].item())
        if p_s2 < route_threshold:
            return DualSolveResult(
                routed_to="SYSTEM1",
                route_prob_s2=p_s2,
                answer_named=None,
                evals_used=0,
                solved_program=None,
            )
        if program is None:
            return DualSolveResult(
                routed_to="SYSTEM2",
                route_prob_s2=p_s2,
                answer_named=None,
                evals_used=0,
                solved_program=None,
            )
        gw = self.grounder.ground(document, question).world
        ctx = EvalContext(
            world=gw,
            semantic=self.semantic,
            csp_solver=self.csp_solver,
            device=self.device,
            seed=seed,
        )
        raw_ans = self.library.eval_program(program, ctx)
        named_ans = index_answer_to_named(raw_ans, return_type, gw.names, gw.slot_names)
        return DualSolveResult(
            routed_to="SYSTEM2",
            route_prob_s2=p_s2,
            answer_named=named_ans,
            evals_used=1,
            solved_program=program.pretty(),
        )
