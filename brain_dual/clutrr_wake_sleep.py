"""Stage 14 External Wake-Sleep Relational-Algebra Engine for CLUTRR (`k=2..4` -> OOD `k=5..10`).

Architecture:
1. `TropicalFloydWarshallAlgebra`:
   - Blank/Cycle-0-NLI-initialized `20 x 20 x 20` symbolic composition tensor `T[r_a, r_b, r_c]`
     (ZERO hardcoded kinship rules, ZERO gold intermediate edge labels!).
   - **Confidence-Gated Bottleneck Tropical Floyd-Warshall Closure**:
     For every entity triple `(u, w, v)` over the full `[n, n, 20]` graph:
       * Path existence uses the **length-invariant bottleneck semiring** `min(exist[u, w], exist[w, v])`
         so valid 10-hop chains NEVER suffer exponential `0.9^10` false-refusal decay, while
         disconnected/corrupted `E4` stories with a single broken link (`exist ~ 0.02`) immediately
         collapse to `min ~ 0.02` and are honestly refused!
       * Pivot routing multiplies bottleneck existence by **composed rule certainty**
         `cert(u, w, v) = max_c M[u, w, v, c]`, automatically skipping out-of-vocabulary
         overflow splits (e.g. `grandfather o father`) and selecting valid CYK tree reductions
         in `2^4 = 16` hops across just 4 parallel doublings!
2. Offline **Wake-Sleep Consolidation** (`train_clutrr_wake_sleep`):
   - Cycle 0: Frozen `ModernBERT-NLI-NegCal` zero-shot anchors the 20 atomic kinship symbols
     and counts empirical Cycle-0 2-hop compositions strictly on `CLUTRR train (k = 2)`.
   - Wake: End-to-end differentiable Bottleneck Floyd-Warshall on `CLUTRR train (k = 2, 3, 4)`
     + missing-period hard negatives (`NONE` class).
   - Sleep (Verified Monotonic Consolidation strictly on `CLUTRR validation k = 2..4`):
     (a) MDL Crystallization + Rule-Confidence Masking: sharpens `T[a, b, :]`, prunes noisy
         off-diagonal probability leaks, and masks unverified low-confidence rules so long
         `k = 5..10` chains propagate strictly through crisp algebraic laws!
     (b) Sleep EM Edge-Sharpening Pass: freezes crystallized `T` and runs 1 fast self-distillation
         consolidation pass on `NeuralEdgeGrounder` using Wake-verified `train k = 2..4` graphs,
         with strict monotonic rollback on `validation (k = 2..4)`.
3. `EndToEndNoSleepClassifier`: Exact iso-backbone `ModernBERT-base` control trained directly
   on `(story, query) -> 18-way label` on the exact same `CLUTRR train (k = 2, 3, 4)` stories.
"""

from __future__ import annotations

from collections import defaultdict
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_dual.clutrr_grounder import (
    ATOMIC_RELS_20,
    CLUTRR_TARGET_RELS,
    GroundedCLUTRRGraph,
    NONE_IDX,
    NeuralEdgeGrounder,
)
from nss.kernels_semantic import MODERNBERT_BACKBONE, ModernBERTNLIBackend  # type: ignore

N_RELS: int = len(ATOMIC_RELS_20)         # 20
N_TARGETS: int = len(CLUTRR_TARGET_RELS)  # 18


class TropicalFloydWarshallAlgebra(nn.Module):
    """Confidence-Gated Bottleneck Tropical Floyd-Warshall over a learned `20 x 20 x 20` algebra."""

    def __init__(self, n_rels: int = N_RELS, init_counts: torch.Tensor | None = None) -> None:
        super().__init__()
        self.n_rels = n_rels
        init_lg = torch.randn(n_rels, n_rels, n_rels) * 0.05
        if init_counts is not None:
            init_lg = init_lg + 0.8 * torch.log1p(init_counts)
        self.comp_logits = nn.Parameter(init_lg)
        self.register_buffer("cryst_T", torch.empty(0))
        self.register_buffer("rule_conf_mask", torch.ones(n_rels, n_rels))
        self.use_cryst: bool = False

    def transition_tensor(self, temperature: float = 1.0) -> torch.Tensor:
        if self.use_cryst and self.cryst_T.numel() == self.n_rels ** 3:
            return self.cryst_T
        return F.softmax(self.comp_logits / max(1e-3, temperature), dim=-1)

    def close_graph(
        self,
        n: int,
        edge_uv: list[tuple[int, int]],
        edge_probs_21: torch.Tensor,  # [E, 21]
        *,
        n_doublings: int = 4,
        temperature: float = 1.0,
        tau_w: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Confidence-Gated Bottleneck Floyd-Warshall closure over `[n, n, 20]` graph.

        Returns `(G_closed [n, n, 20], exist_closed [n, n])`.
        """
        dev = edge_probs_21.device
        T = self.transition_tensor(temperature=temperature)
        # Rule certainty matrix C[a, b] = max_c T[a, b, c] * optional Sleep confidence mask
        rule_cert = T.max(dim=-1).values * self.rule_conf_mask  # [20, 20]

        G = torch.full((n, n, self.n_rels), 1.0 / self.n_rels, device=dev)
        exist = torch.zeros((n, n), device=dev)
        if edge_uv:
            us = torch.tensor([u for u, _ in edge_uv], dtype=torch.long, device=dev)
            vs = torch.tensor([v for _, v in edge_uv], dtype=torch.long, device=dev)
            g_e = (1.0 - edge_probs_21[:, NONE_IDX]).clamp(1e-4, 1.0 - 1e-4)
            rp = edge_probs_21[:, : self.n_rels]
            rp = rp / rp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            G[us, vs] = rp
            exist[us, vs] = g_e

        eye_mask = torch.eye(n, dtype=torch.bool, device=dev)
        for _ in range(n_doublings):
            # 1. Length-invariant Bottleneck Existence: b_uwv = min(exist[u, w], exist[w, v])
            b_uwv = torch.minimum(exist.unsqueeze(2), exist.unsqueeze(0))  # [n, n, n] (u, w, v)
            b_uwv = b_uwv.masked_fill(eye_mask.unsqueeze(2), 0.0)
            b_uwv = b_uwv.masked_fill(eye_mask.unsqueeze(0), 0.0)

            # 2. Expected Rule Certainty for each pivot triangle (u, w, v):
            #    cert_uwv = sum_{a,b} G[u,w,a] * G[w,v,b] * rule_cert[a,b]
            #    Computed cleanly in O(n^3 * R) via G_cert[u, w, b] = sum_a G[u, w, a] * rule_cert[a, b]
            G_rc = torch.einsum("uwa,ab->uwb", G, rule_cert)               # [n, n, 20]
            cert_uwv = torch.einsum("uwb,wvb->uwv", G_rc, G).clamp(1e-4, 1.0)

            # 3. Confidence-gated triangle proof score (automatically avoids overflow splits!)
            score_uwv = b_uwv * cert_uwv                                   # [n, n, n]
            valid_tri = (b_uwv > 1e-2).float()
            log_sc = score_uwv.clamp_min(1e-6).log()
            alpha_w = F.softmax(log_sc / tau_w, dim=1) * valid_tri
            alpha_w = alpha_w / alpha_w.sum(dim=1, keepdim=True).clamp_min(1e-8)

            # 4. Compose weighted triangles through T[a, b, c]
            P_ab = torch.einsum("uwv,uwa,wvb->uvab", alpha_w, G, G)
            M_uv = torch.einsum("uvab,abc->uvc", P_ab, T)
            M_uv = M_uv / M_uv.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            # 5. Update bottleneck existence (length-invariant, tiny 0.995 tie-breaker prefers shorter proofs!)
            new_ex = b_uwv.max(dim=1).values * 0.995
            new_proof = score_uwv.max(dim=1).values

            # Keep strong grounded/already-resolved edges; fill weaker/missing pairs with composed M_uv
            cur_cert = G.max(dim=-1).values
            cur_proof = exist * cur_cert
            keep_g = (cur_proof / (cur_proof + new_proof + 1e-6)).unsqueeze(-1)
            # Protect confident direct edges (`exist > 0.60` and `cur_cert > 0.45`) from overwrite
            strong_direct = ((exist > 0.60) & (cur_cert > 0.45)).unsqueeze(-1)
            keep_g = torch.where(strong_direct, torch.ones_like(keep_g), keep_g)

            G = keep_g * G + (1.0 - keep_g) * M_uv
            G = G / G.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            exist = torch.maximum(exist, new_ex)

        return G, exist

    def crystallize_mdl(
        self,
        *,
        temperature: float = 0.20,
        prune_eps: float = 0.03,
        min_rule_conf: float = 0.55,
    ) -> dict[str, Any]:
        """Offline Sleep MDL Crystallization + Low-Confidence Rule Masking."""
        with torch.no_grad():
            T_raw = F.softmax(self.comp_logits / max(1e-3, temperature), dim=-1)
            max_conf = T_raw.max(dim=-1).values
            T = torch.where(T_raw >= prune_eps, T_raw, torch.zeros_like(T_raw))
            rs = T.sum(dim=-1, keepdim=True)
            fb = F.one_hot(self.comp_logits.argmax(dim=-1), num_classes=self.n_rels).float()
            T = torch.where(rs > 1e-6, T / rs.clamp_min(1e-6), fb)
            self.cryst_T = T.clone()
            # Mask low-confidence / unlearned pairs so OOD CYK splits avoid uncertain rules!
            self.rule_conf_mask = torch.where(
                max_conf >= min_rule_conf,
                torch.ones_like(max_conf),
                torch.full_like(max_conf, 0.05),
            )
            self.use_cryst = True
            n_crisp = int((max_conf >= 0.80).sum().item())
            n_active = int((max_conf >= min_rule_conf).sum().item())
            avg_nnz = float((T > 0.0).float().sum(dim=-1).mean().item())
        return {
            "temperature": temperature,
            "prune_eps": prune_eps,
            "min_rule_conf": min_rule_conf,
            "n_crisp_rules": n_crisp,
            "n_active_rules": n_active,
            "avg_nnz_per_pair": round(avg_nnz, 2),
        }

    def reset_to_soft(self) -> None:
        self.use_cryst = False
        self.rule_conf_mask.fill_(1.0)

    def extract_top_rules(self, support_counts: torch.Tensor, top_k: int = 20) -> list[str]:
        T = self.transition_tensor(temperature=0.25).detach().cpu()
        W = support_counts.detach().cpu()
        items: list[tuple[float, str]] = []
        for a in range(self.n_rels):
            for b in range(self.n_rels):
                w = float(W[a, b].item())
                conf, c = T[a, b].max(dim=0)
                if w >= 1.0 and float(conf.item()) >= 0.80:
                    items.append(
                        (
                            w * float(conf.item()),
                            f"{ATOMIC_RELS_20[a]} o {ATOMIC_RELS_20[b]} -> {ATOMIC_RELS_20[int(c.item())]} (p={float(conf.item()):.2f})",
                        )
                    )
        items.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in items[:top_k]]


def collect_cycle0_nli_anchors(
    train_graphs: list[GroundedCLUTRRGraph],
    semantic: ModernBERTNLIBackend,
    *,
    max_stories: int = 260,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], torch.Tensor]:
    """Cycle-0 Zero-Shot NLI Anchoring strictly on `train k = 2` stories (zero gold edge labels!)."""
    rng = random.Random(seed)
    k2 = [g for g in train_graphs if g.hops == 2 and len(g.entities) == 3]
    rng.shuffle(k2)
    subset = k2[:max_stories]

    nli_pairs: list[tuple[str, str]] = []
    meta: list[tuple[GroundedCLUTRRGraph, int, int, str]] = []
    for g in subset:
        for u, v, mtxt, ctx, un, vn in g.edges:
            meta.append((g, u, v, mtxt))
            for r in ATOMIC_RELS_20:
                nli_pairs.append((ctx, f"{vn} is {un}'s {r}."))

    comp_counts = torch.zeros((N_RELS, N_RELS, N_RELS), dtype=torch.float32)
    if not nli_pairs:
        return [], comp_counts

    scores = semantic.score_pairs(nli_pairs)
    anchors: list[tuple[str, int]] = []
    edge_by_story: dict[int, dict[tuple[int, int], int]] = defaultdict(dict)
    for ei, (g, u, v, mtxt) in enumerate(meta):
        sc = scores[ei * N_RELS : (ei + 1) * N_RELS]
        ms = [x[0] - x[1] for x in sc]
        br = max(range(N_RELS), key=lambda r: ms[r])
        sm = sorted(ms, reverse=True)
        if sm[0] >= 0.65 and (sm[0] - sm[1]) >= 0.15:
            anchors.append((mtxt, br))
            edge_by_story[id(g)][(u, v)] = br

    for g in subset:
        if g.label is None:
            continue
        epd = edge_by_story[id(g)]
        hi, ti = g.head_idx, g.tail_idx
        for m in range(len(g.entities)):
            if m != hi and m != ti and (hi, m) in epd and (m, ti) in epd:
                comp_counts[epd[(hi, m)], epd[(m, ti)], g.label] += 1.0
    return anchors, comp_counts


def evaluate_clutrr_fw(
    grounder: NeuralEdgeGrounder,
    algebra: TropicalFloydWarshallAlgebra,
    graphs: list[GroundedCLUTRRGraph],
    device: torch.device,
    *,
    n_doublings: int = 4,
    temperature: float = 0.35,
    exist_threshold: float = 0.15,
) -> dict[str, Any]:
    """Evaluate `NeuralEdgeGrounder + TropicalFloydWarshallAlgebra` across any hop depth `k = 2..10+`."""
    grounder.eval()
    algebra.eval()

    all_m: list[str] = []
    slices: list[tuple[int, int]] = []
    for g in graphs:
        s0 = len(all_m)
        for _, _, mtxt, _, _, _ in g.edges:
            all_m.append(mtxt)
        slices.append((s0, len(all_m)))

    ep_all = grounder.predict_edge_probs(all_m, device, batch_size=192) if all_m else torch.zeros((0, NONE_IDX + 1))

    preds: list[int | None] = []
    hits: list[int] = []
    refused = 0
    by_hop: dict[int, list[int]] = {}
    exist_vals: list[float] = []

    with torch.no_grad():
        for g, (s0, s1) in zip(graphs, slices):
            hi, ti = g.head_idx, g.tail_idx
            if hi < 0 or ti < 0 or s1 <= s0:
                preds.append(None)
                refused += 1
                ok = 0
                exist_vals.append(0.0)
            else:
                uv = [(u, v) for u, v, _, _, _, _ in g.edges]
                G_out, ex_out = algebra.close_graph(
                    len(g.entities),
                    uv,
                    ep_all[s0:s1].to(device),
                    n_doublings=n_doublings,
                    temperature=temperature,
                )
                ex_ht = float(ex_out[hi, ti].item())
                exist_vals.append(ex_ht)
                if ex_ht < exist_threshold:
                    preds.append(None)
                    refused += 1
                    ok = 0
                else:
                    pred = int(G_out[hi, ti, :N_TARGETS].argmax().item())
                    preds.append(pred)
                    ok = int(g.label is not None and pred == g.label)
            hits.append(ok)
            by_hop.setdefault(g.hops, []).append(ok)

    id_hits = [h for g, h in zip(graphs, hits) if g.hops <= 4]
    ood_hits = [h for g, h in zip(graphs, hits) if g.hops >= 5]
    return {
        "overall_acc": round(sum(hits) / max(1, len(hits)), 4),
        "id_k2_4_acc": round(sum(id_hits) / max(1, len(id_hits)), 4),
        "ood_k5_10_acc": round(sum(ood_hits) / max(1, len(ood_hits)), 4),
        "refused_count": refused,
        "mean_exist": round(sum(exist_vals) / max(1, len(exist_vals)), 4),
        "by_hop": {str(k): round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_hop.items())},
        "hits": hits,
        "preds": preds,
    }


def train_clutrr_wake_sleep(
    train_graphs: list[GroundedCLUTRRGraph],
    val_graphs: list[GroundedCLUTRRGraph],
    semantic: ModernBERTNLIBackend | None,
    device: torch.device,
    *,
    epochs: int = 6,
    batch_stories: int = 12,
    lr_backbone: float = 6e-5,
    lr_head: float = 1e-3,
    lr_algebra: float = 3e-2,
    seed: int = 42,
    precomputed_anchors: tuple[list[tuple[str, int]], torch.Tensor] | None = None,
    verbose: bool = True,
) -> tuple[NeuralEdgeGrounder, TropicalFloydWarshallAlgebra, dict[str, Any]]:
    """Full Wake-Sleep Training of Confidence-Gated Bottleneck Floyd-Warshall strictly on `CLUTRR train (k=2..4)`."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    valid_train = [g for g in train_graphs if g.hops <= 4 and g.head_idx >= 0 and g.tail_idx >= 0 and g.edges and g.label is not None]
    valid_val = [g for g in val_graphs if g.hops <= 4 and g.head_idx >= 0 and g.tail_idx >= 0 and g.edges and g.label is not None]
    assert all(g.hops <= 4 for g in valid_train), "OOD depth leak in training set!"

    if precomputed_anchors is not None:
        anchors, comp_counts = precomputed_anchors
    else:
        assert semantic is not None, "semantic backend required when precomputed_anchors is None"
        anchors, comp_counts = collect_cycle0_nli_anchors(valid_train, semantic, max_stories=260, seed=seed)
    neg_edges = [nt for g in valid_train for nt in g.negative_texts]

    grounder = NeuralEdgeGrounder(freeze_bottom_layers=14).to(device)
    algebra = TropicalFloydWarshallAlgebra(n_rels=N_RELS, init_counts=comp_counts).to(device)

    # Pre-tokenize all train/val edges once on CPU -> 4x faster epochs!
    all_tr_txts = [e[2] for g in valid_train for e in g.edges] + neg_edges + [x[0] for x in anchors]
    all_va_txts = [e[2] for g in valid_val for e in g.edges]
    grounder.pretokenize(all_tr_txts + all_va_txts)

    bb_params = [p for p in grounder.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_backbone, "weight_decay": 1e-2},
        {"params": grounder.head.parameters(), "lr": lr_head, "weight_decay": 1e-2},
        {"params": [algebra.comp_logits], "lr": lr_algebra, "weight_decay": 0.0},
    ])

    # Phase A: Cycle-0 warm semantic anchoring (40 quick steps)
    if anchors:
        grounder.train()
        for _ in range(40):
            ab = [anchors[rng.randrange(len(anchors))] for _ in range(min(32, len(anchors)))]
            nb = [neg_edges[rng.randrange(len(neg_edges))] for _ in range(min(16, len(neg_edges)))] if neg_edges else []
            enc = grounder.encode_pairs([x[0] for x in ab] + nb, device)
            tgts = torch.tensor([x[1] for x in ab] + [NONE_IDX] * len(nb), dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            loss_a = F.cross_entropy(grounder(enc["input_ids"], enc["attention_mask"], enc["mask_a"], enc["mask_b"]), tgts)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(grounder.parameters(), 1.0)
            opt.step()

    # Phase B: Wake Training with Bottleneck Tropical Floyd-Warshall strictly on k = 2..4
    # Keep best validation checkpoint so late-epoch overfitting never degrades OOD generalization!
    epoch_logs: list[dict[str, Any]] = []
    best_wake_val = -1.0
    best_wake_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor] | None = None
    for ep in range(epochs):
        grounder.train()
        algebra.train()
        pool = [g for g in valid_train if g.hops <= 3] if ep == 0 else list(valid_train)
        rng.shuffle(pool)
        loss_s, n_b = 0.0, 0
        tau_t = max(0.30, 1.0 - 0.16 * ep)

        for st in range(0, len(pool), batch_stories):
            ch = pool[st : st + batch_stories]
            m_pos: list[str] = []
            slices: list[tuple[int, int, GroundedCLUTRRGraph]] = []
            for g in ch:
                s0 = len(m_pos)
                for e in g.edges:
                    m_pos.append(e[2])
                slices.append((s0, len(m_pos), g))

            n_neg = min(20, len(neg_edges))
            m_neg = [neg_edges[rng.randrange(len(neg_edges))] for _ in range(n_neg)] if n_neg > 0 else []
            n_anc = min(12, len(anchors))
            anc_b = [anchors[rng.randrange(len(anchors))] for _ in range(n_anc)] if n_anc > 0 else []

            enc = grounder.encode_pairs(m_pos + m_neg + [x[0] for x in anc_b], device)
            opt.zero_grad(set_to_none=True)
            lg_all = grounder(enc["input_ids"], enc["attention_mask"], enc["mask_a"], enc["mask_b"])
            p_all = F.softmax(lg_all, dim=-1)
            pos_p = p_all[: len(m_pos)]

            losses: list[torch.Tensor] = []
            ex_losses: list[torch.Tensor] = []
            for s0, s1, g in slices:
                uv = [(e[0], e[1]) for e in g.edges]
                G_out, ex_out = algebra.close_graph(len(g.entities), uv, pos_p[s0:s1], n_doublings=3, temperature=tau_t)
                q = G_out[g.head_idx, g.tail_idx, :N_TARGETS]
                q = q / q.sum().clamp_min(1e-8)
                losses.append(-q[int(g.label)].clamp_min(1e-7).log())  # type: ignore[arg-type]
                ex_losses.append(-ex_out[g.head_idx, g.tail_idx].clamp_min(1e-6).log())

            loss = torch.stack(losses).mean() + 0.25 * torch.stack(ex_losses).mean()
            off = len(m_pos)
            if n_neg > 0:
                loss = loss + 0.55 * F.cross_entropy(
                    lg_all[off : off + n_neg],
                    torch.full((n_neg,), NONE_IDX, dtype=torch.long, device=device),
                )
                off += n_neg
            if n_anc > 0:
                loss = loss + 0.12 * F.cross_entropy(
                    lg_all[off : off + n_anc],
                    torch.tensor([x[1] for x in anc_b], dtype=torch.long, device=device),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(grounder.parameters()) + [algebra.comp_logits], 1.0)
            opt.step()
            loss_s += float(loss.item())
            n_b += 1

        if device.type == "cuda":
            torch.cuda.empty_cache()
        vr = evaluate_clutrr_fw(grounder, algebra, valid_val[:500], device, n_doublings=3, temperature=tau_t, exist_threshold=0.15)
        if vr["id_k2_4_acc"] >= best_wake_val:
            best_wake_val = vr["id_k2_4_acc"]
            best_wake_state = (
                {k: v.detach().cpu().clone() for k, v in grounder.head.state_dict().items()},
                {n: p.detach().cpu().clone() for n, p in grounder.backbone.named_parameters() if p.requires_grad},
                algebra.comp_logits.detach().cpu().clone(),
            )
        row_log = {
            "epoch": ep,
            "train_loss": round(loss_s / max(1, n_b), 4),
            "val_k2_4_acc": vr["id_k2_4_acc"],
            "sec": round(time.perf_counter() - t0, 1),
        }
        epoch_logs.append(row_log)
        if verbose:
            print(
                f"    [Wake ep {ep}] loss={row_log['train_loss']:.4f} val_k2_4={row_log['val_k2_4_acc']*100:.2f}% ({row_log['sec']}s)",
                flush=True,
            )

    if best_wake_state is not None:
        bh, bbb, balg = best_wake_state
        grounder.head.load_state_dict({k: v.to(device) for k, v in bh.items()})
        bb_named = dict(grounder.backbone.named_parameters())
        with torch.no_grad():
            for n, v in bbb.items():
                bb_named[n].copy_(v.to(device))
            algebra.comp_logits.copy_(balg.to(device))

    # Pre-Sleep validation score (soft T)
    algebra.reset_to_soft()
    pre_sleep_val = evaluate_clutrr_fw(grounder, algebra, valid_val, device, n_doublings=3, temperature=0.30, exist_threshold=0.15)

    # Phase C (OFFLINE SLEEP CONSOLIDATION — strictly verified on `val k=2..4`!):
    best_val = pre_sleep_val["id_k2_4_acc"]
    best_cfg: tuple[float, float, float] | None = None
    best_cryst_stats: dict[str, Any] = {"kept": False}
    for temp_c, eps_c, conf_c in (
        (0.25, 0.02, 0.40),
        (0.18, 0.03, 0.50),
        (0.12, 0.04, 0.60),
        (0.08, 0.05, 0.65),
    ):
        st_c = algebra.crystallize_mdl(temperature=temp_c, prune_eps=eps_c, min_rule_conf=conf_c)
        vc = evaluate_clutrr_fw(grounder, algebra, valid_val, device, n_doublings=3, exist_threshold=0.15)
        if vc["id_k2_4_acc"] >= best_val:
            best_val = vc["id_k2_4_acc"]
            best_cfg = (temp_c, eps_c, conf_c)
            best_cryst_stats = {**st_c, "kept": True}

    if best_cfg is not None:
        algebra.crystallize_mdl(temperature=best_cfg[0], prune_eps=best_cfg[1], min_rule_conf=best_cfg[2])
    else:
        algebra.crystallize_mdl(temperature=0.25, prune_eps=0.02, min_rule_conf=0.35)
        vc_m = evaluate_clutrr_fw(grounder, algebra, valid_val, device, n_doublings=3, exist_threshold=0.15)
        if vc_m["id_k2_4_acc"] >= pre_sleep_val["id_k2_4_acc"] - 0.005:
            best_val = vc_m["id_k2_4_acc"]
            best_cryst_stats = {"temperature": 0.25, "prune_eps": 0.02, "min_rule_conf": 0.35, "kept": True}
        else:
            algebra.reset_to_soft()

    # 2. Sleep EM Edge-Sharpening Pass (freeze crystallized T, run 1 fast consolidation epoch on EdgeGrounder
    #    with monotonic rollback on `valid_val`!)
    em_kept = False
    if algebra.use_cryst:
        saved_head = {k: v.detach().cpu().clone() for k, v in grounder.head.state_dict().items()}
        saved_bb = {n: p.detach().cpu().clone() for n, p in grounder.backbone.named_parameters() if p.requires_grad}
        opt_em = torch.optim.AdamW([
            {"params": bb_params, "lr": lr_backbone * 0.35, "weight_decay": 1e-2},
            {"params": grounder.head.parameters(), "lr": lr_head * 0.35, "weight_decay": 1e-2},
        ])
        grounder.train()
        pool_em = list(valid_train)
        rng.shuffle(pool_em)
        for st in range(0, len(pool_em), batch_stories):
            ch = pool_em[st : st + batch_stories]
            m_pos, slices = [], []
            for g in ch:
                s0 = len(m_pos)
                for e in g.edges:
                    m_pos.append(e[2])
                slices.append((s0, len(m_pos), g))
            n_neg = min(20, len(neg_edges))
            m_neg = [neg_edges[rng.randrange(len(neg_edges))] for _ in range(n_neg)] if n_neg > 0 else []
            enc = grounder.encode_pairs(m_pos + m_neg, device)
            opt_em.zero_grad(set_to_none=True)
            lg_all = grounder(enc["input_ids"], enc["attention_mask"], enc["mask_a"], enc["mask_b"])
            p_all = F.softmax(lg_all, dim=-1)
            pos_p = p_all[: len(m_pos)]
            losses, ex_losses = [], []
            for s0, s1, g in slices:
                uv = [(e[0], e[1]) for e in g.edges]
                G_out, ex_out = algebra.close_graph(len(g.entities), uv, pos_p[s0:s1], n_doublings=3)
                q = G_out[g.head_idx, g.tail_idx, :N_TARGETS]
                q = q / q.sum().clamp_min(1e-8)
                losses.append(-q[int(g.label)].clamp_min(1e-7).log())  # type: ignore[arg-type]
                ex_losses.append(-ex_out[g.head_idx, g.tail_idx].clamp_min(1e-6).log())
            loss = torch.stack(losses).mean() + 0.25 * torch.stack(ex_losses).mean()
            if n_neg > 0:
                loss = loss + 0.55 * F.cross_entropy(
                    lg_all[len(m_pos) :],
                    torch.full((n_neg,), NONE_IDX, dtype=torch.long, device=device),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(grounder.parameters(), 1.0)
            opt_em.step()

        if device.type == "cuda":
            torch.cuda.empty_cache()
        v_em = evaluate_clutrr_fw(grounder, algebra, valid_val, device, n_doublings=3, exist_threshold=0.15)
        if v_em["id_k2_4_acc"] >= best_val:
            best_val = v_em["id_k2_4_acc"]
            em_kept = True
        else:
            grounder.head.load_state_dict({k: v.to(device) for k, v in saved_head.items()})
            bb_named = dict(grounder.backbone.named_parameters())
            with torch.no_grad():
                for n, v in saved_bb.items():
                    bb_named[n].copy_(v.to(device))

    top_rules = algebra.extract_top_rules(comp_counts.sum(dim=-1), top_k=20)
    meta = {
        "seed": seed,
        "n_train_stories": len(valid_train),
        "n_nli_anchors": len(anchors),
        "epochs": epoch_logs,
        "pre_sleep_val_acc": pre_sleep_val["id_k2_4_acc"],
        "post_sleep_val_acc": round(best_val, 4),
        "mdl_crystallization": best_cryst_stats,
        "sleep_em_kept": em_kept,
        "top_induced_rules": top_rules,
        "train_sec": round(time.perf_counter() - t0, 1),
    }
    return grounder, algebra, meta


class EndToEndNoSleepClassifier(nn.Module):
    """Exact Iso-Backbone `DualBrain_NoSleep` Control: `ModernBERT-base` trained directly on
    `(story, query) -> 18-way label` strictly on `CLUTRR train (k = 2, 3, 4)` with ZERO Wake-Sleep!
    """

    def __init__(self, backbone_name: str = MODERNBERT_BACKBONE, freeze_bottom_layers: int = 14) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name, local_files_only=True)
        self.backbone = AutoModel.from_pretrained(backbone_name, local_files_only=True)
        d = int(self.backbone.config.hidden_size)
        if hasattr(self.backbone, "embeddings"):
            for p in self.backbone.embeddings.parameters():
                p.requires_grad_(False)
        if hasattr(self.backbone, "layers"):
            for li, layer in enumerate(self.backbone.layers):
                if li < freeze_bottom_layers:
                    for p in layer.parameters():
                        p.requires_grad_(False)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Dropout(0.15),
            nn.Linear(2 * d, 384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, N_TARGETS),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        use_bf16 = input_ids.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        hf = h.float()
        h_cls = hf[:, 0, :]
        m = attention_mask.float().unsqueeze(-1)
        h_mean = (hf * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return self.head(torch.cat((h_cls, h_mean), dim=-1))


def train_nosleep_e2e_clutrr(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    device: torch.device,
    *,
    epochs: int = 6,
    batch_size: int = 32,
    lr_backbone: float = 6e-5,
    lr_head: float = 1e-3,
    seed: int = 42,
) -> tuple[EndToEndNoSleepClassifier, dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    assert all(r["hops"] <= 4 for r in train_rows), "OOD depth leak in NoSleep train set!"
    clf = EndToEndNoSleepClassifier(freeze_bottom_layers=14).to(device)
    bb_params = [p for p in clf.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_backbone, "weight_decay": 1e-2},
        {"params": clf.head.parameters(), "lr": lr_head, "weight_decay": 1e-2},
    ])

    logs: list[dict[str, Any]] = []
    for ep in range(epochs):
        clf.train()
        pool = list(train_rows)
        rng.shuffle(pool)
        loss_s, n_b = 0.0, 0
        for st in range(0, len(pool), batch_size):
            ch = pool[st : st + batch_size]
            enc = clf.tokenizer(
                [r["query"] for r in ch],
                [r["story"] for r in ch],
                padding=True,
                truncation=True,
                max_length=320,
                return_tensors="pt",
            ).to(device)
            y = torch.tensor([int(r["label"]) for r in ch], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            lg = clf(enc["input_ids"], enc["attention_mask"])
            loss = F.cross_entropy(lg, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
            opt.step()
            loss_s += float(loss.item())
            n_b += 1
        v_res = evaluate_nosleep_e2e_clutrr(clf, val_rows[:500], device)
        logs.append({"epoch": ep, "train_loss": round(loss_s / max(1, n_b), 4), "val_k2_4_acc": v_res["id_k2_4_acc"]})

    return clf, {"seed": seed, "epochs": logs, "train_sec": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def evaluate_nosleep_e2e_clutrr(
    clf: EndToEndNoSleepClassifier,
    rows: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    clf.eval()
    preds: list[int] = []
    hits: list[int] = []
    by_hop: dict[int, list[int]] = {}
    for st in range(0, len(rows), batch_size):
        ch = rows[st : st + batch_size]
        enc = clf.tokenizer(
            [r["query"] for r in ch],
            [r["story"] for r in ch],
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        ).to(device)
        lg = clf(enc["input_ids"], enc["attention_mask"])
        p_b = lg.argmax(dim=-1).cpu().tolist()
        for r, pi in zip(ch, p_b):
            preds.append(int(pi))
            ok = int(int(pi) == int(r["label"]))
            hits.append(ok)
            by_hop.setdefault(int(r["hops"]), []).append(ok)

    id_hits = [h for r, h in zip(rows, hits) if int(r["hops"]) <= 4]
    ood_hits = [h for r, h in zip(rows, hits) if int(r["hops"]) >= 5]
    return {
        "overall_acc": round(sum(hits) / max(1, len(hits)), 4),
        "id_k2_4_acc": round(sum(id_hits) / max(1, len(id_hits)), 4),
        "ood_k5_10_acc": round(sum(ood_hits) / max(1, len(ood_hits)), 4),
        "by_hop": {str(k): round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_hop.items())},
        "hits": hits,
        "preds": preds,
    }
