"""Candidate 5: Google Sleep + HiCL + Error-Filtered Dreaming.

Refs: arXiv:2606.03979 + HiCL + harishkotra error-filtered dreaming replication.
Architecture (strictly O(1) mem_state in D, FP32 internal weights/buffers):
  - Hippocampus: bounded K_hip=24 buffer of highest-surprise neurally extracted (k, v) pairs.
  - Neocortex: E=8 low-rank associative experts (U: [B, E, d, r], V: [B, E, r, d], r=16)
    with per-expert usage counters routed by a Dentate Gyrus (DG) sparse top-2 pattern
    separation router (d -> 4d sparse top-k ReLU -> E top-2 gates, zero task-ID input).
  - Two-Stage Sleep (sleep_steps = N):
      * N=0 (wake-only): stores high-surprise pairs into Hippocampus only.
      * N>=1: N alternating cycles of:
          (a) SWS Knowledge Seeding: vectorized analytic rank-r updates with usage-protected
              adaptive step size lr_e = lr_base / (1 + lam * usage_e).
          (b) REM Error-Filtered Dreaming: cross-memory stitched probes (k -> mid_hat -> v2_hat),
              keeping ONLY top-50% highest-error recombinations for Neocortex consolidation.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    D_MODEL,
    L_DAY,
    LocalContextStem,
    MultiHeadCrossAttention,
    MultiHeadSelfAttention,
    N_HEADS,
    RMSNorm,
    SharedTokenEmbedder,
    SwiGLU,
    TiedEntityHead,
    TransformerBlock,
)


def _fp32_ctx(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device.type, enabled=False)
    return nullcontext()


@dataclass
class HiCLMemState:
    hip_k: torch.Tensor     # [B, K_hip, d] FP32
    hip_v: torch.Tensor     # [B, K_hip, d] FP32
    hip_surp: torch.Tensor  # [B, K_hip] FP32
    hip_mask: torch.Tensor  # [B, K_hip] FP32 (0=empty, 1=occupied)
    neo_u: torch.Tensor     # [B, E, d, r] FP32
    neo_v: torch.Tensor     # [B, E, r, d] FP32
    usage: torch.Tensor     # [B, E] FP32


class DentateGyrusRouter(nn.Module):
    """Sparse pattern-separation router: d -> 4d top-k ReLU -> E top-2 gates."""

    def __init__(self, d_model: int = D_MODEL, n_experts: int = 8, expansion: int = 4, sparse_k: int = 64) -> None:
        super().__init__()
        hidden = d_model * expansion
        self.n_experts = n_experts
        self.sparse_k = min(sparse_k, hidden)
        self.expand = nn.Linear(d_model, hidden)
        self.gate = nn.Linear(hidden, n_experts)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [..., d] -> weights: [..., E] (top-2 nonzero), aux_loss scalar
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])
        h = F.relu(self.expand(x_flat))

        # Sparse DG pattern separation: retain only top-k granule neurons.
        topk_vals, topk_idx = torch.topk(h, k=self.sparse_k, dim=-1)
        h_sparse = torch.zeros_like(h).scatter(-1, topk_idx, topk_vals)

        logits = self.gate(h_sparse).float()
        probs = F.softmax(logits, dim=-1)

        top2_vals, top2_idx = torch.topk(logits, k=2, dim=-1)
        top2_w = F.softmax(top2_vals, dim=-1)
        weights = torch.zeros_like(probs).scatter(-1, top2_idx, top2_w)

        # Standard load-balancing loss keeps all 8 experts utilized without task IDs.
        mean_prob = probs.mean(dim=0)
        mean_freq = (weights > 0).float().mean(dim=0)
        aux_loss = self.n_experts * (mean_prob * mean_freq).sum()
        return weights.view(*orig_shape, self.n_experts), aux_loss


class SlotExtractorBlock(nn.Module):
    """Neural cross-attention extractor mapping day_tokens to candidate (k, v) pairs."""

    def __init__(self, dim: int = D_MODEL, n_heads: int = N_HEADS, mlp_ratio: float = 2.5) -> None:
        super().__init__()
        self.norm_s = RMSNorm(dim)
        self.self_attn = MultiHeadSelfAttention(dim, n_heads)
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, n_heads)
        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_ratio=mlp_ratio)

    def forward(self, slots: torch.Tensor, day_ctx: torch.Tensor) -> torch.Tensor:
        slots = slots + self.self_attn(self.norm_s(slots), use_rope=False)
        slots = slots + self.cross_attn(self.norm_q(slots), self.norm_kv(day_ctx))
        slots = slots + self.ffn(self.norm_f(slots))
        return slots


class HiCLQueryBlock(nn.Module):
    """Query decoder block reading Hippocampus + DG-routed Neocortex + last_day_tokens."""

    def __init__(self, dim: int = D_MODEL, n_heads: int = N_HEADS, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.norm_q = RMSNorm(dim)
        self.self_attn = MultiHeadSelfAttention(dim, n_heads)

        self.norm_r = RMSNorm(dim)

        # Hippocampus surprise-biased associative cross-attention.
        self.hip_q = nn.Linear(dim, dim, bias=False)
        self.hip_k = nn.Linear(dim, dim, bias=False)
        self.hip_v = nn.Linear(dim, dim, bias=False)
        self.hip_out = nn.Linear(dim, dim, bias=False)
        self.hip_surp_bias = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.hip_scale = nn.Parameter(torch.tensor(dim ** -0.5, dtype=torch.float32))

        # DG-routed Neocortex query projection & fusion.
        self.neo_q = nn.Linear(dim, dim, bias=False)
        self.neo_out = nn.Linear(dim, dim, bias=False)
        self.neo_gate = nn.Parameter(torch.zeros(dim))

        # Last-day window cross-attention.
        self.norm_c = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, n_heads)
        self.last_day_gate = nn.Parameter(torch.ones(dim))

        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_ratio=mlp_ratio)

    def forward(
        self,
        q: torch.Tensor,
        rel_proj_hint: torch.Tensor,
        mem_state: HiCLMemState,
        read_neocortex_fn,
        last_day_ctx: torch.Tensor,
        last_day_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_q, _ = q.shape
        orig_dtype = q.dtype

        q = q + self.self_attn(self.norm_q(q), use_rope=False)
        qr = self.norm_r(q + rel_proj_hint)

        with _fp32_ctx(q.device):
            qr_f = qr.float()
            hk = mem_state.hip_k.float()
            hv = mem_state.hip_v.float()
            hm = mem_state.hip_mask.float()
            hs = mem_state.hip_surp.float()

            hq = self.hip_q(qr_f).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
            h_k = self.hip_k(hk).view(bsz, -1, self.n_heads, self.head_dim).transpose(1, 2)
            h_v = self.hip_v(hv).view(bsz, -1, self.n_heads, self.head_dim).transpose(1, 2)
            logits = (hq @ h_k.transpose(-2, -1)) * (self.hip_scale.float().clamp(0.05, 4.0) * (self.head_dim ** 0.5))
            mask_bias = torch.log(hm.clamp_min(1e-4)) + self.hip_surp_bias.float() * torch.log1p(hs.clamp_min(0.0))
            logits = logits + mask_bias.view(bsz, 1, 1, -1)
            attn = F.softmax(logits, dim=-1)
            h_read = (attn @ h_v).transpose(1, 2).contiguous().view(bsz, n_q, self.dim)
            h_read = self.hip_out(h_read).to(dtype=orig_dtype)

            nq = F.normalize(self.neo_q(qr_f), dim=-1)
            neo_read, aux_q = read_neocortex_fn(nq, mem_state.neo_u.float(), mem_state.neo_v.float())
            neo_read = self.neo_out(neo_read).to(dtype=orig_dtype)

        q = q + h_read + torch.tanh(self.neo_gate.to(dtype=orig_dtype) + 0.5) * neo_read

        ca = self.cross_attn(self.norm_c(q), self.norm_kv(last_day_ctx))
        if last_day_mask is not None:
            ca = ca * last_day_mask.to(dtype=ca.dtype)
        q = q + torch.tanh(self.last_day_gate.to(dtype=orig_dtype)) * ca
        q = q + self.ffn(self.norm_f(q))
        return q, aux_q


class GoogleSleepHiCLModel(BaseBrainModel):
    """HiCL hippocampal buffer + DG-routed low-rank Neocortex + SWS/REM sleep."""

    name = "cand5_google_sleep_hicl"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        k_hip: int = 24,
        n_extract: int = 16,
        n_experts: int = 8,
        rank: int = 16,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.k_hip = k_hip
        self.n_extract = n_extract
        self.n_experts = n_experts
        self.rank = rank
        self.last_day_drop_p = 0.0

        self.embedder = SharedTokenEmbedder(d_model)
        self.local_stem = LocalContextStem(d_model, kernel_size=4)
        self.encoder = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=3.5, max_seq_len=L_DAY) for _ in range(2)]
        )
        self.enc_norm = RMSNorm(d_model)

        # Neural hippocampal pair extractor (zero hardcoded token parsing).
        self.extract_q = nn.Parameter(torch.randn(1, n_extract, d_model) * 0.05)
        self.extract_block = SlotExtractorBlock(d_model, n_heads, mlp_ratio=2.5)
        self.cand_k = nn.Linear(d_model, d_model, bias=False)
        self.cand_v = nn.Linear(d_model, d_model, bias=False)
        self.cand_conf = nn.Linear(d_model, 1)

        # Dentate Gyrus sparse pattern-separation router (shared across sleep & wake reads).
        self.dg_router = DentateGyrusRouter(d_model, n_experts=n_experts, expansion=4, sparse_k=64)

        # Small fixed symmetry-breaking Neocortex low-rank template (avoids zero-grad dead meta-init).
        gen = torch.Generator(device="cpu").manual_seed(20260405)
        u_init = torch.randn(1, n_experts, d_model, rank, generator=gen) * 0.05
        v_init = torch.randn(1, n_experts, rank, d_model, generator=gen) * 0.02
        self.register_buffer("neo_u_init", u_init)
        self.register_buffer("neo_v_init", v_init)

        # SWS usage-protected plasticity parameters.
        self.sws_lr_raw = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.sws_lam_raw = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        self.hip_decay_raw = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

        # REM error-filtered cross-memory dreaming modules.
        self.rem_bridge = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.stitch_q = nn.Linear(d_model, d_model, bias=False)
        self.stitch_k = nn.Linear(d_model, d_model, bias=False)
        self.stitch_scale = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        self.rem_key_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.rem_gate = nn.Linear(1, 1)
        self.rem_lr_raw = nn.Parameter(torch.tensor(-1.2, dtype=torch.float32))

        # Query encoder & 3-layer decoder (concat 5 slots + shared rel_proj for zero-shot OOD 3-hop).
        self.q_proj = nn.Linear(5 * d_model, d_model, bias=False)
        self.rel_proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.q_proj.weight[:, 4 * d_model :].zero_()
        self.decoder = nn.ModuleList(
            [HiCLQueryBlock(d_model, n_heads, mlp_ratio=3.0) for _ in range(3)]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = TiedEntityHead(self.embedder)

        with torch.no_grad():
            self.cand_conf.bias.fill_(0.5)
            self.rem_gate.bias.fill_(0.0)

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        x = self.local_stem(self.embedder(day_tokens))
        for blk in self.encoder:
            x = blk(x, use_rope=True)
        return self.enc_norm(x)

    def init_memory(self, batch_size: int, device: torch.device) -> HiCLMemState:
        return HiCLMemState(
            hip_k=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            hip_v=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            hip_surp=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            hip_mask=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            neo_u=self.neo_u_init.to(device=device, dtype=torch.float32).expand(batch_size, -1, -1, -1).contiguous(),
            neo_v=self.neo_v_init.to(device=device, dtype=torch.float32).expand(batch_size, -1, -1, -1).contiguous(),
            usage=torch.zeros(batch_size, self.n_experts, device=device, dtype=torch.float32),
        )

    def _neocortex_read(
        self,
        keys_n: torch.Tensor,
        neo_u: torch.Tensor,
        neo_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # keys_n: [B, M, d], neo_u: [B, E, d, r], neo_v: [B, E, r, d]
        g_w, aux = self.dg_router(keys_n)  # [B, M, E]
        h_e = torch.einsum("bmd,bedr->bemr", keys_n, neo_u)
        pred_e = torch.einsum("bemr,berd->bemd", h_e, neo_v)
        out = torch.einsum("bme,bemd->bmd", g_w, pred_e)
        return out, aux

    def _neocortex_update(
        self,
        keys_n: torch.Tensor,
        vals: torch.Tensor,
        item_w: torch.Tensor,
        neo_u: torch.Tensor,
        neo_v: torch.Tensor,
        usage: torch.Tensor,
        lr_base: torch.Tensor,
        lam: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Vectorized analytic rank-r gradient step across all E experts with usage protection.
        g_w, aux = self.dg_router(keys_n)  # [B, M, E]
        h_e = torch.einsum("bmd,bedr->bemr", keys_n, neo_u)
        pred_e = torch.einsum("bemr,berd->bemd", h_e, neo_v)
        pred = torch.einsum("bme,bemd->bmd", g_w, pred_e)

        err = (pred - vals) * item_w.unsqueeze(-1)  # [B, M, d]
        eff_g = g_w * item_w.unsqueeze(-1)          # [B, M, E]
        err_e = eff_g.permute(0, 2, 1).unsqueeze(-1) * err.unsqueeze(1)  # [B, E, M, d]
        denom_e = eff_g.sum(dim=1).clamp_min(1.0)   # [B, E]

        dv = torch.matmul(h_e.transpose(-2, -1), err_e) / denom_e.view(-1, self.n_experts, 1, 1)
        dh = torch.matmul(err_e, neo_v.transpose(-2, -1))
        du = torch.matmul(keys_n.unsqueeze(1).transpose(-2, -1), dh) / denom_e.view(-1, self.n_experts, 1, 1)

        # Smooth per-expert norm bounding avoids exploding rank-r steps.
        du_norm = du.flatten(2).norm(dim=-1).view(-1, self.n_experts, 1, 1)
        dv_norm = dv.flatten(2).norm(dim=-1).view(-1, self.n_experts, 1, 1)
        du = du * (1.0 / (1.0 + du_norm))
        dv = dv * (1.0 / (1.0 + dv_norm))

        # Usage-protected adaptive step size: lr_e = lr_base / (1 + lam * usage_e).
        lr_e = lr_base / (1.0 + lam * usage)  # [B, E]
        lr_view = lr_e.view(-1, self.n_experts, 1, 1)
        neo_u = neo_u - lr_view * du
        neo_v = neo_v - lr_view * dv
        usage = (usage + eff_g.sum(dim=1)).clamp_max(500.0)
        return neo_u, neo_v, usage, aux

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: HiCLMemState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[HiCLMemState, Dict[str, torch.Tensor]]:
        del day_idx
        h_day = self._encode_day(day_tokens)
        orig_dtype = h_day.dtype
        bsz = h_day.shape[0]

        q_ext = self.extract_q.to(dtype=orig_dtype).expand(bsz, -1, -1)
        z = self.extract_block(q_ext, h_day)
        k_cand = F.normalize(self.cand_k(z).float(), dim=-1)
        v_cand = self.cand_v(z).float()
        w_conf = torch.sigmoid(self.cand_conf(z).float()).squeeze(-1)  # [B, M]

        aux_total = day_tokens.new_zeros((), dtype=torch.float32)

        with _fp32_ctx(day_tokens.device):
            # Differentiable day-to-day carries so query CE trains Day-0 writes directly.
            hip_k = mem_state.hip_k.float()
            hip_v = mem_state.hip_v.float()
            hip_surp = mem_state.hip_surp.float()
            hip_mask = mem_state.hip_mask.float()
            neo_u = mem_state.neo_u.float()
            neo_v = mem_state.neo_v.float()
            usage = mem_state.usage.float()

            # Score candidate surprise against current Neocortex prediction.
            v_hat, aux_surp = self._neocortex_read(k_cand, neo_u, neo_v)
            aux_total = aux_total + aux_surp
            err_cand = (v_hat - v_cand).norm(dim=-1)
            surp_cand = w_conf * (0.25 + err_cand)

            # Merge old hippocampal buffer with new candidates, keeping top K_hip highest surprise.
            hip_decay = torch.sigmoid(self.hip_decay_raw.float())
            all_k = torch.cat([hip_k, k_cand], dim=1)
            all_v = torch.cat([hip_v, v_cand], dim=1)
            all_surp = torch.cat([hip_surp * hip_decay, surp_cand], dim=1)
            all_mask = torch.cat([hip_mask, w_conf], dim=1)

            top_idx = torch.topk(all_surp * all_mask + (all_mask - 1.0) * 1e-3, k=self.k_hip, dim=1).indices
            idx_d = top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            hip_k = all_k.gather(1, idx_d)
            hip_v = all_v.gather(1, idx_d)
            hip_surp = all_surp.gather(1, top_idx)
            hip_mask = all_mask.gather(1, top_idx)

            # Two-Stage Sleep (skipped completely when sleep_steps == 0 -> wake-only baseline).
            if sleep_steps > 0:
                sws_lr = F.softplus(self.sws_lr_raw.float()).clamp(0.01, 2.0)
                rem_lr = F.softplus(self.rem_lr_raw.float()).clamp(0.005, 1.5)
                lam = F.softplus(self.sws_lam_raw.float()).clamp(0.0, 2.0)
                k_dream = max(1, self.k_hip // 2)  # Keep ONLY top-50% highest-error dreams.

                for _ in range(sleep_steps):
                    # Stage A: SWS Knowledge Seeding (Hippocampus -> DG-routed Neocortex).
                    hip_kn = F.normalize(hip_k, dim=-1)
                    neo_u, neo_v, usage, aux_sws = self._neocortex_update(
                        hip_kn, hip_v, hip_mask, neo_u, neo_v, usage, sws_lr, lam
                    )
                    aux_total = aux_total + aux_sws

                    # Stage B: REM Error-Filtered Dreaming (cross-memory hop stitching).
                    mid_hat, aux_rem1 = self._neocortex_read(hip_kn, neo_u, neo_v)
                    q_dream = F.normalize(
                        self.rem_bridge(torch.cat([hip_kn, mid_hat], dim=-1)),
                        dim=-1,
                    )
                    v2_hat, aux_rem2 = self._neocortex_read(q_dream, neo_u, neo_v)

                    # Stitch mid_hat to matching hippocampal key across days (k1 -> mid -> k2 -> v2).
                    sq = F.normalize(self.stitch_q(mid_hat), dim=-1)
                    sk = F.normalize(self.stitch_k(hip_kn), dim=-1)
                    match_logits = torch.bmm(sq, sk.transpose(1, 2)) * self.stitch_scale.float().clamp(1.0, 32.0)
                    match_logits = match_logits + torch.log(hip_mask.clamp_min(1e-4)).unsqueeze(1)
                    match_w = F.softmax(match_logits, dim=-1)
                    v2_target = torch.bmm(match_w, hip_v)
                    match_conf = torch.sigmoid(match_logits.max(dim=-1).values)

                    # Keep ONLY top-50% highest-error cross-memory recombinations.
                    dream_err = (v2_hat - v2_target).norm(dim=-1) * match_conf * hip_mask
                    dream_idx = torch.topk(dream_err, k=k_dream, dim=-1).indices
                    d_idx_d = dream_idx.unsqueeze(-1).expand(-1, -1, self.d_model)

                    hk_top = hip_kn.gather(1, d_idx_d)
                    mid_top = mid_hat.gather(1, d_idx_d)
                    v2_top = v2_target.gather(1, d_idx_d)
                    err_top = dream_err.gather(1, dream_idx)

                    rem_k = F.normalize(
                        self.rem_key_proj(torch.cat([hk_top, mid_top], dim=-1)),
                        dim=-1,
                    )
                    rem_w = torch.sigmoid(self.rem_gate(err_top.unsqueeze(-1))).squeeze(-1)
                    rem_w = rem_w * hip_mask.gather(1, dream_idx)

                    neo_u, neo_v, usage, aux_rem3 = self._neocortex_update(
                        rem_k, v2_top, rem_w, neo_u, neo_v, usage, rem_lr, lam
                    )
                    aux_total = aux_total + 0.25 * (aux_rem1 + aux_rem2 + aux_rem3)

        aux = {"aux_loss": 0.01 * aux_total}
        state_out = HiCLMemState(
            hip_k=hip_k,
            hip_v=hip_v,
            hip_surp=hip_surp,
            hip_mask=hip_mask,
            neo_u=neo_u,
            neo_v=neo_v,
            usage=usage,
        )
        return state_out, aux

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: HiCLMemState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_q, _ = query_tokens.shape
        q_emb = self.embedder(query_tokens)
        q_state = self.q_proj(q_emb.reshape(bsz, n_q, -1))

        last_day_ctx = self._encode_day(last_day_tokens)
        last_day_mask = None
        if self.training and self.last_day_drop_p > 0.0:
            last_day_mask = (torch.rand(bsz, 1, 1, device=query_tokens.device) >= self.last_day_drop_p).float()

        rel_slots = self.rel_proj(q_emb[:, :, 2:5, :])
        for layer_idx, blk in enumerate(self.decoder):
            rel_hint = rel_slots[:, :, min(layer_idx, rel_slots.shape[2] - 1), :]
            q_state, _ = blk(
                q_state,
                rel_hint,
                mem_state,
                self._neocortex_read,
                last_day_ctx,
                last_day_mask=last_day_mask,
            )

        return self.head(self.out_norm(q_state))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return GoogleSleepHiCLModel(d_model=d_model)
