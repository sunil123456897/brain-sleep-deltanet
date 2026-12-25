"""CAND-1: LaCT + Titans + ATLAS chunk-parallel neural long-term memory (O(1) state).

References: arXiv:2501.00663 (Titans), arXiv:2505.23735 (LaCT), arXiv:2505.23884 (ATLAS).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    CrossAttnBlock,
    D_MODEL,
    LocalContextStem,
    N_HEADS,
    PAD_ID,
    QUERY_LEN,
    RMSNorm,
    SharedTokenEmbedder,
    TiedEntityHead,
    TransformerBlock,
)


class _ATLASFeatureMap(nn.Module):
    """Degree-2 multiplicative residual key feature map for conjunctive (s, r) binding."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj_u = nn.Linear(d_model, d_model, bias=False)
        self.proj_a = nn.Linear(d_model, d_model, bias=False)
        self.proj_b = nn.Linear(d_model, d_model, bias=False)
        self.poly_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            u = F.normalize(self.proj_u(xf).float(), dim=-1, eps=1e-6)
            a = F.normalize(self.proj_a(xf).float(), dim=-1, eps=1e-6)
            b = F.normalize(self.proj_b(xf).float(), dim=-1, eps=1e-6)
            quad = F.normalize(a * b, dim=-1, eps=1e-6)
            scale = self.poly_scale.float().clamp(-2.0, 2.0)
            return F.normalize(u + scale * quad, dim=-1, eps=1e-6)


class _MACQueryEncoder(nn.Module):
    """Concatenates all 5 contextual query slots to keep [tag, subj, r1, r2, r3] sharp."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.block = TransformerBlock(d_model, n_heads, mlp_ratio=2.0, max_seq_len=16)
        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(QUERY_LEN * d_model, d_model, bias=False)

    def forward(
        self, embedder: SharedTokenEmbedder, query_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_q, q_len = query_tokens.shape
        q_emb = embedder(query_tokens.reshape(bsz * n_q, q_len))
        q_mask = query_tokens.reshape(bsz * n_q, q_len) != PAD_ID
        h = self.norm(self.block(q_emb, use_rope=True, attn_mask=q_mask[:, None, None, :]))
        h = h * q_mask.to(dtype=h.dtype).unsqueeze(-1)
        q_state = self.q_proj(h.view(bsz, n_q, q_len * h.shape[-1]))
        return q_state, h.view(bsz, n_q, q_len, -1), q_mask.view(bsz, n_q, q_len)


class _MACDecoderLayer(nn.Module):
    """Memory-as-Context layer: per-hop slot attention + Neural LTM read + last day context."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_slot_q = RMSNorm(d_model)
        self.slot_q_proj = nn.Linear(d_model, d_model, bias=False)
        self.slot_kv_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.slot_out_proj = nn.Linear(d_model, d_model, bias=False)

        self.mem_q_norm = RMSNorm(d_model)
        self.mem_q_proj = nn.Linear(d_model, d_model, bias=False)
        self.mem_out_proj = nn.Linear(d_model, d_model, bias=False)
        self.mem_gate = nn.Linear(d_model * 2, d_model, bias=True)
        nn.init.zeros_(self.mem_gate.bias)

        self.cross_blk = CrossAttnBlock(d_model, n_heads, mlp_ratio=mlp_ratio)

    def _attend_slots(
        self, q: torch.Tensor, q_slots: torch.Tensor, q_mask: torch.Tensor
    ) -> torch.Tensor:
        d = q_slots.shape[-1]
        qt = self.slot_q_proj(self.norm_slot_q(q)).unsqueeze(2)
        k, v = self.slot_kv_proj(q_slots).chunk(2, dim=-1)
        scores = (qt * k).sum(dim=-1) * (d ** -0.5)
        scores = scores.masked_fill(~q_mask, -1e4)
        attn = F.softmax(scores, dim=-1).unsqueeze(-1)
        return q + self.slot_out_proj((attn * v).sum(dim=2))

    def forward(
        self,
        q: torch.Tensor,
        q_slots: torch.Tensor,
        q_mask: torch.Tensor,
        day_ctx: torch.Tensor,
        atlas_map: _ATLASFeatureMap,
        w1: torch.Tensor,
        w2: torch.Tensor,
        h_scale: float,
    ) -> torch.Tensor:
        q = self._attend_slots(q, q_slots, q_mask)
        q_key = atlas_map(self.mem_q_proj(self.mem_q_norm(q)))
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            z1 = torch.bmm(q_key.float(), w1.float())
            h1 = torch.tanh(z1) * h_scale
            m_ret = torch.bmm(h1, w2.float())
        m_out = self.mem_out_proj(m_ret.to(dtype=q.dtype))
        gate = torch.sigmoid(self.mem_gate(torch.cat([q, m_out], dim=-1)))
        q = q + gate * m_out
        return self.cross_blk(q, day_ctx, self_rope=False)


class Cand1LaCTTitans(BaseBrainModel):
    """2-layer causal SWA encoder + FP32 2-layer tanh Neural LTM + 3-layer MAC decoder."""

    name = "cand1_lact_titans"
    uses_full_context = False
    supports_sleep_scaling = False

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_enc_layers: int = 2,
        n_dec_layers: int = 3,
        mem_hidden_mult: int = 2,
        inner_steps: int = 2,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.mem_hidden = d_model * mem_hidden_mult
        self.h_scale = 1.0 / math.sqrt(float(self.mem_hidden))
        self.inner_steps = inner_steps

        self.embedder = SharedTokenEmbedder(d_model)
        self.stem = LocalContextStem(d_model, kernel_size=4)
        self.encoder = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=mlp_ratio, max_seq_len=256) for _ in range(n_enc_layers)]
        )
        self.enc_norm = RMSNorm(d_model)

        self.key_map = _ATLASFeatureMap(d_model)
        self.val_proj = nn.Linear(d_model, d_model, bias=False)
        self.val_res_weight = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.write_gate = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.write_gate.bias)

        self.alpha_proj = nn.Linear(d_model + 1, 1, bias=True)
        self.eta_proj = nn.Linear(d_model + 1, 1, bias=True)
        self.lr_proj = nn.Linear(d_model + 1, 1, bias=True)
        nn.init.constant_(self.alpha_proj.bias, -4.0)
        nn.init.constant_(self.eta_proj.bias, -1.5)
        nn.init.constant_(self.lr_proj.bias, 0.3)

        # Seeded fixed random W1 initialization avoids dead zero-gradient symmetry with W2=0.
        gen = torch.Generator(device="cpu").manual_seed(20260501)
        w1_init = torch.randn(d_model, self.mem_hidden, generator=gen, dtype=torch.float32)
        w1_init = F.normalize(w1_init, dim=0) * math.sqrt(float(d_model))
        self.register_buffer("w1_init", w1_init)

        self.query_enc = _MACQueryEncoder(d_model, n_heads)
        self.decoder = nn.ModuleList(
            [_MACDecoderLayer(d_model, n_heads, mlp_ratio=mlp_ratio) for _ in range(n_dec_layers)]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        w1 = self.w1_init.to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        w2 = torch.zeros(batch_size, self.mem_hidden, self.d_model, device=device, dtype=torch.float32)
        s1 = torch.zeros_like(w1)
        s2 = torch.zeros_like(w2)
        return {"W1": w1, "W2": w2, "S1": s1, "S2": s2}

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        x = self.stem(self.embedder(day_tokens))
        for blk in self.encoder:
            x = blk(x, use_rope=True, is_causal=True)
        return self.enc_norm(x)

    def _clip_grad(self, g: torch.Tensor, max_norm: float = 5.0) -> torch.Tensor:
        norm = g.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return g * (max_norm / norm).clamp(max=1.0).unsqueeze(-1)

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: Any,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        # Keep day-to-day carries differentiable so query CE gradients reach Day 0.
        w1 = mem_state["W1"]
        w2 = mem_state["W2"]
        s1 = mem_state["S1"]
        s2 = mem_state["S2"]

        h_day = self._encode_day(day_tokens)
        e_next = self.embedder(day_tokens[:, 1:])
        h_prev = h_day[:, :-1]

        k_phi = self.key_map(h_prev)
        beta = torch.sigmoid(self.write_gate(h_prev).float())

        with torch.amp.autocast(device_type=day_tokens.device.type, enabled=False):
            e_f = e_next.float()
            rw = torch.sigmoid(self.val_res_weight.float())
            v_raw = (1.0 - rw) * e_f + rw * self.val_proj(e_f).float()
            v = F.normalize(v_raw, dim=-1, eps=1e-6)

            w1_cur = w1.float()
            w2_cur = w2.float()
            s1_cur = s1.float()
            s2_cur = s2.float()

            z1_0 = torch.bmm(k_phi, w1_cur)
            h1_0 = torch.tanh(z1_0) * self.h_scale
            err_0 = (torch.bmm(h1_0, w2_cur) - v) * beta
            surprise = err_0.norm(dim=-1).mean(dim=-1, keepdim=True)
            day_summary = h_prev.float().mean(dim=1)
            gate_in = torch.cat([day_summary, surprise], dim=-1)

            alpha = torch.sigmoid(self.alpha_proj(gate_in).float()).clamp(1e-4, 0.5).unsqueeze(-1)
            eta = torch.sigmoid(self.eta_proj(gate_in).float()).clamp(0.0, 0.9).unsqueeze(-1)
            lr_step = (F.softplus(self.lr_proj(gate_in).float()).clamp(1e-3, 2.0) / float(self.inner_steps)).unsqueeze(-1)
            w1_anchor = self.w1_init.to(device=w1_cur.device, dtype=torch.float32).unsqueeze(0)
            w1_cur = w1_anchor + (1.0 - alpha) * (w1_cur - w1_anchor)
            w2_cur = (1.0 - alpha) * w2_cur

            w1_max = 4.0 * math.sqrt(float(self.d_model * self.mem_hidden))
            w2_max = 4.0 * math.sqrt(float(self.d_model))

            # Vectorized chunk-parallel analytic forward+backward of 0.5 * sum_t beta_t ||M(k_t) - v_t||^2.
            for _ in range(self.inner_steps):
                z1 = torch.bmm(k_phi, w1_cur)
                th = torch.tanh(z1)
                h1 = th * self.h_scale
                y_hat = torch.bmm(h1, w2_cur)
                err = (y_hat - v) * beta

                g2 = self._clip_grad(torch.bmm(h1.transpose(1, 2), err))
                dh = torch.bmm(err, w2_cur.transpose(1, 2))
                dz = dh * (1.0 - th.pow(2)) * self.h_scale
                g1 = self._clip_grad(torch.bmm(k_phi.transpose(1, 2), dz))

                s1_cur = eta * s1_cur - lr_step * g1
                s2_cur = eta * s2_cur - lr_step * g2
                w1_cur = w1_cur + s1_cur
                w2_cur = w2_cur + s2_cur

                w1_norm = w1_cur.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
                w1_cur = w1_cur * (w1_max / w1_norm).clamp(max=1.0).unsqueeze(-1)
                w2_norm = w2_cur.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
                w2_cur = w2_cur * (w2_max / w2_norm).clamp(max=1.0).unsqueeze(-1)

        return {"W1": w1_cur, "W2": w2_cur, "S1": s1_cur, "S2": s2_cur}, {}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        day_ctx = self._encode_day(last_day_tokens)
        q_state, q_slots, q_mask = self.query_enc(self.embedder, query_tokens)
        w1 = mem_state["W1"]
        w2 = mem_state["W2"]
        for blk in self.decoder:
            q_state = blk(q_state, q_slots, q_mask, day_ctx, self.key_map, w1, w2, self.h_scale)
        return self.head(self.out_norm(q_state))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return Cand1LaCTTitans(d_model=d_model)
