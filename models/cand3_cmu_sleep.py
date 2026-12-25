"""CAND-3: CMU-style sleeping fast-weight associative memory (supports sleep_steps scaling).

Reference: arXiv:2605.26099.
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


class _MultiHeadQuadraticKeyMap(nn.Module):
    """Maps d_model vectors to normalized multi-head 64-dim conjunctive keys."""

    def __init__(self, d_model: int, n_heads: int = 4, d_k: int = 64) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        total_k = n_heads * d_k
        self.proj_u = nn.Linear(d_model, total_k, bias=False)
        self.proj_a = nn.Linear(d_model, total_k, bias=False)
        self.proj_b = nn.Linear(d_model, total_k, bias=False)
        self.poly_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            u = F.normalize(self.proj_u(xf).view(bsz, seq_len, self.n_heads, self.d_k), dim=-1, eps=1e-6)
            a = F.normalize(self.proj_a(xf).view(bsz, seq_len, self.n_heads, self.d_k), dim=-1, eps=1e-6)
            b = F.normalize(self.proj_b(xf).view(bsz, seq_len, self.n_heads, self.d_k), dim=-1, eps=1e-6)
            quad = F.normalize(a * b, dim=-1, eps=1e-6)
            k = F.normalize(u + self.poly_scale.float().clamp(-2.0, 2.0) * quad, dim=-1, eps=1e-6)
            return k.transpose(1, 2)  # [B, H, L, d_k]


class _SleepRefineBlock(nn.Module):
    """Shared recurrent sleep pass: reads M_fast into buffered H_day and refines representations."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm_in = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.mem_out_proj = nn.Linear(d_model, d_model, bias=False)
        self.mem_gate = nn.Linear(d_model * 2, d_model, bias=True)
        nn.init.constant_(self.mem_gate.bias, -0.5)
        self.attn_ffn = TransformerBlock(d_model, n_heads, mlp_ratio=2.0, max_seq_len=256)
        self.delta_scale = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

    def forward(
        self,
        h_sleep: torch.Tensor,
        mem: torch.Tensor,
        key_map: _MultiHeadQuadraticKeyMap,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_sleep.shape
        h_n = self.norm_in(h_sleep)
        q_k = key_map(self.q_proj(h_n))
        with torch.amp.autocast(device_type=h_sleep.device.type, enabled=False):
            m_ret = torch.matmul(q_k, mem.float())
            m_ret = m_ret.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        m_out = self.mem_out_proj(m_ret.to(dtype=h_sleep.dtype))
        gate = torch.sigmoid(self.mem_gate(torch.cat([h_n, m_out], dim=-1)))
        h_fused = h_sleep + gate * m_out
        refined = self.attn_ffn(h_fused, use_rope=True, is_causal=False)
        step = torch.sigmoid(self.delta_scale.float()).to(dtype=h_sleep.dtype)
        return h_sleep + step * (refined - h_sleep)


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


class _CMUDecoderLayer(nn.Module):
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
        key_map: _MultiHeadQuadraticKeyMap,
        mem: torch.Tensor,
    ) -> torch.Tensor:
        q = self._attend_slots(q, q_slots, q_mask)
        bsz, n_q, _ = q.shape
        q_k = key_map(self.mem_q_proj(self.mem_q_norm(q)))
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            m_ret = torch.matmul(q_k, mem.float())
            m_ret = m_ret.transpose(1, 2).contiguous().view(bsz, n_q, -1)
        m_out = self.mem_out_proj(m_ret.to(dtype=q.dtype))
        gate = torch.sigmoid(self.mem_gate(torch.cat([q, m_out], dim=-1)))
        q = q + gate * m_out
        return self.cross_blk(q, day_ctx, self_rope=False)


class Cand3CMUSleep(BaseBrainModel):
    """2-layer local causal encoder + FP32 multi-head DeltaNet fast weights + N offline sleep passes."""

    name = "cand3_cmu_sleep"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        mem_heads: int = 4,
        mem_d_k: int = 64,
        n_enc_layers: int = 2,
        n_dec_layers: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if d_model % mem_heads != 0:
            raise ValueError(f"d_model {d_model} must be divisible by mem_heads {mem_heads}")
        self.d_model = d_model
        self.mem_heads = mem_heads
        self.mem_d_k = mem_d_k
        self.mem_d_v = d_model // mem_heads

        self.embedder = SharedTokenEmbedder(d_model)
        self.stem = LocalContextStem(d_model, kernel_size=4)
        self.encoder = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=mlp_ratio, max_seq_len=256) for _ in range(n_enc_layers)]
        )
        self.enc_norm = RMSNorm(d_model)

        self.key_map = _MultiHeadQuadraticKeyMap(d_model, n_heads=mem_heads, d_k=mem_d_k)

        self.wake_v_proj = nn.Linear(d_model, d_model, bias=False)
        self.wake_v_res = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.wake_beta = nn.Linear(d_model, mem_heads, bias=True)
        nn.init.zeros_(self.wake_beta.bias)
        self.wake_alpha = nn.Linear(d_model + 1, mem_heads, bias=True)
        nn.init.constant_(self.wake_alpha.bias, -3.8)
        self.wake_lr_raw = nn.Parameter(torch.full((mem_heads,), -0.2, dtype=torch.float32))

        self.sleep_refine = _SleepRefineBlock(d_model, n_heads)
        self.sleep_k_in = nn.Linear(d_model, d_model, bias=False)
        self.sleep_v_in = nn.Linear(d_model, d_model, bias=False)
        self.sleep_beta = nn.Linear(d_model, mem_heads, bias=True)
        nn.init.zeros_(self.sleep_beta.bias)
        self.sleep_lr_raw = nn.Parameter(torch.full((mem_heads,), -1.2, dtype=torch.float32))
        self.sleep_alpha_raw = nn.Parameter(torch.full((mem_heads,), -5.5, dtype=torch.float32))

        self.query_enc = _MACQueryEncoder(d_model, n_heads)
        self.decoder = nn.ModuleList(
            [_CMUDecoderLayer(d_model, n_heads, mlp_ratio=mlp_ratio) for _ in range(n_dec_layers)]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        mem = torch.zeros(
            batch_size, self.mem_heads, self.mem_d_k, self.mem_d_v,
            device=device, dtype=torch.float32,
        )
        return {"M": mem}

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        x = self.stem(self.embedder(day_tokens))
        for blk in self.encoder:
            x = blk(x, use_rope=True, is_causal=True)
        return self.enc_norm(x)

    def _delta_write(
        self,
        mem: torch.Tensor,
        k_h: torch.Tensor,
        v_vec: torch.Tensor,
        beta_h: torch.Tensor,
        alpha_h: torch.Tensor,
        lr_h: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = v_vec.shape
        with torch.amp.autocast(device_type=v_vec.device.type, enabled=False):
            m = mem.float()
            k = k_h.float()
            v = F.normalize(v_vec.float(), dim=-1, eps=1e-6).view(bsz, seq_len, self.mem_heads, self.mem_d_v).transpose(1, 2)
            beta = beta_h.float().transpose(1, 2).unsqueeze(-1)

            pred = torch.matmul(k, m)
            err = (pred - v) * beta
            grad = torch.matmul(k.transpose(-1, -2), err)

            gnorm = grad.flatten(2).norm(dim=-1, keepdim=True).clamp(min=1e-6)
            grad = grad * (5.0 / gnorm).clamp(max=1.0).unsqueeze(-1)

            alpha = alpha_h.float().view(bsz, self.mem_heads, 1, 1)
            lr = lr_h.float().view(bsz, self.mem_heads, 1, 1)
            m_new = (1.0 - alpha) * m - lr * grad

            m_norm = m_new.flatten(2).norm(dim=-1, keepdim=True).clamp(min=1e-6)
            m_max = 4.0 * math.sqrt(float(self.mem_d_k))
            return m_new * (m_max / m_norm).clamp(max=1.0).unsqueeze(-1)

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: Any,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        # Keep day-to-day carry differentiable so query CE gradients reach Day 0.
        m = mem_state["M"]

        h_day = self._encode_day(day_tokens)
        h_prev = h_day[:, :-1]
        e_next = self.embedder(day_tokens[:, 1:])

        k_w = self.key_map(h_prev)
        with torch.amp.autocast(device_type=day_tokens.device.type, enabled=False):
            e_f = e_next.float()
            rw = torch.sigmoid(self.wake_v_res.float())
            v_w = (1.0 - rw) * e_f + rw * self.wake_v_proj(e_f).float()
            beta_w = torch.sigmoid(self.wake_beta(h_prev.float()).float())

            v_w_h = F.normalize(v_w, dim=-1, eps=1e-6).view(
                day_tokens.shape[0], -1, self.mem_heads, self.mem_d_v
            ).transpose(1, 2)
            err_0 = (torch.matmul(k_w, m.float()) - v_w_h) * beta_w.transpose(1, 2).unsqueeze(-1)
            surprise = err_0.norm(dim=-1).mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
            alpha_in = torch.cat([h_prev.float().mean(dim=1), surprise], dim=-1)
            alpha_w = torch.sigmoid(self.wake_alpha(alpha_in).float()).clamp(1e-4, 0.5)
            lr_w = F.softplus(self.wake_lr_raw.float()).clamp(1e-3, 1.5).unsqueeze(0).expand(day_tokens.shape[0], -1)

        m = self._delta_write(m, k_w, v_w, beta_w, alpha_w, lr_w)

        if sleep_steps > 0:
            h_sleep = h_day
            bsz = day_tokens.shape[0]
            alpha_s = torch.sigmoid(self.sleep_alpha_raw.float()).clamp(1e-5, 0.2).unsqueeze(0).expand(bsz, -1)
            lr_s = (0.5 * torch.sigmoid(self.sleep_lr_raw.float())).clamp(1e-3, 0.5).unsqueeze(0).expand(bsz, -1)
            for _ in range(sleep_steps):
                h_sleep = self.sleep_refine(h_sleep, m, self.key_map)
                hs_prev = h_sleep[:, :-1]
                k_s = self.key_map(self.sleep_k_in(hs_prev))
                v_s = self.sleep_v_in(h_sleep[:, 1:])
                beta_s = torch.sigmoid(self.sleep_beta(hs_prev).float())
                m = self._delta_write(m, k_s, v_s, beta_s, alpha_s, lr_s)

        return {"M": m}, {}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        day_ctx = self._encode_day(last_day_tokens)
        q_state, q_slots, q_mask = self.query_enc(self.embedder, query_tokens)
        m = mem_state["M"]
        for blk in self.decoder:
            q_state = blk(q_state, q_slots, q_mask, day_ctx, self.key_map, m)
        return self.head(self.out_norm(q_state))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return Cand3CMUSleep(d_model=d_model)
