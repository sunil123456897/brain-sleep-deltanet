"""Stage-6 BrainLM: Titans-delta continual autoregressive LM (d=256, V=4096).

Architecture (strictly O(1) mem_state=~81 KB/stream across arbitrary length):
  - 4-layer CausalSWABlock(d=256, n_heads=4, mlp_ratio=2.5, window=128) + RMSNorm + tied lm_head.
  - MultiScaleEntorhinalEncoder(d=256, n_mem_heads=4, d_kh=64) over frozen orthogonal per-head
    JL BPE codebook (seed=20260601).
  - Multi-head FP32 delta matrix M_hip [B, 4, 64, 64] (64 KB) updated per 128-token segment
    with causal VTA surprise-augmented salience and Gershgorin row-sum preconditioning.
  - Cortex context injection after layer 1 + Pointer-Generator logaddexp copy readout.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseLMBrainModel,
    CausalSWABlock,
    MultiScaleEntorhinalEncoder,
    RMSNorm,
)


@dataclass
class S6TitansState:
    carry_tokens: torch.Tensor    # [B, W] int64
    m_hip: torch.Tensor           # [B, H, d_kh, d_kh] FP32
    prev_last_logp: torch.Tensor  # [B, 1, V] FP32
    has_prev: torch.Tensor        # [B, 1, 1] FP32 (0 before first committed segment, else 1)


class S6TitansLM(BaseLMBrainModel):
    """Streaming continual autoregressive LM with multi-head Titans-delta memory."""

    name = "s6_titans_lm"
    vocab_size = 4096
    pad_id = 0
    uses_full_context = False
    supports_sleep_scaling = False
    supports_hnet_probe = False
    seg_len = 128

    def __init__(
        self,
        d_model: int = 256,
        vocab_size: int = 4096,
        pad_id: int = 0,
        n_heads: int = 4,
        n_layers: int = 4,
        window: int = 128,
        seg_len: int = 128,
        n_mem_heads: int = 4,
        mlp_ratio: float = 2.5,
        codebook_seed: int = 20260601,
    ) -> None:
        super().__init__()
        if d_model % n_mem_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_mem_heads={n_mem_heads}")
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.window = window
        self.seg_len = seg_len
        self.n_mem_heads = n_mem_heads
        self.d_kh = d_model // n_mem_heads
        self._uniform_logp = -math.log(float(vocab_size))

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()

        self.cortex = nn.ModuleList(
            [
                CausalSWABlock(d_model=d_model, n_heads=n_heads, mlp_ratio=mlp_ratio, window=window)
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self.cue_enc = MultiScaleEntorhinalEncoder(
            d_model=d_model, n_heads=n_heads, n_mem_heads=n_mem_heads, d_kh=self.d_kh
        )

        # Frozen orthogonal-like per-head JL BPE codebook (strictly zero-shot token-aligned).
        gen = torch.Generator(device="cpu").manual_seed(codebook_seed)
        cb_h = F.normalize(
            torch.randn(vocab_size, n_mem_heads, self.d_kh, generator=gen, dtype=torch.float32),
            dim=-1,
        )
        cb_h[pad_id].zero_()
        cb_flat = F.normalize(cb_h.reshape(vocab_size, d_model), dim=-1)
        cb_flat[pad_id].zero_()
        self.register_buffer("mem_codebook_h", cb_h)
        self.register_buffer("mem_codebook_flat", cb_flat)

        self.mem_ctx_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.mem_ctx_proj.weight, mean=0.0, std=0.02)

        self.copy_scales = nn.Parameter(torch.tensor([6.0, 6.0, 12.0, 12.0], dtype=torch.float32)[:n_mem_heads])
        self.ptr_gate = nn.Sequential(
            nn.Linear(n_mem_heads + 2, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.sal_net = nn.Sequential(
            RMSNorm(d_model + 1),
            nn.Linear(d_model + 1, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.hip_decay_logit = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.lr_hip_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        with torch.no_grad():
            self.ptr_gate[-1].bias.fill_(-1.0)
            self.sal_net[-1].bias.fill_(-0.5)

    def init_memory(self, batch_size: int, device: torch.device) -> S6TitansState:
        return S6TitansState(
            carry_tokens=torch.full(
                (batch_size, self.window), self.pad_id, device=device, dtype=torch.long
            ),
            m_hip=torch.zeros(
                batch_size, self.n_mem_heads, self.d_kh, self.d_kh, device=device, dtype=torch.float32
            ),
            prev_last_logp=torch.zeros(
                batch_size, 1, self.vocab_size, device=device, dtype=torch.float32
            ),
            has_prev=torch.zeros(batch_size, 1, 1, device=device, dtype=torch.float32),
        )

    def _delta_write(
        self,
        m_hip: torch.Tensor,
        kh: torch.Tensor,
        vh: torch.Tensor,
        sal: torch.Tensor,
    ) -> torch.Tensor:
        decay = torch.sigmoid(self.hip_decay_logit.float()) * 0.15
        lr_hip = torch.sigmoid(self.lr_hip_raw.float()) * 0.95
        m_hip = (1.0 - decay) * m_hip

        # kh, vh: [B, L, H, d_kh] -> [B, H, L, d_kh]
        kh_t = kh.transpose(1, 2)
        vh_t = vh.transpose(1, 2)
        pred_h = torch.matmul(kh_t, m_hip)
        err_h = (vh_t - pred_h) * sal.unsqueeze(1).unsqueeze(-1)
        gram = torch.matmul(kh_t, kh_t.transpose(-2, -1)).abs()
        g_row = (gram * sal.unsqueeze(1).unsqueeze(2)).sum(dim=-1, keepdim=True).clamp_min(1.0)
        return m_hip + lr_hip * torch.matmul(kh_t.transpose(-2, -1), err_h / g_row)

    def step_stream(
        self,
        tokens: torch.Tensor,
        mem_state: S6TitansState,
        *,
        sleep_steps: int = 2,
        commit: bool = True,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, S6TitansState, Dict[str, Any]]:
        del sleep_steps
        bsz, total_len = tokens.shape
        zero_aux = tokens.new_zeros((), dtype=torch.float32)
        if total_len == 0:
            empty_lp = tokens.new_empty((bsz, 0, self.vocab_size), dtype=torch.float32)
            return empty_lp, zero_aux, mem_state, {}

        w_len = self.window
        carry = mem_state.carry_tokens
        m_hip = mem_state.m_hip
        prev_last_logp = mem_state.prev_last_logp
        has_prev = mem_state.has_prev

        lp_chunks: list[torch.Tensor] = []

        for start in range(0, total_len, self.seg_len):
            end = min(start + self.seg_len, total_len)
            seg = tokens[:, start:end]
            cur_s = seg.shape[1]
            win_tok = torch.cat((carry, seg), dim=1)
            win_pad = win_tok == self.pad_id
            emb_win = self.tok_emb(win_tok)

            with torch.amp.autocast(tokens.device.type, enabled=False):
                m_hip_f = m_hip.float()
                cb_flat = self.mem_codebook_flat.float()
                cb_h = self.mem_codebook_h.float()

                cue_in = emb_win.float() + 0.7 * F.embedding(win_tok, cb_flat)
                hs_win, he_win = self.cue_enc.encode_branches(cue_in, pad_mask=win_pad)

                # Strict causality: read memory from strictly prior segments before committing seg.
                if memory_enabled:
                    qh, _ = self.cue_enc.to_heads(hs_win[:, w_len:], he_win[:, w_len:], is_q=True)
                    v_mem_h = torch.einsum("blhd,bhdc->blhc", qh, m_hip_f)
                else:
                    v_mem_h = hs_win.new_zeros((bsz, cur_s, self.n_mem_heads, self.d_kh))

            # Causal SWA cortex with memory injection after layer index 1.
            h = emb_win
            for li, blk in enumerate(self.cortex):
                h = blk(h, pad_mask=win_pad)
                if li == 1 and memory_enabled:
                    v_flat = v_mem_h.reshape(bsz, cur_s, self.d_model).to(dtype=h.dtype)
                    h_tail = h[:, w_len:] + self.mem_ctx_proj(v_flat)
                    h = torch.cat((h[:, :w_len], h_tail), dim=1)

            with torch.amp.autocast(tokens.device.type, enabled=False):
                out_h = self.out_norm(h[:, w_len:].float())
                logits_lm = F.linear(out_h, self.tok_emb.weight.float())
                log_p_lm = F.log_softmax(logits_lm, dim=-1)

                if memory_enabled:
                    scales = self.copy_scales.float().clamp(1.0, 28.0)
                    copy_logits = torch.einsum("blhc,vhc,h->blv", v_mem_h, cb_h, scales)
                    log_p_copy = F.log_softmax(copy_logits, dim=-1)
                    peak_copy = copy_logits.max(dim=-1, keepdim=True).values / 10.0
                    head_norms = v_mem_h.norm(dim=-1)
                    v_norm = v_mem_h.reshape(bsz, cur_s, self.d_model).norm(dim=-1, keepdim=True)
                    has_any = torch.tanh(v_norm * 2.0)
                    gate_in = torch.cat((head_norms, peak_copy, v_norm), dim=-1)
                    lam = (torch.sigmoid(self.ptr_gate(gate_in)) * has_any).clamp(1e-5, 1.0 - 1e-5)
                    log_p = torch.logaddexp(torch.log(1.0 - lam) + log_p_lm, torch.log(lam) + log_p_copy)
                else:
                    log_p = log_p_lm

                lp_chunks.append(log_p)

                # Commit current segment into O(1) memory strictly after reading log_probs.
                if commit:
                    first_pred = torch.where(
                        has_prev.float() > 0.5,
                        prev_last_logp.float(),
                        log_p_lm.new_full((bsz, 1, self.vocab_size), self._uniform_logp),
                    )
                    if cur_s > 1:
                        lp_pred_seg = torch.cat((first_pred, log_p_lm.detach()[:, :-1, :]), dim=1)
                    else:
                        lp_pred_seg = first_pred

                    surp = (
                        -lp_pred_seg.gather(-1, seg.unsqueeze(-1)).squeeze(-1) / 10.0
                    ).clamp(0.0, 2.0)
                    sal_in = torch.cat((he_win[:, w_len:], surp.unsqueeze(-1)), dim=-1)
                    sal = torch.sigmoid(self.sal_net(sal_in).squeeze(-1))
                    sal = sal.masked_fill(win_pad[:, w_len:], 0.0)

                    kh, _ = self.cue_enc.to_heads(hs_win[:, w_len:], he_win[:, w_len:], is_q=False)
                    vh = cb_h[seg]
                    m_hip = self._delta_write(m_hip_f, kh, vh, sal)

                    carry = win_tok[:, -w_len:]
                    prev_last_logp = log_p_lm.detach()[:, -1:, :]
                    has_prev = has_prev.new_ones((bsz, 1, 1), dtype=torch.float32)

        all_log_probs = torch.cat(lp_chunks, dim=1)
        next_state = S6TitansState(
            carry_tokens=carry,
            m_hip=m_hip,
            prev_last_logp=prev_last_logp,
            has_prev=has_prev,
        )
        return all_log_probs, zero_aux, next_state, {}


def build_model(d_model: int = 256, vocab_size: int = 4096, pad_id: int = 0) -> BaseLMBrainModel:
    return S6TitansLM(d_model=d_model, vocab_size=vocab_size, pad_id=pad_id)
