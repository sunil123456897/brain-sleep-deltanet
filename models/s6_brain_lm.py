"""Stage-6 Model: s6_brain_lm (Open-Vocab 4096-BPE Continual Brain Language Model).

Genuine autoregressive continual streaming LM combining:
- 4-layer CausalSWABlock(d_model=256, n_heads=4, window=128) + tied tok_emb/lm_head.
- MultiScaleEntorhinalEncoder (short k=3 residual + episodic k=8/SWA-14) with 1-token
  causal key shift (key at t-1 predicts value at t) into frozen 4-head JL BPE codebook.
- HNetBoundaryRouter (target_chunk=12.0) feeding boundary activity into VTA surprise-
  augmented salience (sal_net) and sleep plasticity modulation (boundary_gate).
- Dual-memory hierarchy (strictly O(1) across L=512..4096):
  * Hippocampus: 4-head delta matrix m_hip [B, 4, 64, 64] (64 KB) + K_hip=64 episodic buf.
  * Neocortex: E=8 DG-MoE [B, 8, 4, 64, 64] (512 KB) routed by sparse top-2 FHRR DG router,
    updated via SWS + REM error-filtered top-50% cycles with per-expert per-head Gershgorin
    preconditioning (also callable standalone via sleep_consolidate() with zero input tokens).
- Pointer-Generator logaddexp mixture readout calibrated to logsumexp == 0.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common import (
    BaseLMBrainModel,
    CausalSWABlock,
    HNetBoundaryRouter,
    MultiScaleEntorhinalEncoder,
    RMSNorm,
)
from models.s4_hope_dg_hnet import FHRRDentateGyrusRouter


@dataclass
class S6BrainState:
    """Strictly O(1)-in-L memory state for s6_brain_lm (~741 KB/stream)."""

    carry_tokens: torch.Tensor    # [B, W] int64
    m_hip: torch.Tensor           # [B, H, d_kh, d_kh] FP32
    hip_kh: torch.Tensor          # [B, K_hip, H, d_kh] FP32
    hip_kf: torch.Tensor          # [B, K_hip, H*d_kh] FP32
    hip_vh: torch.Tensor          # [B, K_hip, H, d_kh] FP32
    hip_sal: torch.Tensor         # [B, K_hip] FP32
    m_neo: torch.Tensor           # [B, E, H, d_kh, d_kh] FP32
    neo_pop: torch.Tensor         # [B, E] FP32
    last_p_mean: torch.Tensor     # [B, 1] FP32
    prev_last_logp: torch.Tensor  # [B, 1, V] FP32
    has_prev: torch.Tensor        # [B, 1, 1] FP32


class S6BrainLM(BaseLMBrainModel):
    name = "s6_brain_lm"
    vocab_size: int = 4096
    pad_id: int = 0
    uses_full_context = False
    supports_sleep_scaling = True
    supports_hnet_probe = True
    seg_len = 128

    def __init__(
        self,
        d_model: int = 256,
        vocab_size: int = 4096,
        pad_id: int = 0,
        n_heads: int = 4,
        n_layers: int = 4,
        window: int = 128,
        n_mem_heads: int = 4,
        d_kh: int = 64,
        n_experts: int = 8,
        k_hip: int = 64,
        n_extract: int = 32,
        target_chunk: float = 12.0,
        codebook_seed: int = 20260601,
    ) -> None:
        super().__init__()
        if n_mem_heads * d_kh != d_model:
            raise ValueError(f"Expected n_mem_heads*d_kh == d_model ({n_mem_heads}*{d_kh} != {d_model})")
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.window = window
        self.seg_len = window
        self.n_mem_heads = n_mem_heads
        self.d_kh = d_kh
        self.n_experts = n_experts
        self.k_hip = k_hip
        self.n_extract = n_extract

        # Tied token embedding / LM head.
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()

        # 4-layer causal sliding-window cortex.
        self.blocks = nn.ModuleList(
            [CausalSWABlock(d_model=d_model, n_heads=n_heads, mlp_ratio=2.5, window=window) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(d_model)
        self.mem_ctx_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.mem_ctx_proj.weight, mean=0.0, std=0.02)

        # Entorhinal encoder, H-Net boundary router, and DG-MoE router.
        self.cue_enc = MultiScaleEntorhinalEncoder(
            d_model=d_model, n_heads=n_heads, n_mem_heads=n_mem_heads, d_kh=d_kh
        )
        self.hnet = HNetBoundaryRouter(d_model=d_model, target_chunk=target_chunk)
        self.dg_router = FHRRDentateGyrusRouter(
            d_k=n_mem_heads * d_kh, n_experts=n_experts, expansion=2, sparse_k=64
        )

        # Frozen orthogonal per-head JL BPE codebook.
        gen = torch.Generator(device="cpu").manual_seed(codebook_seed)
        cb_h = F.normalize(
            torch.randn(vocab_size, n_mem_heads, d_kh, generator=gen, dtype=torch.float32), dim=-1
        )
        cb_h[pad_id].zero_()
        cb_flat = F.normalize(cb_h.reshape(vocab_size, d_model), dim=-1)
        cb_flat[pad_id].zero_()
        self.register_buffer("mem_codebook_h", cb_h)
        self.register_buffer("mem_codebook_flat", cb_flat)

        # VTA surprise- & boundary-augmented salience network.
        self.sal_net = nn.Sequential(
            RMSNorm(d_model + 2),
            nn.Linear(d_model + 2, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.constant_(self.sal_net[-1].bias, -0.5)

        # Plasticity & sleep parameters (FP32).
        self.hip_decay_logit = nn.Parameter(torch.tensor(-1.2, dtype=torch.float32))
        self.neo_decay_logit = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))
        self.buf_decay_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.lr_hip_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.lr_sws_raw = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.lr_rem_raw = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))

        self.boundary_gate = nn.Linear(1, 1)
        nn.init.normal_(self.boundary_gate.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.boundary_gate.bias)

        self.fuse_gate = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.fuse_gate[-1].bias, 1.2)

        # Pointer-Generator calibrated copy head.
        self.copy_scales = nn.Parameter(torch.tensor([6.0, 6.0, 12.0, 12.0], dtype=torch.float32))
        self.ptr_gate = nn.Sequential(
            nn.Linear(n_mem_heads + 3, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.ptr_gate[-1].bias, -1.0)

    def init_memory(self, batch_size: int, device: torch.device) -> S6BrainState:
        return S6BrainState(
            carry_tokens=torch.full(
                (batch_size, self.window), self.pad_id, device=device, dtype=torch.long
            ),
            m_hip=torch.zeros(
                batch_size, self.n_mem_heads, self.d_kh, self.d_kh, device=device, dtype=torch.float32
            ),
            hip_kh=torch.zeros(
                batch_size, self.k_hip, self.n_mem_heads, self.d_kh, device=device, dtype=torch.float32
            ),
            hip_kf=torch.zeros(
                batch_size, self.k_hip, self.n_mem_heads * self.d_kh, device=device, dtype=torch.float32
            ),
            hip_vh=torch.zeros(
                batch_size, self.k_hip, self.n_mem_heads, self.d_kh, device=device, dtype=torch.float32
            ),
            hip_sal=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            m_neo=torch.zeros(
                batch_size,
                self.n_experts,
                self.n_mem_heads,
                self.d_kh,
                self.d_kh,
                device=device,
                dtype=torch.float32,
            ),
            neo_pop=torch.zeros(batch_size, self.n_experts, device=device, dtype=torch.float32),
            last_p_mean=torch.zeros(batch_size, 1, device=device, dtype=torch.float32),
            prev_last_logp=torch.zeros(batch_size, 1, self.vocab_size, device=device, dtype=torch.float32),
            has_prev=torch.zeros(batch_size, 1, 1, device=device, dtype=torch.float32),
        )

    def _neocortex_read(
        self, qh: torch.Tensor, qf: torch.Tensor, m_neo: torch.Tensor
    ) -> torch.Tensor:
        g_w, _ = self.dg_router(qf)  # [B, L, E]
        pred_e = torch.einsum("blhd,behdc->belhc", qh, m_neo)
        return torch.einsum("ble,belhc->blhc", g_w, pred_e)

    def _neocortex_delta_write(
        self,
        m_neo: torch.Tensor,
        neo_pop: torch.Tensor,
        kh: torch.Tensor,
        kf: torch.Tensor,
        vh: torch.Tensor,
        item_w: torch.Tensor,
        gram_h: torch.Tensor,
        lr_eff: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g_w, aux_lb = self.dg_router(kf)  # [B, K, E]
        pred_e = torch.einsum("bkhd,behdc->bekhc", kh, m_neo)
        pred = torch.einsum("bke,bekhc->bkhc", g_w, pred_e)

        eff_g = g_w * item_w.unsqueeze(-1)  # [B, K, E]
        eff_g_t = eff_g.transpose(1, 2)  # [B, E, K]
        err_e = eff_g_t[:, :, :, None, None] * (vh - pred).unsqueeze(1)  # [B, E, K, H, C]

        # Per-expert per-head Gershgorin row-sum preconditioning.
        g_row = (
            (gram_h.unsqueeze(1) * eff_g_t[:, :, None, None, :])
            .sum(dim=-1)
            .clamp_min(1.0)
        )  # [B, E, H, K]
        err_scaled = err_e / g_row.transpose(2, 3).unsqueeze(-1)
        delta = torch.einsum("bkhd,bekhc->behdc", kh, err_scaled)
        m_neo = m_neo + lr_eff * delta
        neo_pop = (neo_pop + eff_g.sum(dim=1)).clamp_max(1e4)
        return m_neo, neo_pop, pred, aux_lb

    def _sleep_core(
        self,
        m_neo_in: torch.Tensor,
        neo_pop_in: torch.Tensor,
        hip_kh: torch.Tensor,
        hip_kf: torch.Tensor,
        hip_vh: torch.Tensor,
        hip_sal: torch.Tensor,
        p_mean: torch.Tensor,
        *,
        n_sleep: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(m_neo_in.device.type, enabled=False):
            m_neo = m_neo_in.float()
            neo_pop = neo_pop_in.float()
            b_mod = (0.5 + 0.5 * torch.sigmoid(self.boundary_gate(p_mean.float()))).view(-1, 1, 1, 1, 1)
            neo_decay = torch.sigmoid(self.neo_decay_logit.float()) * 0.10
            lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.2 * b_mod
            lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.2 * b_mod
            m_neo = (1.0 - neo_decay) * m_neo

            gram_h_hip = torch.einsum("bihd,bjhd->bhij", hip_kh, hip_kh).abs()
            k_rem = max(1, self.k_hip // 2)
            aux_acc = m_neo.new_zeros(())
            aux_count = 0

            for _ in range(n_sleep):
                m_neo, neo_pop, pred_neo, aux_sws = self._neocortex_delta_write(
                    m_neo, neo_pop, hip_kh, hip_kf, hip_vh, hip_sal, gram_h_hip, lr_sws
                )
                aux_acc = aux_acc + aux_sws
                aux_count += 1

                err_norm = (pred_neo - hip_vh).flatten(2).norm(dim=-1) * hip_sal
                rem_idx = torch.topk(err_norm, k=k_rem, dim=1).indices
                idx_h = rem_idx[:, :, None, None].expand(-1, -1, self.n_mem_heads, self.d_kh)
                idx_f = rem_idx[:, :, None].expand(-1, -1, self.d_model)
                rem_kh = hip_kh.gather(1, idx_h)
                rem_kf = hip_kf.gather(1, idx_f)
                rem_vh = hip_vh.gather(1, idx_h)
                rem_sal = hip_sal.gather(1, rem_idx)
                gram_h_rem = torch.einsum("bihd,bjhd->bhij", rem_kh, rem_kh).abs()

                m_neo, neo_pop, _, aux_rem = self._neocortex_delta_write(
                    m_neo, neo_pop, rem_kh, rem_kf, rem_vh, rem_sal, gram_h_rem, lr_rem
                )
                aux_acc = aux_acc + aux_rem
                aux_count += 1

            aux_lb = 0.02 * (aux_acc / max(aux_count, 1))
        return m_neo, neo_pop, aux_lb

    def sleep_consolidate(self, mem_state: S6BrainState, *, sleep_steps: int = 2) -> S6BrainState:
        """Offline SWS + REM consolidation strictly from buffered episodic traces (zero input tokens)."""
        n_sleep = max(int(sleep_steps), 0)
        if n_sleep == 0:
            return S6BrainState(
                carry_tokens=mem_state.carry_tokens.clone(),
                m_hip=mem_state.m_hip.clone(),
                hip_kh=mem_state.hip_kh.clone(),
                hip_kf=mem_state.hip_kf.clone(),
                hip_vh=mem_state.hip_vh.clone(),
                hip_sal=mem_state.hip_sal.clone(),
                m_neo=mem_state.m_neo.clone(),
                neo_pop=mem_state.neo_pop.clone(),
                last_p_mean=mem_state.last_p_mean.clone(),
                prev_last_logp=mem_state.prev_last_logp.clone(),
                has_prev=mem_state.has_prev.clone(),
            )
        with torch.no_grad():
            m_neo_new, neo_pop_new, _ = self._sleep_core(
                mem_state.m_neo.detach(),
                mem_state.neo_pop.detach(),
                mem_state.hip_kh.detach(),
                mem_state.hip_kf.detach(),
                mem_state.hip_vh.detach(),
                mem_state.hip_sal.detach(),
                mem_state.last_p_mean.detach(),
                n_sleep=n_sleep,
            )
        return S6BrainState(
            carry_tokens=mem_state.carry_tokens.clone(),
            m_hip=mem_state.m_hip.clone(),
            hip_kh=mem_state.hip_kh.clone(),
            hip_kf=mem_state.hip_kf.clone(),
            hip_vh=mem_state.hip_vh.clone(),
            hip_sal=mem_state.hip_sal.clone(),
            m_neo=m_neo_new,
            neo_pop=neo_pop_new,
            last_p_mean=mem_state.last_p_mean.clone(),
            prev_last_logp=mem_state.prev_last_logp.clone(),
            has_prev=mem_state.has_prev.clone(),
        )

    def _update_carry(self, win_tok: torch.Tensor) -> torch.Tensor:
        if win_tok.shape[1] >= self.window:
            return win_tok[:, -self.window :].detach()
        return F.pad(win_tok, (self.window - win_tok.shape[1], 0), value=self.pad_id).detach()

    def step_stream(
        self,
        tokens: torch.Tensor,
        mem_state: S6BrainState,
        *,
        sleep_steps: int = 2,
        commit: bool = True,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, S6BrainState, Dict[str, Any]]:
        bsz, total_len = tokens.shape
        w = self.window
        n_sleep = max(int(sleep_steps), 0)

        carry = mem_state.carry_tokens
        m_hip = mem_state.m_hip
        hip_kh = mem_state.hip_kh
        hip_kf = mem_state.hip_kf
        hip_vh = mem_state.hip_vh
        hip_sal = mem_state.hip_sal
        m_neo = mem_state.m_neo
        neo_pop = mem_state.neo_pop
        last_p_mean = mem_state.last_p_mean
        prev_last_logp = mem_state.prev_last_logp
        has_prev = mem_state.has_prev

        lp_chunks: list[torch.Tensor] = []
        hnet_chunks: list[torch.Tensor] = []
        total_aux = tokens.new_zeros((), dtype=torch.float32)

        for start in range(0, total_len, self.seg_len):
            end = min(start + self.seg_len, total_len)
            seg = tokens[:, start:end]
            cur_s = seg.shape[1]
            win_tok = torch.cat((carry, seg), dim=1)
            win_pad = win_tok == self.pad_id
            seg_pad = win_pad[:, w:]

            emb_win = self.tok_emb(win_tok)
            p_b, barrier, ratio_loss = self.hnet(emb_win[:, w:].float(), pad_mask=seg_pad)
            hnet_chunks.append(p_b.float())

            with torch.amp.autocast(tokens.device.type, enabled=False):
                cue_in = emb_win.float() + 0.7 * F.embedding(win_tok, self.mem_codebook_flat.float())
                hs_win, he_win = self.cue_enc.encode_branches(cue_in, pad_mask=win_pad)
                qh, qf = self.cue_enc.to_heads(hs_win[:, w:], he_win[:, w:], is_q=True)

                # Strict pre-commit read from current (m_hip, m_neo).
                if memory_enabled:
                    m_hip_f = m_hip.float()
                    m_neo_f = m_neo.float()
                    v_hip_h = torch.einsum("blhd,bhdc->blhc", qh, m_hip_f)
                    v_neo_h = self._neocortex_read(qh, qf, m_neo_f)

                    has_neo = torch.tanh(neo_pop.float().sum(dim=-1, keepdim=True) * 0.2).view(bsz, 1, 1, 1)
                    n_hip = v_hip_h.norm(dim=-1, keepdim=True)
                    n_neo = v_neo_h.norm(dim=-1, keepdim=True)
                    cos_hn = (
                        F.normalize(v_hip_h, dim=-1, eps=1e-6)
                        * F.normalize(v_neo_h, dim=-1, eps=1e-6)
                    ).sum(dim=-1, keepdim=True)
                    f_in = torch.cat((n_hip, n_neo, cos_hn, has_neo.expand_as(n_hip)), dim=-1)
                    g_neo = torch.sigmoid(self.fuse_gate(f_in)) * has_neo
                    v_mem_h = (1.0 - g_neo) * v_hip_h + g_neo * v_neo_h
                    v_mem_flat = v_mem_h.reshape(bsz, cur_s, self.d_model)
                else:
                    v_mem_h = None
                    v_mem_flat = None
                    has_neo = None

            # 4-layer causal sliding-window cortex with memory injection after layer 1.
            h = emb_win
            for li, blk in enumerate(self.blocks):
                h = blk(h, pad_mask=win_pad)
                if li == 1 and memory_enabled and v_mem_flat is not None:
                    inj = self.mem_ctx_proj(v_mem_flat.to(dtype=h.dtype))
                    h = torch.cat((h[:, :w], h[:, w:] + inj), dim=1)

            with torch.amp.autocast(tokens.device.type, enabled=False):
                h_out = self.out_norm(h[:, w:].float())
                lm_logits = F.linear(h_out, self.tok_emb.weight.float())
                log_p_lm = F.log_softmax(lm_logits, dim=-1)

                if memory_enabled and v_mem_h is not None and v_mem_flat is not None and has_neo is not None:
                    scales = self.copy_scales.float().clamp(1.0, 28.0)
                    copy_logits = torch.einsum("blhc,vhc,h->blv", v_mem_h, self.mem_codebook_h.float(), scales)
                    log_p_copy = F.log_softmax(copy_logits, dim=-1)

                    peak_copy = copy_logits.max(dim=-1, keepdim=True).values / 10.0
                    head_norms = v_mem_h.norm(dim=-1)
                    v_norm = v_mem_flat.norm(dim=-1, keepdim=True)
                    has_any = torch.tanh(v_norm * 2.0)
                    has_neo_tok = has_neo.squeeze(-1).expand(bsz, cur_s, 1)
                    ptr_in = torch.cat((head_norms, peak_copy, v_norm, has_neo_tok), dim=-1)
                    lam = (torch.sigmoid(self.ptr_gate(ptr_in)) * has_any).clamp(1e-5, 1.0 - 1e-5)
                    log_p = torch.logaddexp(
                        torch.log(1.0 - lam) + log_p_lm,
                        torch.log(lam) + log_p_copy,
                    )
                else:
                    log_p = log_p_lm

            lp_chunks.append(log_p)
            aux_seg = 0.02 * ratio_loss.float()

            if commit:
                with torch.amp.autocast(tokens.device.type, enabled=False):
                    # Causal VTA surprise uses only prior-position LM predictions.
                    unif_lp = log_p_lm.new_full((bsz, 1, self.vocab_size), -math.log(self.vocab_size))
                    prev_lp = torch.where(has_prev.float() > 0.5, prev_last_logp.float(), unif_lp)
                    if cur_s > 1:
                        lp_prev_tok = torch.cat((prev_lp, log_p_lm.detach()[:, :-1, :]), dim=1)
                    else:
                        lp_prev_tok = prev_lp
                    surp = (-lp_prev_tok.gather(-1, seg.unsqueeze(-1)).squeeze(-1) / 10.0).clamp(0.0, 2.0)
                    prev_last_logp = log_p_lm.detach()[:, -1:, :]
                    has_prev = has_prev.new_ones((bsz, 1, 1))

                    # Causal 1-token key shift: key at t-1 binds value seg[t] for next-token recall.
                    kh_k, kf_k = self.cue_enc.to_heads(
                        hs_win[:, w - 1 : w + cur_s - 1],
                        he_win[:, w - 1 : w + cur_s - 1],
                        is_q=False,
                    )
                    vh = self.mem_codebook_h.float()[seg]
                    prev_is_pad = win_pad[:, w - 1 : w + cur_s - 1]
                    sal_in = torch.cat(
                        (he_win[:, w:].float(), p_b.float().unsqueeze(-1), surp.unsqueeze(-1)), dim=-1
                    )
                    sal = torch.sigmoid(self.sal_net(sal_in).squeeze(-1)).masked_fill(
                        seg_pad | prev_is_pad, 0.0
                    )

                    valid_s = (~seg_pad).float()
                    p_mean = (p_b.float() * valid_s).sum(dim=-1, keepdim=True) / valid_s.sum(
                        dim=-1, keepdim=True
                    ).clamp_min(1.0)
                    # Strictly causal cumulative event-boundary distance from H-Net barrier.
                    seg_bar = barrier[:, -1:, 0].float()
                    last_p_mean = p_mean + 0.1 * seg_bar

                    # Multi-head Gershgorin delta write into fast Hippocampus m_hip.
                    bar_scale = 0.5 + 0.5 * torch.sigmoid(self.boundary_gate(last_p_mean))
                    hip_decay = (
                        torch.sigmoid(self.hip_decay_logit.float()) * 0.45 * bar_scale.view(bsz, 1, 1, 1)
                    )
                    lr_hip = torch.sigmoid(self.lr_hip_raw.float()) * 0.95
                    m_hip_f = (1.0 - hip_decay) * m_hip.float()
                    gram_h = torch.einsum("bihd,bjhd->bhij", kh_k, kh_k).abs()
                    pred_h = torch.einsum("blhd,bhdc->blhc", kh_k, m_hip_f)
                    err_h = (vh - pred_h) * sal[:, :, None, None]
                    g_row_h = (gram_h * sal[:, None, None, :]).sum(dim=-1).transpose(1, 2).clamp_min(1.0)
                    m_hip = m_hip_f + lr_hip * torch.einsum(
                        "blhd,blhc->bhdc", kh_k, err_h / g_row_h.unsqueeze(-1)
                    )

                    # Update bounded K_hip=64 episodic buffer (top min(32, cur_s) by salience).
                    k_ext = min(self.n_extract, cur_s)
                    day_top = torch.topk(sal, k=k_ext, dim=1).indices
                    idx_eh = day_top[:, :, None, None].expand(-1, -1, self.n_mem_heads, self.d_kh)
                    idx_ef = day_top[:, :, None].expand(-1, -1, self.d_model)
                    cand_kh = kh_k.gather(1, idx_eh)
                    cand_kf = kf_k.gather(1, idx_ef)
                    cand_vh = vh.gather(1, idx_eh)
                    cand_sal = sal.gather(1, day_top)

                    buf_decay = torch.sigmoid(self.buf_decay_logit.float())
                    pool_kh = torch.cat((hip_kh.float(), cand_kh), dim=1)
                    pool_kf = torch.cat((hip_kf.float(), cand_kf), dim=1)
                    pool_vh = torch.cat((hip_vh.float(), cand_vh), dim=1)
                    pool_sal = torch.cat((hip_sal.float() * buf_decay, cand_sal), dim=1)

                    keep_idx = torch.topk(pool_sal, k=self.k_hip, dim=1).indices
                    idx_kh = keep_idx[:, :, None, None].expand(-1, -1, self.n_mem_heads, self.d_kh)
                    idx_kf = keep_idx[:, :, None].expand(-1, -1, self.d_model)
                    hip_kh = pool_kh.gather(1, idx_kh)
                    hip_kf = pool_kf.gather(1, idx_kf)
                    hip_vh = pool_vh.gather(1, idx_kh)
                    hip_sal = pool_sal.gather(1, keep_idx)

                    if n_sleep > 0:
                        if self.training and torch.is_grad_enabled():
                            def _sleep_fn(*args: torch.Tensor):
                                return self._sleep_core(*args, n_sleep=n_sleep)

                            m_neo, neo_pop, aux_lb = checkpoint(
                                _sleep_fn,
                                m_neo.float(),
                                neo_pop.float(),
                                hip_kh,
                                hip_kf,
                                hip_vh,
                                hip_sal,
                                last_p_mean,
                                use_reentrant=False,
                            )
                        else:
                            m_neo, neo_pop, aux_lb = self._sleep_core(
                                m_neo.float(),
                                neo_pop.float(),
                                hip_kh,
                                hip_kf,
                                hip_vh,
                                hip_sal,
                                last_p_mean,
                                n_sleep=n_sleep,
                            )
                        aux_seg = aux_seg + aux_lb

                carry = self._update_carry(win_tok)
                total_aux = total_aux + aux_seg
            else:
                carry = self._update_carry(win_tok)

        if commit:
            new_state = S6BrainState(
                carry_tokens=carry,
                m_hip=m_hip,
                hip_kh=hip_kh,
                hip_kf=hip_kf,
                hip_vh=hip_vh,
                hip_sal=hip_sal,
                m_neo=m_neo,
                neo_pop=neo_pop,
                last_p_mean=last_p_mean,
                prev_last_logp=prev_last_logp,
                has_prev=has_prev,
            )
        else:
            new_state = mem_state

        info: Dict[str, Any] = {"hnet_probs": torch.cat(hnet_chunks, dim=1)}
        return torch.cat(lp_chunks, dim=1), total_aux, new_state, info


def build_model(
    d_model: int = 256,
    vocab_size: int = 4096,
    pad_id: int = 0,
) -> BaseLMBrainModel:
    return S6BrainLM(d_model=d_model, vocab_size=vocab_size, pad_id=pad_id)
