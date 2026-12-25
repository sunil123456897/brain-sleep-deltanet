"""Stage-2 Model: s2_brain_hybrid (Unified Biological Memory Synthesis).

Four coupled neural organs (strictly O(1) in D, FP32 internal states, no syntax tags):
1. Hippocampus: Path-B conflict-energy episodic factor bank (K_hip=64, top-16 traces/day).
2. Neocortex: Sparse top-2 Dentate Gyrus (DG) routed MoE associative cortex (E=8 experts x
   128x128 = 1,024 effective key dims, 512 KB), zero-shot aligned to unseen entities via FHRR.
3. Two-Phase Biological Sleep (sleep_steps=N):
   - N=0: wake insert into Hippocampus only (no conflict erasure, no Neocortex writes).
   - N>=1: Phase A conflict-energy erasure & bridge tagging in Hippocampus -> prune to 64;
     Phase B SWS replay (N delta passes, 0-BPTT anchored) + REM error-filtered top-50%
     sharpening of surviving traces into DG-routed Neocortex experts.
4. Prefrontal Dual-Memory Multi-Hop Readout (3 hops): reads both Hippocampus (with hollow-
   cavity prev_hop_w masking) and DG-routed Neocortex, dynamically blending by confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    BochnerFHRRBinder,
    D_MODEL,
    N_HEADS,
    NeuralTupleBindStem,
    PAD_ID,
    RMSNorm,
    SharedTokenEmbedder,
    SwiGLU,
    TiedEntityHead,
)


@dataclass
class HybridBrainState:
    """Strictly O(1)-in-D FP32 state for s2_brain_hybrid (Hippocampus + Neocortex)."""

    k_hip: torch.Tensor    # [B, K_HIP, d_k]
    u_hip: torch.Tensor    # [B, K_HIP, d_model]
    v_hip: torch.Tensor    # [B, K_HIP, d_model]
    rec_hip: torch.Tensor  # [B, K_HIP]
    w_hip: torch.Tensor    # [B, K_HIP]
    b_hip: torch.Tensor    # [B, K_HIP]
    m_neo: torch.Tensor    # [B, E, d_k, d_model]


class UnifiedHybridBrain(BaseBrainModel):
    name = "s2_brain_hybrid"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 128,
        k_hip: int = 64,
        k_day: int = 16,
        n_experts: int = 8,
        dg_dim: int = 512,
        dg_topk: int = 64,
        max_window: int = 12,
        rec_step: float = 0.035,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.k_hip = k_hip
        self.k_day = k_day
        self.n_experts = n_experts
        self.dg_topk = dg_topk
        self.rec_step = rec_step
        self.neo_cap = 20.0

        self.embedder = SharedTokenEmbedder(d_model=d_model)
        self.head = TiedEntityHead(self.embedder)
        self.tuple_stem = NeuralTupleBindStem(d_model=d_model, n_heads=n_heads, max_window=max_window)
        self.binder = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=1.5, seed=20260901)

        # Dentate Gyrus (DG) sparse top-2 FHRR pattern-separation router (zero task-ID).
        self.dg_expand = nn.Linear(d_k, dg_dim, bias=True)
        self.dg_out = nn.Linear(dg_dim, n_experts, bias=False)

        # Phase A: Hippocampal conflict-energy & bridge parameters.
        self.eta_conflict_raw = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.eta_bridge_raw = nn.Parameter(torch.tensor(-0.6, dtype=torch.float32))
        self.beta_rec_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.alpha_bridge_raw = nn.Parameter(torch.tensor(-0.8, dtype=torch.float32))
        self.conflict_temp_raw = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.conflict_bias = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.bridge_temp_raw = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.bridge_bias = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))

        # Phase B: SWS & REM Neocortex consolidation parameters.
        self.neo_decay_logit = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))
        self.lr_sws_raw = nn.Parameter(torch.tensor(-0.1, dtype=torch.float32))  # softplus ~0.64
        self.lr_rem_raw = nn.Parameter(torch.tensor(-0.3, dtype=torch.float32))  # softplus ~0.55

        # Organ 4: Prefrontal dual-memory readout parameters.
        self.q_temp_raw = nn.Parameter(torch.tensor(16.0, dtype=torch.float32))
        self.q_rec_bonus = nn.Parameter(torch.tensor(12.0, dtype=torch.float32))
        self.q_cav_inhib_raw = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))
        self.blend_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.blend_mlp[-1].bias, 1.0)

        self.read_norm = RMSNorm(d_model)
        self.read_refine = SwiGLU(d_model, hidden_dim=d_model)
        nn.init.normal_(self.read_refine.w_down.weight, mean=0.0, std=1e-3)
        self.read_gate = nn.Parameter(torch.tensor(-2.5, dtype=torch.float32))

    def _dg_route(
        self, k_f: torch.Tensor, weights: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Input k_f: [..., d_k] FP32 unit-norm FHRR key (seen & unseen entities identically distributed).
        h_dg = self.dg_expand(k_f)
        vals, idx = torch.topk(h_dg, k=self.dg_topk, dim=-1)
        h_sp = torch.zeros_like(h_dg).scatter(-1, idx, F.relu(vals))
        logits = self.dg_out(h_sp)

        top_v, top_i = torch.topk(logits, k=2, dim=-1)
        top_g = F.softmax(top_v, dim=-1)
        gates = torch.zeros_like(logits).scatter(-1, top_i, top_g)

        probs = F.softmax(logits, dim=-1)
        if weights is not None:
            w = weights.unsqueeze(-1)
            denom = w.sum(dim=-2).clamp(min=1e-4)
            p_mean = (probs * w).sum(dim=-2) / denom
            f_mean = ((gates > 0).float() * w).sum(dim=-2) / denom
        else:
            p_mean = probs.mean(dim=-2)
            f_mean = (gates > 0).float().mean(dim=-2)
        aux_lb = (self.n_experts * (p_mean * f_mean).sum(dim=-1)).mean()
        return gates, aux_lb

    def _hip_relax_step(
        self,
        k_pool: torch.Tensor,
        u_pool: torch.Tensor,
        v_pool: torch.Tensor,
        rec_pool: torch.Tensor,
        w_cur: torch.Tensor,
        b_cur: torch.Tensor,
        eye_k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eta_c = F.softplus(self.eta_conflict_raw.float()).clamp(0.05, 8.0)
        eta_b = F.softplus(self.eta_bridge_raw.float()).clamp(0.0, 2.0)
        beta_rec = F.softplus(self.beta_rec_raw.float()).clamp(0.5, 25.0)
        c_temp = F.softplus(self.conflict_temp_raw.float()).clamp(1.0, 24.0)
        b_temp = F.softplus(self.bridge_temp_raw.float()).clamp(1.0, 24.0)

        sim_k = torch.matmul(k_pool, k_pool.transpose(-2, -1))
        sim_v = torch.matmul(v_pool, v_pool.transpose(-2, -1))
        key_match = torch.sigmoid(c_temp * (sim_k - self.conflict_bias.float()))
        div_v = (0.5 * (1.0 - sim_v)).clamp(0.0, 1.0)
        conflict_ij = key_match * div_v * (1.0 - eye_k)

        rec_diff = rec_pool.unsqueeze(1) - rec_pool.unsqueeze(2)
        newer_j = torch.sigmoid(beta_rec * 40.0 * (rec_diff - 0.5 * self.rec_step))
        c_pressure = (conflict_ij * newer_j * w_cur.unsqueeze(1)).sum(dim=-1).clamp(0.0, 4.0)
        suppressed = torch.exp(-eta_c * c_pressure)
        w_next = (w_cur * suppressed).clamp(0.0, 1.0)

        vu_sim = torch.matmul(v_pool, u_pool.transpose(-2, -1))
        bridge_ij = torch.sigmoid(b_temp * (vu_sim - self.bridge_bias.float())) * (1.0 - eye_k)
        out_b = (bridge_ij * w_next.unsqueeze(1)).max(dim=-1).values
        in_b = (w_next.unsqueeze(2) * bridge_ij).max(dim=-2).values
        b_next = (0.7 * b_cur + eta_b * (out_b + in_b) * suppressed).clamp(0.0, 2.0)
        return w_next, b_next

    def _cap_neo(self, m_neo: torch.Tensor) -> torch.Tensor:
        frob = m_neo.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        return m_neo * (self.neo_cap / frob).clamp(max=1.0)

    def _sws_step(
        self,
        m_neo: torch.Tensor,
        k_hip: torch.Tensor,
        v_hip: torch.Tensor,
        a_exp: torch.Tensor,
        lr: torch.Tensor,
    ) -> torch.Tensor:
        # Vectorized batched GEMM delta rule per expert: k [B,1,K,P], m [B,E,P,D].
        pred = torch.matmul(k_hip.unsqueeze(1), m_neo)  # [B, E, K, D]
        err = (v_hip.unsqueeze(1) - pred) * a_exp.unsqueeze(-1)
        delta = torch.matmul(k_hip.transpose(-1, -2).unsqueeze(1), err)  # [B, E, P, D]
        return self._cap_neo(m_neo + lr * delta)

    def init_memory(self, batch_size: int, device: torch.device) -> HybridBrainState:
        return HybridBrainState(
            k_hip=torch.zeros(batch_size, self.k_hip, self.d_k, device=device, dtype=torch.float32),
            u_hip=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            v_hip=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            rec_hip=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            w_hip=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            b_hip=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            m_neo=torch.zeros(batch_size, self.n_experts, self.d_k, self.d_model, device=device, dtype=torch.float32),
        )

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: HybridBrainState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[HybridBrainState, Dict[str, torch.Tensor]]:
        emb = self.embedder(day_tokens)
        u_all, r_all, v_all, sal_all, _ = self.tuple_stem(emb)

        with torch.amp.autocast(day_tokens.device.type, enabled=False):
            # Differentiable carry across days so pure query CE trains Day-0 memory writes.
            k_old = mem_state.k_hip.float()
            u_old = mem_state.u_hip.float()
            v_old = mem_state.v_hip.float()
            rec_old = (mem_state.rec_hip.float() - self.rec_step).clamp(min=0.0)
            w_old = mem_state.w_hip.float()
            b_old = mem_state.b_hip.float()
            m_neo = mem_state.m_neo.float()

            k_pick = min(self.k_day, day_tokens.shape[1])
            top_sal, top_idx = torch.topk(sal_all.float(), k=k_pick, dim=-1, largest=True, sorted=False)
            idx_d = top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            u_new = F.normalize(torch.gather(u_all.float(), 1, idx_d), dim=-1, eps=1e-5)
            r_new = F.normalize(torch.gather(r_all.float(), 1, idx_d), dim=-1, eps=1e-5)
            v_new = F.normalize(torch.gather(v_all.float(), 1, idx_d), dim=-1, eps=1e-5)
            k_new = self.binder.bind(u_new, r_new)
            rec_new = torch.ones_like(top_sal)
            b_new = torch.zeros_like(top_sal)

            # Mild self-supervised diversity penalty on selected day keys.
            sim_day = torch.matmul(k_new, k_new.transpose(-2, -1))
            eye_d = torch.eye(k_pick, device=day_tokens.device, dtype=torch.float32).unsqueeze(0)
            pair_w = top_sal.unsqueeze(-1) * top_sal.unsqueeze(-2) * (1.0 - eye_d)
            div_loss = (
                (sim_day.clamp(min=0.0).pow(2) * pair_w).sum(dim=(-2, -1))
                / pair_w.sum(dim=(-2, -1)).clamp(min=1.0)
            ).mean()

            k_pool = torch.cat([k_old, k_new], dim=1)
            u_pool = torch.cat([u_old, u_new], dim=1)
            v_pool = torch.cat([v_old, v_new], dim=1)
            rec_pool = torch.cat([rec_old, rec_new], dim=1)
            w_pool = torch.cat([w_old, top_sal], dim=1)
            b_pool = torch.cat([b_old, b_new], dim=1)

            aux_lb = day_tokens.new_zeros((), dtype=torch.float32)
            n_sleep = max(int(sleep_steps), 0)

            if n_sleep > 0:
                # Phase A: Hippocampal conflict-energy erasure & bridge tagging.
                k_tot = k_pool.shape[1]
                eye_k = torch.eye(k_tot, device=k_pool.device, dtype=torch.float32).unsqueeze(0)
                if n_sleep > 1:
                    with torch.no_grad():
                        w_det, b_det = w_pool.detach(), b_pool.detach()
                        kd, ud, vd, rd = k_pool.detach(), u_pool.detach(), v_pool.detach(), rec_pool.detach()
                        for _ in range(n_sleep - 1):
                            w_det, b_det = self._hip_relax_step(kd, ud, vd, rd, w_det, b_det, eye_k)
                    w_start = w_pool + (w_det - w_pool).detach()
                    b_start = b_pool + (b_det - b_pool).detach()
                    w_pool, b_pool = self._hip_relax_step(k_pool, u_pool, v_pool, rec_pool, w_start, b_start, eye_k)
                else:
                    w_pool, b_pool = self._hip_relax_step(k_pool, u_pool, v_pool, rec_pool, w_pool, b_pool, eye_k)

            alpha_b = F.softplus(self.alpha_bridge_raw.float()).clamp(0.0, 2.0)
            rank = w_pool * (1.0 + alpha_b * b_pool) + 1e-3 * rec_pool
            _, keep_idx = torch.topk(rank, k=self.k_hip, dim=-1, largest=True, sorted=False)

            keep_k = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
            keep_d = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            k_keep = torch.gather(k_pool, 1, keep_k)
            u_keep = torch.gather(u_pool, 1, keep_d)
            v_keep = torch.gather(v_pool, 1, keep_d)
            rec_keep = torch.gather(rec_pool, 1, keep_idx)
            w_keep = torch.gather(w_pool, 1, keep_idx)
            b_keep = torch.gather(b_pool, 1, keep_idx)

            if n_sleep > 0:
                # Phase B: SWS replay + REM error-filtered top-50% sharpening into DG-MoE Neocortex.
                neo_decay = torch.sigmoid(self.neo_decay_logit.float()).clamp(0.0, 0.2)
                m_neo = m_neo * (1.0 - neo_decay)

                gates, aux_lb = self._dg_route(k_keep, weights=w_keep)
                a_exp = w_keep.unsqueeze(1) * gates.transpose(1, 2)  # [B, E, K_hip]
                lr_sws = F.softplus(self.lr_sws_raw.float()).clamp(0.05, 1.2)
                lr_rem = F.softplus(self.lr_rem_raw.float()).clamp(0.05, 1.2)

                if n_sleep > 1:
                    with torch.no_grad():
                        m_det = m_neo.detach()
                        kd, vd, ad = k_keep.detach(), v_keep.detach(), a_exp.detach()
                        for _ in range(n_sleep - 1):
                            m_det = self._sws_step(m_det, kd, vd, ad, lr_sws.detach())
                    m_start = m_neo + (m_det - m_neo).detach()
                    m_neo = self._sws_step(m_start, k_keep, v_keep, a_exp, lr_sws)
                else:
                    m_neo = self._sws_step(m_neo, k_keep, v_keep, a_exp, lr_sws)

                # REM error-filtered sharpening: keep top-50% highest-error surviving traces.
                pred_all = torch.matmul(k_keep.unsqueeze(1), m_neo)  # [B, E, K_hip, D]
                v_hat = (gates.unsqueeze(-1) * pred_all.transpose(1, 2)).sum(dim=2)
                err_norm = (v_keep - v_hat).norm(dim=-1) * w_keep
                k_rem = max(1, self.k_hip // 2)
                _, rem_idx = torch.topk(err_norm, k=k_rem, dim=-1)
                rem_mask = torch.zeros_like(err_norm).scatter(-1, rem_idx, 1.0)
                a_rem = (w_keep * rem_mask).unsqueeze(1) * gates.transpose(1, 2)
                m_neo = self._sws_step(m_neo, k_keep, v_keep, a_rem, lr_rem)

        state = HybridBrainState(
            k_hip=k_keep,
            u_hip=u_keep,
            v_hip=v_keep,
            rec_hip=rec_keep,
            w_hip=w_keep,
            b_hip=b_keep,
            m_neo=m_neo,
        )
        return state, {"aux_loss": 0.02 * aux_lb + 0.02 * div_loss}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: HybridBrainState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        q_emb = self.embedder(query_tokens)
        rel_active = (query_tokens[:, :, 2:5] != PAD_ID).float()

        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            h_node = F.normalize(q_emb[:, :, 1].float(), dim=-1, eps=1e-5)
            r_seq = q_emb[:, :, 2:5].float()

            k_hip = mem_state.k_hip.float()
            v_hip_bank = mem_state.v_hip.float()
            rec_hip = mem_state.rec_hip.float()
            w_hip = mem_state.w_hip.float()
            alpha_b = F.softplus(self.alpha_bridge_raw.float()).clamp(0.0, 2.0)
            eff_w = (w_hip * (1.0 + alpha_b * mem_state.b_hip.float())).clamp(min=1e-4)
            log_w = torch.log(eff_w).unsqueeze(1)
            m_neo = mem_state.m_neo.float()

            temp = F.softplus(self.q_temp_raw.float()).clamp(1.0, 40.0)
            rec_bonus = self.q_rec_bonus.float().clamp(-20.0, 40.0)
            cav_inhib = F.softplus(self.q_cav_inhib_raw.float()).clamp(0.0, 16.0)

            bsz, n_q, _ = h_node.shape
            prev_hop_w = torch.zeros(bsz, n_q, self.k_hip, device=h_node.device, dtype=torch.float32)

            # Mild train-only hippocampal readout dropout forces DG-MoE Neocortex mastery even on D=3..5.
            if self.training:
                drop_mask = (torch.rand(bsz, self.k_hip, device=h_node.device) < 0.15).float()
            else:
                drop_mask = None

            for hop in range(3):
                r_step = r_seq[:, :, hop]
                mask = rel_active[:, :, hop : hop + 1]
                k_q = self.binder.bind(h_node, r_step)

                # Organ 1 read: Hippocampus hollow-cavity factor attention.
                sim_h = torch.matmul(k_q, k_hip.transpose(-2, -1))
                logits_h = temp * sim_h + rec_bonus * rec_hip.unsqueeze(1) + log_w - cav_inhib * prev_hop_w
                if drop_mask is not None:
                    # Only apply dropout when Neocortex is populated (protects N=0 training edge case).
                    neo_alive = (m_neo.abs().sum(dim=(1, 2, 3), keepdim=False) > 1e-4).float().view(bsz, 1)
                    logits_h = logits_h - 30.0 * (drop_mask * neo_alive).unsqueeze(1)
                    conf_hip = (sim_h * (w_hip * (1.0 - drop_mask * neo_alive)).unsqueeze(1)).max(dim=-1, keepdim=True).values
                else:
                    conf_hip = (sim_h * w_hip.unsqueeze(1)).max(dim=-1, keepdim=True).values
                attn_h = F.softmax(logits_h, dim=-1)
                v_hip = torch.matmul(attn_h, v_hip_bank)

                # Organ 2 read: DG-routed Neocortex sparse matrix read.
                g_q, _ = self._dg_route(k_q)
                neo_all = torch.matmul(k_q.unsqueeze(1), m_neo)  # [B, E, Q, D]
                v_neo = (g_q.transpose(1, 2).unsqueeze(-1) * neo_all).sum(dim=1)
                neo_norm = v_neo.norm(dim=-1, keepdim=True)

                v_hip_n = F.normalize(v_hip, dim=-1, eps=1e-5)
                v_neo_n = F.normalize(v_neo, dim=-1, eps=1e-5)
                agree = (v_hip_n * v_neo_n).sum(dim=-1, keepdim=True)

                # Organ 4: Prefrontal confidence-gated fusion (safe fallback to Hippocampus at N=0).
                g_in = torch.cat([conf_hip, neo_norm, agree], dim=-1)
                use_hip = torch.sigmoid(self.blend_mlp(g_in))
                neo_ready = neo_norm / (neo_norm + 0.05)
                use_neo = (1.0 - use_hip) * neo_ready
                use_hip_eff = use_hip + (1.0 - use_hip) * (1.0 - neo_ready)
                v_blend = F.normalize(use_hip_eff * v_hip_n + use_neo * v_neo_n, dim=-1, eps=1e-5)

                h_node = mask * v_blend + (1.0 - mask) * h_node
                prev_hop_w = (prev_hop_w + mask * attn_h.detach()).clamp(max=1.0)

            g_ref = torch.sigmoid(self.read_gate.float())
            h_out = h_node + g_ref * self.read_refine(self.read_norm(h_node))

        return self.head(h_out.to(dtype=q_emb.dtype))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return UnifiedHybridBrain(d_model=d_model)
