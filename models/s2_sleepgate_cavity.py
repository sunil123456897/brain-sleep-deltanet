"""Stage-2 Model: s2_sleepgate_cavity (SleepGate + Path-B Conflict-Energy Factor Bank).

Combines:
- NeuralTupleBindStem (causal local-window neural (u, r, v, sal) extraction, no syntax tags)
- BochnerFHRRBinder (d_k=256 unit-norm FP32 phase-bound keys aligned across seen/unseen entities)
- Bounded FHRR Factor Bank (K_fac=160, strictly O(1) in D) refined at sleep via pairwise
  conflict erasure and transitive bridge reinforcement (0-BPTT with straight-through anchor)
- 0-BPTT hollow-cavity 3-hop readout masking previously traversed hop slots.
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
class CavityFactorState:
    """Strictly O(1)-in-D FP32 factor bank for s2_sleepgate_cavity."""

    k_ur: torch.Tensor        # [B, K_FAC, d_k], unit-norm FHRR keys
    u_vec: torch.Tensor       # [B, K_FAC, d_model], unit-norm entity vectors
    v_vec: torch.Tensor       # [B, K_FAC, d_model], unit-norm entity vectors
    recency: torch.Tensor     # [B, K_FAC], additive bounded recency in [0, 1]
    active_w: torch.Tensor    # [B, K_FAC], confidence weight in [0, 1]
    bridge_pot: torch.Tensor  # [B, K_FAC], transitive bridge potential in [0, 2]


class SleepGateCavityBrain(BaseBrainModel):
    name = "s2_sleepgate_cavity"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 256,
        k_fac: int = 160,
        k_day: int = 16,
        max_window: int = 12,
        rec_step: float = 0.035,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.k_fac = k_fac
        self.k_day = k_day
        self.rec_step = rec_step

        self.embedder = SharedTokenEmbedder(d_model=d_model)
        self.head = TiedEntityHead(self.embedder)
        self.tuple_stem = NeuralTupleBindStem(d_model=d_model, n_heads=n_heads, max_window=max_window)
        self.binder = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=1.5, seed=20260901)

        # Energy relaxation parameters (FP32, smooth bounded parameterizations).
        self.eta_conflict_raw = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.eta_bridge_raw = nn.Parameter(torch.tensor(-0.6, dtype=torch.float32))
        self.beta_rec_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.alpha_bridge_raw = nn.Parameter(torch.tensor(-0.8, dtype=torch.float32))
        self.conflict_temp_raw = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.conflict_bias = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.bridge_temp_raw = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.bridge_bias = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))

        # Hollow-cavity 3-hop readout parameters.
        self.q_temp_raw = nn.Parameter(torch.tensor(16.0, dtype=torch.float32))
        self.q_rec_bonus = nn.Parameter(torch.tensor(12.0, dtype=torch.float32))
        self.q_cav_inhib_raw = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))

        # Small near-identity residual refiner keeps model inside [0.5M, 4.0M] and Step-0 aligned.
        self.read_norm = RMSNorm(d_model)
        self.read_refine = SwiGLU(d_model, hidden_dim=d_model)
        nn.init.normal_(self.read_refine.w_down.weight, mean=0.0, std=1e-3)
        self.read_gate = nn.Parameter(torch.tensor(-2.5, dtype=torch.float32))

    def _relax_step(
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

        # Additive recency step keeps adjacent-day gap constant across D=4..24.
        rec_diff = rec_pool.unsqueeze(1) - rec_pool.unsqueeze(2)  # rec[j] - rec[i]
        newer_j = torch.sigmoid(beta_rec * 40.0 * (rec_diff - 0.5 * self.rec_step))
        c_pressure = (conflict_ij * newer_j * w_cur.unsqueeze(1)).sum(dim=-1).clamp(0.0, 4.0)
        suppressed = torch.exp(-eta_c * c_pressure)
        w_next = (w_cur * suppressed).clamp(0.0, 1.0)

        # Transitive bridge reinforcement: v_i matches u_j (hollow self-mask).
        vu_sim = torch.matmul(v_pool, u_pool.transpose(-2, -1))
        bridge_ij = torch.sigmoid(b_temp * (vu_sim - self.bridge_bias.float())) * (1.0 - eye_k)
        out_b = (bridge_ij * w_next.unsqueeze(1)).max(dim=-1).values
        in_b = (w_next.unsqueeze(2) * bridge_ij).max(dim=-2).values
        b_next = (0.7 * b_cur + eta_b * (out_b + in_b) * suppressed).clamp(0.0, 2.0)
        return w_next, b_next

    def init_memory(self, batch_size: int, device: torch.device) -> CavityFactorState:
        return CavityFactorState(
            k_ur=torch.zeros(batch_size, self.k_fac, self.d_k, device=device, dtype=torch.float32),
            u_vec=torch.zeros(batch_size, self.k_fac, self.d_model, device=device, dtype=torch.float32),
            v_vec=torch.zeros(batch_size, self.k_fac, self.d_model, device=device, dtype=torch.float32),
            recency=torch.zeros(batch_size, self.k_fac, device=device, dtype=torch.float32),
            active_w=torch.zeros(batch_size, self.k_fac, device=device, dtype=torch.float32),
            bridge_pot=torch.zeros(batch_size, self.k_fac, device=device, dtype=torch.float32),
        )

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: CavityFactorState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[CavityFactorState, Dict[str, torch.Tensor]]:
        emb = self.embedder(day_tokens)
        u_all, r_all, v_all, sal_all, _ = self.tuple_stem(emb)

        with torch.amp.autocast(day_tokens.device.type, enabled=False):
            # Differentiable carry across days so pure query CE trains Day-0 tuple extraction.
            k_old = mem_state.k_ur.float()
            u_old = mem_state.u_vec.float()
            v_old = mem_state.v_vec.float()
            rec_old = (mem_state.recency.float() - self.rec_step).clamp(min=0.0)
            w_old = mem_state.active_w.float()
            b_old = mem_state.bridge_pot.float()

            k_pick = min(self.k_day, day_tokens.shape[1])
            top_sal, top_idx = torch.topk(sal_all.float(), k=k_pick, dim=-1, largest=True, sorted=False)
            idx_d = top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            u_new = F.normalize(torch.gather(u_all.float(), 1, idx_d), dim=-1, eps=1e-5)
            r_new = F.normalize(torch.gather(r_all.float(), 1, idx_d), dim=-1, eps=1e-5)
            v_new = F.normalize(torch.gather(v_all.float(), 1, idx_d), dim=-1, eps=1e-5)
            k_new = self.binder.bind(u_new, r_new)
            rec_new = torch.ones_like(top_sal)
            b_new = torch.zeros_like(top_sal)

            # Mild self-supervised duplicate-key diversity penalty across selected day tuples.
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

            n_sleep = max(int(sleep_steps), 0)
            if n_sleep > 0:
                k_tot = k_pool.shape[1]
                eye_k = torch.eye(k_tot, device=k_pool.device, dtype=torch.float32).unsqueeze(0)
                if n_sleep > 1:
                    # 0-BPTT iterates + straight-through anchor keeping Day-0..d grads intact.
                    with torch.no_grad():
                        w_det, b_det = w_pool.detach(), b_pool.detach()
                        kd, ud, vd, rd = k_pool.detach(), u_pool.detach(), v_pool.detach(), rec_pool.detach()
                        for _ in range(n_sleep - 1):
                            w_det, b_det = self._relax_step(kd, ud, vd, rd, w_det, b_det, eye_k)
                    w_start = w_pool + (w_det - w_pool).detach()
                    b_start = b_pool + (b_det - b_pool).detach()
                    w_pool, b_pool = self._relax_step(k_pool, u_pool, v_pool, rec_pool, w_start, b_start, eye_k)
                else:
                    w_pool, b_pool = self._relax_step(k_pool, u_pool, v_pool, rec_pool, w_pool, b_pool, eye_k)

            alpha_b = F.softplus(self.alpha_bridge_raw.float()).clamp(0.0, 2.0)
            rank = w_pool * (1.0 + alpha_b * b_pool) + 1e-3 * rec_pool
            _, keep_idx = torch.topk(rank, k=self.k_fac, dim=-1, largest=True, sorted=False)

            keep_k = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
            keep_d = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            state = CavityFactorState(
                k_ur=torch.gather(k_pool, 1, keep_k),
                u_vec=torch.gather(u_pool, 1, keep_d),
                v_vec=torch.gather(v_pool, 1, keep_d),
                recency=torch.gather(rec_pool, 1, keep_idx),
                active_w=torch.gather(w_pool, 1, keep_idx),
                bridge_pot=torch.gather(b_pool, 1, keep_idx),
            )

        return state, {"aux_loss": 0.02 * div_loss}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: CavityFactorState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        q_emb = self.embedder(query_tokens)
        rel_active = (query_tokens[:, :, 2:5] != PAD_ID).float()

        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            h_node = F.normalize(q_emb[:, :, 1].float(), dim=-1, eps=1e-5)
            r_seq = q_emb[:, :, 2:5].float()

            k_bank = mem_state.k_ur.float()
            v_bank = mem_state.v_vec.float()
            rec_bank = mem_state.recency.float()
            alpha_b = F.softplus(self.alpha_bridge_raw.float()).clamp(0.0, 2.0)
            eff_w = (mem_state.active_w.float() * (1.0 + alpha_b * mem_state.bridge_pot.float())).clamp(min=1e-4)
            log_w = torch.log(eff_w).unsqueeze(1)

            temp = F.softplus(self.q_temp_raw.float()).clamp(1.0, 40.0)
            rec_bonus = self.q_rec_bonus.float().clamp(-20.0, 40.0)
            cav_inhib = F.softplus(self.q_cav_inhib_raw.float()).clamp(0.0, 16.0)

            bsz, n_q, _ = h_node.shape
            prev_hop_w = torch.zeros(bsz, n_q, self.k_fac, device=h_node.device, dtype=torch.float32)

            for hop in range(3):
                r_step = r_seq[:, :, hop]
                mask = rel_active[:, :, hop : hop + 1]
                k_q = self.binder.bind(h_node, r_step)
                sim = torch.matmul(k_q, k_bank.transpose(-2, -1))
                logits = temp * sim + rec_bonus * rec_bank.unsqueeze(1) + log_w - cav_inhib * prev_hop_w
                attn = F.softmax(logits, dim=-1)
                v_read = F.normalize(torch.matmul(attn, v_bank), dim=-1, eps=1e-5)
                h_node = mask * v_read + (1.0 - mask) * h_node
                prev_hop_w = (prev_hop_w + mask * attn.detach()).clamp(max=1.0)

            g_ref = torch.sigmoid(self.read_gate.float())
            h_out = h_node + g_ref * self.read_refine(self.read_norm(h_node))

        return self.head(h_out.to(dtype=q_emb.dtype))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return SleepGateCavityBrain(d_model=d_model)
