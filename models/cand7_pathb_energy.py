"""Candidate 7: Bochner-FHRR Phase-Binding + Hollow-Cavity 0-BPTT Energy Relaxation.

Synthesizes:
- ebt-jepa Bochner-FHRR phase binding: frozen random Fourier frequencies map entities and
  relations into unit-modulus (cos, sin) phase representations so distinct relations,
  overwritten values, and unseen entities stay near-orthogonal with shared geometry.
- path-b-lab Hollow-Cavity 0-BPTT energy relaxation: bounded factor bank (K_fac=48) refined
  at sleep via pairwise conflict suppression and transitive bridge reinforcement, then queried
  via T=6 steps of hollow-cavity factor-graph message passing (2 settling/passing steps per
  relation hop, transferring zero-shot to OOD 3-hop queries).

Strictly O(1) memory in horizon D, FP32 internal factor/phase math, zero hardcoded token-index
parsing of day chunks, and Jacobian-free 1-step differentiation so all energy parameters get
clean non-zero gradients without exploding BPTT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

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
    RMSNorm,
    SharedTokenEmbedder,
    SwiGLU,
    TiedEntityHead,
    TransformerBlock,
)


@dataclass
class FactorBankState:
    """Strictly O(1)-in-D FP32 bounded factor bank for cand7_pathb_energy."""

    u_vec: torch.Tensor       # [B, K_FAC, d_model], fp32 normalized entity vectors
    r_vec: torch.Tensor       # [B, K_FAC, d_model], fp32 normalized relation vectors
    v_vec: torch.Tensor       # [B, K_FAC, d_model], fp32 normalized entity vectors
    recency: torch.Tensor     # [B, K_FAC], fp32 in [0, 1]
    active_w: torch.Tensor    # [B, K_FAC], fp32 in [0, 1]
    bridge_pot: torch.Tensor  # [B, K_FAC], fp32 in [0, 2]


class _NullCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _autocast_off(is_cuda: bool):
    return torch.amp.autocast("cuda", enabled=False) if is_cuda else _NullCtx()


class PathBEnergyBrain(BaseBrainModel):
    name = "cand7_pathb_energy"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        k_fac: int = 48,
        k_day: int = 14,
        d_phase: int = 64,
        fhrr_sigma: float = 1.5,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.k_fac = k_fac
        self.k_day = k_day
        self.d_phase = d_phase

        self.embedder = SharedTokenEmbedder(d_model=d_model)
        self.head = TiedEntityHead(self.embedder)
        # Initialize head near identity so zero-shot unseen entities align from step 0.
        nn.init.eye_(self.head.out_proj.weight)

        # Frozen random Bochner Fourier frequency banks (shared entity frame for u and v!).
        gen = torch.Generator(device="cpu").manual_seed(20260707)
        omega_ent = torch.randn(d_model, d_phase, generator=gen, dtype=torch.float32) * fhrr_sigma
        omega_rel = torch.randn(d_model, d_phase, generator=gen, dtype=torch.float32) * fhrr_sigma
        self.register_buffer("omega_ent", omega_ent)
        self.register_buffer("omega_rel", omega_rel)

        # 2-layer local SWA day encoder with causal residual conv stem.
        self.stem = LocalContextStem(d_model=d_model, kernel_size=4)
        self.day_encoder = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, mlp_ratio=4.0, max_seq_len=max_seq_len)
                for _ in range(2)
            ]
        )
        self.day_norm = RMSNorm(d_model)

        # Learned neural slot extractor (zero hardcoded token-index slicing on day_tokens).
        self.slot_queries = nn.Parameter(torch.randn(1, k_day, d_model) * 0.02)
        self.slot_blocks = nn.ModuleList(
            [CrossAttnBlock(d_model, n_heads, mlp_ratio=4.0) for _ in range(2)]
        )
        self.slot_norm = RMSNorm(d_model)

        # Shared entity adapter (near-identity init preserves zero-shot unseen entity geometry).
        self.ent_map = nn.Linear(d_model, d_model, bias=False)
        self.rel_map = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.ent_map.weight)
        nn.init.eye_(self.rel_map.weight)

        self.u_head = nn.Linear(d_model, d_model, bias=False)
        self.r_head = nn.Linear(d_model, d_model, bias=False)
        self.v_head = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.u_head.weight)
        nn.init.eye_(self.r_head.weight)
        nn.init.eye_(self.v_head.weight)
        self.sal_head = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.sal_head.bias, 1.0)

        # Learnable energy relaxation parameters (FP32, bounded via softplus/sigmoid).
        self.recency_decay_logit = nn.Parameter(torch.tensor(1.7, dtype=torch.float32))  # ~0.85
        self.eta_conflict_raw = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
        self.eta_bridge_raw = nn.Parameter(torch.tensor(-0.8, dtype=torch.float32))
        self.beta_rec_raw = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.alpha_bridge_raw = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.conflict_temp_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.conflict_bias = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.bridge_temp_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.bridge_bias = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))

        # Wake hollow-cavity factor-graph query parameters (T = 6 = 3 hops x 2 steps/hop).
        self.q_key_temp_raw = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.q_cons_raw = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.q_rec_bonus = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.q_cav_inhib_raw = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.q_damp_logit = nn.Parameter(torch.tensor(1.8, dtype=torch.float32))  # ~0.86

        # Fusion of cavity retrieval with last_day_tokens cross-attention at each hop step.
        self.hop_rel_fuse = nn.Linear(d_model * 2, d_model, bias=False)
        self.last_day_block = CrossAttnBlock(d_model, n_heads, mlp_ratio=3.0)
        self.cav_fuse_gate = nn.Linear(d_model * 2, d_model, bias=True)
        nn.init.zeros_(self.cav_fuse_gate.weight)
        nn.init.constant_(self.cav_fuse_gate.bias, -1.0)
        self.out_ffn = SwiGLU(d_model, mlp_ratio=3.0)
        self.out_norm = RMSNorm(d_model)
        # Residual blend between cavity entity vector and refined decoder vector.
        self.out_refine_gate = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        h = self.stem(self.embedder(day_tokens))
        for blk in self.day_encoder:
            h = blk(h, use_rope=True)
        return self.day_norm(h)

    def _fhrr_ent(self, vec_unit: torch.Tensor) -> torch.Tensor:
        # Returns unit-modulus (cos, sin) phase vector [..., 2 * d_phase].
        ang = vec_unit.float() @ self.omega_ent.float()
        return torch.cat([ang.cos(), ang.sin()], dim=-1)

    def _fhrr_rel(self, vec_unit: torch.Tensor) -> torch.Tensor:
        ang = vec_unit.float() @ self.omega_rel.float()
        return torch.cat([ang.cos(), ang.sin()], dim=-1)

    def _fhrr_bind(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        ca, sa = z_a.chunk(2, dim=-1)
        cb, sb = z_b.chunk(2, dim=-1)
        return torch.cat([ca * cb - sa * sb, sa * cb + ca * sb], dim=-1)

    def _fhrr_sim(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        # Normalized Re(<z1, z2>) / d_phase in [-1, 1] (1.0 when identical, ~0 when distinct).
        return (z1 @ z2.transpose(-2, -1)) / float(self.d_phase)

    def _extract_factors(
        self, h_day: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = h_day.shape[0]
        slots = self.slot_queries.to(dtype=h_day.dtype).expand(bsz, -1, -1)
        for blk in self.slot_blocks:
            slots = blk(slots, h_day, self_rope=False)
        slots = self.slot_norm(slots)

        with _autocast_off(h_day.is_cuda):
            s_f = slots.float()
            u_vec = F.normalize(self.ent_map(self.u_head(s_f)), dim=-1, eps=1e-5)
            r_vec = F.normalize(self.rel_map(self.r_head(s_f)), dim=-1, eps=1e-5)
            v_vec = F.normalize(self.ent_map(self.v_head(s_f)), dim=-1, eps=1e-5)
            cand_w = torch.sigmoid(self.sal_head(s_f).squeeze(-1))

            # Mild self-supervised slot diversity penalty on (u, r) phase overlap (no task leak).
            z_ur = self._fhrr_bind(self._fhrr_ent(u_vec), self._fhrr_rel(r_vec))
            sim = self._fhrr_sim(z_ur, z_ur)
            eye = torch.eye(self.k_day, device=sim.device, dtype=sim.dtype).unsqueeze(0)
            pair_w = cand_w.unsqueeze(-1) * cand_w.unsqueeze(-2) * (1.0 - eye)
            div_loss = ((sim.clamp(min=0.0).pow(2) * pair_w).sum(dim=(-2, -1)) / pair_w.sum(dim=(-2, -1)).clamp(min=1.0)).mean()
        return u_vec, r_vec, v_vec, cand_w, div_loss

    def _relax_step(
        self,
        z_u: torch.Tensor,
        z_r: torch.Tensor,
        z_v: torch.Tensor,
        recency: torch.Tensor,
        w_cur: torch.Tensor,
        b_cur: torch.Tensor,
        eye_k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eta_conflict = F.softplus(self.eta_conflict_raw.float()).clamp(max=6.0)
        eta_bridge = F.softplus(self.eta_bridge_raw.float()).clamp(max=2.0)
        beta_rec = F.softplus(self.beta_rec_raw.float()).clamp(max=20.0)
        c_temp = F.softplus(self.conflict_temp_raw.float()).clamp(max=16.0)
        b_temp = F.softplus(self.bridge_temp_raw.float()).clamp(max=16.0)

        # Pairwise conflict energy: high FHRR bound (u, r) match + low v agreement.
        z_ur = self._fhrr_bind(z_u, z_r)
        key_sim = self._fhrr_sim(z_ur, z_ur)
        val_sim = self._fhrr_sim(z_v, z_v)
        key_match = torch.sigmoid(c_temp * (key_sim - self.conflict_bias.float()))
        val_div = (1.0 - val_sim).clamp(0.0, 2.0) * 0.5
        conflict_ij = key_match * val_div * (1.0 - eye_k)

        # Newer factor j suppresses older conflicted factor i (hollow self-mask).
        rec_diff = recency.unsqueeze(1) - recency.unsqueeze(2)  # [B, K, K]: rec[j] - rec[i]
        newer_j = torch.sigmoid(beta_rec * (rec_diff - 0.04))
        c_pressure = (conflict_ij * newer_j * w_cur.unsqueeze(1)).sum(dim=-1).clamp(0.0, 4.0)
        suppressed = torch.exp(-eta_conflict * c_pressure)
        w_next = (w_cur * suppressed).clamp(0.0, 1.0)

        # Transitive bridge composition energy: v_i matches u_j (hollow self-mask).
        vu_sim = self._fhrr_sim(z_v, z_u)
        bridge_ij = torch.sigmoid(b_temp * (vu_sim - self.bridge_bias.float())) * (1.0 - eye_k)
        out_bridge = (bridge_ij * w_next.unsqueeze(1)).max(dim=-1).values
        in_bridge = (w_next.unsqueeze(2) * bridge_ij).max(dim=-2).values
        b_drive = (out_bridge + in_bridge) * suppressed
        b_next = (0.7 * b_cur + eta_bridge * b_drive).clamp(0.0, 2.0)
        return w_next, b_next

    def init_memory(self, batch_size: int, device: torch.device) -> FactorBankState:
        return FactorBankState(
            u_vec=torch.zeros(batch_size, self.k_fac, self.d_model, device=device, dtype=torch.float32),
            r_vec=torch.zeros(batch_size, self.k_fac, self.d_model, device=device, dtype=torch.float32),
            v_vec=torch.zeros(batch_size, self.k_fac, self.d_model, device=device, dtype=torch.float32),
            recency=torch.zeros(batch_size, self.k_fac, device=device, dtype=torch.float32),
            active_w=torch.zeros(batch_size, self.k_fac, device=device, dtype=torch.float32),
            bridge_pot=torch.zeros(batch_size, self.k_fac, device=device, dtype=torch.float32),
        )

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: FactorBankState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[FactorBankState, Dict[str, torch.Tensor]]:
        # Differentiable carry across days so pure query CE trains Day-0 factor writes.
        u_old = mem_state.u_vec.float()
        r_old = mem_state.r_vec.float()
        v_old = mem_state.v_vec.float()
        rec_old = mem_state.recency.float()
        w_old = mem_state.active_w.float()
        b_old = mem_state.bridge_pot.float()

        h_day = self._encode_day(day_tokens)
        u_new, r_new, v_new, w_new, div_loss = self._extract_factors(h_day)

        with _autocast_off(day_tokens.is_cuda):
            rec_decay = torch.sigmoid(self.recency_decay_logit.float()).clamp(0.5, 0.99)
            rec_old_d = rec_old * rec_decay
            rec_new = torch.ones_like(w_new)
            b_new = torch.zeros_like(w_new)

            # Form bounded [K_fac + K_day] candidate pool before pruning back to K_fac.
            u_pool = torch.cat([u_old, u_new], dim=1)
            r_pool = torch.cat([r_old, r_new], dim=1)
            v_pool = torch.cat([v_old, v_new], dim=1)
            rec_pool = torch.cat([rec_old_d, rec_new], dim=1)
            w_pool = torch.cat([w_old, w_new], dim=1)
            b_pool = torch.cat([b_old, b_new], dim=1)

            n_sleep = max(int(sleep_steps), 0)
            if n_sleep > 0:
                z_u = self._fhrr_ent(u_pool)
                z_r = self._fhrr_rel(r_pool)
                z_v = self._fhrr_ent(v_pool)
                k_tot = u_pool.shape[1]
                eye_k = torch.eye(k_tot, device=u_pool.device, dtype=u_pool.dtype).unsqueeze(0)

                # 0-BPTT relaxation: (n_sleep - 1) detached steps + 1 Jacobian-free grad step.
                # Straight-through anchor keeps Day-0..d salience/bridge gradients alive without BPTT.
                if n_sleep > 1:
                    with torch.no_grad():
                        w_det, b_det = w_pool.detach(), b_pool.detach()
                        z_u_d, z_r_d, z_v_d = z_u.detach(), z_r.detach(), z_v.detach()
                        rec_d = rec_pool.detach()
                        for _ in range(n_sleep - 1):
                            w_det, b_det = self._relax_step(
                                z_u_d, z_r_d, z_v_d, rec_d, w_det, b_det, eye_k
                            )
                    w_start = w_pool + (w_det - w_pool).detach()
                    b_start = b_pool + (b_det - b_pool).detach()
                    w_pool, b_pool = self._relax_step(
                        z_u, z_r, z_v, rec_pool, w_start, b_start, eye_k
                    )
                else:
                    w_pool, b_pool = self._relax_step(
                        z_u, z_r, z_v, rec_pool, w_pool, b_pool, eye_k
                    )

            alpha_b = F.softplus(self.alpha_bridge_raw.float()).clamp(max=2.0)
            survival = w_pool * (1.0 + alpha_b * b_pool)
            # Break ties slightly toward newer entries when sleep_steps == 0.
            rank_score = survival + 1e-3 * rec_pool
            _, top_idx = torch.topk(rank_score, k=self.k_fac, dim=-1, largest=True, sorted=False)

            idx_d = top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            u_keep = torch.gather(u_pool, 1, idx_d)
            r_keep = torch.gather(r_pool, 1, idx_d)
            v_keep = torch.gather(v_pool, 1, idx_d)
            rec_keep = torch.gather(rec_pool, 1, top_idx)
            w_keep = torch.gather(w_pool, 1, top_idx)
            b_keep = torch.gather(b_pool, 1, top_idx)

        aux = {"aux_loss": 0.05 * div_loss}
        state = FactorBankState(
            u_vec=u_keep,
            r_vec=r_keep,
            v_vec=v_keep,
            recency=rec_keep,
            active_w=w_keep,
            bridge_pot=b_keep,
        )
        return state, aux

    def _cavity_step(
        self,
        h_source: torch.Tensor,
        h_belief: torch.Tensor,
        r_step: torch.Tensor,
        z_u_bank: torch.Tensor,
        z_r_bank: torch.Tensor,
        v_bank: torch.Tensor,
        rec_bank: torch.Tensor,
        eff_w: torch.Tensor,
        prev_hop_w: torch.Tensor,
        last_enc_f: torch.Tensor,
        use_belief: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Cavity query against FHRR phase bank (hollow: mask slots consumed by earlier hops).
        key_temp = F.softplus(self.q_key_temp_raw.float()).clamp(0.5, 24.0)
        cav_inhib = F.softplus(self.q_cav_inhib_raw.float()).clamp(max=8.0)
        damp = torch.sigmoid(self.q_damp_logit.float()).clamp(0.2, 0.98)

        h_u = F.normalize(self.ent_map(h_source), dim=-1, eps=1e-5)
        z_qu = self._fhrr_ent(h_u)
        z_qr = self._fhrr_rel(r_step)

        sim_u = self._fhrr_sim(z_qu, z_u_bank)
        sim_r = self._fhrr_sim(z_qr, z_r_bank)
        match = sim_u * sim_r

        log_w = torch.log(eff_w.clamp(min=1e-4)).unsqueeze(1)
        logits = (
            key_temp * match
            + self.q_rec_bonus.float() * rec_bank.unsqueeze(1)
            + log_w
            - cav_inhib * prev_hop_w
        )
        if use_belief:
            cons_w = F.softplus(self.q_cons_raw.float()).clamp(max=6.0)
            logits = logits + cons_w * (h_belief @ v_bank.transpose(-2, -1))
        attn = torch.softmax(logits, dim=-1)
        m_fac = attn @ v_bank  # [B, Q, d_model]

        # Fuse with last_day_tokens cross-attention (recovers fresh Day D-1 facts even at D=12).
        q_ctx = self.hop_rel_fuse(torch.cat([h_source, r_step], dim=-1))
        d_msg = self.last_day_block(q_ctx, last_enc_f, self_rope=False)
        g_day = torch.sigmoid(self.cav_fuse_gate(torch.cat([m_fac, d_msg], dim=-1)))
        m_total = (1.0 - g_day) * m_fac + g_day * d_msg

        h_next = F.normalize((1.0 - damp) * h_source + damp * m_total, dim=-1, eps=1e-5)
        return h_next, attn

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: FactorBankState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        last_enc = self._encode_day(last_day_tokens)
        q_emb = self.embedder(query_tokens)  # [B, Q, 5, d_model]
        rel_active = (query_tokens[:, :, 2:5] != PAD_ID).float()  # [B, Q, 3]

        with _autocast_off(query_tokens.is_cuda):
            last_enc_f = last_enc.float()
            h_node = F.normalize(self.ent_map(q_emb[:, :, 1].float()), dim=-1, eps=1e-5)
            r_seq = F.normalize(self.rel_map(q_emb[:, :, 2:5].float()), dim=-1, eps=1e-5)

            z_u_bank = self._fhrr_ent(mem_state.u_vec.float())
            z_r_bank = self._fhrr_rel(mem_state.r_vec.float())
            v_bank = mem_state.v_vec.float()
            rec_bank = mem_state.recency.float()
            alpha_b = F.softplus(self.alpha_bridge_raw.float()).clamp(max=2.0)
            eff_w = (mem_state.active_w.float() * (1.0 + alpha_b * mem_state.bridge_pot.float())).clamp(min=1e-4)

            bsz, n_q, _ = h_node.shape
            prev_hop_w = torch.zeros(bsz, n_q, self.k_fac, device=h_node.device, dtype=torch.float32)

            # T = 6 total hollow-cavity steps: 3 hops x 2 steps/hop (no_grad settle + 1 grad JFB step).
            # Inactive PAD hops preserve h_node cleanly -> zero-shot transfer to OOD 3-hop.
            for hop in range(3):
                r_step = r_seq[:, :, hop]
                mask = rel_active[:, :, hop : hop + 1]

                with torch.no_grad():
                    h_belief, _ = self._cavity_step(
                        h_node.detach(),
                        h_node.detach(),
                        r_step.detach(),
                        z_u_bank.detach(),
                        z_r_bank.detach(),
                        v_bank.detach(),
                        rec_bank.detach(),
                        eff_w.detach(),
                        prev_hop_w.detach(),
                        last_enc_f.detach(),
                        use_belief=False,
                    )

                h_step, w_step = self._cavity_step(
                    h_node,
                    h_belief.detach(),
                    r_step,
                    z_u_bank,
                    z_r_bank,
                    v_bank,
                    rec_bank,
                    eff_w,
                    prev_hop_w.detach(),
                    last_enc_f,
                    use_belief=True,
                )
                h_node = mask * h_step + (1.0 - mask) * h_node
                prev_hop_w = (prev_hop_w + mask * w_step.detach()).clamp(max=1.0)

            # Preserve unit-norm entity alignment while letting a gated FFN sharpen logits.
            h_ref = self.out_ffn(self.out_norm(h_node))
            g_ref = torch.sigmoid(self.out_refine_gate.float())
            h_out = h_node + g_ref * h_ref

        return self.head(h_out.to(dtype=q_emb.dtype))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return PathBEnergyBrain(d_model=d_model)
