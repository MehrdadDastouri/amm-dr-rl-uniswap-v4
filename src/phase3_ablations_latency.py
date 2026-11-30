import json
import math
import pathlib
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.phase3_main_multiseed import (
    V0_RATIO, ETA, C_BASE, F_REF, F_MIN, F_MAX, DELTA_BOUND, LAMBDA_SMOOTH,
    REWARD_SCALE, NUM_ENVS, HORIZON, ITERS, PPO_EPOCHS, MINI_BATCH,
    GAMMA, GAE_NU, CLIP_EPS, ENT_COEF, LOG_STD_INIT, LOG_STD_MIN, LOG_STD_MAX,
    LR_ACTOR, LR_CRITIC, GRAD_NORM_CAP, EPS_S_OPT,
    load_months, kkt_step_vec, RunningNormalizer, ActorCritic, evaluate_policy,
)

MON_DIR = pathlib.Path("data/monthly")
MAIN_DIR = pathlib.Path("results/phase3_main")
ABL_DIR = pathlib.Path("results/phase3_ablations")
SEED = 42

torch.set_num_threads(4)


def copy_clipboard(text: str):
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=text.encode("utf-8"), check=True,
    )


class FlexibleVecEnv:
    def __init__(self, prices: np.ndarray, vmult: np.ndarray, mode: str = "residual",
                 eps_r: float = 0.0, lam_smooth: float = LAMBDA_SMOOTH,
                 delta_bound: float = DELTA_BOUND, seed: int = SEED):
        # mode in {"residual", "oracle_res"}
        self.prices = prices
        self.vmult = vmult
        self.n_total = len(prices)
        self.mode = mode
        self.eps_r = eps_r
        self.lam_smooth = lam_smooth
        self.delta_bound = delta_bound
        self.num_envs = NUM_ENVS
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.idx = self.rng.integers(50, self.n_total - HORIZON - 50, size=self.num_envs)
        self.p_d = self.prices[self.idx].copy()
        self.twap = self.p_d.copy()
        self.sigma = np.full(self.num_envs, 2.5e-4, dtype=np.float64)
        self.ofi = np.zeros(self.num_envs, dtype=np.float64)
        self.f_prev = np.full(self.num_envs, F_REF, dtype=np.float64)
        return self._obs()

    def _obs(self) -> np.ndarray:
        if self.mode == "oracle_res":
            p_next = self.prices[np.minimum(self.idx + 1, self.n_total - 1)]
            sp = np.log(p_next / self.p_d) * 1e3
            return np.stack([np.abs(sp), self.sigma * 1e3, self.ofi, sp, self.f_prev * 1e2], axis=1)
        return np.stack([
            np.log(self.p_d / self.twap) * 1e3,
            self.sigma * 1e3,
            self.ofi,
            np.ones(self.num_envs, dtype=np.float64),
            self.f_prev * 1e2,
        ], axis=1)

    def step(self, delta_f: np.ndarray):
        self.idx += 1
        wrap = self.idx >= (self.n_total - 2)
        if np.any(wrap):
            self.idx[wrap] = self.rng.integers(50, self.n_total - HORIZON - 50, size=int(wrap.sum()))
            self.p_d[wrap] = self.prices[self.idx[wrap]]
            self.twap[wrap] = self.p_d[wrap]
            self.sigma[wrap] = 2.5e-4
            self.ofi[wrap] = 0.0
            self.f_prev[wrap] = F_REF

        p_c = self.prices[self.idx]
        vm = self.vmult[self.idx]
        if self.mode == "oracle_res":
            # Full-information residual backbone combines volatility + exact contemporaneous spread
            f_t = np.clip(F_REF + C_BASE * self.sigma + delta_f, F_MIN, F_MAX)
        else:
            f_t = np.clip(F_REF + C_BASE * self.sigma + delta_f, F_MIN, F_MAX)

        p_new, net_lvr_nom, dir_arb = kkt_step_vec(self.p_d, p_c, f_t)
        if self.eps_r > 0.0:
            sgn = np.sign(p_c - self.p_d)
            _, net_lvr_rob, _ = kkt_step_vec(self.p_d, p_c * np.exp(sgn * self.eps_r), f_t)
        else:
            net_lvr_rob = net_lvr_nom

        v_ret = V0_RATIO * vm * np.exp(-ETA * np.maximum(0.0, f_t - F_REF))
        rew = (f_t * v_ret - net_lvr_rob - self.lam_smooth * np.abs(f_t - self.f_prev)) * REWARD_SCALE

        ret_dex = np.log(p_new / self.p_d)
        self.p_d = p_new
        self.twap = 0.935 * self.twap + 0.065 * p_new
        self.sigma = 0.935 * self.sigma + 0.065 * np.abs(ret_dex)
        self.ofi = 0.75 * self.ofi + 0.25 * dir_arb
        self.f_prev = f_t
        return self._obs(), rew.astype(np.float32)


def train_flexible(prices: np.ndarray, vmult: np.ndarray, mode: str,
                   eps_r_bps: float, eps_s: float, lam_smooth: float = LAMBDA_SMOOTH,
                   delta_bound: float = DELTA_BOUND, seed: int = SEED):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = FlexibleVecEnv(prices, vmult, mode=mode, eps_r=eps_r_bps * 1e-4,
                         lam_smooth=lam_smooth, delta_bound=delta_bound, seed=seed)
    norm = RunningNormalizer(5)
    model = ActorCritic(5, mode="residual")
    opt_a = torch.optim.Adam(list(model.actor.parameters()) + [model.log_std], lr=LR_ACTOR)
    opt_c = torch.optim.Adam(model.critic.parameters(), lr=LR_CRITIC)

    obs = env.reset()
    norm.update(obs)
    for it in range(ITERS):
        frac = 1.0 - it / ITERS
        for pg in opt_a.param_groups:
            pg["lr"] = LR_ACTOR * max(0.1, frac)
        for pg in opt_c.param_groups:
            pg["lr"] = LR_CRITIC * max(0.1, frac)

        b_obs = np.zeros((HORIZON, NUM_ENVS, 5), dtype=np.float32)
        b_u = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)
        b_logp = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)
        b_rew = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)
        b_val = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)
        b_vnext = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)

        for t in range(HORIZON):
            obs_n = norm.normalize(obs).astype(np.float32)
            b_obs[t] = obs_n
            with torch.no_grad():
                mu = model.actor(torch.from_numpy(obs_n)).squeeze(-1)
                std = model.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
                dist = torch.distributions.Normal(mu, std)
                u = dist.sample()
                at = torch.tanh(u)
                df = delta_bound * at
                lp = dist.log_prob(u) - torch.log(delta_bound * torch.clamp(1.0 - at.pow(2), min=1e-6))
                val = model.critic(torch.from_numpy(obs_n)).squeeze(-1)
            b_u[t], b_logp[t], b_val[t] = u.numpy(), lp.numpy(), val.numpy()
            obs_next, rew = env.step(df.numpy().astype(np.float64))
            norm.update(obs_next)
            b_rew[t] = rew
            obs_next_n = norm.normalize(obs_next).astype(np.float32)
            if eps_s > 0.0:
                sn_t = torch.from_numpy(obs_next_n).requires_grad_(True)
                vn = model.critic(sn_t).squeeze(-1)
                grad = torch.autograd.grad(vn.sum(), sn_t)[0]
                gnorm = grad.norm(dim=-1).clamp(max=GRAD_NORM_CAP)
                b_vnext[t] = (vn.detach() - eps_s * gnorm.detach()).numpy()
            else:
                with torch.no_grad():
                    b_vnext[t] = model.critic(torch.from_numpy(obs_next_n)).squeeze(-1).numpy()
            obs = obs_next

        adv = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)
        last_gae = np.zeros(NUM_ENVS, dtype=np.float32)
        for t in reversed(range(HORIZON)):
            delta = b_rew[t] + GAMMA * b_vnext[t] - b_val[t]
            last_gae = delta + GAMMA * GAE_NU * last_gae
            adv[t] = last_gae
        ret = adv + b_val

        flat_obs = torch.from_numpy(b_obs.reshape(-1, 5))
        flat_u = torch.from_numpy(b_u.reshape(-1))
        flat_logp = torch.from_numpy(b_logp.reshape(-1))
        flat_adv = torch.from_numpy(adv.reshape(-1))
        flat_ret = torch.from_numpy(ret.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        n_s = HORIZON * NUM_ENVS
        idx_all = np.arange(n_s)
        for _ in range(PPO_EPOCHS):
            np.random.shuffle(idx_all)
            for s in range(0, n_s, MINI_BATCH):
                mb = idx_all[s:s + MINI_BATCH]
                mu = model.actor(flat_obs[mb]).squeeze(-1)
                std = model.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
                dist = torch.distributions.Normal(mu, std)
                at = torch.tanh(flat_u[mb])
                new_lp = dist.log_prob(flat_u[mb]) - torch.log(delta_bound * torch.clamp(1.0 - at.pow(2), min=1e-6))
                new_v = model.critic(flat_obs[mb]).squeeze(-1)
                ratio = (new_lp - flat_logp[mb]).exp()
                loss_a = -torch.min(ratio * flat_adv[mb], ratio.clamp(1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * flat_adv[mb]).mean() - ENT_COEF * dist.entropy().mean()
                loss_c = 0.5 * (new_v - flat_ret[mb]).pow(2).mean()

                opt_a.zero_grad()
                loss_a.backward()
                nn.utils.clip_grad_norm_(list(model.actor.parameters()) + [model.log_std], 0.5)
                opt_a.step()

                opt_c.zero_grad()
                loss_c.backward()
                nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5)
                opt_c.step()

    return model, norm, time.time() - t0


def eval_oracle_res(prices: np.ndarray, vmult: np.ndarray, np_weights, norm: RunningNormalizer,
                    delta_bound: float = 0.0060) -> dict:
    (W1, b1), (W2, b2), (W3, b3) = np_weights
    mean, inv_std = norm.mean, 1.0 / np.sqrt(norm.var + 1e-6)
    n = len(prices)
    p_d, twap, sigma, ofi, f_prev = float(prices[0]), float(prices[0]), 2.5e-4, 0.0, F_REF
    cum_pnl = peak = max_dd = tot_nlvr = tot_ret_v = tot_ref = sum_f = sum_df = 0.0
    n_days = max(1, (n - 1 + 7199) // 7200)
    daily = np.zeros(n_days, dtype=np.float64)

    for i in range(1, n):
        p_c = float(prices[i])
        sp = math.log(p_c / p_d) * 1e3
        xv = np.array([
            max(-4.0, min(4.0, (abs(sp) - mean[0]) * inv_std[0])),
            max(-4.0, min(4.0, (sigma * 1e3 - mean[1]) * inv_std[1])),
            max(-4.0, min(4.0, (ofi - mean[2]) * inv_std[2])),
            max(-4.0, min(4.0, (sp - mean[3]) * inv_std[3])),
            max(-4.0, min(4.0, (f_prev * 1e2 - mean[4]) * inv_std[4])),
        ], dtype=np.float64)
        h1 = np.maximum(0.0, W1 @ xv + b1)
        h2 = np.maximum(0.0, W2 @ h1 + b2)
        mu = float((W3 @ h2 + b3)[0])
        f_t = min(F_MAX, max(F_MIN, F_REF + C_BASE * sigma + delta_bound * math.tanh(mu)))

        one_m_f = 1.0 - f_t
        if p_c > p_d / one_m_f:
            p_new = p_c * one_m_f
            z = math.sqrt(p_new / p_d)
            nlvr = 0.5 / one_m_f * (z - 1.0) ** 2
            da = 1.0
        elif p_c < p_d * one_m_f:
            p_new = p_c / one_m_f
            w = math.sqrt(p_d / p_new)
            nlvr = 0.5 * (1.0 - 1.0 / w) ** 2
            da = -1.0
        else:
            p_new, nlvr, da = p_d, 0.0, 0.0

        v_ref = V0_RATIO * float(vmult[i])
        v_ret = v_ref * math.exp(-ETA * max(0.0, f_t - F_REF))
        spnl = f_t * v_ret - nlvr
        cum_pnl += spnl
        if cum_pnl > peak:
            peak = cum_pnl
        if peak - cum_pnl > max_dd:
            max_dd = peak - cum_pnl
        daily[min(n_days - 1, (i - 1) // 7200)] += spnl
        tot_nlvr += nlvr
        tot_ret_v += v_ret
        tot_ref += v_ref
        sum_f += f_t
        sum_df += abs(f_t - f_prev)
        ret_d = math.log(p_new / p_d)
        p_d = p_new
        twap = 0.935 * twap + 0.065 * p_new
        sigma = 0.935 * sigma + 0.065 * abs(ret_d)
        ofi = 0.75 * ofi + 0.25 * da
        f_prev = f_t

    steps = n - 1
    sh = math.sqrt(365.0) * float(np.mean(daily)) / max(float(np.std(daily, ddof=1)), 1e-12)
    return {
        "NetPnL_pct": round(cum_pnl * 100.0, 4),
        "NetLVR_pct": round(tot_nlvr * 100.0, 4),
        "MDD_pct": round(max_dd * 100.0, 4),
        "MeanFee_bps": round(sum_f / steps * 1e4, 2),
        "RVRR_pct": round(tot_ret_v / max(tot_ref, 1e-12) * 100.0, 2),
        "MAFC_bps": round(sum_df / steps * 1e4, 3),
        "Sharpe": round(sh, 2),
    }


def eval_fast_scalar(prices: np.ndarray, vmult: np.ndarray, kind: str,
                     dt_sec: float = 12.0, eta_val: float = ETA,
                     static_fee: float = F_REF, poly_w=None, mean=None, inv_std=None) -> dict:
    """Zero-allocation pure-scalar evaluator: runs 2.67M 1s blocks in ~3-4s."""
    n = len(prices)
    scale_dt = dt_sec / 12.0
    v0_dt = V0_RATIO * scale_dt
    sig_to_12 = math.sqrt(12.0 / dt_sec)
    a_tw = 1.0 - (1.0 - 0.065) ** scale_dt
    a_of = 1.0 - (1.0 - 0.25) ** scale_dt
    om_tw = 1.0 - a_tw
    om_of = 1.0 - a_of

    p_d = float(prices[0])
    twap = p_d
    sigma = 2.5e-4 / sig_to_12
    ofi = 0.0
    f_prev = static_fee if kind == "static" else F_REF

    if kind == "poly2":
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14 = [float(x) for x in poly_w]
        m0, m1, m2, m4 = float(mean[0]), float(mean[1]), float(mean[2]), float(mean[4])
        is0, is1, is2, is4 = float(inv_std[0]), float(inv_std[1]), float(inv_std[2]), float(inv_std[4])

    cum_pnl = peak = max_dd = tot_nlvr = tot_glvr = tot_ret_v = tot_ref = sum_f = sum_df = 0.0
    arb_cnt = 0
    blks_per_day = int(round(86400.0 / dt_sec))
    n_days = max(1, (n - 1 + blks_per_day - 1) // blks_per_day)
    daily = [0.0] * n_days

    p_list = prices.tolist()
    v_list = vmult.tolist()
    log = math.log
    exp = math.exp
    sqrt = math.sqrt

    for i in range(1, n):
        p_c = p_list[i]
        if kind == "static":
            f_t = static_fee
        else:
            sig_eq = sigma * sig_to_12
            f_base = F_REF + C_BASE * sig_eq
            if kind == "vol":
                f_t = F_MAX if f_base > F_MAX else (F_MIN if f_base < F_MIN else f_base)
            else:
                c0 = (log(p_d / twap) * 1e3 - m0) * is0
                c0 = 3.5 if c0 > 3.5 else (-3.5 if c0 < -3.5 else c0)
                c1 = (sig_eq * 1e3 - m1) * is1
                c1 = 3.5 if c1 > 3.5 else (-3.5 if c1 < -3.5 else c1)
                c2 = (ofi - m2) * is2
                c2 = 3.5 if c2 > 3.5 else (-3.5 if c2 < -3.5 else c2)
                c4 = (f_prev * 1e2 - m4) * is4
                c4 = 3.5 if c4 > 3.5 else (-3.5 if c4 < -3.5 else c4)
                df_p = (w0 + w1*c0 + w2*c1 + w3*c2 + w4*c4
                        + w5*c0*c0 + w6*c0*c1 + w7*c0*c2 + w8*c0*c4
                        + w9*c1*c1 + w10*c1*c2 + w11*c1*c4
                        + w12*c2*c2 + w13*c2*c4 + w14*c4*c4)
                if df_p > DELTA_BOUND:
                    df_p = DELTA_BOUND
                elif df_p < -DELTA_BOUND:
                    df_p = -DELTA_BOUND
                f_t = f_base + df_p
                if f_t > F_MAX:
                    f_t = F_MAX
                elif f_t < F_MIN:
                    f_t = F_MIN

        one_m_f = 1.0 - f_t
        if p_c > p_d / one_m_f:
            p_new = p_c * one_m_f
            z = sqrt(p_new / p_d)
            nlvr = 0.5 / one_m_f * (z - 1.0) * (z - 1.0)
            glvr = nlvr + 0.5 * f_t / one_m_f * (z - 1.0)
            da = 1.0
            arb_cnt += 1
        elif p_c < p_d * one_m_f:
            p_new = p_c / one_m_f
            w = sqrt(p_d / p_new)
            nlvr = 0.5 * (1.0 - 1.0 / w) * (1.0 - 1.0 / w)
            glvr = nlvr + 0.5 * f_t / (w * w) * (w - 1.0)
            da = -1.0
            arb_cnt += 1
        else:
            p_new = p_d
            nlvr = 0.0
            glvr = 0.0
            da = 0.0

        v_ref = v0_dt * v_list[i]
        v_ret = v_ref * exp(-eta_val * (f_t - F_REF if f_t > F_REF else 0.0))
        spnl = f_t * v_ret - nlvr
        cum_pnl += spnl
        if cum_pnl > peak:
            peak = cum_pnl
        dd = peak - cum_pnl
        if dd > max_dd:
            max_dd = dd

        d_idx = (i - 1) // blks_per_day
        if d_idx >= n_days:
            d_idx = n_days - 1
        daily[d_idx] += spnl

        tot_nlvr += nlvr
        tot_glvr += glvr
        tot_ret_v += v_ret
        tot_ref += v_ref
        sum_f += f_t
        sum_df += abs(f_t - f_prev)

        if p_new != p_d:
            ret_d = log(p_new / p_d)
            p_d = p_new
            sigma = om_tw * sigma + a_tw * (ret_d if ret_d >= 0.0 else -ret_d)
        else:
            sigma = om_tw * sigma
        twap = om_tw * twap + a_tw * p_d
        ofi = om_of * ofi + a_of * da
        f_prev = f_t

    steps = n - 1
    d_arr = np.array(daily, dtype=np.float64)
    sh = math.sqrt(365.0) * float(d_arr.mean()) / max(float(d_arr.std(ddof=1)) if n_days > 1 else 1e-12, 1e-12)
    return {
        "NetPnL_pct": round(cum_pnl * 100.0, 4),
        "NetLVR_pct": round(tot_nlvr * 100.0, 4),
        "GrossLVR_pct": round(tot_glvr * 100.0, 4),
        "MDD_pct": round(max_dd * 100.0, 4),
        "MeanFee_bps": round(sum_f / steps * 1e4, 2),
        "RVRR_pct": round(tot_ret_v / max(tot_ref, 1e-12) * 100.0, 2),
        "MAFC_bps": round(sum_df / steps * 1e4, 3),
        "ArbFreq_pct": round(arb_cnt / steps * 100.0, 2),
        "Sharpe": round(sh, 2),
    }


def main():
    t0 = time.time()
    ABL_DIR.mkdir(parents=True, exist_ok=True)
    p_tr, v_tr, med_vol, _ = load_months(["2024-04", "2024-05", "2024-06"])
    p_id, v_id, _, _ = load_months(["2024-09"], med_vol)
    p_ood, v_ood, _, _ = load_months(["2024-08"], med_vol)

    # Load Seed 42 JointWass_DR_PPO + Distilled Poly2 from Phase 3 main
    dr_ckpt = torch.load(MAIN_DIR / "JointWass_DR_PPO_seed42.pt", weights_only=False)
    dr_norm = RunningNormalizer(5)
    dr_norm.load_state_dict(dr_ckpt["norm"])
    poly_w = np.array(dr_ckpt["poly_w"], dtype=np.float64)
    dr_mean = dr_norm.mean
    dr_inv_std = 1.0 / np.sqrt(dr_norm.var + 1e-6)

    # ------------------------------------------------------------------
    # 1. RESIDUAL ORACLE PPO UPPER BOUND (fixes Direct Oracle OOD clamp)
    # ------------------------------------------------------------------
    ora_p = ABL_DIR / "oracle_res_seed42.json"
    if ora_p.exists():
        ora_res = json.loads(ora_p.read_text(encoding="utf-8"))
        print("[SKIP] Oracle_ResPPO loaded from cache")
    else:
        print("\n=== 1. Training Residual Oracle PPO (Non-Saturating Upper Bound) ===", flush=True)
        mdl_o, norm_o, el = train_flexible(p_tr, v_tr, mode="oracle_res", eps_r_bps=0.0, eps_s=0.0, delta_bound=0.0060, seed=SEED)
        np_wo = mdl_o.extract_numpy_actor()
        ora_res = {
            "train_sec": round(el, 1),
            "ID_Sep": eval_oracle_res(p_id, v_id, np_wo, norm_o, delta_bound=0.0060),
            "OOD_Aug": eval_oracle_res(p_ood, v_ood, np_wo, norm_o, delta_bound=0.0060),
        }
        ora_p.write_text(json.dumps(ora_res, indent=2), encoding="utf-8")
        print(f"  -> {el:.1f}s | ID={ora_res['ID_Sep']['NetPnL_pct']:+.4f}% | OOD={ora_res['OOD_Aug']['NetPnL_pct']:+.4f}% (LVR={ora_res['OOD_Aug']['NetLVR_pct']:.4f}%)")

    # ------------------------------------------------------------------
    # 2. SECTION 4.7.3: CONSISTENT PARETO FRONTIER AT c* = 20.0
    # ------------------------------------------------------------------
    print("\n=== 2. Section 4.7.3: Wasserstein Radius Pareto Sweep @ c* = 20.0 ===", flush=True)
    pareto_rows = []
    for eps_bps in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        tag = f"{eps_bps:.1f}".replace(".", "p")
        p_file = ABL_DIR / f"pareto_c20_eps_{tag}.json"
        if p_file.exists():
            row = json.loads(p_file.read_text(encoding="utf-8"))
            print(f"  [SKIP] eps_r={eps_bps:.1f}bp loaded")
        elif eps_bps in (0.0, 1.0):
            # Reuse exact Seed 42 trained models from Phase 3 main
            src_name = "Vanilla_ResPPO_seed42.json" if eps_bps == 0.0 else "JointWass_DR_PPO_seed42.json"
            d = json.loads((MAIN_DIR / src_name).read_text(encoding="utf-8"))
            row = {
                "eps_r_bps": eps_bps,
                "ID_NetPnL_pct": d["ID_Sep_NetPnL_pct"], "ID_NetLVR_pct": d["ID_Sep_NetLVR_pct"],
                "ID_MeanFee_bps": d["ID_Sep_MeanFee_bps"],
                "OOD_NetPnL_pct": d["OOD_Aug_NetPnL_pct"], "OOD_NetLVR_pct": d["OOD_Aug_NetLVR_pct"],
                "OOD_MDD_pct": d["OOD_Aug_MDD_pct"], "OOD_MeanFee_bps": d["OOD_Aug_MeanFee_bps"],
                "OOD_Sharpe": d["OOD_Aug_Sharpe"], "Spoof_NetPnL_pct": d["OOD_Spoof_NetPnL_pct"],
            }
            p_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"  [REUSE] eps_r={eps_bps:.1f}bp from Phase 3 main")
        else:
            print(f"  [TRAIN] eps_r={eps_bps:.1f}bp @ c*=20.0 ...", flush=True)
            mdl, nrm, el = train_flexible(p_tr, v_tr, mode="residual", eps_r_bps=eps_bps, eps_s=EPS_S_OPT, seed=SEED)
            np_w = mdl.extract_numpy_actor()
            m_id, _, _ = evaluate_policy(p_id, v_id, kind="residual", np_weights=np_w, norm=nrm)
            m_ood, _, _ = evaluate_policy(p_ood, v_ood, kind="residual", np_weights=np_w, norm=nrm)
            m_sp, _, _ = evaluate_policy(p_ood, v_ood, kind="residual", np_weights=np_w, norm=nrm, spoof=True)
            row = {
                "eps_r_bps": eps_bps, "train_sec": round(el, 1),
                "ID_NetPnL_pct": m_id["NetPnL_pct"], "ID_NetLVR_pct": m_id["NetLVR_pct"],
                "ID_MeanFee_bps": m_id["MeanFee_bps"],
                "OOD_NetPnL_pct": m_ood["NetPnL_pct"], "OOD_NetLVR_pct": m_ood["NetLVR_pct"],
                "OOD_MDD_pct": m_ood["MDD_pct"], "OOD_MeanFee_bps": m_ood["MeanFee_bps"],
                "OOD_Sharpe": m_ood["Sharpe"], "Spoof_NetPnL_pct": m_sp["NetPnL_pct"],
            }
            p_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"    -> {el:.1f}s | ID={row['ID_NetPnL_pct']:+.4f}% | OOD={row['OOD_NetPnL_pct']:+.4f}% (LVR={row['OOD_NetLVR_pct']:.4f}%) | Spoof={row['Spoof_NetPnL_pct']:+.4f}%")
        pareto_rows.append(row)
    pd.DataFrame(pareto_rows).to_csv("results/phase3_pareto_c20.csv", index=False)

    # ------------------------------------------------------------------
    # 3. SECTION 4.7.1a: ACTION SMOOTHING SENSITIVITY (LAMBDA)
    # ------------------------------------------------------------------
    print("\n=== 3. Section 4.7.1a: Action Smoothing Sensitivity (lambda) ===", flush=True)
    lam_rows = []
    for lam in [0.0, 1e-6, 3e-6, 1e-5, 3e-5]:
        tag = f"{lam:.0e}".replace("+", "").replace("-", "m")
        l_file = ABL_DIR / f"lambda_{tag}.json"
        if l_file.exists():
            row = json.loads(l_file.read_text(encoding="utf-8"))
            print(f"  [SKIP] lambda={lam:.0e} loaded")
        elif abs(lam - LAMBDA_SMOOTH) < 1e-12:
            d = json.loads((MAIN_DIR / "JointWass_DR_PPO_seed42.json").read_text(encoding="utf-8"))
            row = {
                "lambda": lam,
                "ID_NetPnL_pct": d["ID_Sep_NetPnL_pct"], "ID_MAFC_bps": d["ID_Sep_MAFC_bps"],
                "OOD_NetPnL_pct": d["OOD_Aug_NetPnL_pct"], "OOD_NetLVR_pct": d["OOD_Aug_NetLVR_pct"],
                "OOD_MAFC_bps": d["OOD_Aug_MAFC_bps"], "OOD_MeanFee_bps": d["OOD_Aug_MeanFee_bps"],
            }
            l_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"  [REUSE] lambda={lam:.0e} from Phase 3 main")
        else:
            print(f"  [TRAIN] lambda={lam:.0e} ...", flush=True)
            mdl, nrm, el = train_flexible(p_tr, v_tr, mode="residual", eps_r_bps=1.0, eps_s=EPS_S_OPT, lam_smooth=lam, seed=SEED)
            np_w = mdl.extract_numpy_actor()
            m_id, _, _ = evaluate_policy(p_id, v_id, kind="residual", np_weights=np_w, norm=nrm)
            m_ood, _, _ = evaluate_policy(p_ood, v_ood, kind="residual", np_weights=np_w, norm=nrm)
            row = {
                "lambda": lam, "train_sec": round(el, 1),
                "ID_NetPnL_pct": m_id["NetPnL_pct"], "ID_MAFC_bps": m_id["MAFC_bps"],
                "OOD_NetPnL_pct": m_ood["NetPnL_pct"], "OOD_NetLVR_pct": m_ood["NetLVR_pct"],
                "OOD_MAFC_bps": m_ood["MAFC_bps"], "OOD_MeanFee_bps": m_ood["MeanFee_bps"],
            }
            l_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"    -> {el:.1f}s | OOD PnL={row['OOD_NetPnL_pct']:+.4f}% | OOD MAFC={row['OOD_MAFC_bps']:.3f}bp")
        lam_rows.append(row)
    pd.DataFrame(lam_rows).to_csv("results/phase3_sensitivity_lambda.csv", index=False)

    # ------------------------------------------------------------------
    # 4. SECTION 4.7.1b: ZERO-SHOT RETAIL ELASTICITY SENSITIVITY (ETA)
    # ------------------------------------------------------------------
    print("\n=== 4. Section 4.7.1b: Zero-Shot Retail Elasticity Misspecification (eta) ===", flush=True)
    eta_rows = []
    for eta_v in [400.0, 600.0, 810.0, 1000.0, 1200.0]:
        r_s5 = eval_fast_scalar(p_ood, v_ood, "static", 12.0, eta_v, 0.0005)
        r_s30 = eval_fast_scalar(p_ood, v_ood, "static", 12.0, eta_v, 0.0030)
        r_vol = eval_fast_scalar(p_ood, v_ood, "vol", 12.0, eta_v)
        r_dr = eval_fast_scalar(p_ood, v_ood, "poly2", 12.0, eta_v, poly_w=poly_w, mean=dr_mean, inv_std=dr_inv_std)
        eta_rows.append({
            "eta": eta_v,
            "Static5_OOD_PnL": r_s5["NetPnL_pct"],
            "Static30_OOD_PnL": r_s30["NetPnL_pct"],
            "VolHook_OOD_PnL": r_vol["NetPnL_pct"],
            "DR_Poly2_OOD_PnL": r_dr["NetPnL_pct"],
            "DR_Poly2_RVRR": r_dr["RVRR_pct"],
        })
    pd.DataFrame(eta_rows).to_csv("results/phase3_sensitivity_eta.csv", index=False)

    # ------------------------------------------------------------------
    # 5. SECTION 4.7.2: L1 (12s) vs L2 (2s, 1s) LATENCY ABLATION (FULL AUG 2024)
    # ------------------------------------------------------------------
    print("\n=== 5. Section 4.7.2: L1 (12s) vs L2 (2s / 1s) Confirmation Latency (Full Aug 2024) ===", flush=True)
    lat_rows = []
    for freq_tag, dt_s in [("12s", 12.0), ("2s", 2.0), ("1s", 1.0)]:
        df_m = pd.read_parquet(MON_DIR / f"ETHUSDC_{freq_tag}_2024-08.parquet").sort_index()
        pr = df_m["close"].to_numpy(dtype=np.float64)
        qv = df_m["quote_vol"].to_numpy(dtype=np.float64)
        med_dt = med_vol * (dt_s / 12.0)
        vm = np.sqrt(np.clip(qv / med_dt, 0.25, 9.0))
        print(f"  [LATENCY] {freq_tag:3s} ({len(pr):,} blocks) ...", flush=True)
        for mname, knd, sf in [
            ("Static_5bp", "static", 0.0005),
            ("Static_30bp", "static", 0.0030),
            ("CalibVolHook(c=20)", "vol", F_REF),
            ("Distilled_ResPoly2", "poly2", F_REF),
        ]:
            m = eval_fast_scalar(pr, vm, knd, dt_sec=dt_s, eta_val=ETA, static_fee=sf,
                                 poly_w=poly_w, mean=dr_mean, inv_std=dr_inv_std)
            lat_rows.append({"Latency": freq_tag, "dt_sec": dt_s, "Blocks": len(pr), "Model": mname, **m})
    pd.DataFrame(lat_rows).to_csv("results/phase3_latency_l1_l2.csv", index=False)

    # ------------------------------------------------------------------
    # SUMMARY REPORT TO CLIPBOARD
    # ------------------------------------------------------------------
    lines = [
        f"=== PHASE 3 ABLATIONS, SENSITIVITY & L1/L2 LATENCY COMPLETE ({time.time() - t0:.1f}s) ===",
        "",
        "--- 1. NON-SATURATING RESIDUAL ORACLE PPO UPPER BOUND (Seed 42) ---",
        f"ID (Sep 2024) : NetPnL={ora_res['ID_Sep']['NetPnL_pct']:+.4f}% | NetLVR={ora_res['ID_Sep']['NetLVR_pct']:.4f}% | MDD={ora_res['ID_Sep']['MDD_pct']:.4f}% | Fee={ora_res['ID_Sep']['MeanFee_bps']:.2f}bp | Sharpe={ora_res['ID_Sep']['Sharpe']:.2f}",
        f"OOD (Aug 2024): NetPnL={ora_res['OOD_Aug']['NetPnL_pct']:+.4f}% | NetLVR={ora_res['OOD_Aug']['NetLVR_pct']:.4f}% | MDD={ora_res['OOD_Aug']['MDD_pct']:.4f}% | Fee={ora_res['OOD_Aug']['MeanFee_bps']:.2f}bp | Sharpe={ora_res['OOD_Aug']['Sharpe']:.2f}",
        "",
        "--- 2. SECTION 4.7.3: PARETO FRONTIER @ c* = 20.0 (Seed 42) ---",
        "eps_r(bp) | ID_PnL%  ID_LVR%  ID_Fee | OOD_PnL% OOD_LVR% OOD_MDD% OOD_Fee Sharpe | Spoof_PnL%",
        "-" * 95,
    ]
    for r in pareto_rows:
        lines.append(
            f"{r['eps_r_bps']:9.1f} | {r['ID_NetPnL_pct']:+7.4f} {r['ID_NetLVR_pct']:8.4f} {r['ID_MeanFee_bps']:6.2f} | "
            f"{r['OOD_NetPnL_pct']:+8.4f} {r['OOD_NetLVR_pct']:8.4f} {r['OOD_MDD_pct']:8.4f} {r['OOD_MeanFee_bps']:7.2f} {r['OOD_Sharpe']:6.2f} | {r['Spoof_NetPnL_pct']:+10.4f}"
        )

    lines.extend([
        "",
        "--- 3. SECTION 4.7.1a: ACTION SMOOTHING SENSITIVITY (lambda, OOD Aug 2024) ---",
        "lambda  | ID_PnL%  ID_MAFC(bp) | OOD_PnL% OOD_LVR% OOD_MAFC(bp) OOD_Fee(bp)",
        "-" * 76,
    ])
    for r in lam_rows:
        lines.append(
            f"{r['lambda']:7.0e} | {r['ID_NetPnL_pct']:+7.4f} {r['ID_MAFC_bps']:11.3f} | "
            f"{r['OOD_NetPnL_pct']:+8.4f} {r['OOD_NetLVR_pct']:8.4f} {r['OOD_MAFC_bps']:12.3f} {r['OOD_MeanFee_bps']:11.2f}"
        )

    lines.extend([
        "",
        "--- 4. SECTION 4.7.1b: ZERO-SHOT RETAIL ELASTICITY MISSPECIFICATION (eta, OOD Aug 2024) ---",
        "eta    | Static5_PnL% | Static30_PnL% | VolHook(c=20)_PnL% | DR_Poly2_PnL% | DR_Poly2_RVRR%",
        "-" * 92,
    ])
    for r in eta_rows:
        lines.append(
            f"{r['eta']:6.0f} | {r['Static5_OOD_PnL']:+12.4f} | {r['Static30_OOD_PnL']:+13.4f} | "
            f"{r['VolHook_OOD_PnL']:+18.4f} | {r['DR_Poly2_OOD_PnL']:+13.4f} | {r['DR_Poly2_RVRR']:13.2f}%"
        )

    lines.extend([
        "",
        "--- 5. SECTION 4.7.2: BLOCKCHAIN LATENCY REGIMES (L1 12s vs L2 2s / 1s, FULL AUG 2024) ---",
        "Cadence | Model              | NetPnL%  | NetLVR%  | GrossLVR% | MDD%    | MeanFee(bp) | ArbFreq% | Sharpe",
        "-" * 106,
    ])
    for r in lat_rows:
        lines.append(
            f"{r['Latency']:7s} | {r['Model']:18s} | {r['NetPnL_pct']:+8.4f} | {r['NetLVR_pct']:8.4f} | "
            f"{r['GrossLVR_pct']:9.4f} | {r['MDD_pct']:7.4f} | {r['MeanFee_bps']:11.2f} | {r['ArbFreq_pct']:8.2f} | {r['Sharpe']:6.2f}"
        )
    lines.append("-" * 106)
    lines.append("Saved CSVs: phase3_pareto_c20.csv, phase3_sensitivity_lambda.csv, phase3_sensitivity_eta.csv, phase3_latency_l1_l2.csv")

    report = "\n".join(lines)
    print("\n" + report)
    copy_clipboard(report)
    print("\n>>> COPIED TO CLIPBOARD — Just press Ctrl+V <<<")


if __name__ == "__main__":
    main()
