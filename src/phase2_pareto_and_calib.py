import json
import math
import pathlib
import subprocess
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ============================================================================
# EMPIRICALLY CALIBRATED ETHEREUM MAINNET UNISWAP V3 PARAMETERS (APR-JUL 2024)
# ============================================================================
V0_RATIO = 1.87e-5       # Empirical 5bp pool retail_vol_per_block / median V_virt
ETA = 810.0              # Empirical V_virt-normalized retail fee elasticity (5bp vs 30bp)
F_REF = 0.0005           # 5 bps competitive anchor
F_MIN = 0.0005           # Pareto-dominance lower bound (5 bps)
F_MAX = 0.0100           # 100 bps upper bound
DELTA_BOUND = 0.0025     # ±25 bps residual neural bound
LAMBDA_SMOOTH = 3.0e-6   # Unscaled L1 fee smoothing penalty (~3% of 5bp block rev per 1bp move)
REWARD_SCALE = 1.0e7     # RL numerical reward scaling

# PPO Hyperparameters (locked v4 architecture)
SEED = 42
NUM_ENVS = 32
HORIZON = 256
ITERS = 65               # 532,480 block transitions per agent (~55-65s on CPU)
PPO_EPOCHS = 5
MINI_BATCH = 512
GAMMA = 0.995
GAE_NU = 0.95
CLIP_EPS = 0.20
ENT_COEF = 5e-4
LOG_STD_INIT = -2.2
LOG_STD_MIN, LOG_STD_MAX = -3.0, -1.4
LR_ACTOR, LR_CRITIC = 3e-4, 8e-4
GRAD_NORM_CAP = 15.0
EPS_S_NOMINAL = 0.015
EPS_R_GRID_BPS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]

MON_DIR = pathlib.Path("data/monthly")
OUT_DIR = pathlib.Path("results/phase2_pareto")
OUT_CSV = pathlib.Path("results/phase2_pareto_grid.csv")

torch.set_num_threads(4)


def copy_clipboard(text: str):
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=text.encode("utf-8"), check=True,
    )


def load_months(months: list[str], med_vol: float | None = None):
    dfs = [pd.read_parquet(MON_DIR / f"ETHUSDC_12s_{m}.parquet") for m in months]
    df = pd.concat(dfs).sort_index()
    prices = df["close"].to_numpy(dtype=np.float64)
    qvol = df["quote_vol"].to_numpy(dtype=np.float64)
    if med_vol is None:
        med_vol = float(np.median(qvol[qvol > 0]))
    vmult = np.sqrt(np.clip(qvol / med_vol, 0.25, 9.0))
    return prices, vmult, med_vol


def kkt_step_vec(p_d: np.ndarray, p_c: np.ndarray, f_t: np.ndarray):
    one_m_f = 1.0 - f_t
    buy_mask = p_c > (p_d / one_m_f)
    sell_mask = p_c < (p_d * one_m_f)

    p_new = p_d.copy()
    net_lvr = np.zeros_like(p_d)
    dir_arb = np.zeros_like(p_d)

    if np.any(buy_mask):
        pn = p_c[buy_mask] * one_m_f[buy_mask]
        z = np.sqrt(pn / p_d[buy_mask])
        p_new[buy_mask] = pn
        net_lvr[buy_mask] = 0.5 / one_m_f[buy_mask] * (z - 1.0) ** 2
        dir_arb[buy_mask] = 1.0

    if np.any(sell_mask):
        pn = p_c[sell_mask] / one_m_f[sell_mask]
        w = np.sqrt(p_d[sell_mask] / pn)
        p_new[sell_mask] = pn
        net_lvr[sell_mask] = 0.5 * (1.0 - 1.0 / w) ** 2
        dir_arb[sell_mask] = -1.0

    return p_new, net_lvr, dir_arb


class RunningNormalizer:
    def __init__(self, dim: int = 5):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_cnt = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * b_cnt / tot
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        M2 = m_a + m_b + delta * delta * self.count * b_cnt / tot
        self.mean = new_mean
        self.var = M2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clamp: float = 4.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-6), -clamp, clamp)

    def state_dict(self):
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": float(self.count)}

    def load_state_dict(self, d):
        self.mean = np.array(d["mean"], dtype=np.float64)
        self.var = np.array(d["var"], dtype=np.float64)
        self.count = float(d["count"])


class VecAMMEnv:
    def __init__(self, prices: np.ndarray, vmult: np.ndarray, c_base: float,
                 eps_r: float = 0.0, num_envs: int = NUM_ENVS, seed: int = SEED):
        self.prices = prices
        self.vmult = vmult
        self.n_total = len(prices)
        self.c_base = c_base
        self.eps_r = eps_r
        self.num_envs = num_envs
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
        return np.stack([
            np.log(self.p_d / self.twap) * 1e3,
            self.sigma * 1e3,
            self.ofi,
            np.ones(self.num_envs, dtype=np.float64),
            self.f_prev * 1e2,
        ], axis=1)

    def step(self, delta_f: np.ndarray):
        self.idx += 1
        # Wrap safely if near end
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
        f_t = np.clip(F_REF + self.c_base * self.sigma + delta_f, F_MIN, F_MAX)

        # Nominal transition for endogenous on-chain state
        p_new, net_lvr_nom, dir_arb = kkt_step_vec(self.p_d, p_c, f_t)

        # Adversarial return-shock reward (Joint 1-Wasserstein budget eps_r)
        if self.eps_r > 0.0:
            sgn = np.sign(p_c - self.p_d)
            p_c_adv = p_c * np.exp(sgn * self.eps_r)
            _, net_lvr_rob, _ = kkt_step_vec(self.p_d, p_c_adv, f_t)
        else:
            net_lvr_rob = net_lvr_nom

        v_ret = V0_RATIO * vm * np.exp(-ETA * np.maximum(0.0, f_t - F_REF))
        ret_rev = f_t * v_ret
        smooth_pen = LAMBDA_SMOOTH * np.abs(f_t - self.f_prev)
        rew = (ret_rev - net_lvr_rob - smooth_pen) * REWARD_SCALE

        ret_dex = np.log(p_new / self.p_d)
        self.p_d = p_new
        self.twap = 0.935 * self.twap + 0.065 * p_new
        self.sigma = 0.935 * self.sigma + 0.065 * np.abs(ret_dex)
        self.ofi = 0.75 * self.ofi + 0.25 * dir_arb
        self.f_prev = f_t
        return self._obs(), rew.astype(np.float32)


class ResidualActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 5):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.log_std = nn.Parameter(torch.tensor([LOG_STD_INIT], dtype=torch.float32))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
        # Small init on actor final layer so policy starts cleanly near calibrated Vol Hook
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)

    def get_action_and_value(self, x: torch.Tensor, u: torch.Tensor | None = None):
        mu = self.actor(x).squeeze(-1)
        log_std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        if u is None:
            u = dist.sample()
        a_tanh = torch.tanh(u)
        delta_f = DELTA_BOUND * a_tanh
        log_prob = dist.log_prob(u) - torch.log(DELTA_BOUND * torch.clamp(1.0 - a_tanh.pow(2), min=1e-6))
        entropy = dist.entropy()
        val = self.critic(x).squeeze(-1)
        return u, delta_f, log_prob, entropy, val

    def extract_numpy_actor(self):
        layers = [m for m in self.actor if isinstance(m, nn.Linear)]
        return [(m.weight.detach().numpy().astype(np.float64),
                 m.bias.detach().numpy().astype(np.float64)) for m in layers]


def train_dr_ppo(prices: np.ndarray, vmult: np.ndarray, c_base: float,
                 eps_r_bps: float, seed: int = SEED):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    eps_r = eps_r_bps * 1e-4
    eps_s = EPS_S_NOMINAL if eps_r_bps > 0.0 else 0.0

    env = VecAMMEnv(prices, vmult, c_base=c_base, eps_r=eps_r, num_envs=NUM_ENVS, seed=seed)
    norm = RunningNormalizer(5)
    model = ResidualActorCritic(5)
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
        b_vnext_rob = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)

        for t in range(HORIZON):
            obs_n = norm.normalize(obs).astype(np.float32)
            b_obs[t] = obs_n
            with torch.no_grad():
                u, df, lp, _, val = model.get_action_and_value(torch.from_numpy(obs_n))
            b_u[t] = u.numpy()
            b_logp[t] = lp.numpy()
            b_val[t] = val.numpy()

            obs_next, rew = env.step(df.numpy().astype(np.float64))
            norm.update(obs_next)
            b_rew[t] = rew

            obs_next_n = norm.normalize(obs_next).astype(np.float32)
            if eps_s > 0.0:
                sn_t = torch.from_numpy(obs_next_n).requires_grad_(True)
                vn = model.critic(sn_t).squeeze(-1)
                grad = torch.autograd.grad(vn.sum(), sn_t)[0]
                gnorm = grad.norm(dim=-1).clamp(max=GRAD_NORM_CAP)
                b_vnext_rob[t] = (vn.detach() - eps_s * gnorm.detach()).numpy()
            else:
                with torch.no_grad():
                    b_vnext_rob[t] = model.critic(torch.from_numpy(obs_next_n)).squeeze(-1).numpy()
            obs = obs_next

        # Robust GAE
        adv = np.zeros((HORIZON, NUM_ENVS), dtype=np.float32)
        last_gae = np.zeros(NUM_ENVS, dtype=np.float32)
        for t in reversed(range(HORIZON)):
            delta = b_rew[t] + GAMMA * b_vnext_rob[t] - b_val[t]
            last_gae = delta + GAMMA * GAE_NU * last_gae
            adv[t] = last_gae
        ret = adv + b_val

        flat_obs = torch.from_numpy(b_obs.reshape(-1, 5))
        flat_u = torch.from_numpy(b_u.reshape(-1))
        flat_logp = torch.from_numpy(b_logp.reshape(-1))
        flat_adv = torch.from_numpy(adv.reshape(-1))
        flat_ret = torch.from_numpy(ret.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        n_samples = HORIZON * NUM_ENVS
        idx_all = np.arange(n_samples)
        for _ in range(PPO_EPOCHS):
            np.random.shuffle(idx_all)
            for s in range(0, n_samples, MINI_BATCH):
                mb = idx_all[s:s + MINI_BATCH]
                _, _, new_lp, ent, new_v = model.get_action_and_value(flat_obs[mb], flat_u[mb])
                ratio = (new_lp - flat_logp[mb]).exp()
                pg1 = ratio * flat_adv[mb]
                pg2 = ratio.clamp(1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * flat_adv[mb]
                loss_a = -torch.min(pg1, pg2).mean() - ENT_COEF * ent.mean()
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


def evaluate_policy(prices: np.ndarray, vmult: np.ndarray, mode: str,
                    c_base: float = 0.0, static_fee: float = F_REF,
                    np_weights=None, norm: RunningNormalizer | None = None,
                    spoof: bool = False, cliff12: bool = False) -> dict:
    n = len(prices)
    p_d = float(prices[0])
    twap = p_d
    sigma = 2.5e-4
    ofi = 0.0
    f_prev = static_fee if mode == "static" else F_REF

    if mode == "mlp":
        (W1, b1), (W2, b2), (W3, b3) = np_weights
        mean = norm.mean
        inv_std = 1.0 / np.sqrt(norm.var + 1e-6)

    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    tot_net_lvr = 0.0
    tot_gross_lvr = 0.0
    tot_ret_vol = 0.0
    tot_ret_ref = 0.0
    sum_fee = 0.0
    sum_df = 0.0

    # Daily PnL buckets (7200 blocks/day at 12s)
    blks_per_day = 7200
    n_days = max(1, n // blks_per_day)
    daily_pnl = np.zeros(n_days, dtype=np.float64)

    for i in range(1, n):
        # Compute fee f_t from strictly endogenous state (optionally spoofed)
        if mode == "static":
            f_t = static_fee
        else:
            s0 = math.log(p_d / twap) * 1e3
            s1 = sigma * 1e3
            s2 = ofi
            sig_obs = sigma
            if spoof:
                s0 *= 0.70
                s1 *= 0.75
                sig_obs = sigma * 0.75
                if s2 > 0.0:
                    s2 = max(-1.0, s2 - 0.35)
                elif s2 < 0.0:
                    s2 = min(1.0, s2 + 0.35)

            f_base = F_REF + c_base * sig_obs
            if mode == "vol":
                f_t = min(F_MAX, max(F_MIN, f_base))
            else:
                x0 = max(-4.0, min(4.0, (s0 - mean[0]) * inv_std[0]))
                x1 = max(-4.0, min(4.0, (s1 - mean[1]) * inv_std[1]))
                x2 = max(-4.0, min(4.0, (s2 - mean[2]) * inv_std[2]))
                x3 = max(-4.0, min(4.0, (1.0 - mean[3]) * inv_std[3]))
                x4 = max(-4.0, min(4.0, (f_prev * 1e2 - mean[4]) * inv_std[4]))
                x_vec = np.array([x0, x1, x2, x3, x4], dtype=np.float64)
                h1 = np.maximum(0.0, W1 @ x_vec + b1)
                h2 = np.maximum(0.0, W2 @ h1 + b2)
                mu = float((W3 @ h2 + b3)[0])
                delta_f = DELTA_BOUND * math.tanh(mu)
                f_t = min(F_MAX, max(F_MIN, f_base + delta_f))

        # Exact KKT arbitrageur response
        p_c = float(prices[i])
        one_m_f = 1.0 - f_t
        if p_c > p_d / one_m_f:
            p_new = p_c * one_m_f
            z = math.sqrt(p_new / p_d)
            net_lvr = 0.5 / one_m_f * (z - 1.0) ** 2
            arb_fee = 0.5 * f_t / one_m_f * (z - 1.0)
            gross_lvr = net_lvr + arb_fee
            dir_arb = 1.0
        elif p_c < p_d * one_m_f:
            p_new = p_c / one_m_f
            w = math.sqrt(p_d / p_new)
            net_lvr = 0.5 * (1.0 - 1.0 / w) ** 2
            arb_fee = 0.5 * f_t / (w * w) * (w - 1.0)
            gross_lvr = net_lvr + arb_fee
            dir_arb = -1.0
        else:
            p_new = p_d
            net_lvr = 0.0
            gross_lvr = 0.0
            dir_arb = 0.0

        # Retail volume (smooth exponential or 12bp aggregator routing cliff)
        v_ref = V0_RATIO * float(vmult[i])
        if cliff12:
            arg = min(60.0, max(-60.0, 3500.0 * (f_t - 0.0012)))
            v_ret = v_ref / (1.0 + math.exp(arg))
        else:
            v_ret = v_ref * math.exp(-ETA * max(0.0, f_t - F_REF))

        step_pnl = f_t * v_ret - net_lvr
        cum_pnl += step_pnl
        if cum_pnl > peak_pnl:
            peak_pnl = cum_pnl
        dd = peak_pnl - cum_pnl
        if dd > max_dd:
            max_dd = dd

        d_idx = min(n_days - 1, (i - 1) // blks_per_day)
        daily_pnl[d_idx] += step_pnl

        tot_net_lvr += net_lvr
        tot_gross_lvr += gross_lvr
        tot_ret_vol += v_ret
        tot_ret_ref += v_ref
        sum_fee += f_t
        sum_df += abs(f_t - f_prev)

        # Endogenous state update
        ret_dex = math.log(p_new / p_d)
        p_d = p_new
        twap = 0.935 * twap + 0.065 * p_new
        sigma = 0.935 * sigma + 0.065 * abs(ret_dex)
        ofi = 0.75 * ofi + 0.25 * dir_arb
        f_prev = f_t

    steps = n - 1
    d_std = float(np.std(daily_pnl, ddof=1)) if n_days > 1 else 1e-12
    sharpe = (math.sqrt(365.0) * float(np.mean(daily_pnl)) / max(d_std, 1e-12))
    return {
        "MeanFee_bps": round(sum_fee / steps * 1e4, 2),
        "NetPnL_pct": round(cum_pnl * 100.0, 4),
        "NetLVR_pct": round(tot_net_lvr * 100.0, 4),
        "GrossLVR_pct": round(tot_gross_lvr * 100.0, 4),
        "MDD_pct": round(max_dd * 100.0, 4),
        "RVRR_pct": round(tot_ret_vol / max(tot_ret_ref, 1e-12) * 100.0, 2),
        "MAFC_bps": round(sum_df / steps * 1e4, 3),
        "Sharpe": round(sharpe, 2),
    }


def main():
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Loading 6-Month Strict Chronological Splits (Apr-Sep 2024) ===")
    p_tr, v_tr, med_vol = load_months(["2024-04", "2024-05", "2024-06"])
    p_val, v_val, _ = load_months(["2024-07"], med_vol)
    p_ood, v_ood, _ = load_months(["2024-08"], med_vol)
    p_id, v_id, _ = load_months(["2024-09"], med_vol)
    print(f"Train(Apr-Jun)={len(p_tr):,} | Val(Jul)={len(p_val):,} | OOD(Aug)={len(p_ood):,} | ID(Sep)={len(p_id):,} | med_vol=${med_vol:,.1f}")

    # 1. Calibrate c_base strictly on Validation (July 2024)
    print("\n=== Step 1: Calibrating Endogenous Vol Hook Slope c_base on Val (2024-07) ===")
    best_c, best_val_pnl = 5.0, -1e9
    c_grid_lines = []
    for c in [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]:
        r_val = evaluate_policy(p_val, v_val, mode="vol", c_base=c)
        c_grid_lines.append(f"  c_base={c:4.1f} -> Val NetPnL={r_val['NetPnL_pct']:+.4f}% | NetLVR={r_val['NetLVR_pct']:.4f}% | MeanFee={r_val['MeanFee_bps']:.2f}bp")
        print(c_grid_lines[-1])
        if r_val["NetPnL_pct"] > best_val_pnl:
            best_val_pnl = r_val["NetPnL_pct"]
            best_c = c
    print(f"Selected c_base* = {best_c:.1f} (strictly on Val 2024-07)")

    # 2. Evaluate Baselines (Static 5/30/100 + Calibrated Vol Hook)
    regimes = [
        ("Val_Jul", p_val, v_val, False, False),
        ("ID_Sep", p_id, v_id, False, False),
        ("OOD_Aug", p_ood, v_ood, False, False),
        ("OOD_Spoof", p_ood, v_ood, True, False),
        ("OOD_Cliff12", p_ood, v_ood, False, True),
    ]
    rows = []
    baselines = [
        ("Static_5bp", "static", 0.0, 0.0005),
        ("Static_30bp", "static", 0.0, 0.0030),
        ("Static_100bp", "static", 0.0, 0.0100),
        (f"CalibVolHook(c={best_c:.0f})", "vol", best_c, F_REF),
    ]
    for name, mode, cb, sf in baselines:
        row = {"Model": name, "eps_r_bps": -1.0}
        for rname, pr, vm, sp, cl in regimes:
            m = evaluate_policy(pr, vm, mode=mode, c_base=cb, static_fee=sf, spoof=sp, cliff12=cl)
            for k, v in m.items():
                row[f"{rname}_{k}"] = v
        rows.append(row)

    # 3. Resumable Joint-Wasserstein eps_r Pareto Sweep (seed 42)
    print("\n=== Step 2: Resumable Joint-Wasserstein eps_r Pareto Sweep (Seed 42) ===")
    for eps_bps in EPS_R_GRID_BPS:
        tag = f"{eps_bps:.1f}".replace(".", "p")
        res_p = OUT_DIR / f"res_eps_{tag}.json"
        mdl_p = OUT_DIR / f"model_eps_{tag}.pt"
        name = "Vanilla_ResPPO(eps=0.0)" if eps_bps == 0.0 else f"DR_PPO(eps_r={eps_bps:.1f}bp)"

        if res_p.exists():
            row = json.loads(res_p.read_text(encoding="utf-8"))
            print(f"  [SKIP] {name} loaded from cache")
        else:
            print(f"  [TRAIN] {name} ...", flush=True)
            model, norm, elapsed = train_dr_ppo(p_tr, v_tr, c_base=best_c, eps_r_bps=eps_bps, seed=SEED)
            torch.save({"actor_critic": model.state_dict(), "norm": norm.state_dict(),
                        "c_base": best_c, "eps_r_bps": eps_bps, "seed": SEED}, mdl_p)
            np_w = model.extract_numpy_actor()
            row = {"Model": name, "eps_r_bps": eps_bps, "train_sec": round(elapsed, 1)}
            for rname, pr, vm, sp, cl in regimes:
                m = evaluate_policy(pr, vm, mode="mlp", c_base=best_c, np_weights=np_w, norm=norm, spoof=sp, cliff12=cl)
                for k, v in m.items():
                    row[f"{rname}_{k}"] = v
            res_p.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"    -> done in {elapsed:.1f}s | ID={row['ID_Sep_NetPnL_pct']:+.4f}% | OOD={row['OOD_Aug_NetPnL_pct']:+.4f}% (LVR={row['OOD_Aug_NetLVR_pct']:.4f}%) | Spoof={row['OOD_Spoof_NetPnL_pct']:+.4f}% | Cliff={row['OOD_Cliff12_NetPnL_pct']:+.4f}%", flush=True)
        rows.append(row)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)

    # Compact thesis-ready summary report
    lines = [
        "=== PHASE 2: EMPIRICALLY CALIBRATED 6-MONTH PARETO FRONTIER (V0=1.87e-5, ETA=810) ===",
        f"Splits: Train=Apr-Jun(655k) | Val=Jul(223k) | OOD=Aug(223k) | ID=Sep(216k) | c_base*={best_c:.1f} | TotalTime={time.time()-t_all:.1f}s",
        "",
        "Model                    | Val_PnL% | ID_PnL%  ID_LVR%  ID_Fee | OOD_PnL% OOD_LVR% OOD_MDD% OOD_Fee | Spoof_PnL% | Cliff12_PnL%",
        "-" * 124,
    ]
    for r in rows:
        lines.append(
            f"{r['Model']:24s} | {r['Val_Jul_NetPnL_pct']:+8.4f} | "
            f"{r['ID_Sep_NetPnL_pct']:+8.4f} {r['ID_Sep_NetLVR_pct']:7.4f} {r['ID_Sep_MeanFee_bps']:6.2f} | "
            f"{r['OOD_Aug_NetPnL_pct']:+8.4f} {r['OOD_Aug_NetLVR_pct']:8.4f} {r['OOD_Aug_MDD_pct']:8.4f} {r['OOD_Aug_MeanFee_bps']:7.2f} | "
            f"{r['OOD_Spoof_NetPnL_pct']:+10.4f} | {r['OOD_Cliff12_NetPnL_pct']:+12.4f}"
        )
    lines.append("-" * 124)
    lines.append(f"Saved full metrics -> {OUT_CSV}")

    report = "\n".join(lines)
    print("\n" + report)
    copy_clipboard(report)
    print("\n>>> COPIED TO CLIPBOARD — Just press Ctrl+V <<<")


if __name__ == "__main__":
    main()
