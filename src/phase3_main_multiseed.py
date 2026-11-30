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
# LOCKED EMPIRICALLY CALIBRATED PARAMETERS (ETHEREUM MAINNET UNISWAP V3)
# ============================================================================
V0_RATIO = 1.87e-5       # Empirical 5bp pool retail_vol_per_block / median V_virt
ETA = 810.0              # Empirical V_virt-normalized retail fee elasticity
C_BASE = 20.0            # True uncapped optimum on Val (2024-07)
F_REF = 0.0005           # 5 bps
F_MIN = 0.0005           # 5 bps Pareto dominance floor
F_MAX = 0.0100           # 100 bps ceiling
DELTA_BOUND = 0.0025     # ±25 bps residual bound
LAMBDA_SMOOTH = 3.0e-6   # L1 fee smoothing penalty
REWARD_SCALE = 1.0e7

# PPO Hyperparameters (locked v4 architecture)
SEEDS = [42, 101, 2026]
NUM_ENVS = 32
HORIZON = 256
ITERS = 60               # 491,520 block transitions per agent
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
EPS_R_OPT_BPS = 1.0
EPS_S_OPT = 0.015

MON_DIR = pathlib.Path("data/monthly")
OUT_DIR = pathlib.Path("results/phase3_main")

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
    ts = df.index
    if med_vol is None:
        med_vol = float(np.median(qvol[qvol > 0]))
    vmult = np.sqrt(np.clip(qvol / med_vol, 0.25, 9.0))
    return prices, vmult, med_vol, ts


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
        self.mean = self.mean + delta * b_cnt / tot
        M2 = self.var * self.count + b_var * b_cnt + delta * delta * self.count * b_cnt / tot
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
    def __init__(self, prices: np.ndarray, vmult: np.ndarray, mode: str = "residual",
                 eps_r: float = 0.0, num_envs: int = NUM_ENVS, seed: int = 42):
        # mode in {"residual", "direct", "oracle"}
        self.prices = prices
        self.vmult = vmult
        self.n_total = len(prices)
        self.mode = mode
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
        if self.mode == "oracle":
            # Full-information theoretical upper bound observes contemporaneous CEX-DEX spread before committing f_t
            p_next_cex = self.prices[np.minimum(self.idx + 1, self.n_total - 1)]
            spread = np.log(p_next_cex / self.p_d) * 1e3
            return np.stack([
                np.abs(spread),
                self.sigma * 1e3,
                self.ofi,
                spread,
                self.f_prev * 1e2,
            ], axis=1)
        return np.stack([
            np.log(self.p_d / self.twap) * 1e3,
            self.sigma * 1e3,
            self.ofi,
            np.ones(self.num_envs, dtype=np.float64),
            self.f_prev * 1e2,
        ], axis=1)

    def step(self, action_val: np.ndarray):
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
        if self.mode == "residual":
            f_t = np.clip(F_REF + C_BASE * self.sigma + action_val, F_MIN, F_MAX)
        else:
            f_t = np.clip(action_val, F_MIN, F_MAX)

        p_new, net_lvr_nom, dir_arb = kkt_step_vec(self.p_d, p_c, f_t)

        if self.eps_r > 0.0:
            sgn = np.sign(p_c - self.p_d)
            p_c_adv = p_c * np.exp(sgn * self.eps_r)
            _, net_lvr_rob, _ = kkt_step_vec(self.p_d, p_c_adv, f_t)
        else:
            net_lvr_rob = net_lvr_nom

        v_ret = V0_RATIO * vm * np.exp(-ETA * np.maximum(0.0, f_t - F_REF))
        rew = (f_t * v_ret - net_lvr_rob - LAMBDA_SMOOTH * np.abs(f_t - self.f_prev)) * REWARD_SCALE

        ret_dex = np.log(p_new / self.p_d)
        self.p_d = p_new
        self.twap = 0.935 * self.twap + 0.065 * p_new
        self.sigma = 0.935 * self.sigma + 0.065 * np.abs(ret_dex)
        self.ofi = 0.75 * self.ofi + 0.25 * dir_arb
        self.f_prev = f_t
        return self._obs(), rew.astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 5, mode: str = "residual"):
        super().__init__()
        self.mode = mode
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
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        if mode == "residual":
            nn.init.zeros_(self.actor[-1].bias)
        else:
            # Fair initialization around ~13 bps inside [5, 100] bps
            nn.init.constant_(self.actor[-1].bias, -1.2)

    def get_action_and_value(self, x: torch.Tensor, u: torch.Tensor | None = None):
        mu = self.actor(x).squeeze(-1)
        std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        dist = torch.distributions.Normal(mu, std)
        if u is None:
            u = dist.sample()
        a_tanh = torch.tanh(u)
        if self.mode == "residual":
            act = DELTA_BOUND * a_tanh
            scale = DELTA_BOUND
        else:
            half = 0.5 * (F_MAX - F_MIN)
            act = F_MIN + half * (a_tanh + 1.0)
            scale = half
        log_prob = dist.log_prob(u) - torch.log(scale * torch.clamp(1.0 - a_tanh.pow(2), min=1e-6))
        val = self.critic(x).squeeze(-1)
        return u, act, log_prob, dist.entropy(), val

    def extract_numpy_actor(self):
        layers = [m for m in self.actor if isinstance(m, nn.Linear)]
        return [(m.weight.detach().numpy().astype(np.float64),
                 m.bias.detach().numpy().astype(np.float64)) for m in layers]


def train_agent(prices: np.ndarray, vmult: np.ndarray, mode: str,
                eps_r_bps: float, eps_s: float, seed: int):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = VecAMMEnv(prices, vmult, mode=mode, eps_r=eps_r_bps * 1e-4, num_envs=NUM_ENVS, seed=seed)
    norm = RunningNormalizer(5)
    model = ActorCritic(5, mode=mode)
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
                u, act, lp, _, val = model.get_action_and_value(torch.from_numpy(obs_n))
            b_u[t], b_logp[t], b_val[t] = u.numpy(), lp.numpy(), val.numpy()
            obs_next, rew = env.step(act.numpy().astype(np.float64))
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
                _, _, new_lp, ent, new_v = model.get_action_and_value(flat_obs[mb], flat_u[mb])
                ratio = (new_lp - flat_logp[mb]).exp()
                loss_a = -torch.min(ratio * flat_adv[mb], ratio.clamp(1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * flat_adv[mb]).mean() - ENT_COEF * ent.mean()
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


def poly2_features_4(x0: float, x1: float, x2: float, x3: float) -> np.ndarray:
    return np.array([
        1.0, x0, x1, x2, x3,
        x0 * x0, x0 * x1, x0 * x2, x0 * x3,
        x1 * x1, x1 * x2, x1 * x3,
        x2 * x2, x2 * x3,
        x3 * x3,
    ], dtype=np.float64)


def distill_poly2(prices_tr: np.ndarray, np_weights, norm: RunningNormalizer, n_steps: int = 120_000):
    (W1, b1), (W2, b2), (W3, b3) = np_weights
    mean = norm.mean
    inv_std = 1.0 / np.sqrt(norm.var + 1e-6)
    step_end = min(len(prices_tr), n_steps)
    p_d = float(prices_tr[0])
    twap = p_d
    sigma = 2.5e-4
    ofi = 0.0
    f_prev = F_REF

    X_list = np.empty((step_end - 1, 15), dtype=np.float64)
    y_list = np.empty(step_end - 1, dtype=np.float64)

    for i in range(1, step_end):
        s0 = math.log(p_d / twap) * 1e3
        s1 = sigma * 1e3
        s2 = ofi
        x0 = max(-4.0, min(4.0, (s0 - mean[0]) * inv_std[0]))
        x1 = max(-4.0, min(4.0, (s1 - mean[1]) * inv_std[1]))
        x2 = max(-4.0, min(4.0, (s2 - mean[2]) * inv_std[2]))
        x3 = max(-4.0, min(4.0, (1.0 - mean[3]) * inv_std[3]))
        x4 = max(-4.0, min(4.0, (f_prev * 1e2 - mean[4]) * inv_std[4]))
        xv = np.array([x0, x1, x2, x3, x4], dtype=np.float64)
        h1 = np.maximum(0.0, W1 @ xv + b1)
        h2 = np.maximum(0.0, W2 @ h1 + b2)
        df = DELTA_BOUND * math.tanh(float((W3 @ h2 + b3)[0]))

        c0 = max(-3.5, min(3.5, x0))
        c1 = max(-3.5, min(3.5, x1))
        c2 = max(-3.5, min(3.5, x2))
        c4 = max(-3.5, min(3.5, x4))
        X_list[i - 1] = poly2_features_4(c0, c1, c2, c4)
        y_list[i - 1] = df

        f_t = min(F_MAX, max(F_MIN, F_REF + C_BASE * sigma + df))
        p_c = float(prices_tr[i])
        one_m_f = 1.0 - f_t
        if p_c > p_d / one_m_f:
            p_new, dir_arb = p_c * one_m_f, 1.0
        elif p_c < p_d * one_m_f:
            p_new, dir_arb = p_c / one_m_f, -1.0
        else:
            p_new, dir_arb = p_d, 0.0
        ret_dex = math.log(p_new / p_d)
        p_d = p_new
        twap = 0.935 * twap + 0.065 * p_new
        sigma = 0.935 * sigma + 0.065 * abs(ret_dex)
        ofi = 0.75 * ofi + 0.25 * dir_arb
        f_prev = f_t

    XtX = X_list.T @ X_list + 1.0 * np.eye(15)
    Xty = X_list.T @ y_list
    w_poly = np.linalg.solve(XtX, Xty)
    return w_poly


def evaluate_policy(prices: np.ndarray, vmult: np.ndarray, kind: str,
                    static_fee: float = F_REF, np_weights=None, norm: RunningNormalizer | None = None,
                    poly_w: np.ndarray | None = None, spoof: bool = False,
                    cliff_bps: float | None = None, trace_slice: tuple[int, int] | None = None):
    # kind in {"static", "vol", "residual", "direct", "oracle", "poly2"}
    n = len(prices)
    p_d = float(prices[0])
    twap = p_d
    sigma = 2.5e-4
    ofi = 0.0
    f_prev = static_fee if kind == "static" else F_REF

    if kind in ("residual", "direct", "oracle"):
        (W1, b1), (W2, b2), (W3, b3) = np_weights
        mean = norm.mean
        inv_std = 1.0 / np.sqrt(norm.var + 1e-6)
    elif kind == "poly2":
        mean = norm.mean
        inv_std = 1.0 / np.sqrt(norm.var + 1e-6)
        if np_weights is not None:
            (W1, b1), (W2, b2), (W3, b3) = np_weights

    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    tot_net_lvr = 0.0
    tot_gross_lvr = 0.0
    tot_ret_rev = 0.0
    tot_ret_vol = 0.0
    tot_ret_ref = 0.0
    sum_fee = 0.0
    sum_df = 0.0
    arb_blocks = 0

    blks_per_day = 7200
    n_days = max(1, (n - 1 + blks_per_day - 1) // blks_per_day)
    daily_pnl = np.zeros(n_days, dtype=np.float64)

    distill_errs = []
    trace_rows = []
    t_lo, t_hi = trace_slice if trace_slice is not None else (-1, -1)

    for i in range(1, n):
        p_c = float(prices[i])
        if kind == "static":
            f_t = static_fee
        elif kind == "oracle":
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
            f_t = F_MIN + 0.5 * (F_MAX - F_MIN) * (math.tanh(mu) + 1.0)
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

            f_base = F_REF + C_BASE * sig_obs
            if kind == "vol":
                f_t = min(F_MAX, max(F_MIN, f_base))
            else:
                x0 = max(-4.0, min(4.0, (s0 - mean[0]) * inv_std[0]))
                x1 = max(-4.0, min(4.0, (s1 - mean[1]) * inv_std[1]))
                x2 = max(-4.0, min(4.0, (s2 - mean[2]) * inv_std[2]))
                x3 = max(-4.0, min(4.0, (1.0 - mean[3]) * inv_std[3]))
                x4 = max(-4.0, min(4.0, (f_prev * 1e2 - mean[4]) * inv_std[4]))
                if kind == "poly2":
                    c0 = max(-3.5, min(3.5, x0))
                    c1 = max(-3.5, min(3.5, x1))
                    c2 = max(-3.5, min(3.5, x2))
                    c4 = max(-3.5, min(3.5, x4))
                    df_p = float(poly_w @ poly2_features_4(c0, c1, c2, c4))
                    df_p = max(-DELTA_BOUND, min(DELTA_BOUND, df_p))
                    f_t = min(F_MAX, max(F_MIN, f_base + df_p))
                    if np_weights is not None:
                        xv = np.array([x0, x1, x2, x3, x4], dtype=np.float64)
                        h1 = np.maximum(0.0, W1 @ xv + b1)
                        h2 = np.maximum(0.0, W2 @ h1 + b2)
                        df_t = DELTA_BOUND * math.tanh(float((W3 @ h2 + b3)[0]))
                        f_teacher = min(F_MAX, max(F_MIN, f_base + df_t))
                        distill_errs.append(abs(f_t - f_teacher) * 1e4)
                else:
                    xv = np.array([x0, x1, x2, x3, x4], dtype=np.float64)
                    h1 = np.maximum(0.0, W1 @ xv + b1)
                    h2 = np.maximum(0.0, W2 @ h1 + b2)
                    mu = float((W3 @ h2 + b3)[0])
                    if kind == "residual":
                        f_t = min(F_MAX, max(F_MIN, f_base + DELTA_BOUND * math.tanh(mu)))
                    else:
                        f_t = F_MIN + 0.5 * (F_MAX - F_MIN) * (math.tanh(mu) + 1.0)

        one_m_f = 1.0 - f_t
        if p_c > p_d / one_m_f:
            p_new = p_c * one_m_f
            z = math.sqrt(p_new / p_d)
            net_lvr = 0.5 / one_m_f * (z - 1.0) ** 2
            arb_fee = 0.5 * f_t / one_m_f * (z - 1.0)
            gross_lvr = net_lvr + arb_fee
            dir_arb = 1.0
            arb_blocks += 1
        elif p_c < p_d * one_m_f:
            p_new = p_c / one_m_f
            w = math.sqrt(p_d / p_new)
            net_lvr = 0.5 * (1.0 - 1.0 / w) ** 2
            arb_fee = 0.5 * f_t / (w * w) * (w - 1.0)
            gross_lvr = net_lvr + arb_fee
            dir_arb = -1.0
            arb_blocks += 1
        else:
            p_new = p_d
            net_lvr = 0.0
            gross_lvr = 0.0
            dir_arb = 0.0

        v_ref = V0_RATIO * float(vmult[i])
        if cliff_bps is not None:
            arg = min(60.0, max(-60.0, 3500.0 * (f_t - cliff_bps * 1e-4)))
            v_ret = v_ref / (1.0 + math.exp(arg))
        else:
            v_ret = v_ref * math.exp(-ETA * max(0.0, f_t - F_REF))

        ret_rev = f_t * v_ret
        step_pnl = ret_rev - net_lvr
        cum_pnl += step_pnl
        if cum_pnl > peak_pnl:
            peak_pnl = cum_pnl
        dd = peak_pnl - cum_pnl
        if dd > max_dd:
            max_dd = dd

        d_idx = min(n_days - 1, (i - 1) // blks_per_day)
        daily_pnl[d_idx] += step_pnl

        if t_lo <= i < t_hi:
            trace_rows.append((i, p_c, p_d, math.log(p_c / p_d) * 1e4, sigma * 1e4, ofi, f_t * 1e4, step_pnl * 1e4, net_lvr * 1e4))

        tot_net_lvr += net_lvr
        tot_gross_lvr += gross_lvr
        tot_ret_rev += ret_rev
        tot_ret_vol += v_ret
        tot_ret_ref += v_ref
        sum_fee += f_t
        sum_df += abs(f_t - f_prev)

        ret_dex = math.log(p_new / p_d)
        p_d = p_new
        twap = 0.935 * twap + 0.065 * p_new
        sigma = 0.935 * sigma + 0.065 * abs(ret_dex)
        ofi = 0.75 * ofi + 0.25 * dir_arb
        f_prev = f_t

    steps = n - 1
    d_mean = float(np.mean(daily_pnl))
    d_std = float(np.std(daily_pnl, ddof=1)) if n_days > 1 else 1e-12
    down = daily_pnl[daily_pnl < 0.0]
    d_down = float(np.sqrt(np.mean(down ** 2))) if len(down) > 0 else 1e-12
    metrics = {
        "MeanFee_bps": round(sum_fee / steps * 1e4, 2),
        "NetPnL_pct": round(cum_pnl * 100.0, 4),
        "NetLVR_pct": round(tot_net_lvr * 100.0, 4),
        "GrossLVR_pct": round(tot_gross_lvr * 100.0, 4),
        "RetRev_pct": round(tot_ret_rev * 100.0, 4),
        "MDD_pct": round(max_dd * 100.0, 4),
        "RVRR_pct": round(tot_ret_vol / max(tot_ret_ref, 1e-12) * 100.0, 2),
        "MAFC_bps": round(sum_df / steps * 1e4, 3),
        "ArbFreq_pct": round(arb_blocks / steps * 100.0, 2),
        "Sharpe": round(math.sqrt(365.0) * d_mean / max(d_std, 1e-12), 2),
        "Sortino": round(math.sqrt(365.0) * d_mean / max(d_down, 1e-12), 2),
    }
    if distill_errs:
        arr = np.array(distill_errs, dtype=np.float64)
        metrics["Distill_MAE_bps"] = round(float(arr.mean()), 4)
        metrics["Distill_P95_bps"] = round(float(np.percentile(arr, 95)), 4)
    return metrics, daily_pnl, trace_rows


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_tr, v_tr, med_vol, _ = load_months(["2024-04", "2024-05", "2024-06"])
    p_val, v_val, _, _ = load_months(["2024-07"], med_vol)
    p_ood, v_ood, _, ts_ood = load_months(["2024-08"], med_vol)
    p_id, v_id, _, ts_id = load_months(["2024-09"], med_vol)

    # Locate the exact 400-block peak of the Aug 5 flash crash for Figure 4.2 trace
    log_rets_ood = np.abs(np.diff(np.log(p_ood)))
    peak_i = int(np.argmax(log_rets_ood))
    crash_slice = (max(10, peak_i - 150), min(len(p_ood) - 1, peak_i + 250))
    print(f"Aug 5 crash peak block index={peak_i} ({ts_ood[peak_i]}), trace window={crash_slice}")

    regimes = [
        ("ID_Sep", p_id, v_id, False, None),
        ("OOD_Aug", p_ood, v_ood, False, None),
        ("OOD_Spoof", p_ood, v_ood, True, None),
        ("OOD_Cliff15", p_ood, v_ood, False, 15.0),
        ("OOD_Cliff20", p_ood, v_ood, False, 20.0),
    ]

    all_records = []
    daily_curves = {"ID_Sep": {}, "OOD_Aug": {}}
    crash_traces = {}

    # 1. Deterministic Baselines
    det_specs = [
        ("Static_5bp", "static", 0.0005),
        ("Static_30bp", "static", 0.0030),
        ("Static_100bp", "static", 0.0100),
        ("CalibVolHook(c=20)", "vol", F_REF),
    ]
    for name, kind, sf in det_specs:
        rec = {"Model": name, "Seed": 0}
        for rname, pr, vm, sp, cl in regimes:
            tslice = crash_slice if rname == "OOD_Aug" else None
            m, dpnl, tr = evaluate_policy(pr, vm, kind=kind, static_fee=sf, spoof=sp, cliff_bps=cl, trace_slice=tslice)
            for k, v in m.items():
                rec[f"{rname}_{k}"] = v
            if rname in daily_curves:
                daily_curves[rname][name] = dpnl.tolist()
            if tr and name in ("Static_5bp", "CalibVolHook(c=20)"):
                crash_traces[name] = tr
        all_records.append(rec)
        print(f"[BASE] {name:20s} | ID={rec['ID_Sep_NetPnL_pct']:+.4f}% | OOD={rec['OOD_Aug_NetPnL_pct']:+.4f}% (LVR={rec['OOD_Aug_NetLVR_pct']:.4f}%) | Spoof={rec['OOD_Spoof_NetPnL_pct']:+.4f}%")

    # 2. Multi-Seed RL Models (Resumable per model & seed)
    rl_specs = [
        ("Direct_Vanilla_PPO", "direct", 0.0, 0.0),
        ("Vanilla_ResPPO", "residual", 0.0, 0.0),
        ("JointWass_DR_PPO", "residual", EPS_R_OPT_BPS, EPS_S_OPT),
        ("Oracle_PPO_UpperBound", "oracle", 0.0, 0.0),
    ]

    for name, mode, er, es in rl_specs:
        for seed in SEEDS:
            res_p = OUT_DIR / f"{name}_seed{seed}.json"
            mdl_p = OUT_DIR / f"{name}_seed{seed}.pt"
            poly_p = OUT_DIR / f"Distilled_ResPoly2_seed{seed}.json"

            if res_p.exists() and (name != "JointWass_DR_PPO" or poly_p.exists()):
                rec = json.loads(res_p.read_text(encoding="utf-8"))
                print(f"[SKIP] {name:22s} seed={seed} loaded from cache")
                all_records.append(rec)
                if name == "JointWass_DR_PPO":
                    all_records.append(json.loads(poly_p.read_text(encoding="utf-8")))
                # Also reload daily curves for seed 42
                if seed == SEEDS[0]:
                    ckpt = torch.load(mdl_p, weights_only=False)
                    mdl = ActorCritic(5, mode=mode)
                    mdl.load_state_dict(ckpt["actor_critic"])
                    nrm = RunningNormalizer(5)
                    nrm.load_state_dict(ckpt["norm"])
                    np_w = mdl.extract_numpy_actor()
                    _, dp_id, _ = evaluate_policy(p_id, v_id, kind=mode, np_weights=np_w, norm=nrm)
                    _, dp_ood, tr = evaluate_policy(p_ood, v_ood, kind=mode, np_weights=np_w, norm=nrm, trace_slice=crash_slice)
                    daily_curves["ID_Sep"][name] = dp_id.tolist()
                    daily_curves["OOD_Aug"][name] = dp_ood.tolist()
                    crash_traces[name] = tr
                    if name == "JointWass_DR_PPO":
                        pw = np.array(ckpt["poly_w"], dtype=np.float64)
                        _, dp_id_p, _ = evaluate_policy(p_id, v_id, kind="poly2", np_weights=np_w, norm=nrm, poly_w=pw)
                        _, dp_ood_p, tr_p = evaluate_policy(p_ood, v_ood, kind="poly2", np_weights=np_w, norm=nrm, poly_w=pw, trace_slice=crash_slice)
                        daily_curves["ID_Sep"]["Distilled_ResPoly2"] = dp_id_p.tolist()
                        daily_curves["OOD_Aug"]["Distilled_ResPoly2"] = dp_ood_p.tolist()
                        crash_traces["Distilled_ResPoly2"] = tr_p
                continue

            print(f"[TRAIN] {name:22s} seed={seed} ...", flush=True)
            mdl, nrm, elapsed = train_agent(p_tr, v_tr, mode=mode, eps_r_bps=er, eps_s=es, seed=seed)
            np_w = mdl.extract_numpy_actor()

            rec = {"Model": name, "Seed": seed, "train_sec": round(elapsed, 1)}
            for rname, pr, vm, sp, cl in regimes:
                tslice = crash_slice if (rname == "OOD_Aug" and seed == SEEDS[0]) else None
                m, dpnl, tr = evaluate_policy(pr, vm, kind=mode, np_weights=np_w, norm=nrm, spoof=sp, cliff_bps=cl, trace_slice=tslice)
                for k, v in m.items():
                    rec[f"{rname}_{k}"] = v
                if seed == SEEDS[0] and rname in daily_curves:
                    daily_curves[rname][name] = dpnl.tolist()
                if tr:
                    crash_traces[name] = tr

            save_blob = {"actor_critic": mdl.state_dict(), "norm": nrm.state_dict(), "mode": mode, "seed": seed}
            res_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            all_records.append(rec)
            print(f"  -> {elapsed:.1f}s | ID={rec['ID_Sep_NetPnL_pct']:+.4f}% | OOD={rec['OOD_Aug_NetPnL_pct']:+.4f}% (LVR={rec['OOD_Aug_NetLVR_pct']:.4f}%, MDD={rec['OOD_Aug_MDD_pct']:.4f}%) | Spoof={rec['OOD_Spoof_NetPnL_pct']:+.4f}%", flush=True)

            # Distill Joint-Wass DR-PPO teacher into 15-coefficient O(1) bounded Poly2 hook
            if name == "JointWass_DR_PPO":
                pw = distill_poly2(p_tr, np_w, nrm, n_steps=120_000)
                save_blob["poly_w"] = pw.tolist()
                prec = {"Model": "Distilled_ResPoly2", "Seed": seed, "poly_coeffs": [round(float(x), 8) for x in pw]}
                for rname, pr, vm, sp, cl in regimes:
                    tslice = crash_slice if (rname == "OOD_Aug" and seed == SEEDS[0]) else None
                    m, dpnl, tr = evaluate_policy(pr, vm, kind="poly2", np_weights=np_w, norm=nrm, poly_w=pw, spoof=sp, cliff_bps=cl, trace_slice=tslice)
                    for k, v in m.items():
                        prec[f"{rname}_{k}"] = v
                    if seed == SEEDS[0] and rname in daily_curves:
                        daily_curves[rname]["Distilled_ResPoly2"] = dpnl.tolist()
                    if tr:
                        crash_traces["Distilled_ResPoly2"] = tr
                poly_p.write_text(json.dumps(prec, indent=2), encoding="utf-8")
                all_records.append(prec)
                print(f"  -> [DISTILL] Poly2 | ID={prec['ID_Sep_NetPnL_pct']:+.4f}% (MAE={prec['ID_Sep_Distill_MAE_bps']:.3f}bp) | OOD={prec['OOD_Aug_NetPnL_pct']:+.4f}% (MAE={prec['OOD_Aug_Distill_MAE_bps']:.3f}bp, P95={prec['OOD_Aug_Distill_P95_bps']:.3f}bp) | Spoof={prec['OOD_Spoof_NetPnL_pct']:+.4f}%", flush=True)
                if seed == SEEDS[0]:
                    feat_names = ["1", "x_twap", "x_sig", "x_ofi", "x_fprev",
                                  "x_twap^2", "x_twap*x_sig", "x_twap*x_ofi", "x_twap*x_fprev",
                                  "x_sig^2", "x_sig*x_ofi", "x_sig*x_fprev",
                                  "x_ofi^2", "x_ofi*x_fprev", "x_fprev^2"]
                    hook_spec = {
                        "c_base": C_BASE, "f_ref_bps": F_REF * 1e4, "delta_bound_bps": DELTA_BOUND * 1e4,
                        "norm_mean": nrm.mean.tolist(), "norm_std": np.sqrt(nrm.var + 1e-6).tolist(),
                        "coefficients": dict(zip(feat_names, [round(float(x), 9) for x in pw])),
                        "id_mae_bps": prec["ID_Sep_Distill_MAE_bps"], "ood_mae_bps": prec["OOD_Aug_Distill_MAE_bps"],
                        "ood_p95_bps": prec["OOD_Aug_Distill_P95_bps"],
                    }
                    pathlib.Path("results/phase3_distilled_hook_coeffs.json").write_text(json.dumps(hook_spec, indent=2), encoding="utf-8")

            torch.save(save_blob, mdl_p)

    # Save raw per-seed CSV, daily equity curves, and Aug 5 flash-crash trace
    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv("results/phase3_main_per_seed.csv", index=False)
    pathlib.Path("results/phase3_daily_curves.json").write_text(json.dumps(daily_curves), encoding="utf-8")

    if crash_traces:
        base_tr = crash_traces["Static_5bp"]
        tr_df = pd.DataFrame({
            "block_idx": [r[0] for r in base_tr],
            "p_cex": [r[1] for r in base_tr],
            "spread_bps": [r[3] for r in base_tr],
            "sigma_bps": [r[4] for r in base_tr],
            "ofi": [r[5] for r in base_tr],
        })
        for mname, rows_t in crash_traces.items():
            tr_df[f"fee_{mname}"] = [r[6] for r in rows_t]
            tr_df[f"pnl_{mname}"] = [r[7] for r in rows_t]
            tr_df[f"lvr_{mname}"] = [r[8] for r in rows_t]
        tr_df.to_csv("results/phase3_flash_crash_trace.csv", index=False)

    # Aggregate Mean ± Std summary table
    order = [
        "Static_5bp", "Static_30bp", "Static_100bp", "CalibVolHook(c=20)",
        "Direct_Vanilla_PPO", "Vanilla_ResPPO", "JointWass_DR_PPO",
        "Distilled_ResPoly2", "Oracle_PPO_UpperBound",
    ]
    def fmt(vals, dec=4, sign=False):
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        fstr = f"{m:+.{dec}f}" if sign else f"{m:.{dec}f}"
        return f"{fstr}±{s:.{dec}f}" if len(vals) > 1 else f"{fstr}      "

    lines = [
        "=== PHASE 3 FINAL MULTI-SEED BENCHMARK (3 SEEDS: 42, 101, 2026 | V0=1.87e-5, ETA=810, c*=20.0) ===",
        f"Total Elapsed: {time.time() - t0:.1f}s | Splits: Train=Apr-Jun(655k) | Val=Jul(223k) | ID=Sep(216k) | OOD=Aug(223k)",
        "",
        "--- TABLE 4.3: IN-DISTRIBUTION TEST (SEPTEMBER 2024, 216,000 BLOCKS) ---",
        "Model                 | NetPnL (%)       | NetLVR (%)     | MDD (%)        | MeanFee(bp) | RVRR(%) | MAFC(bp) | Sharpe",
        "-" * 118,
    ]
    for mname in order:
        sub = df_raw[df_raw["Model"] == mname]
        lines.append(
            f"{mname:21s} | {fmt(sub['ID_Sep_NetPnL_pct'],4,True):16s} | {fmt(sub['ID_Sep_NetLVR_pct'],4):14s} | "
            f"{fmt(sub['ID_Sep_MDD_pct'],4):14s} | {sub['ID_Sep_MeanFee_bps'].mean():11.2f} | "
            f"{sub['ID_Sep_RVRR_pct'].mean():7.2f} | {sub['ID_Sep_MAFC_bps'].mean():8.3f} | {sub['ID_Sep_Sharpe'].mean():6.2f}"
        )

    lines.extend([
        "",
        "--- TABLE 4.4: OUT-OF-DISTRIBUTION FLASH-CRASH TEST (AUGUST 2024, 223,200 BLOCKS) ---",
        "Model                 | OOD NetPnL (%)   | OOD NetLVR (%) | OOD MDD (%)    | MeanFee(bp) | RVRR(%) | Sharpe | Spoof PnL (%)    | Cliff15 PnL% | Cliff20 PnL%",
        "-" * 155,
    ])
    for mname in order:
        sub = df_raw[df_raw["Model"] == mname]
        lines.append(
            f"{mname:21s} | {fmt(sub['OOD_Aug_NetPnL_pct'],4,True):16s} | {fmt(sub['OOD_Aug_NetLVR_pct'],4):14s} | "
            f"{fmt(sub['OOD_Aug_MDD_pct'],4):14s} | {sub['OOD_Aug_MeanFee_bps'].mean():11.2f} | "
            f"{sub['OOD_Aug_RVRR_pct'].mean():7.2f} | {sub['OOD_Aug_Sharpe'].mean():6.2f} | "
            f"{fmt(sub['OOD_Spoof_NetPnL_pct'],4,True):16s} | {sub['OOD_Cliff15_NetPnL_pct'].mean():+12.4f} | {sub['OOD_Cliff20_NetPnL_pct'].mean():+12.4f}"
        )

    psub = df_raw[df_raw["Model"] == "Distilled_ResPoly2"]
    lines.extend([
        "-" * 155,
        f"Distillation Fidelity (15-coeff Poly2 vs Neural Teacher, 3 seeds): "
        f"ID MAE={psub['ID_Sep_Distill_MAE_bps'].mean():.3f}±{psub['ID_Sep_Distill_MAE_bps'].std(ddof=1):.3f} bp (P95={psub['ID_Sep_Distill_P95_bps'].mean():.3f} bp) | "
        f"OOD MAE={psub['OOD_Aug_Distill_MAE_bps'].mean():.3f}±{psub['OOD_Aug_Distill_MAE_bps'].std(ddof=1):.3f} bp (P95={psub['OOD_Aug_Distill_P95_bps'].mean():.3f} bp)",
        "Saved: results/phase3_main_per_seed.csv, results/phase3_distilled_hook_coeffs.json, results/phase3_daily_curves.json, results/phase3_flash_crash_trace.csv",
    ])

    report = "\n".join(lines)
    print("\n" + report)
    copy_clipboard(report)
    print("\n>>> COPIED TO CLIPBOARD — Just press Ctrl+V <<<")


if __name__ == "__main__":
    main()
