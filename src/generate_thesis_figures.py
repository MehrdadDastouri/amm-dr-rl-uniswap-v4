import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FIG_DIR = pathlib.Path("figures")
FIG_DIR.mkdir(exist_ok=True)

COLORS = {
    "Static_5bp": "#7f7f7f",
    "Static_30bp": "#bcbd22",
    "CalibVolHook(c=20)": "#1f77b4",
    "Direct_Vanilla_PPO": "#d62728",
    "Vanilla_ResPPO": "#ff7f0e",
    "JointWass_DR_PPO": "#2ca02c",
    "Distilled_ResPoly2": "#9467bd",
    "Oracle_PPO_UpperBound": "#17becf",
}

# =====================================================================
# FIGURE 4.1: Cumulative Daily Net LP PnL (%) — ID (Sep) vs OOD (Aug)
# =====================================================================
curves = json.loads(pathlib.Path("results/phase3_daily_curves.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
plot_models = [
    ("Static_5bp", "Static 5 bps", "--", 1.6),
    ("Static_30bp", "Static 30 bps", ":", 1.6),
    ("CalibVolHook(c=20)", "Calib. Vol Hook (c*=20)", "-.", 1.8),
    ("Direct_Vanilla_PPO", "Direct Vanilla PPO", "--", 1.7),
    ("Vanilla_ResPPO", "Vanilla Res-PPO (ε=0)", "-", 1.7),
    ("JointWass_DR_PPO", "Joint-Wass DR-PPO (εr=1bp)", "-", 2.3),
    ("Distilled_ResPoly2", "Distilled Res-Poly2 (<2k gas)", ":", 2.1),
]
for ax, (reg_key, title) in zip(axes, [
    ("ID_Sep", "(a) In-Distribution Test: September 2024 (216k Blocks)"),
    ("OOD_Aug", "(b) Out-of-Distribution Flash Crash: August 2024 (223.2k Blocks)"),
]):
    for mkey, lbl, ls, lw in plot_models:
        if mkey in curves[reg_key]:
            y = np.cumsum(curves[reg_key][mkey]) * 100.0
            x = np.arange(1, len(y) + 1)
            ax.plot(x, y, label=lbl, color=COLORS[mkey], linestyle=ls, linewidth=lw)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    if reg_key == "OOD_Aug":
        ax.axvline(5, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.7)
        ax.text(5.4, ax.get_ylim()[0] + 0.04, "Aug 5 Crash\n(379.5 bp jump)", fontsize=8, color="#b22222")
    ax.set_title(title)
    ax.set_xlabel("Calendar Day of Month")
    ax.set_ylabel("Cumulative Net LP PnL (% of V_virt)")
axes[0].legend(loc="upper left", frameon=True, framealpha=0.92)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_1_equity_curves.png")
plt.close(fig)

# =====================================================================
# FIGURE 4.2: Block-by-Block Aug 5 Flash-Crash Microstructure Trace
# =====================================================================
tr = pd.read_csv("results/phase3_flash_crash_trace.csv")
t_min = (tr["block_idx"] - tr["block_idx"].iloc[0]) * 12.0 / 60.0  # minutes across 400 blocks (~80 min)

fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6), sharex=True)
# Panel 1: CEX Price & On-Chain Volatility
ax1 = axes[0]
ax1.plot(t_min, tr["p_cex"], color="#1f77b4", linewidth=1.8, label="Binance ETH/USDC Spot ($)")
ax1.set_ylabel("ETH/USDC Price ($)", color="#1f77b4")
ax1.set_title("August 5, 2024 Flash-Crash Microstructure Dynamics (400-Block Window, 12s Cadence)")
ax1b = ax1.twinx()
ax1b.fill_between(t_min, 0, tr["sigma_bps"], color="#ff7f0e", alpha=0.25, label="On-Chain EMA Volatility σ (bp)")
ax1b.set_ylabel("Endogenous σ (bps)", color="#cc5500")
ax1b.grid(False)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1b.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

# Panel 2: Dynamic Fee Trajectories
ax2 = axes[1]
ax2.plot(t_min, tr["fee_Static_5bp"], color=COLORS["Static_5bp"], ls="--", lw=1.4, label="Static 5 bps")
ax2.plot(t_min, tr["fee_CalibVolHook(c=20)"], color=COLORS["CalibVolHook(c=20)"], ls="-.", lw=1.6, label="Calib. Vol Hook (c*=20)")
ax2.plot(t_min, tr["fee_Direct_Vanilla_PPO"], color=COLORS["Direct_Vanilla_PPO"], ls="--", lw=1.5, label="Direct Vanilla PPO (saturates)")
ax2.plot(t_min, tr["fee_JointWass_DR_PPO"], color=COLORS["JointWass_DR_PPO"], ls="-", lw=2.2, label="Joint-Wass DR-PPO (Teacher)")
ax2.plot(t_min, tr["fee_Distilled_ResPoly2"], color=COLORS["Distilled_ResPoly2"], ls=":", lw=2.0, label="Distilled Res-Poly2 (15-coeff)")
ax2.set_ylabel("Pool Fee f_t (bps)")
ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

# Panel 3: Cumulative Window Net PnL (bps of V_virt)
ax3 = axes[2]
for mkey, lbl, ls, lw in [
    ("Static_5bp", "Static 5 bps", "--", 1.5),
    ("Direct_Vanilla_PPO", "Direct Vanilla PPO", "--", 1.6),
    ("CalibVolHook(c=20)", "Calib. Vol Hook (c*=20)", "-.", 1.7),
    ("JointWass_DR_PPO", "Joint-Wass DR-PPO", "-", 2.2),
    ("Distilled_ResPoly2", "Distilled Res-Poly2", ":", 2.0),
]:
    col = f"pnl_{mkey}"
    if col in tr.columns:
        ax3.plot(t_min, tr[col].cumsum(), color=COLORS[mkey], ls=ls, lw=lw, label=lbl)
ax3.axhline(0.0, color="black", lw=0.8, alpha=0.6)
ax3.set_ylabel("Cum. Window Net PnL (bps)")
ax3.set_xlabel("Elapsed Time in Flash-Crash Window (Minutes)")
ax3.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_2_flash_crash_trace.png")
plt.close(fig)

# =====================================================================
# FIGURE 4.3: Joint-Wasserstein Pareto Frontier @ c* = 20.0
# =====================================================================
par = pd.read_csv("results/phase3_pareto_c20.csv")
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

ax = axes[0]
sc = ax.plot(par["OOD_NetLVR_pct"], par["OOD_NetPnL_pct"], "o-", color="#2ca02c", lw=2.2, ms=7, label="OOD Nominal Net PnL")
ax.plot(par["OOD_NetLVR_pct"], par["Spoof_NetPnL_pct"], "s--", color="#9467bd", lw=1.9, ms=6, label="OOD Adversarial Spoof PnL")
for _, r in par.iterrows():
    off_y = 0.0005 if r["eps_r_bps"] not in (1.5, 2.0) else -0.0010
    ax.annotate(f"εr={r['eps_r_bps']:.1f}bp", (r["OOD_NetLVR_pct"], r["OOD_NetPnL_pct"]),
                xytext=(4, 6 if off_y > 0 else -13), textcoords="offset points", fontsize=8)
ax.axvspan(0.1916, 0.1922, color="#2ca02c", alpha=0.14, label="Pareto Sweet Spot (1.0–1.5 bp)")
ax.invert_xaxis()
ax.set_title("(a) OOD Robustness–Efficiency Pareto Frontier (Aug 2024)")
ax.set_xlabel("OOD Net LVR (% of V_virt)  [Lower / Right is Safer →]")
ax.set_ylabel("OOD Net LP PnL (% of V_virt)")
ax.legend(loc="lower left", frameon=True)

ax = axes[1]
ax.plot(par["eps_r_bps"], par["ID_NetPnL_pct"], "o-", color="#1f77b4", lw=2.0, label="ID Net PnL % (Sep 2024)")
ax.set_xlabel("Wasserstein Adverse-Return Radius ε_r (bps)")
ax.set_ylabel("ID Net LP PnL (%)", color="#1f77b4")
ax.set_title("(b) Conservatism Horizon: ID PnL vs. Mean Fee")
ax2 = ax.twinx()
ax2.plot(par["eps_r_bps"], par["OOD_MeanFee_bps"], "d--", color="#d62728", lw=1.8, label="OOD Mean Fee (bps)")
ax2.plot(par["eps_r_bps"], par["ID_MeanFee_bps"], "^:", color="#ff7f0e", lw=1.7, label="ID Mean Fee (bps)")
ax2.set_ylabel("Mean Dynamic Fee (bps)", color="#d62728")
ax2.grid(False)
l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1 + l2, lb1 + lb2, loc="center right", frameon=True)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_3_pareto_frontier.png")
plt.close(fig)

# =====================================================================
# FIGURE 4.4: Blockchain Confirmation Latency Ablation (L1 12s vs L2 2s/1s)
# =====================================================================
lat = pd.read_csv("results/phase3_latency_l1_l2.csv")
cadences = ["12s", "2s", "1s"]
cad_labels = ["L1 Mainnet (12s)\n223.2k blocks", "L2 Rollup (2s)\n1.34M blocks", "Fast L2 (1s)\n2.68M blocks"]
m_order = ["Static_5bp", "Static_30bp", "CalibVolHook(c=20)", "Distilled_ResPoly2"]
m_labels = ["Static 5 bps", "Static 30 bps", "Calib. Vol Hook", "Distilled Res-Poly2"]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
x = np.arange(len(cadences))
w = 0.19

for idx, (m, ml) in enumerate(zip(m_order, m_labels)):
    sub = lat[lat["Model"] == m].set_index("Latency").loc[cadences]
    vals_pnl = sub["NetPnL_pct"].to_numpy()
    vals_lvr = sub["NetLVR_pct"].to_numpy()
    vals_sh = sub["Sharpe"].to_numpy()
    b1 = axes[0].bar(x + (idx - 1.5) * w, vals_pnl, width=w, label=ml, color=COLORS[m], edgecolor="black", linewidth=0.5)
    b2 = axes[1].bar(x + (idx - 1.5) * w, vals_lvr, width=w, label=ml, color=COLORS[m], edgecolor="black", linewidth=0.5)
    if m == "Distilled_ResPoly2":
        for rect, sh in zip(b1, vals_sh):
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008,
                         f"SR={sh:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#4b0082")

axes[0].axhline(0.0, color="black", lw=0.8)
axes[0].set_xticks(x)
axes[0].set_xticklabels(cad_labels)
axes[0].set_ylabel("OOD Net LP PnL (% of V_virt)")
axes[0].set_title("(a) OOD Net LP PnL Across L1 / L2 Block Times")
axes[0].set_ylim(-0.18, 0.23)
axes[0].legend(loc="lower right", frameon=True)

axes[1].set_xticks(x)
axes[1].set_xticklabels(cad_labels)
axes[1].set_ylabel("OOD Net LVR (% of V_virt)")
axes[1].set_title("(b) Discrete-Block Net LVR Compression (Aug 2024)")
axes[1].legend(loc="upper right", frameon=True)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_4_latency_l1_l2.png")
plt.close(fig)

# =====================================================================
# FIGURE 4.5: Sensitivity to Retail Elasticity (eta) & Smoothing (lambda)
# =====================================================================
eta_df = pd.read_csv("results/phase3_sensitivity_eta.csv")
lam_df = pd.read_csv("results/phase3_sensitivity_lambda.csv")

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
ax = axes[0]
ax.plot(eta_df["eta"], eta_df["Static5_OOD_PnL"], "--", color=COLORS["Static_5bp"], lw=1.7, label="Static 5 bps")
ax.plot(eta_df["eta"], eta_df["Static30_OOD_PnL"], "s:", color=COLORS["Static_30bp"], lw=1.8, label="Static 30 bps")
ax.plot(eta_df["eta"], eta_df["VolHook_OOD_PnL"], "^-.", color=COLORS["CalibVolHook(c=20)"], lw=1.9, label="Calib. Vol Hook (c*=20)")
ax.plot(eta_df["eta"], eta_df["DR_Poly2_OOD_PnL"], "o-", color=COLORS["Distilled_ResPoly2"], lw=2.3, label="Distilled Res-Poly2 (Zero-Shot)")
ax.axvline(810.0, color="black", ls=":", lw=1.1, alpha=0.7)
ax.text(822, 0.36, "Calibrated\nη = 810", fontsize=8)
ax.axhline(0.0, color="black", lw=0.7)
ax.set_title("(a) Zero-Shot Retail Elasticity Misspecification (OOD Aug)")
ax.set_xlabel("True Market Retail Fee Elasticity η")
ax.set_ylabel("OOD Net LP PnL (% of V_virt)")
ax.legend(loc="upper right", frameon=True)

ax = axes[1]
lam_labels = ["0", "1e-6", "3e-6\n(locked)", "1e-5", "3e-5"]
xi = np.arange(len(lam_df))
ax.plot(xi, lam_df["OOD_NetPnL_pct"], "o-", color="#2ca02c", lw=2.2, label="OOD Net PnL (%)")
ax.set_xticks(xi)
ax.set_xticklabels(lam_labels)
ax.set_xlabel("Action Smoothing Penalty λ")
ax.set_ylabel("OOD Net LP PnL (%)", color="#2ca02c")
ax.set_title("(b) Action Smoothing Trade-Off (PnL vs. MAFC)")
ax2 = ax.twinx()
ax2.bar(xi, lam_df["OOD_MAFC_bps"], width=0.38, color="#ff7f0e", alpha=0.32, edgecolor="#cc5500", label="OOD MAFC (bps/block)")
ax2.set_ylabel("Mean Abs. Fee Change MAFC (bps)", color="#cc5500")
ax2.grid(False)
l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1 + l2, lb1 + lb2, loc="lower left", frameon=True)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_5_sensitivity_eta_lambda.png")
plt.close(fig)

# =====================================================================
# FIGURE 4.6: Multi-Seed Stress Audit (Nominal, Spoofing, Router Cliff)
# =====================================================================
raw = pd.read_csv("results/phase3_main_per_seed.csv")
aud_models = [
    ("Static_5bp", "Static\n5 bps"),
    ("CalibVolHook(c=20)", "Calib. Vol\nHook"),
    ("Direct_Vanilla_PPO", "Direct\nVanilla PPO"),
    ("Vanilla_ResPPO", "Vanilla\nRes-PPO"),
    ("JointWass_DR_PPO", "Joint-Wass\nDR-PPO"),
    ("Distilled_ResPoly2", "Distilled\nRes-Poly2"),
]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

x = np.arange(len(aud_models))
w = 0.26
nom_m, nom_s, sp_m, sp_s, cl_m, cl_s = [], [], [], [], [], []
for mk, _ in aud_models:
    sub = raw[raw["Model"] == mk]
    nom_m.append(sub["OOD_Aug_NetPnL_pct"].mean())
    nom_s.append(sub["OOD_Aug_NetPnL_pct"].std(ddof=1) if len(sub) > 1 else 0.0)
    sp_m.append(sub["OOD_Spoof_NetPnL_pct"].mean())
    sp_s.append(sub["OOD_Spoof_NetPnL_pct"].std(ddof=1) if len(sub) > 1 else 0.0)
    cl_m.append(sub["OOD_Cliff15_NetPnL_pct"].mean())
    cl_s.append(sub["OOD_Cliff15_NetPnL_pct"].std(ddof=1) if len(sub) > 1 else 0.0)

ax = axes[0]
ax.bar(x - w, nom_m, yerr=nom_s, width=w, capsize=3, color="#2ca02c", edgecolor="black", lw=0.5, label="OOD Nominal (Aug)")
ax.bar(x, sp_m, yerr=sp_s, width=w, capsize=3, color="#9467bd", edgecolor="black", lw=0.5, label="OOD Adversarial Spoofing")
ax.bar(x + w, cl_m, yerr=cl_s, width=w, capsize=3, color="#ff7f0e", edgecolor="black", lw=0.5, label="OOD Router Cliff (15 bp)")
ax.axhline(0.0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels([lb for _, lb in aud_models], fontsize=8.5)
ax.set_ylabel("OOD Net LP PnL (% of V_virt)")
ax.set_title("(a) OOD Resilience Under Spoofing & Routing Cliffs (3 Seeds)")
ax.legend(loc="lower right", frameon=True)

# Panel (b): Multi-seed OOD Net LVR vs Net PnL scatter with teacher->distilled parity
ax = axes[1]
for mk, lbl in [
    ("CalibVolHook(c=20)", "Calib. Vol Hook (c*=20)"),
    ("Direct_Vanilla_PPO", "Direct Vanilla PPO"),
    ("Vanilla_ResPPO", "Vanilla Res-PPO"),
    ("JointWass_DR_PPO", "Joint-Wass DR-PPO (Teacher)"),
    ("Distilled_ResPoly2", "Distilled Res-Poly2 (<2k gas)"),
]:
    sub = raw[raw["Model"] == mk]
    marker = "*" if mk == "Distilled_ResPoly2" else ("D" if mk == "JointWass_DR_PPO" else "o")
    sz = 120 if mk in ("Distilled_ResPoly2", "JointWass_DR_PPO") else 65
    ax.scatter(sub["OOD_Aug_NetLVR_pct"], sub["OOD_Aug_NetPnL_pct"], s=sz, marker=marker,
               color=COLORS[mk], edgecolors="black", linewidths=0.6, alpha=0.9, label=lbl)
ax.invert_xaxis()
ax.set_xlabel("OOD Net LVR (% of V_virt)  [Lower / Right is Better →]")
ax.set_ylabel("OOD Net LP PnL (% of V_virt)")
ax.set_title("(b) Per-Seed Consistency & Neural-to-Poly2 Parity (3 Seeds)")
ax.legend(loc="lower left", frameon=True, fontsize=8)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_6_security_and_distillation.png")
plt.close(fig)

# =====================================================================
# INSPECT DISTILLED COEFFS + DOCX STRUCTURE OF CH4, CH5, APPENDIX B
# =====================================================================
hook = json.loads(pathlib.Path("results/phase3_distilled_hook_coeffs.json").read_text(encoding="utf-8"))
lines = [
    "=== 6 PUBLICATION-GRADE 300-DPI FIGURES GENERATED ===",
]
for f in sorted(FIG_DIR.glob("fig4_*.png")):
    lines.append(f"  [OK] {f} ({f.stat().st_size / 1024:.1f} KB)")

lines.extend([
    "",
    "=== LOCKED 15-COEFFICIENT DISTILLED POLY2 HOOK (SEED 42) ===",
    f"c_base={hook['c_base']} | f_ref={hook['f_ref_bps']}bp | delta_bound=±{hook['delta_bound_bps']}bp | ID_MAE={hook['id_mae_bps']}bp | OOD_MAE={hook['ood_mae_bps']}bp | OOD_P95={hook['ood_p95_bps']}bp",
    f"norm_mean={[round(x, 5) for x in hook['norm_mean']]}",
    f"norm_std ={[round(x, 5) for x in hook['norm_std']]}",
    "coeffs   =" + json.dumps(hook["coefficients"]),
    "",
])
print("\n".join(lines))
