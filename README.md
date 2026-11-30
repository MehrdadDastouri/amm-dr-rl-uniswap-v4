# Distributionally Robust Reinforcement Learning for Dynamic Fee Mechanisms in Automated Market Makers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24700405.svg)](https://doi.org/10.5281/zenodo.24700405)

[![Paper](https://img.shields.io/badge/Working%20Paper-PDF-b31b1b.svg)](paper/Dastouri_2026_AMM_DR_RL_Working_Paper.pdf)
[![Monograph](https://img.shields.io/badge/Technical%20Monograph-73p%20PDF-1f3864.svg)](available upon request via email)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--7959--770X-A6CE39.svg)](https://orcid.org/0009-0003-7959-770X)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![SSRN](https://img.shields.io/badge/SSRN-7755523-blue.svg)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7755523)

**Author:** Mehrdad Dastouri (Independent Researcher)  
**Contact:** `s.dastouri@alumni.sbu.ac.ir` | [ORCID](https://orcid.org/0009-0003-7959-770X)

---

## Overview

This repository provides the simulation engine, mainnet calibration pipeline, training code, and reproducible empirical benchmarks for:

> **Distributionally Robust Reinforcement Learning for Dynamic Fee Mechanisms under Non-Stationary Order Flow in Automated Market Makers** (Working Paper, 2026).

We formulate oracle-free dynamic swap-fee control for **Uniswap v4 `beforeSwap` hooks** as a strictly endogenous Robust Markov Decision Process nested inside a sequential **Stackelberg game** with closed-form KKT arbitrageur clearing and empirically calibrated fee-elastic retail flow.

### Key Architectural Components
1. **Strictly Endogenous State Space:** Relies exclusively on five verifiable on-chain observables (TWAP deviation, realized DEX EMA volatility, signed arbitrage OFI, active liquidity, lagged fee) with zero off-chain price oracles.
2. **Residual Action Parameterization + Joint 1-Wasserstein DR-PPO:** Anchors pool fees on an uncapped validation-calibrated volatility floor ($c_{\text{base}}^* = 20.0$) to guarantee monotonic out-of-distribution extrapolation, while training a bounded residual ($\pm 25$ bps) under a joint reward-transition 1-Wasserstein ambiguity ball ($\epsilon_r = 1.0$ bp, $\epsilon_s = 0.015$).
3. **Constant-Time $\mathcal{O}(1)$ On-Chain Policy Distillation ($<2{,}000$ EVM Gas):** Compiles the converged neural actor via $L_2$-regularized ridge regression into a closed-form 15-coefficient degree-2 polynomial executable deterministically inside Solidity.

---

## Mainnet-Calibrated Headline Results

Calibrated directly to **15,811,200 1-second Binance ETH/USDC observations** (Apr–Sep 2024) and **31,252 Ethereum mainnet Uniswap v3 swaps** across competing 5 bps and 30 bps pools ($V_0/V_{\text{virt}} = 1.87\times 10^{-5}$, $\eta = 810.0$):

| Regime (ETH/USDC, 2024) | Mechanism | Net PnL (%) | Net LVR (%) | MDD (%) | Delta-Hedged Sharpe |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Aug 2024 Flash Crash (OOD)** | Static 5 bps | -0.1440 | 0.4521 | 0.2244 | -2.44 |
| | Calibrated Vol Hook ($c_{\text{base}}^* = 20$) | +0.1510 | 0.2003 | 0.0928 | 5.19 |
| | Direct Vanilla PPO | +0.1043 ± 0.0080 | 0.3118 | 0.1473 | 2.30 |
| | **Joint-Wass DR-PPO (Ours)** | **+0.1666 ± 0.0015** | **0.1921** | **0.0912** | **5.72** |
| | **Distilled Res-Poly2 (<2k gas)** | **+0.1664 ± 0.0010** | **0.1923** | **0.0913** | **5.71** |
| **Sep 2024 Stationary (ID)** | Static 5 bps | +0.1803 | 0.1184 | 0.0042 | 49.57 |
| | Calibrated Vol Hook ($c_{\text{base}}^* = 20$) | +0.3103 | 0.0525 | 0.0018 | 102.36 |
| | **Joint-Wass DR-PPO (Ours)** | **+0.3326 ± 0.0006** | **0.0460** | **0.0015** | **110.95** |
| | **Distilled Res-Poly2 (<2k gas)** | **+0.3326 ± 0.0006** | **0.0460** | **0.0015** | **110.84** |
| | Full-Info Direct Oracle PPO (Upper Bound) | +0.3535 | — | — | 106.45 |

* **Flash-Crash LVR & Tail-Risk Reduction:** Cuts Net LVR by **57.5%** and Maximum Drawdown by **59.4%** vs. Static 5 bps during August 2024.
* **Oracle-Free Efficiency:** Captures **94.1%** of Full-Information Oracle profitability in stationary trading with **0.145 bp** ID / **0.169 bp** OOD distillation MAE.
* **Zero-Shot Layer-2 Transfer:** Ranks `#1` across 12s L1, 2s L2, and 1s L2 confirmation cadences (crisis delta-hedged Sharpe rising $3.05\times$ to **17.53** at 1s blocks) and ranks `#1` under continuous adversarial state spoofing (**+0.1688%**).

### Key Figures
![August 2024 Equity Curves](figures/fig4_1_equity_curves.png)
![Wasserstein Pareto Frontier](figures/fig4_3_pareto_frontier.png)

---

## Documents
* **Flagship Working Paper (12 pages):** `paper/Dastouri_2026_AMM_DR_RL_Working_Paper.pdf` *(manuscript available upon academic request)*
* **Extended Technical Monograph (73 pages, full proofs & locked 15-coeff hook table):** `available upon request via email` (available upon request via email)

---

## Repository Structure & Reproduction

```text
amm-dr-rl-uniswap-v4/
├── paper/
│   ├── Dastouri_2026_AMM_DR_RL_Working_Paper.pdf   # Flagship 12-page Working Paper
│   └── Dastouri_2026_AMM_DR_RL_Monograph.pdf       # Extended 73-page Technical Monograph
├── src/
│   ├── prepare_binance_6m.py                       # 1s Binance ETH/USDC ingestion & 12s/2s/1s resampling
│   ├── calibrate_uniswap_v3.py                     # Mainnet Uniswap v3 RPC swap decoding & elasticity calibration
│   ├── phase2_pareto_and_calib.py                  # Validation volatility slope & Wasserstein radius sweep
│   ├── phase3_main_multiseed.py                    # 3-seed DR-PPO training, spoofing, & O(1) distillation
│   ├── phase3_ablations_latency.py                 # Zero-shot L1/L2 latency & eta/lambda/cliff stress tests
│   └── generate_thesis_figures.py                  # Publication-grade 300-DPI figure generation
├── results/                                        # Locked multi-seed JSON/CSV tables, checkpoints & 15-coeff hook
├── figures/                                        # 300-DPI figures
└── requirements.txt
```

### Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download & resample 6 months of 1s Binance ETH/USDC data (Apr-Sep 2024)
python3 src/prepare_binance_6m.py

# 2. Run mainnet Uniswap v3 empirical elasticity calibration
python3 src/calibrate_uniswap_v3.py

# 3. Train & evaluate multi-seed models, O(1) polynomial distillation & spoofing tests
python3 src/phase3_main_multiseed.py

# 4. Run zero-shot L2 latency (12s/2s/1s) and robustness ablations
python3 src/phase3_ablations_latency.py

# 5. Regenerate all 300-DPI paper figures
python3 src/generate_thesis_figures.py
```

---

## Citation

```bibtex
@article{dastouri2026amm,
  title   = {Distributionally Robust Reinforcement Learning for Dynamic Fee Mechanisms under Non-Stationary Order Flow in Automated Market Makers},
  author  = {Dastouri, Mehrdad},
  year    = {2026},
  journal = {SSRN Electronic Journal},
  note    = {SSRN Working Paper No. 7755523},
  url     = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7755523}
}
```
