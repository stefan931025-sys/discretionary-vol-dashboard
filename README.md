# Discretionary Volatility Trading Dashboard & Option Mispricing Engine

![VolDashboard CI](https://github.com/stefan931025-sys/discretionary-vol-dashboard/actions/workflows/ci.yml/badge.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![License MIT](https://img.shields.io/badge/License-MIT-green.svg)

An institutional-grade decision-support engine designed for discretionary options and volatility traders. The system models underlying asset variance using a hybrid **GARCH(1,1)** statistical model and an **LSTM (Long Short-Term Memory)** neural network to forecast realized volatility ($\sigma_{\text{forecast}}$), comparing it in real time against market implied volatility ($\sigma_{\text{implied}}$) to identify actionable option mispricing setups.

---

## Core Discretionary Trading Thesis

In discretionary options trading, models are not used for automated execution; rather, they serve as **quantitative decision-support systems**.

* **Volatility Spread Metric:** $\text{Vol Spread} = \sigma_{\text{implied}} - \sigma_{\text{forecast}}$
* **Trader Execution Rules:**
  * **Vol Spread > +5.0% (Rich IV):** Market options are overpriced relative to forecasted realized volatility. The discretionary desk looks to **sell premium** (e.g., Short Straddles, Iron Condors, Credit Spreads).
  * **Vol Spread < -5.0% (Cheap IV):** Market options are underpriced relative to forecasted realized volatility. The discretionary desk looks to **buy volatility / tail risk** (e.g., Long Straddles, Calendar Spreads, Long Puts ahead of catalysts).
  * **Neutral Spread:** Delta-neutral or directional setups with strict risk controls.

---

## Architecture & Tech Stack

* **Language & Data:** Python 3.10+, `yfinance`, `pandas`, `numpy`
* **Quantitative Modeling:** `arch` (GARCH(1,1) Conditional Volatility)
* **Machine Learning:** `tensorflow` / `keras` (LSTM Volatility Regime Forecasting)
* **Interactive UI & Visualization:** `streamlit`, `plotly`
* **Automated Testing:** `pytest` unit test suite covering stationarity and spread limits

---

## Repository Structure

```text
discretionary-vol-dashboard/
├── .devcontainer/           # Devcontainer configuration for Codespaces
├── .github/
│   └── workflows/
│       └── ci.yml           # GitHub Actions automated test workflow
├── core/
│   └── vol_engine.py        # Hybrid GARCH(1,1) + LSTM volatility engine
├── tests/
│   └── test_vol_engine.py   # Automated pytest suite
├── Desk_Note.md             # Discretionary desk note & trading thesis
├── app.py                   # Streamlit interactive dashboard entry point
├── README.md                # System documentation
├── repo_auditor.py          # Static AST analysis governance tool
└── requirements.txt         # Python dependencies
