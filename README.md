# Discretionary Volatility Trading Dashboard & Option Mispricing Engine

[![Vol Dashboard CI](https://img.shields.io/badge/CI-passing-brightgreen.svg)](https://github.com/stefan931025-sys/discretionary-vol-dashboard/actions)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A discretionary volatility analytics dashboard and option mispricing research tool built in Python. It combines a GARCH(1,1) conditional volatility model with an LSTM sequence model to forecast realized volatility ($\sigma_{\text{forecast}}$) and compare it against market implied volatility ($\sigma_{\text{implied}}$) to surface potential mispricing setups.

---

## Core Discretionary Trading Thesis

In discretionary options trading, models act as decision-support and risk-framing tools rather than automated execution systems:

* **Volatility Spread Metric:**

$$\text{Vol Spread} = \sigma_{\text{implied}} - \sigma_{\text{forecast}}$$

* **Desk Setup Framework:**
  * **Vol Spread > +5.0% (Rich IV):** Implied volatility screens elevated relative to forecasted realized volatility—candidate setups for premium-selling structures (e.g., short straddles, iron condors, or credit spreads) subject to tail-risk limits.
  * **Vol Spread < -5.0% (Cheap IV):** Implied volatility screens compressed relative to forecasted realized volatility—candidate setups for volatility or convexity exposure (e.g., long straddles, calendar spreads, or puts ahead of catalysts).
  * **Neutral Spread:** Delta-neutral or directional setups governed by position and risk limits.

---

## Architecture & Tech Stack

* **Language & Data:** Python 3.10+, `yfinance`, `pandas`, `numpy`
* **Statistical Volatility:** `arch` (GARCH(1,1) conditional variance modeling)
* **Sequence Modeling:** `tensorflow` / `keras` (LSTM volatility regime forecasting)
* **Interactive UI & Visualization:** `streamlit`, `plotly`
* **Automated Testing:** `pytest` unit tests covering model inputs, stationarity constraints, and spread logic

---

## Repository Structure

```text
discretionary-vol-dashboard/
├── .devcontainer/          # Devcontainer configuration for Codespaces
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions automated test workflow
├── core/
│   └── vol_engine.py       # GARCH(1,1) + LSTM volatility forecasting engine
├── tests/
│   └── test_vol_engine.py  # Automated pytest suite
├── .gitignore
├── Desk_Note.md            # Discretionary desk note & trading thesis
├── app.py                  # Streamlit interactive dashboard entry point
├── README.md               # System documentation
├── repo_auditor.py         # Static AST analysis governance tool
└── requirements.txt        # Python dependencies
