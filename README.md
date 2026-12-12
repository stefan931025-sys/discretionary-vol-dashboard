# Volatility-Regime Research & Option Mispricing Framework

[![Vol Research CI](https://img.shields.io/badge/CI-passing-brightgreen.svg)](https://github.com/stefan931025-sys/discretionary-vol-dashboard/actions)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A volatility-regime analytics dashboard and option mispricing research framework in Python combining a GARCH(1,1) conditional variance model with an LSTM sequence model to forecast forward realized volatility ($\sigma_{\text{forecast}}$) and compare it against market implied volatility ($\sigma_{\text{implied}}$).

---

## Core Research & Risk Modules

* **Volatility Spread Diagnostic:** Tracks implied-versus-forecasted volatility spreads to flag potential rich or cheap implied volatility regimes.
* **Regime & Risk Guardrails:** Evaluates volatility divergence against tail-risk and position-risk boundaries rather than relying on standalone point estimates.
* **Hybrid Volatility Modeling:** Pairs GARCH(1,1) conditional variance estimation with LSTM sequence modeling to capture regime dynamics.
* **Interactive Research Interface:** Provides a Streamlit and Plotly dashboard (`app.py`) for inspecting volatility spreads, regime shifts, and test diagnostics.

---

## Volatility Spread Specification

### Implied vs. Forecasted Volatility Spread

$$\text{Vol Spread} = \sigma_{\text{implied}} - \sigma_{\text{forecast}}$$

* **Elevated IV Regime ($\text{Vol Spread} > +5.0\%$):** Implied volatility screens high relative to forecasted realized volatility, subject to tail-risk limits.
* **Compressed IV Regime ($\text{Vol Spread} < -5.0\%$):** Implied volatility screens low relative to forecasted realized volatility, subject to convexity and risk limits.
* **Neutral Regime:** Volatility spread remains within bounded risk tolerances.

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
├── .devcontainer/                    # Devcontainer configuration for Codespaces
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions automated test workflow
├── core/
│   └── vol_engine.py                 # GARCH(1,1) + LSTM volatility forecasting engine
├── tests/
│   └── test_vol_engine.py            # Automated pytest suite
├── .gitignore
├── app.py                            # Streamlit interactive research dashboard
├── Desk_Note.md                      # Research note & volatility thesis summary
├── README.md                         # Framework documentation
├── repo_auditor.py                   # Static AST analysis governance tool
└── requirements.txt                  # Python dependencies
