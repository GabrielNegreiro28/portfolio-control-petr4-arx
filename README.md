# Dynamic Portfolio Control for PETR4 using ARX and Ridge Regression

This project applies **system identification**, **machine learning** and **discrete optimal control** to dynamically allocate capital between **PETR4** and **CDI**.

The pipeline uses real market data, builds ARX-style time-series features, trains a Ridge regression model to forecast weekly PETR4 returns, and feeds the prediction into a discrete optimal controller that decides the portfolio allocation.

> This is an educational and research-oriented project. It is not financial advice.

---

## Project highlights

- Real financial data from PETR4, Ibovespa, USD/BRL, Brent and VIX
- Weekly ARX feature engineering with lagged returns, volatility, trend and relative volume
- Ridge regression with temporal weighting
- Discrete optimal controller for dynamic portfolio allocation
- CDI used as the cash/risk-free leg
- Out-of-sample validation and testing
- Comparison against a Buy and Hold benchmark
- Automatic generation of CSV files and plots

---

## Results

Final out-of-sample test: **2025 second semester**.

| Strategy | Total Return | Annualized Return | Volatility | Sharpe | Max Drawdown |
|---|---:|---:|---:|---:|---:|
| ARX + Control + CDI | 19.72% | 43.34% | 11.78% | 3.6785 | -2.36% |
| Buy and Hold PETR4 | 1.23% | 2.47% | 21.13% | 0.1170 | -7.81% |

The Ridge ARX model achieved **61.54% directional accuracy** on the final test set. Although it did not outperform the zero-return baseline in RMSE, its directional signal was useful for the controller.

---

## Portfolio performance

![Capital curve](outputs/capital_controle_vs_buy_hold_teste_2025s2.png)

## Control signal

![Control signal](outputs/sinal_controle_teste_2025s2.png)

## Drawdown

![Drawdown](outputs/drawdown_controle_vs_buy_hold_teste_2025s2.png)

---

## Methodology

The project follows a chronological train/validation/test structure to avoid look-ahead bias.

| Step | Period | Purpose |
|---|---|---|
| Initial ARX training | 2022-2023 | Train the first predictive model |
| Controller validation | 2024 | Select optimal `lambda` and `rho` |
| Final ARX retraining | 2023-2025 H1 | Train the final model with recent data |
| Final test | 2025 H2 | Out-of-sample evaluation |

The model predicts the next weekly PETR4 return:

```math
\hat r_{k+1}^{PETR4}
```

The controller chooses the PETR4 allocation:

```math
u_k \in [0,1]
```

where:

```text
u_k = 1  -> 100% of the portfolio in PETR4
u_k = 0  -> 100% of the portfolio in CDI
```

The discrete cost function is:

```math
J_k = -\hat r_{k+1}u_k + \lambda u_k^2 + \rho(u_k-u_{k-1})^2
```

The portfolio dynamics are:

```math
C_{k+1}
=
C_k
\left[
1
+
u_k r_{k+1}^{PETR4}
+(1-u_k)r_{k+1}^{CDI}
-c|u_k-u_{k-1}|
\right]
```

The term `c|u_k-u_{k-1}|` represents an effective rebalancing cost, including possible fees, bid-ask spread and slippage.

---

## Repository structure

```text
portfolio-control-petr4-arx/
|
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- features.py
|   |-- arx_model.py
|   |-- controller.py
|   |-- metrics.py
|   |-- main.py
|
|-- outputs/
|   |-- *.csv
|   |-- *.png
|
|-- docs/
|   |-- methodology_summary.md
```

---

## How to run

Open PowerShell and enter the project folder:

```powershell
cd C:\Exame
```

Create a virtual environment:

```powershell
py -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the environment again.

Install the dependencies:

```powershell
pip install -r requirements.txt
```

Run the full experiment:

```powershell
py src\main.py
```

or, with the virtual environment active:

```powershell
python src\main.py
```

The code automatically downloads the market data and CDI series, builds the ARX features, trains the Ridge and OLS models, validates the controller parameters, simulates the controlled strategy, compares it with Buy and Hold, and saves CSV files and PNG figures in the `outputs/` folder.

---

## Skills demonstrated

- Python
- pandas, NumPy and matplotlib
- scikit-learn
- Time-series feature engineering
- Ridge regression
- System identification
- Discrete optimal control
- Portfolio backtesting
- Risk metrics and benchmark comparison
- Reproducible project structure

---

## Main dependencies

```text
numpy
pandas
matplotlib
scikit-learn
yfinance
requests
```

---

## Notes

The results may slightly change depending on future updates or adjustments in financial data sources. For reproducibility of the report, the main configuration uses data up to `2026-01-01`, with the final test starting on `2025-07-01`.
