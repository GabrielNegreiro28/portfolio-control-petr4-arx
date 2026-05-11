# Methodology summary

This project combines three main components:

1. **ARX system identification**: weekly PETR4 returns are modeled using lagged PETR4 returns and exogenous market variables.
2. **Ridge regression**: regularization is used to reduce instability and overfitting in a small-sample financial time-series setting.
3. **Discrete optimal control**: the model forecast is used to choose the weekly allocation between PETR4 and CDI.

The project uses a chronological split:

- Initial training: 2022-2023
- Controller validation: 2024
- Final retraining: 2023-2025 H1
- Final test: 2025 H2

The final model achieved 61.54% directional accuracy in the final test and produced a controlled strategy with lower drawdown and higher Sharpe than Buy and Hold during the selected test window.
