import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression


def criar_modelo_ridge(alpha=1.0):
    """Create a Ridge model with feature standardization."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha))
    ])


def criar_modelo_ols():
    """Create an OLS model with feature standardization."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("linear", LinearRegression())
    ])


def criar_pesos_temporais(indice, anos_recentes=1, peso_recente=3.0):
    """Assign higher weight to the last period inside a training set."""
    indice = pd.to_datetime(indice)
    data_final = indice.max()
    data_corte = data_final - pd.DateOffset(years=anos_recentes)

    pesos = np.ones(len(indice))
    pesos[indice >= data_corte] = peso_recente

    return pesos


def treinar_modelos(X_treino, y_treino, pesos_treino, alpha_ridge=1.0):
    """Train Ridge and OLS models using sample weights."""
    modelo_ridge = criar_modelo_ridge(alpha=alpha_ridge)
    modelo_ols = criar_modelo_ols()

    modelo_ridge.fit(X_treino, y_treino, ridge__sample_weight=pesos_treino)
    modelo_ols.fit(X_treino, y_treino, linear__sample_weight=pesos_treino)

    return modelo_ridge, modelo_ols


def obter_coeficientes(modelo_ridge, modelo_ols, features):
    """Return Ridge and OLS coefficients."""
    coef_ridge = pd.DataFrame({
        "Regressor": features,
        "Coeficiente_Ridge": modelo_ridge.named_steps["ridge"].coef_
    })

    coef_ols = pd.DataFrame({
        "Regressor": features,
        "Coeficiente_OLS": modelo_ols.named_steps["linear"].coef_
    })

    coeficientes = coef_ridge.merge(coef_ols, on="Regressor")
    coeficientes["Abs_Ridge"] = coeficientes["Coeficiente_Ridge"].abs()
    coeficientes = coeficientes.sort_values(by="Abs_Ridge", ascending=False)

    return coeficientes
