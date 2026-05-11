import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error


def avaliar_modelo(nome, y_real, y_previsto):
    """Compute predictive model metrics."""
    mse = mean_squared_error(y_real, y_previsto)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_real, y_previsto)

    sinal_real = np.sign(y_real.values)
    sinal_previsto = np.sign(y_previsto)
    acuracia_direcional = np.mean(sinal_real == sinal_previsto)

    if np.std(y_previsto) == 0:
        corr = np.nan
    else:
        corr = np.corrcoef(y_real.values, y_previsto)[0, 1]

    print(f"\nResultados do modelo {nome}:")
    print(f"MSE  = {mse:.8f}")
    print(f"RMSE = {rmse:.8f}")
    print(f"MAE  = {mae:.8f}")
    print(f"Acurácia direcional = {100 * acuracia_direcional:.2f}%")
    print(f"Correlação real-previsto = {corr:.4f}")

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Acuracia_Direcional": acuracia_direcional,
        "Correlacao": corr
    }


def calcular_drawdown(capital):
    """Compute drawdown series."""
    capital = pd.Series(capital)
    pico_acumulado = capital.cummax()
    return capital / pico_acumulado - 1


def calcular_metricas(resultado, periodos_por_ano=52):
    """Compute financial performance metrics."""
    capital = resultado["capital"]
    retornos = resultado["retorno_carteira"]

    retorno_total = capital.iloc[-1] - 1
    retorno_anualizado = (1 + retorno_total) ** (periodos_por_ano / len(retornos)) - 1
    volatilidade_anualizada = retornos.std() * np.sqrt(periodos_por_ano)
    sharpe = np.nan if volatilidade_anualizada == 0 else retorno_anualizado / volatilidade_anualizada
    drawdown = calcular_drawdown(capital)
    max_drawdown = drawdown.min()
    troca_media = resultado["posicao_u"].diff().abs().mean()

    return {
        "capital_final": capital.iloc[-1],
        "retorno_total": retorno_total,
        "retorno_anualizado": retorno_anualizado,
        "volatilidade_anualizada": volatilidade_anualizada,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "posicao_media": resultado["posicao_u"].mean(),
        "posicao_maxima": resultado["posicao_u"].max(),
        "posicao_minima": resultado["posicao_u"].min(),
        "troca_media": troca_media
    }


def avaliar_estrategia(nome, resultado, periodos_por_ano=52):
    """Compute and print portfolio performance metrics."""
    metricas = calcular_metricas(resultado, periodos_por_ano=periodos_por_ano)

    print(f"\nMétricas da estratégia: {nome}")
    print(f"Capital final           = {metricas['capital_final']:.4f}")
    print(f"Retorno total           = {100 * metricas['retorno_total']:.2f}%")
    print(f"Retorno anualizado      = {100 * metricas['retorno_anualizado']:.2f}%")
    print(f"Volatilidade anualizada = {100 * metricas['volatilidade_anualizada']:.2f}%")
    print(f"Sharpe aproximado       = {metricas['sharpe']:.4f}")
    print(f"Máximo drawdown         = {100 * metricas['max_drawdown']:.2f}%")
    print(f"Posição média           = {metricas['posicao_media']:.4f}")
    print(f"Posição máxima          = {metricas['posicao_maxima']:.4f}")
    print(f"Posição mínima          = {metricas['posicao_minima']:.4f}")
    print(f"Troca média de posição  = {metricas['troca_media']:.4f}")

    return metricas
