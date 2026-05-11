import numpy as np
import pandas as pd
from metrics import calcular_metricas


def controlador_otimo(r_hat, u_anterior, lamb=0.001, rho=0.01):
    """Discrete optimal controller for PETR4 allocation."""
    u_grid = np.linspace(0, 1, 101)

    custos = (
        -r_hat * u_grid
        + lamb * u_grid**2
        + rho * (u_grid - u_anterior)**2
    )

    indice_otimo = np.argmin(custos)
    return u_grid[indice_otimo]


def simular_carteira(retornos_reais, retornos_previstos, datas, lamb=0.001, rho=0.01, custo=0.001, retornos_caixa=None):
    """Simulate the controlled portfolio with CDI as cash leg."""
    capital = [1.0]
    posicoes = []
    retornos_carteira = []
    retornos_caixa_usados = []
    u_anterior = 0.0

    if retornos_caixa is None:
        retornos_caixa = np.zeros_like(retornos_reais)

    for r_real, r_hat, r_caixa in zip(retornos_reais, retornos_previstos, retornos_caixa):
        u = controlador_otimo(r_hat=r_hat, u_anterior=u_anterior, lamb=lamb, rho=rho)
        custo_transacao = custo * abs(u - u_anterior)

        retorno_carteira = u * r_real + (1 - u) * r_caixa - custo_transacao
        novo_capital = capital[-1] * (1 + retorno_carteira)

        capital.append(novo_capital)
        posicoes.append(u)
        retornos_carteira.append(retorno_carteira)
        retornos_caixa_usados.append(r_caixa)
        u_anterior = u

    resultado = pd.DataFrame(index=datas)
    resultado["retorno_real_petr4"] = retornos_reais
    resultado["retorno_previsto"] = retornos_previstos
    resultado["retorno_caixa"] = retornos_caixa_usados
    resultado["posicao_u"] = posicoes
    resultado["retorno_carteira"] = retornos_carteira
    resultado["capital"] = capital[1:]

    return resultado


def criar_buy_and_hold(retornos_reais, datas):
    """Create a Buy and Hold PETR4 benchmark."""
    resultado = pd.DataFrame(index=datas)
    resultado["retorno_real_petr4"] = retornos_reais
    resultado["retorno_previsto"] = np.nan
    resultado["retorno_caixa"] = 0.0
    resultado["posicao_u"] = 1.0
    resultado["retorno_carteira"] = retornos_reais
    resultado["capital"] = np.cumprod(1 + retornos_reais)

    return resultado


def estudar_lambda_rho(retornos_reais, retornos_previstos, datas, lista_lamb, lista_rho, custo=0.001, retornos_caixa=None, periodos_por_ano=52):
    """Grid search for lambda and rho using the validation period."""
    resultados = []

    for lamb in lista_lamb:
        for rho in lista_rho:
            resultado = simular_carteira(
                retornos_reais=retornos_reais,
                retornos_previstos=retornos_previstos,
                datas=datas,
                lamb=lamb,
                rho=rho,
                custo=custo,
                retornos_caixa=retornos_caixa
            )

            metricas = calcular_metricas(resultado, periodos_por_ano=periodos_por_ano)
            linha = {"lambda": lamb, "rho": rho, "custo": custo}
            linha.update(metricas)
            resultados.append(linha)

    return pd.DataFrame(resultados)


def escolher_melhor_lambda_rho(tabela, criterio="sharpe"):
    """Choose the best lambda/rho combination."""
    if criterio == "sharpe":
        indice = tabela["sharpe"].idxmax()
    elif criterio == "retorno_total":
        indice = tabela["retorno_total"].idxmax()
    elif criterio == "menor_drawdown":
        indice = tabela["max_drawdown"].idxmax()
    else:
        raise ValueError("Critério inválido. Use: sharpe, retorno_total ou menor_drawdown.")

    return tabela.loc[indice]


def estudar_custo_transacao(retornos_reais, retornos_previstos, datas, lamb, rho, lista_custo, retornos_caixa=None, periodos_por_ano=52):
    """Analyze transaction-cost sensitivity."""
    resultados = []

    for custo in lista_custo:
        resultado = simular_carteira(
            retornos_reais=retornos_reais,
            retornos_previstos=retornos_previstos,
            datas=datas,
            lamb=lamb,
            rho=rho,
            custo=custo,
            retornos_caixa=retornos_caixa
        )

        metricas = calcular_metricas(resultado, periodos_por_ano=periodos_por_ano)
        linha = {"lambda": lamb, "rho": rho, "custo": custo}
        linha.update(metricas)
        resultados.append(linha)

    return pd.DataFrame(resultados)
