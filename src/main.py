import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_loader import (
    baixar_dados_mercado,
    preparar_precos_volume,
    converter_para_semanal,
    calcular_retornos_log,
    baixar_serie_bcb,
    calcular_retorno_cdi_semanal
)
from features import criar_features_arx, obter_lista_features
from arx_model import criar_pesos_temporais, treinar_modelos, obter_coeficientes
from controller import (
    simular_carteira,
    criar_buy_and_hold,
    estudar_lambda_rho,
    escolher_melhor_lambda_rho,
    estudar_custo_transacao
)
from metrics import avaliar_modelo, avaliar_estrategia, calcular_drawdown


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TICKERS_DICT = {
    "PETR4": "PETR4.SA",
    "IBOV": "^BVSP",
    "USDBRL": "USDBRL=X",
    "BRENT": "BZ=F",
    "VIX": "^VIX"
}
TICKERS = list(TICKERS_DICT.values())

DATA_INICIAL = "2022-01-01"
DATA_FINAL = "2026-01-01"
FREQUENCIA = "W-FRI"
PERIODOS_POR_ANO = 52
ALPHA_RIDGE = 1.0
CODIGO_CDI_SGS = 12

USAR_PESOS_TEMPORAIS = True
ANOS_RECENTES_PESO = 1
PESO_RECENTE = 3.0

INICIO_TREINO_ARX = "2022-01-01"
FIM_TREINO_ARX = "2023-12-31"
INICIO_VALIDACAO = "2024-01-01"
FIM_VALIDACAO = "2024-12-31"
INICIO_RETREINO = "2023-01-01"
FIM_RETREINO = "2025-06-20"
INICIO_TESTE = "2025-07-01"

LISTA_LAMB = [0.0001, 0.0003, 0.0005, 0.001, 0.003, 0.005, 0.01]
LISTA_RHO = [0.001, 0.003, 0.005, 0.01, 0.03, 0.05, 0.1]
CUSTO_TRANSACAO_BASE = 0.001
LISTA_CUSTO = [0.0, 0.0005, 0.001, 0.002, 0.005]


def salvar_csv(df, nome_arquivo):
    caminho = os.path.join(OUTPUT_DIR, nome_arquivo)
    df.to_csv(caminho, index=True)
    print(f"Arquivo salvo: {caminho}")


def salvar_csv_sem_indice(df, nome_arquivo):
    caminho = os.path.join(OUTPUT_DIR, nome_arquivo)
    df.to_csv(caminho, index=False)
    print(f"Arquivo salvo: {caminho}")


def salvar_figura(nome_arquivo):
    caminho = os.path.join(OUTPUT_DIR, nome_arquivo)
    plt.tight_layout()
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    print(f"Figura salva: {caminho}")
    plt.close()


def main():
    dados = baixar_dados_mercado(TICKERS, DATA_INICIAL, DATA_FINAL)
    precos, volume_petr4 = preparar_precos_volume(dados, TICKERS_DICT)
    dados_semanais = converter_para_semanal(precos, volume_petr4, FREQUENCIA)
    retornos = calcular_retornos_log(dados_semanais)

    print("\nBaixando CDI diário pelo SGS/BCB...")
    cdi_diario = baixar_serie_bcb(CODIGO_CDI_SGS, DATA_INICIAL, DATA_FINAL)
    retorno_cdi_semanal = calcular_retorno_cdi_semanal(cdi_diario, retornos.index, FREQUENCIA)

    print("\nPrimeiras linhas do retorno semanal do CDI:")
    print(retorno_cdi_semanal.head())
    print("\nResumo do CDI semanal:")
    print(retorno_cdi_semanal.describe())

    df = criar_features_arx(retornos, dados_semanais)
    features = obter_lista_features()
    target = "target"

    treino_inicial = df.loc[INICIO_TREINO_ARX:FIM_TREINO_ARX]
    validacao = df.loc[INICIO_VALIDACAO:FIM_VALIDACAO]
    treino_retreinado = df.loc[INICIO_RETREINO:FIM_RETREINO]
    teste = df.loc[INICIO_TESTE:]

    X_treino_inicial = treino_inicial[features]
    y_treino_inicial = treino_inicial[target]
    X_validacao = validacao[features]
    y_validacao = validacao[target]
    X_treino_retreinado = treino_retreinado[features]
    y_treino_retreinado = treino_retreinado[target]
    X_teste = teste[features]
    y_teste = teste[target]

    cdi_validacao = retorno_cdi_semanal.reindex(validacao.index).fillna(0.0)
    cdi_teste = retorno_cdi_semanal.reindex(teste.index).fillna(0.0)

    print("\nSeparação temporal dos dados:")
    print(f"Treino inicial ARX: {INICIO_TREINO_ARX} até {FIM_TREINO_ARX}")
    print(f"Validação dos parâmetros: {INICIO_VALIDACAO} até {FIM_VALIDACAO}")
    print(f"Re-treino ARX: {INICIO_RETREINO} até {FIM_RETREINO}")
    print(f"Teste final: a partir de {INICIO_TESTE}")
    print("\nTamanho do treino inicial:", len(treino_inicial))
    print("Tamanho da validação:", len(validacao))
    print("Tamanho do treino re-treinado:", len(treino_retreinado))
    print("Tamanho do teste final:", len(teste))

    if any(len(x) == 0 for x in [treino_inicial, validacao, treino_retreinado, teste]):
        raise ValueError("Algum conjunto ficou vazio. Verifique as datas usadas.")

    if USAR_PESOS_TEMPORAIS:
        pesos_treino_inicial = criar_pesos_temporais(X_treino_inicial.index, ANOS_RECENTES_PESO, PESO_RECENTE)
        pesos_treino_retreinado = criar_pesos_temporais(X_treino_retreinado.index, ANOS_RECENTES_PESO, PESO_RECENTE)
    else:
        pesos_treino_inicial = np.ones(len(X_treino_inicial))
        pesos_treino_retreinado = np.ones(len(X_treino_retreinado))

    print("\nResumo dos pesos do treino inicial:")
    print(pd.Series(pesos_treino_inicial).describe())
    print("\nResumo dos pesos do treino re-treinado:")
    print(pd.Series(pesos_treino_retreinado).describe())
    print(f"\nPesos temporais ativados? {USAR_PESOS_TEMPORAIS}")
    print(f"Anos recentes com maior peso: {ANOS_RECENTES_PESO}")
    print(f"Peso dos dados recentes: {PESO_RECENTE}")

    modelo_ridge_inicial, modelo_ols_inicial = treinar_modelos(
        X_treino_inicial, y_treino_inicial, pesos_treino_inicial, ALPHA_RIDGE
    )

    y_pred_val_ridge_log = modelo_ridge_inicial.predict(X_validacao)
    y_pred_val_ols_log = modelo_ols_inicial.predict(X_validacao)
    y_pred_val_zero_log = np.zeros_like(y_validacao.values)

    print("\n====================")
    print("AVALIAÇÃO NA VALIDAÇÃO")
    print("====================")
    avaliar_modelo("ARX semanal + VIX Ridge ponderado - Validação 2024", y_validacao, y_pred_val_ridge_log)
    avaliar_modelo("ARX semanal + VIX OLS ponderado - Validação 2024", y_validacao, y_pred_val_ols_log)
    avaliar_modelo("Previsão zero - Validação 2024", y_validacao, y_pred_val_zero_log)

    retornos_reais_validacao_simples = np.expm1(y_validacao.values)
    retornos_previstos_validacao_simples = np.expm1(y_pred_val_ridge_log)

    tabela_lambda_rho_validacao = estudar_lambda_rho(
        retornos_reais_validacao_simples,
        retornos_previstos_validacao_simples,
        y_validacao.index,
        LISTA_LAMB,
        LISTA_RHO,
        CUSTO_TRANSACAO_BASE,
        cdi_validacao.values,
        PERIODOS_POR_ANO
    )

    print("\nEstudo conjunto de lambda e rho na validação com CDI no caixa:")
    print(tabela_lambda_rho_validacao)

    melhor_lambda_rho = escolher_melhor_lambda_rho(tabela_lambda_rho_validacao, criterio="sharpe")
    LAMB_OTIMO = melhor_lambda_rho["lambda"]
    RHO_OTIMO = melhor_lambda_rho["rho"]

    print("\nMelhor combinação na validação segundo Sharpe:")
    print(melhor_lambda_rho)
    print(f"\nLambda escolhido pela validação = {LAMB_OTIMO}")
    print(f"Rho escolhido pela validação    = {RHO_OTIMO}")

    salvar_csv_sem_indice(tabela_lambda_rho_validacao, "estudo_lambda_rho_validacao_2024_com_cdi_pesos.csv")

    modelo_ridge_final, modelo_ols_final = treinar_modelos(
        X_treino_retreinado, y_treino_retreinado, pesos_treino_retreinado, ALPHA_RIDGE
    )

    y_pred_test_ridge_log = modelo_ridge_final.predict(X_teste)
    y_pred_test_ols_log = modelo_ols_final.predict(X_teste)
    y_pred_test_zero_log = np.zeros_like(y_teste.values)

    print("\n====================")
    print("AVALIAÇÃO NO TESTE FINAL APÓS RE-TREINO")
    print("====================")
    avaliar_modelo("ARX semanal + VIX Ridge ponderado - Teste 2025S2", y_teste, y_pred_test_ridge_log)
    avaliar_modelo("ARX semanal + VIX OLS ponderado - Teste 2025S2", y_teste, y_pred_test_ols_log)
    avaliar_modelo("Previsão zero - Teste 2025S2", y_teste, y_pred_test_zero_log)

    coeficientes = obter_coeficientes(modelo_ridge_final, modelo_ols_final, features)
    print("\nCoeficientes identificados no modelo final, ordenados por magnitude Ridge:")
    print(coeficientes)
    salvar_csv_sem_indice(coeficientes, "coeficientes_arx_vix_modelo_final_2025s1_com_cdi_pesos.csv")

    resultados_validacao = pd.DataFrame(index=y_validacao.index)
    resultados_validacao["retorno_real_log"] = y_validacao.values
    resultados_validacao["retorno_previsto_ridge_log"] = y_pred_val_ridge_log
    resultados_validacao["retorno_previsto_ols_log"] = y_pred_val_ols_log
    resultados_validacao["previsao_zero_log"] = y_pred_val_zero_log
    resultados_validacao["retorno_cdi"] = cdi_validacao.values

    resultados_teste = pd.DataFrame(index=y_teste.index)
    resultados_teste["retorno_real_log"] = y_teste.values
    resultados_teste["retorno_previsto_ridge_log"] = y_pred_test_ridge_log
    resultados_teste["retorno_previsto_ols_log"] = y_pred_test_ols_log
    resultados_teste["previsao_zero_log"] = y_pred_test_zero_log
    resultados_teste["retorno_cdi"] = cdi_teste.values

    salvar_csv(resultados_validacao, "resultados_arx_vix_validacao_2024_com_cdi_pesos.csv")
    salvar_csv(resultados_teste, "resultados_arx_vix_teste_2025s2_com_cdi_pesos.csv")

    retornos_reais_teste_simples = np.expm1(y_teste.values)
    retornos_previstos_teste_simples = np.expm1(y_pred_test_ridge_log)

    resultado_controle_teste = simular_carteira(
        retornos_reais_teste_simples,
        retornos_previstos_teste_simples,
        y_teste.index,
        LAMB_OTIMO,
        RHO_OTIMO,
        CUSTO_TRANSACAO_BASE,
        cdi_teste.values
    )

    metricas_controle_teste = avaliar_estrategia(
        f"Controle ARX + VIX + CDI + pesos temporais - Teste 2025S2 com lambda = {LAMB_OTIMO} e rho = {RHO_OTIMO}",
        resultado_controle_teste,
        PERIODOS_POR_ANO
    )
    salvar_csv(resultado_controle_teste, "resultado_controle_teste_2025s2_com_cdi_pesos.csv")

    resultado_buy_hold_teste = criar_buy_and_hold(retornos_reais_teste_simples, y_teste.index)
    metricas_buy_hold_teste = avaliar_estrategia("Buy and Hold PETR4 - Teste 2025S2", resultado_buy_hold_teste, PERIODOS_POR_ANO)
    salvar_csv(resultado_buy_hold_teste, "resultado_buy_and_hold_teste_2025s2.csv")

    tabela_custo_teste = estudar_custo_transacao(
        retornos_reais_teste_simples,
        retornos_previstos_teste_simples,
        y_teste.index,
        LAMB_OTIMO,
        RHO_OTIMO,
        LISTA_CUSTO,
        cdi_teste.values,
        PERIODOS_POR_ANO
    )
    print("\nAnálise de sensibilidade ao custo de transação no teste final:")
    print(tabela_custo_teste)
    salvar_csv_sem_indice(tabela_custo_teste, "sensibilidade_custo_teste_2025s2_com_cdi_pesos.csv")

    resumo_estrategias = pd.DataFrame([
        {"estrategia": "Controle ARX + VIX + CDI", **metricas_controle_teste},
        {"estrategia": "Buy and Hold PETR4", **metricas_buy_hold_teste}
    ])
    salvar_csv_sem_indice(resumo_estrategias, "resumo_estrategias_teste_2025s2.csv")

    # Plots
    plt.figure(figsize=(12, 5))
    plt.plot(y_teste.index, y_teste.values, label="Real PETR4 return", linewidth=1.5)
    plt.plot(y_teste.index, y_pred_test_ridge_log, label="Ridge prediction", linewidth=1.5)
    plt.plot(y_teste.index, y_pred_test_ols_log, label="OLS prediction", linewidth=1.2, linestyle="--")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Date")
    plt.ylabel("Weekly log return")
    plt.title("Final test: real vs predicted returns")
    plt.legend()
    plt.grid(True)
    salvar_figura("retorno_real_vs_previsto_teste_2025s2.png")

    plt.figure(figsize=(6, 6))
    plt.scatter(y_teste.values, y_pred_test_ridge_log, alpha=0.7)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Real weekly return")
    plt.ylabel("Predicted weekly return")
    plt.title("Ridge prediction scatter plot")
    plt.grid(True)
    salvar_figura("dispersao_real_vs_previsto_ridge_teste_2025s2.png")

    plt.figure(figsize=(10, 7))
    plt.barh(coeficientes["Regressor"], coeficientes["Coeficiente_Ridge"])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Ridge coefficient")
    plt.ylabel("Regressor")
    plt.title("Final ARX/Ridge model coefficients")
    plt.grid(True)
    salvar_figura("coeficientes_ridge_modelo_final.png")

    tabela_pivo_sharpe = tabela_lambda_rho_validacao.pivot(index="lambda", columns="rho", values="sharpe")
    plt.figure(figsize=(10, 6))
    plt.imshow(tabela_pivo_sharpe, aspect="auto", origin="lower")
    plt.colorbar(label="Approximate Sharpe")
    plt.xticks(np.arange(len(tabela_pivo_sharpe.columns)), labels=tabela_pivo_sharpe.columns)
    plt.yticks(np.arange(len(tabela_pivo_sharpe.index)), labels=tabela_pivo_sharpe.index)
    plt.xlabel("rho")
    plt.ylabel("lambda")
    plt.title("Validation Sharpe by lambda and rho")
    salvar_figura("mapa_calor_sharpe_validacao_2024.png")

    tabela_pivo_troca = tabela_lambda_rho_validacao.pivot(index="lambda", columns="rho", values="troca_media")
    plt.figure(figsize=(10, 6))
    plt.imshow(tabela_pivo_troca, aspect="auto", origin="lower")
    plt.colorbar(label="Average position change")
    plt.xticks(np.arange(len(tabela_pivo_troca.columns)), labels=tabela_pivo_troca.columns)
    plt.yticks(np.arange(len(tabela_pivo_troca.index)), labels=tabela_pivo_troca.index)
    plt.xlabel("rho")
    plt.ylabel("lambda")
    plt.title("Validation control effort")
    salvar_figura("mapa_calor_troca_media_validacao_2024.png")

    plt.figure(figsize=(10, 5))
    plt.plot(tabela_custo_teste["custo"], tabela_custo_teste["sharpe"], marker="o")
    plt.xlabel("Transaction cost")
    plt.ylabel("Approximate Sharpe")
    plt.title("Sharpe sensitivity to transaction cost")
    plt.grid(True)
    salvar_figura("sensibilidade_sharpe_custo_teste_2025s2.png")

    plt.figure(figsize=(10, 5))
    plt.plot(tabela_custo_teste["custo"], 100 * tabela_custo_teste["retorno_total"], marker="o")
    plt.xlabel("Transaction cost")
    plt.ylabel("Total return (%)")
    plt.title("Return sensitivity to transaction cost")
    plt.grid(True)
    salvar_figura("sensibilidade_retorno_custo_teste_2025s2.png")

    plt.figure(figsize=(12, 5))
    plt.plot(resultado_controle_teste.index, resultado_controle_teste["posicao_u"], label=f"u_k, lambda={LAMB_OTIMO}, rho={RHO_OTIMO}", linewidth=1.5)
    plt.xlabel("Date")
    plt.ylabel("PETR4 allocation")
    plt.title("Control signal during final test")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.legend()
    salvar_figura("sinal_controle_teste_2025s2.png")

    plt.figure(figsize=(12, 5))
    plt.plot(resultado_controle_teste.index, resultado_controle_teste["capital"], label="ARX + Control + CDI", linewidth=1.5)
    plt.plot(resultado_buy_hold_teste.index, resultado_buy_hold_teste["capital"], label="Buy and Hold PETR4", linewidth=1.5, linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Normalized capital")
    plt.title("Portfolio performance: control vs Buy and Hold")
    plt.grid(True)
    plt.legend()
    salvar_figura("capital_controle_vs_buy_hold_teste_2025s2.png")

    drawdown_controle = calcular_drawdown(resultado_controle_teste["capital"])
    drawdown_buy_hold = calcular_drawdown(resultado_buy_hold_teste["capital"])
    plt.figure(figsize=(12, 5))
    plt.plot(resultado_controle_teste.index, drawdown_controle, label="Controlled strategy", linewidth=1.5)
    plt.plot(resultado_buy_hold_teste.index, drawdown_buy_hold, label="Buy and Hold", linewidth=1.5, linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.title("Drawdown: control vs Buy and Hold")
    plt.grid(True)
    plt.legend()
    salvar_figura("drawdown_controle_vs_buy_hold_teste_2025s2.png")

    print("\nExecução finalizada.")
    print(f"Todos os arquivos foram salvos na pasta: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
