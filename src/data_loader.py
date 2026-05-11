import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf


def baixar_dados_mercado(tickers, data_inicial, data_final):
    """Download market data from Yahoo Finance."""
    print("Baixando dados de mercado...")

    dados = yf.download(
        tickers,
        start=data_inicial,
        end=data_final,
        auto_adjust=True,
        progress=False
    )

    print("\nColunas baixadas:")
    print(dados.columns)

    return dados


def preparar_precos_volume(dados, tickers):
    """Extract close prices and PETR4 volume."""
    ticker_petr4 = tickers["PETR4"]
    ticker_ibov = tickers["IBOV"]
    ticker_usdbrl = tickers["USDBRL"]
    ticker_brent = tickers["BRENT"]
    ticker_vix = tickers["VIX"]

    precos = dados["Close"].copy()
    volume = dados["Volume"].copy()

    precos = precos.rename(columns={
        ticker_petr4: "PETR4",
        ticker_ibov: "IBOV",
        ticker_usdbrl: "USDBRL",
        ticker_brent: "BRENT",
        ticker_vix: "VIX"
    })

    volume = volume.rename(columns={
        ticker_petr4: "PETR4",
        ticker_ibov: "IBOV",
        ticker_usdbrl: "USDBRL",
        ticker_brent: "BRENT",
        ticker_vix: "VIX"
    })

    precos = precos[["PETR4", "IBOV", "USDBRL", "BRENT", "VIX"]]
    volume_petr4 = volume["PETR4"].copy()

    print("\nPrimeiras linhas dos preços diários:")
    print(precos.head())

    print("\nPrimeiras linhas do volume diário de PETR4:")
    print(volume_petr4.head())

    return precos, volume_petr4


def converter_para_semanal(precos, volume_petr4, frequencia="W-FRI"):
    """Convert daily data to weekly frequency."""
    precos_semanais = precos.resample(frequencia).last()
    volume_petr4_semanal = volume_petr4.resample(frequencia).sum()

    dados_semanais = precos_semanais.copy()
    dados_semanais["Volume_PETR4"] = volume_petr4_semanal
    dados_semanais = dados_semanais.dropna()

    print("\nPrimeiras linhas dos dados semanais:")
    print(dados_semanais.head())

    return dados_semanais


def calcular_retornos_log(dados_semanais):
    """Compute weekly log returns."""
    ativos = ["PETR4", "IBOV", "USDBRL", "BRENT", "VIX"]

    retornos = np.log(
        dados_semanais[ativos]
        /
        dados_semanais[ativos].shift(1)
    ).dropna()

    print("\nPrimeiras linhas dos retornos semanais:")
    print(retornos.head())

    return retornos


def baixar_serie_bcb(codigo, data_inicial, data_final):
    """Download an SGS/BCB series in two-year chunks."""
    inicio = pd.to_datetime(data_inicial)
    fim = pd.to_datetime(data_final)

    series = []
    inicio_bloco = inicio

    while inicio_bloco <= fim:
        fim_bloco = min(inicio_bloco + pd.DateOffset(years=2), fim)

        data_ini_str = inicio_bloco.strftime("%d/%m/%Y")
        data_fim_str = fim_bloco.strftime("%d/%m/%Y")

        url = (
            f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
            f"?formato=json&dataInicial={data_ini_str}&dataFinal={data_fim_str}"
        )

        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json"
        }

        print(f"Baixando série SGS {codigo}: {data_ini_str} até {data_fim_str}")

        sucesso = False

        for tentativa in range(1, 4):
            try:
                resposta = requests.get(url, headers=headers, timeout=120)

                if resposta.status_code != 200:
                    raise RuntimeError(
                        f"Status code: {resposta.status_code}\n"
                        f"Resposta: {resposta.text[:500]}"
                    )

                dados_json = resposta.json()

                if len(dados_json) > 0:
                    serie_bloco = pd.DataFrame(dados_json)
                    serie_bloco["data"] = pd.to_datetime(serie_bloco["data"], dayfirst=True)
                    serie_bloco["valor"] = pd.to_numeric(
                        serie_bloco["valor"].astype(str).str.replace(",", ".", regex=False),
                        errors="coerce"
                    )
                    serie_bloco = serie_bloco.set_index("data")["valor"]
                    series.append(serie_bloco)

                sucesso = True
                break

            except Exception as erro:
                print(f"Falha na tentativa {tentativa}: {erro}")
                time.sleep(5)

        if not sucesso:
            raise RuntimeError(
                f"Não foi possível baixar a série {codigo} "
                f"no intervalo {data_ini_str} até {data_fim_str}."
            )

        inicio_bloco = fim_bloco + pd.DateOffset(days=1)

    if len(series) == 0:
        raise ValueError(f"A série {codigo} veio vazia. Verifique as datas.")

    serie_final = pd.concat(series)
    serie_final = serie_final[~serie_final.index.duplicated(keep="first")]
    serie_final = serie_final.sort_index()

    return serie_final


def calcular_retorno_cdi_semanal(cdi_diario_percentual, indice_semanal, frequencia="W-FRI"):
    """Compute weekly CDI return from daily percent rates."""
    fator_diario = 1 + cdi_diario_percentual / 100.0
    fator_semanal = fator_diario.resample(frequencia).prod()
    retorno_cdi_semanal = fator_semanal - 1
    retorno_cdi_semanal = retorno_cdi_semanal.reindex(indice_semanal)
    retorno_cdi_semanal = retorno_cdi_semanal.ffill().fillna(0.0)

    return retorno_cdi_semanal
