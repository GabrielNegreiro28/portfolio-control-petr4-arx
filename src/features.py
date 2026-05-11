import pandas as pd


def criar_features_arx(retornos, dados_semanais):
    """Build ARX-style features with exogenous market variables."""
    df = pd.DataFrame(index=retornos.index)

    df["r_petr4_k"] = retornos["PETR4"]
    df["r_petr4_k_1"] = retornos["PETR4"].shift(1)
    df["r_petr4_k_2"] = retornos["PETR4"].shift(2)
    df["r_petr4_k_3"] = retornos["PETR4"].shift(3)

    df["vol_petr4_4s"] = retornos["PETR4"].rolling(window=4).std()
    df["vol_petr4_12s"] = retornos["PETR4"].rolling(window=12).std()

    volume_sem = dados_semanais["Volume_PETR4"].reindex(df.index)
    df["volume_relativo_petr4"] = volume_sem / volume_sem.rolling(window=12).mean()

    preco_petr4 = dados_semanais["PETR4"].reindex(df.index)
    df["tendencia_petr4_12s"] = preco_petr4 / preco_petr4.rolling(window=12).mean() - 1

    df["r_ibov_k"] = retornos["IBOV"]
    df["r_ibov_k_1"] = retornos["IBOV"].shift(1)
    df["r_ibov_k_2"] = retornos["IBOV"].shift(2)
    df["vol_ibov_4s"] = retornos["IBOV"].rolling(window=4).std()

    preco_ibov = dados_semanais["IBOV"].reindex(df.index)
    df["tendencia_ibov_12s"] = preco_ibov / preco_ibov.rolling(window=12).mean() - 1

    df["r_usdbrl_k"] = retornos["USDBRL"]
    df["r_usdbrl_k_1"] = retornos["USDBRL"].shift(1)

    df["r_brent_k"] = retornos["BRENT"]
    df["r_brent_k_1"] = retornos["BRENT"].shift(1)

    vix_nivel = dados_semanais["VIX"].reindex(df.index)
    df["vix_nivel_k"] = vix_nivel
    df["r_vix_k"] = retornos["VIX"]
    df["r_vix_k_1"] = retornos["VIX"].shift(1)

    df["target"] = retornos["PETR4"].shift(-1)
    df = df.dropna()

    print("\nDataset final para identificação ARX semanal aumentado com VIX:")
    print(df.head())
    print("\nColunas do dataset:")
    print(df.columns.tolist())

    return df


def obter_lista_features():
    """Return the model feature list."""
    return [
        "r_petr4_k", "r_petr4_k_1", "r_petr4_k_2", "r_petr4_k_3",
        "vol_petr4_4s", "vol_petr4_12s", "volume_relativo_petr4", "tendencia_petr4_12s",
        "r_ibov_k", "r_ibov_k_1", "r_ibov_k_2", "vol_ibov_4s", "tendencia_ibov_12s",
        "r_usdbrl_k", "r_usdbrl_k_1",
        "r_brent_k", "r_brent_k_1",
        "vix_nivel_k", "r_vix_k", "r_vix_k_1"
    ]
