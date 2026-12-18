# -*- coding: utf-8 -*-
"""canonico.py — Fonte unica de verdade do pipeline.

Reune as definicoes e checagens que se repetiam em varios scripts (carregar
dados, OI deflacionado, ocorrencia e intensidade SO-QUEDA, split, funding causal). Todos os
scripts de figura/analise devem importar daqui em vez de reimplementar.

Bug que isto elimina: uma figura usar |.| e outra max(.,0) na queda do OI, sem
ninguem perceber. Aqui a definicao e UMA so.

INTENSIDADE: duas partes,
  ocorrencia  D_t    = 1{ queda_t * V_t > 0 }
  intensidade iota_t = log( queda_t * V_t ),  so quando D_t = 1 (NaN quando D_t = 0)
com queda_t = max(-Delta log OI_deflacionado_t, 0). A forma log(1 + queda*V) nao e
usada: intensidade_canonica() levanta erro.

NAO confundir:
  - intensidade (D_t, iota_t) -> descritiva, regime de 5 min, mapa de risco.
  - choque RICO do PF (deleverage gatilhado x volume x pressao de venda, sem
    log1p) -> vive no script do PF (modelo/volatilidade/pf_volatilidade_diagnosticos.py).
    Sao usos distintos. Este modulo NAO mexe
    no PF nem no VB-Kalman-t.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Caminhos
# --------------------------------------------------------------------------- #
from caminhos import DADOS_BTC                   # comum/caminhos.py

DADOS = DADOS_BTC                                 # dados/btc/
DADOS_1H = (DADOS / "dataset_tese_btc_TRAIN.csv", DADOS / "dataset_tese_btc_TEST.csv")
DADOS_5M = (DADOS / "dataset_tese_btc_5m_TRAIN.csv", DADOS / "dataset_tese_btc_5m_TEST.csv")

# --------------------------------------------------------------------------- #
# 1.4 Constantes do protocolo (um lugar so)
# --------------------------------------------------------------------------- #
SPLIT_DATE = "2025-07-01"      # fronteira TRAIN/TEST, fixa, academica (sem otimizacao)
FUNDING_WIN = 720              # z-score do funding: janela movel de 30 dias = 720 h
PISO_VAR = 0.05               # piso de variancia do regime = 0,05 * Var_TRAIN
SEED = 20260616               # semente CANONICA (filtro de particulas / reprodutibilidade)
SEED_MCMC = 42                # semente dos amostradores NumPyro/JAX (cap. 3) — OUTRA coisa

# Colunas que o painel limpo SEMPRE entrega.
COLUNAS_CHAVE_1H = [
    "oi_deflacionado", "dlog_oi_defl", "queda_oi", "ocorrencia", "intensidade",
    "volume", "target_return", "funding_zscore",
]


# --------------------------------------------------------------------------- #
# 1.2 Variaveis canonicas — a definicao UNICA
# --------------------------------------------------------------------------- #
def oi_deflacionado(df: pd.DataFrame) -> pd.Series:
    """sum_open_interest_value / close. Aproxima a QUANTIDADE de contratos
    (tira a parte mecanica de preco). Valores nao-positivos viram NaN."""
    oi = pd.to_numeric(df["sum_open_interest_value"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    oi = oi.where(oi > 0)
    close = close.where(close > 0)
    return oi / close


def dlog_oi_deflacionado(df: pd.DataFrame) -> pd.Series:
    """Variacao em log do OI deflacionado, Delta log. Assume df ordenado por
    data e contiguo (TRAIN+TEST sao contiguos: diff global, 1a barra = NaN)."""
    oi = oi_deflacionado(df)
    return np.log(oi.where(oi > 0)).diff().replace([np.inf, -np.inf], np.nan)


def queda_oi(df: pd.DataFrame) -> pd.Series:
    """max(-Delta log(OI_deflacionado), 0). SO-QUEDA (deleverage).

    NUNCA |.|: so e positiva quando o OI CAI; quando estavel/sobe, e 0.
    Com |.|, uma subida do OI contaria como desalavancagem.
    """
    return (-dlog_oi_deflacionado(df)).clip(lower=0)


def _queda_vezes_volume(df: pd.DataFrame) -> pd.Series:
    """queda_t * V_t (unidade: contratos-log x BTC; NaN onde falta OI ou volume)."""
    vol = pd.to_numeric(df["volume"], errors="coerce")
    return queda_oi(df) * vol


def ocorrencia_queda(df: pd.DataFrame) -> pd.Series:
    """D_t = 1{queda_t * V_t > 0}: houve desalavancagem com volume na barra (1) ou nao (0).
    NaN onde queda ou volume faltam (1a barra, OI zerado)."""
    x = _queda_vezes_volume(df)
    return (x > 0).astype(float).where(x.notna())


def intensidade(df: pd.DataFrame) -> pd.Series:
    """iota_t = log(queda_t * V_t), so nas barras com D_t = 1; NaN nas demais.

    E a mesma conta dos scripts das figuras do cap. 4
    (fig_intensidade_catalogo, fig_mapa_risco, fig_granularidade, fig_sazonalidade,
    rbpf_comum_hmm3): np.log(x.where(x > 0)) com x = clip(-dlog OI_defl, 0) * volume.
    O choque RICO do PF e OUTRA variavel, vive no script do PF (nao unificar).
    """
    x = _queda_vezes_volume(df)
    return np.log(x.where(x > 0))


def intensidade_canonica(df: pd.DataFrame) -> pd.Series:  # pragma: no cover
    """Desativada: era log(1 + queda * V). Use ocorrencia_queda() e intensidade()."""
    raise RuntimeError("intensidade_canonica (log1p) não é mais usada: "
                       "use canonico.ocorrencia_queda() e canonico.intensidade().")


# --------------------------------------------------------------------------- #
# 1.3 Split e protocolo causal
# --------------------------------------------------------------------------- #
def split_train_test(df: pd.DataFrame, split: str = SPLIT_DATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide por data na fronteira fixa (loc[:split], loc[split:]). Sem
    otimizacao do ponto de corte. Espera coluna 'date' (datetime)."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    corte = pd.Timestamp(split)
    train = d[d["date"] < corte].reset_index(drop=True)
    test = d[d["date"] >= corte].reset_index(drop=True)
    return train, test


def funding_zscore_causal(df: pd.DataFrame, janela: int = FUNDING_WIN) -> pd.Series:
    """z-score movel de 30 d (720 h) do funding: z_t = (fr_t - mu_t) / sigma_t.

    mu_t e sigma_t: media e dp de fundingRate nas 720 h ate t-1 (so o passado). O numerador
    e a taxa da propria hora, conhecida na abertura da vela t (o funding e liquidado na
    hora cheia). Reproduz a definicao de preparar_dados_btc.py.

    Obs.: aplicada ao painel ja cortado (sem o aquecimento pre-2024 do dataset
    original), os primeiros ~720 pontos diferem do funding_zscore ARMAZENADO —
    e burn-in, nao look-ahead. Os modelos usam a coluna armazenada (com aquecimento).
    """
    fr = pd.to_numeric(df["fundingRate"], errors="coerce")
    fp = fr.shift(1)
    return (fr - fp.rolling(janela).mean()) / fp.rolling(janela).std()


# --------------------------------------------------------------------------- #
# 1.1 Carregamento
# --------------------------------------------------------------------------- #
def _ler_par(par: tuple[Path, Path]) -> pd.DataFrame:
    frames = []
    for split, caminho in zip(["TRAIN", "TEST"], par):
        d = pd.read_csv(caminho, parse_dates=["date"])
        d["split"] = split
        frames.append(d)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )


def _validar(df: pd.DataFrame, chave: list[str], rotulo: str) -> None:
    faltando = [c for c in chave if c not in df.columns]
    if faltando:
        raise KeyError(f"[canonico.{rotulo}] colunas ausentes: {faltando}")
    # close e volume tem de ser completos; oi/intensidade podem ter NaN (barras invalidas/1a barra)
    for col in ("close", "volume"):
        n = int(pd.to_numeric(df[col], errors="coerce").isna().sum())
        if n:
            raise ValueError(f"[canonico.{rotulo}] coluna-chave '{col}' tem {n} NaN — dados corrompidos?")


def carrega_dados_1h(caminho: tuple[Path, Path] = DADOS_1H) -> pd.DataFrame:
    """Painel horario limpo (TRAIN+TEST), com as variaveis canonicas.

    Colunas garantidas: oi_deflacionado, dlog_oi_defl, queda_oi, ocorrencia (D_t),
    intensidade (iota_t, NaN quando D_t = 0),
    volume, target_return, funding_zscore (+ raw OHLCV, sum_open_interest_value,
    fundingRate, split, date). Levanta erro se faltar coluna-chave ou se houver
    NaN em close/volume.
    """
    df = _ler_par(caminho)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df.loc[df["volume"] < 0, "volume"] = np.nan
    df["oi_valor"] = pd.to_numeric(df["sum_open_interest_value"], errors="coerce").where(
        lambda s: s > 0
    )

    df["oi_deflacionado"] = oi_deflacionado(df)
    df["dlog_oi_defl"] = dlog_oi_deflacionado(df)
    df["queda_oi"] = queda_oi(df)
    df["ocorrencia"] = ocorrencia_queda(df)          # D_t
    df["intensidade"] = intensidade(df)              # iota_t = log(queda x volume), so com D_t = 1

    _validar(df, ["sum_open_interest_value", "close", "volume", "target_return",
                  "funding_zscore"] + ["oi_deflacionado", "queda_oi", "ocorrencia", "intensidade"],
             "carrega_dados_1h")
    return df


def carrega_dados_5m(caminho: tuple[Path, Path] = DADOS_5M) -> pd.DataFrame:
    """Painel 5 min (para alinhamento de eventos e diagnosticos de granularidade).

    Mesmas variaveis canonicas calculadas na grade de 5 min.
    """
    df = _ler_par(caminho)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["oi_deflacionado"] = oi_deflacionado(df)
    df["dlog_oi_defl"] = dlog_oi_deflacionado(df)
    df["queda_oi"] = queda_oi(df)
    df["ocorrencia"] = ocorrencia_queda(df)
    df["intensidade"] = intensidade(df)

    _validar(df, ["sum_open_interest_value", "close", "volume"]
             + ["oi_deflacionado", "queda_oi", "ocorrencia", "intensidade"], "carrega_dados_5m")
    return df


if __name__ == "__main__":
    d1 = carrega_dados_1h()
    print(f"1h: {len(d1)} linhas | horas sem queda (D=0): {100*(d1['ocorrencia']==0).mean():.1f}%")
    tr, te = split_train_test(d1)
    print(f"split: TRAIN {len(tr)} ({tr['date'].min().date()}..{tr['date'].max().date()})"
          f" | TEST {len(te)} ({te['date'].min().date()}..{te['date'].max().date()})")
    d5 = carrega_dados_5m()
    print(f"5m: {len(d5)} linhas")
