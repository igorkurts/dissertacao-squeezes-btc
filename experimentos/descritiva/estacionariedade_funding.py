# -*- coding: utf-8 -*-
"""Tabelas de estacionariedade do funding (cap. 4).

1. Tabela de estacionariedade: ADF (autolag AIC) e KPSS (constante, defasagens automáticas) e o phi do
   AR(1) da série bruta (fundingRate) e da padronizada (coluna funding_zscore), em FULL, TRAIN e TEST.
   Com a base de 19/06, reproduz os 18 números da tabela da tese.
2. Valores críticos simulados: o funding bruto é simulado em passos de 8 h sob dois
   nulos, (A) passeio aleatório e (B) AR(1) com o phi estimado em 8 h, repetido na grade horária, padronizado
   como na tese e testado da mesma forma. Reporta a fração de rejeições e o p-valor empírico das estatísticas
   observadas.

Numerador da padronização simulada: por padrão fr_t (z_t = (fr_t - mu_t)/sigma_t, mu e sigma nas 720 h
até t-1, como na base); `--numerador-defasado` usa fr_{t-1}. Com a base de 19/06 e `--numerador-defasado`, a
simulação reproduz experimentos/resultados/estacionariedade_funding.json.

    python experimentos/descritiva/estacionariedade_funding.py [--base DIR] [--numerador-defasado] [--B 200] [--saida ARQ.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
import canonico  # noqa: E402
from caminhos import SAIDAS  # noqa: E402

SEED, W = 20260616, 720


def testes(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    ad = adfuller(x, autolag="AIC")
    ks = kpss(x, regression="c", nlags="auto")
    return dict(adf_stat=float(ad[0]), adf_p=float(ad[1]), kpss_stat=float(ks[0]), kpss_p=float(ks[1]))


def phi(x: np.ndarray) -> float:
    x = pd.Series(x).dropna()
    return float(x.autocorr(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", help="pasta com dataset_tese_btc_{TRAIN,TEST}.csv (padrão: dados/btc)")
    ap.add_argument("--numerador-defasado", action="store_true", help="padroniza a simulação com fr_{t-1}, a convenção defasada")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--saida", default=str(SAIDAS / "estacionariedade" / "estacionariedade_funding.json"))
    a = ap.parse_args()

    df = canonico.carrega_dados_1h(tuple(Path(a.base) / f"dataset_tese_btc_{s}.csv" for s in ("TRAIN", "TEST"))) if a.base else canonico.carrega_dados_1h()
    df["date"] = pd.to_datetime(df["date"])
    fund = pd.to_numeric(df["fundingRate"], errors="coerce")
    tr = (df["split"] == "TRAIN").to_numpy()
    splits = {"FULL": np.ones(len(df), bool), "TRAIN": tr, "TEST": ~tr}
    z_obs = pd.to_numeric(df["funding_zscore"], errors="coerce").to_numpy()

    def padroniza(f):
        f = pd.Series(f)
        fp = f.shift(1)
        num = fp if a.numerador_defasado else f
        return ((num - fp.rolling(W).mean()) / fp.rolling(W).std()).to_numpy()

    # 1. tabela de estacionariedade
    tabela = {}
    for nome, s in (("bruta", fund.to_numpy()), ("padronizada", z_obs)):
        tabela[nome] = {k: {**testes(s[m]), "phi_ar1": phi(s[m])} for k, m in splits.items()}
    print(json.dumps(tabela, indent=1))

    # 2. simulação
    obs = {k: {q: tabela["padronizada"][k][q] for q in ("adf_stat", "adf_p", "kpss_stat", "kpss_p")} for k in splits}
    f8 = fund.to_numpy()[::8]
    f8 = f8[np.isfinite(f8)]
    phi8 = float(np.corrcoef(f8[1:], f8[:-1])[0, 1])
    sd8 = float(np.std(np.diff(f8)))
    print(f"phi(8h) = {phi8:.4f}; sd(Δ8h) = {sd8:.2e}; B = {a.B}; numerador = {'fr_t-1' if a.numerador_defasado else 'fr_t'}")
    rng = np.random.default_rng(SEED)
    res = {"base": a.base or "dados/btc", "numerador": "fr_t-1" if a.numerador_defasado else "fr_t",
           "tabela": tabela, "obs": obs, "phi8": phi8, "sd8": sd8, "B": a.B, "sim": {}}
    for nulo, ph in (("A_passeio_aleatorio", 1.0), ("B_AR1_phi_estimado", phi8)):
        t0 = time.time()
        st = {k: {"adf_stat": [], "adf_p": [], "kpss_stat": [], "kpss_p": []} for k in splits}
        for _ in range(a.B):
            n8 = int(np.ceil(len(df) / 8)) + 100
            e = rng.normal(0, sd8, n8)
            x8 = np.empty(n8)
            x8[0] = f8[0]
            for t in range(1, n8):
                x8[t] = ph * x8[t - 1] + e[t]
            x1 = np.repeat(x8, 8)[100 * 8: 100 * 8 + len(df)]   # forward-fill para 1 h, sem o aquecimento
            z = padroniza(x1)
            for k, m in splits.items():
                r = testes(z[m])
                for q in st[k]:
                    st[k][q].append(r[q])
        out = {}
        for k in splits:
            S = {q: np.array(v) for q, v in st[k].items()}
            out[k] = dict(frac_adf_rejeita=float(np.mean(S["adf_p"] < 0.05)), frac_kpss_rejeita=float(np.mean(S["kpss_p"] < 0.05)),
                          p_emp_adf=float(np.mean(S["adf_stat"] <= obs[k]["adf_stat"])), p_emp_kpss=float(np.mean(S["kpss_stat"] >= obs[k]["kpss_stat"])),
                          adf_stat_q05=float(np.quantile(S["adf_stat"], .05)), kpss_stat_q95=float(np.quantile(S["kpss_stat"], .95)))
        res["sim"][nulo] = out
        print(f"{nulo}: {time.time() - t0:.0f} s")
        print(json.dumps(out, indent=1))
    destino = Path(a.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(res, indent=1))
    print("salvo em", destino)


if __name__ == "__main__":
    main()
