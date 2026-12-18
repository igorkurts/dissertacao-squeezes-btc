# -*- coding: utf-8 -*-
"""test_canonico.py — guardioes dos invariantes do canonico.

Cada teste e um alarme: se alguem quebrar a definicao canonica, o teste grita
ANTES de virar figura/numero errado. Todos rodam em poucos segundos.

Intensidade: ocorrencia D_t = 1{queda*V > 0} e
iota_t = log(queda*V) so com D_t = 1.

Rodar:
    python3 test_canonico.py              # 9 rapidos (sem pytest)
    pytest test_canonico.py -m "not slow" # idem, sob pytest
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
import canonico  # noqa: E402

# marca @slow se houver pytest; senao vira no-op (roda standalone sem atrito)
try:
    import pytest
    slow = pytest.mark.slow
except Exception:  # pragma: no cover
    def slow(f):
        f._slow = True
        return f

# carrega uma vez (rapido, ~1 s)
DF1 = canonico.carrega_dados_1h()


# --------------------------------------------------------------------------- #
# 1) intensidade so existe quando ha queda, e e o log do produto
# --------------------------------------------------------------------------- #
def test_intensidade_so_na_queda():
    D = canonico.ocorrencia_queda(DF1)
    i = canonico.intensidade(DF1)
    x = canonico.queda_oi(DF1) * DF1["volume"]
    ok_dom = bool(((D == 1) == i.notna())[D.notna()].all())
    m = D == 1
    erro = float((np.exp(i[m]) / x[m] - 1).abs().max())
    assert ok_dom and erro < 1e-12, (
        f"iota deveria existir exatamente onde D=1 (ok={ok_dom}) e valer log(queda*V) "
        f"(erro relativo {erro:.2e}). Alguem voltou para log1p ou mudou a queda?"
    )


# --------------------------------------------------------------------------- #
# 2) queda e SO-QUEDA: zero exatamente onde o OI nao cai
# --------------------------------------------------------------------------- #
def test_queda_so_queda():
    dlog = canonico.dlog_oi_deflacionado(DF1)
    q = canonico.queda_oi(DF1)
    m = dlog.notna()
    bate = bool(((q[m] == 0) == (dlog[m] >= 0)).all())
    assert bate, (
        "queda_oi nao e zero exatamente onde dlog>=0 — alguem ligou a queda em "
        "acumulo de OI (provavel volta para |.| no lugar de max(.,0))."
    )


# --------------------------------------------------------------------------- #
# 3) horas sem queda ~51% (calmaria). Se sair de 48–54%, mudou a formula
# --------------------------------------------------------------------------- #
def test_fracao_sem_queda():
    D = canonico.ocorrencia_queda(DF1).dropna()
    frac = float((D == 0).mean())
    assert 0.48 <= frac <= 0.54, (
        f"{frac:.1%} das horas sem queda (D=0), esperado 48–54%. Fora disso alguem "
        f"mudou a formula da queda (ex.: voltou para |.|, que zera quase nada)."
    )


# --------------------------------------------------------------------------- #
# 4) coerencia 5m <-> 1h: a queda de 1h reagregada dos 5m bate com a nativa
# --------------------------------------------------------------------------- #
def test_alinhamento_5m_1h():
    d5 = canonico.carrega_dados_5m()
    s1 = pd.Series(canonico.queda_oi(DF1).to_numpy(), index=pd.to_datetime(DF1["date"]))
    # A base de 5 min tem o OI realinhado: a linha T carrega o OI$ do
    # instante T+5 (mesmo instante do close). A base de 1 h nao foi realinhada: a hora [T, T+60)
    # usa o OI$ das :55 (create_time) dividido pelo close de T+60. Para a comparacao fechar,
    # reagregamos o OI$ de 5 min na convencao da base de 1 h (shift(1): linha T = instante T, logo
    # resample.last pega as :55) e deflacionamos pelo close HORARIO, como a base de 1 h faz.
    oi5_usd = pd.Series(d5["sum_open_interest_value"].to_numpy(), index=pd.to_datetime(d5["date"]))
    oi5_usd_1h = oi5_usd.shift(1).resample("1h").last()
    close1 = pd.Series(DF1["close"].to_numpy(), index=pd.to_datetime(DF1["date"]))
    oi5_1h = (oi5_usd_1h / close1).where(lambda s: s > 0)
    q5 = (-np.log(oi5_1h.where(oi5_1h > 0)).diff()).clip(lower=0)
    j = pd.concat([s1.rename("a"), q5.rename("b")], axis=1).dropna()
    corr = float(j["a"].corr(j["b"]))
    assert corr >= 0.999, (
        f"corr(queda_1h_nativa, queda_5m_reagregada)={corr:.4f} < 0.999 — as grades "
        f"5m e 1h divergiram (alguem mexeu na deflacao/agregacao do OI?)."
    )


# --------------------------------------------------------------------------- #
# 5) funding sem look-ahead: z[t] nao muda ao esconder o futuro
# --------------------------------------------------------------------------- #
def test_sem_lookahead_funding():
    z_full = canonico.funding_zscore_causal(DF1).to_numpy()
    erro = 0.0
    for t in (2000, 6000, 10000, 14000, 17000):
        if t < len(z_full) and np.isfinite(z_full[t]):
            z_trunc = canonico.funding_zscore_causal(DF1.iloc[: t + 1]).to_numpy()[t]
            erro = max(erro, abs(z_full[t] - z_trunc))
    assert erro < 3e-14, (
        f"funding_zscore[t] muda ao truncar o futuro (erro={erro:.1e}) — ha "
        f"look-ahead (a janela/shift deve usar so o passado)."
    )


# --------------------------------------------------------------------------- #
# 5b) funding entra na vela da liquidação (0 h, 8 h, 16 h UTC), sem atraso
#     (ver dados/baixar_dados/corrigir_funding_hora.py)
# --------------------------------------------------------------------------- #
def test_funding_troca_na_liquidacao():
    for nome, d in (("1h", DF1), ("5m", canonico.carrega_dados_5m())):
        datas = pd.to_datetime(d["date"])
        fr = pd.to_numeric(d["fundingRate"], errors="coerce").to_numpy()
        troca = np.r_[False, fr[1:] != fr[:-1]]
        t = pd.DatetimeIndex(datas[troca])
        fora = t[~((t.minute == 0) & (t.hour % 8 == 0))]
        assert len(fora) == 0, (
            f"base de {nome}: {len(fora)} trocas do fundingRate fora de 0/8/16 h UTC "
            f"(primeira: {fora[0]}) — o funding voltou a atrasar uma vela."
        )


# --------------------------------------------------------------------------- #
# 5c) z do funding padroniza a taxa da propria hora: z_t = (fr_t - mu_t)/sigma_t,
#     mu_t e sigma_t nas 720 h ate t-1
# --------------------------------------------------------------------------- #
def test_z_funding_taxa_corrente():
    for nome, d in (("1h", DF1), ("5m", canonico.carrega_dados_5m())):
        g = {c: pd.to_numeric(d[c], errors="coerce").to_numpy() for c in
             ("fundingRate", "funding_prev", "funding_mean", "funding_std", "funding_zscore")}
        z_ft = (g["fundingRate"] - g["funding_mean"]) / g["funding_std"]
        z_ft1 = (g["funding_prev"] - g["funding_mean"]) / g["funding_std"]
        ok = np.isfinite(z_ft) & np.isfinite(g["funding_zscore"])
        troca = ok & (g["fundingRate"] != g["funding_prev"])
        erro = float(np.max(np.abs(g["funding_zscore"][ok] - z_ft[ok])))
        antigo = float(np.max(np.abs(g["funding_zscore"][troca] - z_ft1[troca])))
        assert erro < 1e-10 and antigo > 0.1, (
            f"base de {nome}: o funding_zscore armazenado nao e (fr_t - media)/dp "
            f"(erro {erro:.1e}; distancia para a forma antiga com fr_t-1: {antigo:.2e})."
        )
    # a funcao do canonico usa o mesmo numerador (comparada onde a grade nao tem buracos)
    zf = canonico.funding_zscore_causal(DF1).to_numpy()
    m = (pd.to_datetime(DF1["date"]) >= "2025-03-01").to_numpy()
    dif = float(np.nanmax(np.abs(zf[m] - pd.to_numeric(DF1["funding_zscore"]).to_numpy()[m])))
    assert dif < 1e-9, f"canonico.funding_zscore_causal difere da coluna armazenada em {dif:.1e} (numerador?)"


# --------------------------------------------------------------------------- #
# 6) split TRAIN/TEST sem overlap, fronteira fixa
# --------------------------------------------------------------------------- #
def test_split_sem_overlap():
    tr, te = canonico.split_train_test(DF1)
    inter = set(tr["date"]) & set(te["date"])
    assert not inter, f"TRAIN e TEST compartilham {len(inter)} timestamps."
    corte = pd.Timestamp(canonico.SPLIT_DATE)
    assert tr["date"].max() < corte <= te["date"].min(), (
        f"fronteira do split != {canonico.SPLIT_DATE} "
        f"(TRAIN max={tr['date'].max()}, TEST min={te['date'].min()})."
    )


# --------------------------------------------------------------------------- #
# 7) [LENTO] regime detecta: rho(P_alto, intensidade) >= 0.85. Protege o pilar B1
# --------------------------------------------------------------------------- #
def test_ancora_intensidade_5min():
    """A definicao canonica reproduz os numeros da figura aprovada de intensidade em 5 min
    (experimentos/resultados/intensidade_5min.json): velas do treino, media e dp de iota."""
    import json
    from caminhos import RES_EXPERIMENTOS
    d = canonico.carrega_dados_5m()
    d = d.set_index(pd.to_datetime(d["date"]))
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))   # grade completa, como as figuras
    d["split"] = d["split"].ffill()
    D, i = canonico.ocorrencia_queda(d), canonico.intensidade(d)
    tr = (d["split"] == "TRAIN").to_numpy()
    ref = json.loads((RES_EXPERIMENTOS / "intensidade_5min.json").read_text())
    n, z = int(D[tr].notna().sum()), i[tr].dropna().to_numpy()
    ok = (n == ref["barras_treino"], abs(z.mean() - ref["iota_media"]) < 1e-9, abs(z.std() - ref["iota_dp"]) < 1e-9)
    assert all(ok), f"ancora de 5 min nao bate: velas {n} x {ref['barras_treino']}, media {z.mean():.12f}, dp {z.std():.12f} ({ok})"


# --------------------------------------------------------------------------- #
# runner standalone (sem pytest)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    import time

    rapidos = [
        test_intensidade_so_na_queda, test_queda_so_queda, test_fracao_sem_queda,
        test_alinhamento_5m_1h, test_sem_lookahead_funding, test_funding_troca_na_liquidacao,
        test_z_funding_taxa_corrente, test_split_sem_overlap, test_ancora_intensidade_5min,
    ]
    falhas = 0
    t0 = time.time()
    for fn in rapidos:
        try:
            fn(); print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            falhas += 1; print(f"FAIL  {fn.__name__}\n      {e}")
    print(f"--- {len(rapidos)-falhas}/{len(rapidos)} OK em {time.time()-t0:.2f}s ---")

    sys.exit(1 if falhas else 0)
