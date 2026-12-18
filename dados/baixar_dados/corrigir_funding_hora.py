# -*- coding: utf-8 -*-
"""Corrige o atraso de uma vela na troca do funding.

PROBLEMA: em parte dos ciclos, a API da Binance devolve o
fundingTime alguns milissegundos depois da hora cheia (por exemplo, 08:00:00.005). Em
preparar_dados_btc.fetch_funding_history, o resample(freq).ffill() só enxerga a taxa nova na vela
seguinte. Na base oficial (19/06/2026), 539 ciclos trocam às 1 h, 9 h e 17 h UTC na base de 1 h e
às 0h05, 8h05 e 16h05 na de 5 min. São os mesmos ciclos nas duas bases.

CRITÉRIO: o funding fica disponível na hora em que é liquidado (0 h, 8 h e 16 h UTC), então a troca
volta para a vela da liquidação. Nesta correção, a definição do z não mudou: janela de 720 h (8 640
velas em 5 min), com funding_prev = fundingRate[t-1], como no cap. 4.

DEPOIS: o z passou a padronizar fr_t, com a mesma média e o mesmo dp
(dados/baixar_dados/z_funding_taxa_corrente.py). Rodado de novo, este script não encontra ciclos atrasados e
não muda nada; só a linha conferencia_z_armazenado deixa de ser zero, porque o z gravado já usa fr_t.

CORREÇÃO:
1. fundingRate: a taxa nova passa a valer desde a vela da liquidação.
2. funding_prev = fundingRate[t-1], na grade em que a janela foi calculada.
3. funding_mean e funding_std: corrigidos por diferença sobre os valores armazenados, somando à soma
   e à soma dos quadrados da janela só a mudança de funding_prev. A composição original da janela
   fica preservada: o aquecimento de dezembro de 2023 e as velas que o dropna do corte TRAIN/TEST
   removeu depois de a janela ser calculada (na base de 1 h, 7 horas com OI zerado: julho de 2024
   e 05/01/2025; reconhecidas por delta_oi = -1 na vela anterior).
4. funding_zscore = (funding_prev - funding_mean) / funding_std.
5. As cópias dessas colunas em dados_limpos_1h.csv e nas janelas dos squeezes (dados/squeezes e
   dados/squeezes_corrigidos_entradas) são atualizadas pela data; funding_bp = 10^4 x taxa.

Linhas fora do alcance da correção ficam iguais byte a byte.

LIMITAÇÕES (medidas e impressas pelo script):
- Aquecimento: até 30/01/2024 a janela inclui dezembro de 2023, que não está na base; um ciclo
  atrasado de dezembro de 2023 não pode ser corrigido.
- Base de 5 min: a grade em que a janela de 8 640 velas foi calculada não é recuperável vela a vela
  (o OI foi realinhado por corrigir_alinhamento_5m.py). A janela usa a grade do arquivo, mais a vela removida que
  ainda deixa rastro no funding_prev. O script mede o maior efeito dessa escolha sobre o z. Nenhuma
  figura usa o z de 5 min.

Uso:  python dados/baixar_dados/corrigir_funding_hora.py [--dry-run]
Idempotente: rodado de novo, não encontra ciclos atrasados e não muda nada. Os originais vão para
dados/_pre_funding_20261103/ (fora do git), com a mesma estrutura de pastas.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS, DADOS_BTC, DADOS_SQUEEZES  # noqa: E402

BACKUP = DADOS / "_pre_funding_20261103"
COLS = ["fundingRate", "funding_prev", "funding_mean", "funding_std", "funding_zscore"]
BASES = {"1h": ("", 720, pd.Timedelta("1h")), "5m": ("_5m", 8640, pd.Timedelta("5min"))}
TOL = 1e-14


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def ler(p: Path) -> tuple[list[str], list[list[str]]]:
    with p.open(newline="", encoding="utf-8") as f:
        linhas = list(csv.reader(f))
    return linhas[0], linhas[1:]


def texto(cab: list[str], linhas: list[list[str]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cab)
    w.writerows(linhas)
    return buf.getvalue()


def num(x: float) -> str:
    """Mesmo formato do pandas.to_csv: o repr mais curto que reconstrói o float."""
    return repr(float(x))


def gravar(p: Path, cab, linhas, dry: bool):
    novo = texto(cab, linhas)
    if novo == p.read_text(encoding="utf-8"):
        return False
    if not dry:
        destino = BACKUP / p.relative_to(DADOS)
        if not destino.exists():
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, destino)
        p.write_text(novo, encoding="utf-8")
    return True


def para_float(s: str) -> float:
    return float(s) if s != "" else np.nan


# ---------------------------------------------------------------------------------------------
# 1. bases
# ---------------------------------------------------------------------------------------------
def grade_da_janela(datas: pd.DatetimeIndex, fr: np.ndarray, fp: np.ndarray, doi: np.ndarray, passo, freq: str):
    """Velas que não estão no arquivo, mas estavam na grade quando a janela foi calculada."""
    completa = pd.date_range(datas[0], datas[-1], freq=passo)
    faltam = completa.difference(datas)
    extra: list[pd.Timestamp] = []
    for t in faltam:
        k = datas.searchsorted(t) - 1                      # última vela do arquivo antes de t
        if freq == "1h":
            if doi[k] == -1.0 or (extra and t - extra[-1] == passo):
                extra.append(t)
        else:
            # 5 min: só a vela removida que deixou rastro (o funding_prev da vela seguinte não é a taxa da anterior)
            j = k + 1
            if j < len(datas) and datas[j] - t == passo and fp[j] != fr[k]:
                extra.append(t)
    return pd.DatetimeIndex(extra)


def estatisticas_corrigidas(G, fr_g, fp_old_g, fp_new_g, m_old, s_old, N, em_arq):
    """Média e desvio da janela de N velas da grade G, corrigidos por diferença."""
    d1 = pd.Series(fp_new_g - fp_old_g, index=G)
    d2 = pd.Series(fp_new_g ** 2 - fp_old_g ** 2, index=G)
    rs1 = d1.rolling(N, min_periods=1).sum().to_numpy()[em_arq]
    rs2 = d2.rolling(N, min_periods=1).sum().to_numpy()[em_arq]
    S1 = N * m_old + rs1
    S2 = (N - 1) * s_old ** 2 + N * m_old ** 2 + rs2
    m_new = S1 / N
    s_new = np.sqrt(np.maximum((S2 - N * m_new ** 2) / (N - 1), 0.0))
    tocada = (rs1 != 0) | (rs2 != 0)
    return m_new, s_new, tocada


def corrigir_base(freq: str, dry: bool) -> dict:
    pref, N, passo = BASES[freq]
    arquivos = [DADOS_BTC / f"dataset_tese_btc{pref}_{s}.csv" for s in ("TRAIN", "TEST")]
    lidos = [ler(a) for a in arquivos]
    for a, (cab, linhas) in zip(arquivos, lidos):
        assert texto(cab, linhas) == a.read_text(encoding="utf-8"), f"{a.name}: o CSV não faz ida e volta exata"
    cab = lidos[0][0]
    assert lidos[1][0] == cab
    n_tr = len(lidos[0][1])
    linhas = lidos[0][1] + lidos[1][1]
    ix = {c: cab.index(c) for c in COLS + ["date", "delta_oi"]}
    datas = pd.DatetimeIndex(pd.to_datetime([l[ix["date"]] for l in linhas]))
    assert datas.is_monotonic_increasing and datas.is_unique
    v = {c: np.array([para_float(l[ix[c]]) for l in linhas]) for c in COLS + ["delta_oi"]}

    # grade da janela: arquivo + velas removidas depois
    extra = grade_da_janela(datas, v["fundingRate"], v["funding_prev"], v["delta_oi"], passo, freq)
    G = datas.union(extra)
    em_arq = G.get_indexer(datas)
    fr_g = pd.Series(np.nan, index=G)
    fr_g.iloc[em_arq] = v["fundingRate"]
    # taxa de uma vela removida = funding_prev da vela seguinte (quando consecutiva), senão a anterior
    for t in extra:
        j = datas.searchsorted(t)
        if j < len(datas) and datas[j] - t == passo:
            fr_g[t] = v["funding_prev"][j]
    fr_g = fr_g.ffill()
    fp_old_g = fr_g.shift(1).to_numpy(copy=True)
    fp_old_g[0] = v["funding_prev"][0]
    conf_fp = np.abs(fp_old_g[em_arq] - v["funding_prev"])
    assert np.nanmax(conf_fp) == 0.0, f"{freq}: funding_prev armazenado difere de fundingRate[t-1] na grade"

    # ciclos atrasados (na grade)
    fr_old = fr_g.to_numpy(copy=True)
    fr_new = fr_old.copy()
    troca = np.r_[False, fr_old[1:] != fr_old[:-1]]
    ciclos = []
    for i in np.flatnonzero(troca):
        t = G[i]
        if t.minute == 0 and t.hour % 8 == 0:
            continue
        H = t.floor("8h")
        assert t - H <= 2 * passo, f"{freq}: troca fora do padrão em {t}"
        ks = [k for k in range(i - 1, -1, -1) if G[k] >= H]
        assert ks, f"{freq}: nenhuma vela entre {H} e {t}"
        assert all(fr_old[k] == fr_old[i - 1] for k in ks)
        for k in ks:
            fr_new[k] = fr_old[i]
        ciclos.append(dict(liquidacao=H, troca_na_base=t, taxa_anterior=fr_old[i - 1], taxa_nova=fr_old[i]))
    fp_new_g = pd.Series(fr_new, index=G).shift(1).to_numpy(copy=True)
    fp_new_g[0] = fp_old_g[0]

    m_new, s_new, tocada = estatisticas_corrigidas(G, fr_g, fp_old_g, fp_new_g, v["funding_mean"], v["funding_std"], N, em_arq)
    novo = {
        "fundingRate": fr_new[em_arq],
        "funding_prev": fp_new_g[em_arq],
        "funding_mean": np.where(tocada, m_new, v["funding_mean"]),
        "funding_std": np.where(tocada, s_new, v["funding_std"]),
    }
    z_rec = (v["funding_prev"] - v["funding_mean"]) / v["funding_std"]
    conf_z = float(np.nanmax(np.abs(z_rec - v["funding_zscore"])))
    novo["funding_zscore"] = np.where(tocada, (novo["funding_prev"] - novo["funding_mean"]) / novo["funding_std"], v["funding_zscore"])

    rel = dict(freq=freq, linhas=len(datas), velas_removidas_na_janela=len(extra), ciclos_atrasados=len(ciclos),
               conferencia_z_armazenado=conf_z)

    # conferência: recálculo direto na grade (exato depois do aquecimento, se a grade for a original)
    fp_new_s = pd.Series(fp_new_g, index=G)
    m_dir = fp_new_s.rolling(N).mean().to_numpy()[em_arq]
    s_dir = fp_new_s.rolling(N).std().to_numpy()[em_arq]
    fp_old_s = pd.Series(fp_old_g, index=G)
    m_dir_old = fp_old_s.rolling(N).mean().to_numpy()[em_arq]
    ok = ~np.isnan(m_dir)
    rel["janela_reproduz_armazenado"] = float(np.nanmax(np.abs(m_dir_old[ok] - v["funding_mean"][ok])))
    rel["diferenca_vs_recalculo_direto_media"] = float(np.nanmax(np.abs(m_dir[ok] - novo["funding_mean"][ok])))
    rel["diferenca_vs_recalculo_direto_dp"] = float(np.nanmax(np.abs(s_dir[ok] - novo["funding_std"][ok])))
    rel["aquecimento_ate"] = str(datas[~ok].max()) if (~ok).any() else None
    if freq == "1h":
        assert rel["janela_reproduz_armazenado"] < TOL, "a grade inferida não reproduz a média armazenada"
        assert rel["diferenca_vs_recalculo_direto_media"] < TOL and rel["diferenca_vs_recalculo_direto_dp"] < TOL
    else:
        # limite do efeito da grade: refaz com a grade completa (todas as velas faltantes) e compara o z
        Gc = pd.date_range(datas[0], datas[-1], freq=passo)
        em_c = Gc.get_indexer(datas)
        frc = pd.Series(np.nan, index=Gc)
        frc.iloc[em_c] = v["fundingRate"]
        frc_new = frc.copy()
        frc_new.iloc[em_c] = novo["fundingRate"]
        frc, frc_new = frc.ffill().to_numpy(), frc_new.ffill().to_numpy()
        fpo = pd.Series(frc, index=Gc).shift(1).to_numpy(copy=True); fpo[0] = v["funding_prev"][0]
        fpn = pd.Series(frc_new, index=Gc).shift(1).to_numpy(copy=True); fpn[0] = v["funding_prev"][0]
        mc, sc, tc = estatisticas_corrigidas(Gc, None, fpo, fpn, v["funding_mean"], v["funding_std"], N, em_c)
        zc = np.where(tc, (novo["funding_prev"] - np.where(tc, mc, v["funding_mean"])) / np.where(tc, sc, v["funding_std"]), v["funding_zscore"])
        rel["limite_efeito_grade_no_z_5m"] = float(np.nanmax(np.abs(zc - novo["funding_zscore"])))

    # grava (só as linhas que mudaram)
    mudou = {c: ~((novo[c] == v[c]) | (np.isnan(novo[c]) & np.isnan(v[c]))) for c in COLS}
    rel["linhas_alteradas"] = {c: int(mudou[c].sum()) for c in COLS}
    for i in np.flatnonzero(np.any([mudou[c] for c in COLS], axis=0)):
        for c in COLS:
            if mudou[c][i]:
                linhas[i][ix[c]] = num(novo[c][i])
    rel["arquivos"] = {}
    for a, parte in zip(arquivos, (linhas[:n_tr], linhas[n_tr:])):
        antes = sha(a)
        alterado = gravar(a, cab, parte, dry)
        rel["arquivos"][a.name] = (antes, sha(a) if (alterado and not dry) else antes)
    tabela = pd.DataFrame({c: novo[c] for c in COLS}, index=datas)
    tabela_old = pd.DataFrame({c: v[c] for c in COLS}, index=datas)
    return dict(relatorio=rel, ciclos=ciclos, novo=tabela, antigo=tabela_old)


# ---------------------------------------------------------------------------------------------
# 2. cópias das colunas em outros arquivos
# ---------------------------------------------------------------------------------------------
def atualizar_copias(arq: Path, res: dict, colunas: list[str], dry: bool) -> dict:
    cab, linhas = ler(arq)
    assert texto(cab, linhas) == arq.read_text(encoding="utf-8"), f"{arq}: o CSV não faz ida e volta exata"
    novo, antigo = res["novo"], res["antigo"]
    ix = {c: cab.index(c) for c in colunas if c in cab}
    ib = cab.index("funding_bp") if "funding_bp" in cab else None
    idate = cab.index("date")
    n_alt, maior_dif_antigo = 0, 0.0
    for l in linhas:
        t = pd.Timestamp(l[idate])
        if t not in novo.index:
            continue
        alterou = False
        for c, j in ix.items():
            a_arq = para_float(l[j])
            a_base, n_base = antigo.at[t, c], novo.at[t, c]
            if not (np.isnan(a_arq) and np.isnan(a_base)):
                maior_dif_antigo = max(maior_dif_antigo, abs(a_arq - a_base) / max(abs(a_base), 1e-300))
            if n_base != a_base:
                l[j] = num(n_base)
                alterou = True
                if c == "fundingRate" and ib is not None:
                    l[ib] = num(n_base * 10000)
        n_alt += alterou
    assert maior_dif_antigo < 1e-12, f"{arq}: as colunas de funding não são cópias da base (dif. relativa {maior_dif_antigo:.2e})"
    alterado = gravar(arq, cab, linhas, dry) if n_alt else False
    return dict(arquivo=str(arq.relative_to(DADOS)), linhas_alteradas=n_alt, gravado=alterado)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="mede e informa, sem gravar")
    a = ap.parse_args()

    res = {f: corrigir_base(f, a.dry_run) for f in ("1h", "5m")}
    for f, r in res.items():
        rel = r["relatorio"]
        print(f"\n== base de {f}")
        for k, x in rel.items():
            print(f"   {k}: {x}")

    # os mesmos ciclos nas duas bases
    c1 = {c["liquidacao"]: c for c in res["1h"]["ciclos"]}
    c5 = {c["liquidacao"]: c for c in res["5m"]["ciclos"]}
    print(f"\nciclos atrasados: 1 h {len(c1)}, 5 min {len(c5)}, nos dois {len(set(c1) & set(c5))}")
    tab = pd.DataFrame([dict(liquidacao=H, troca_atrasada_1h=c1[H]["troca_na_base"], troca_atrasada_5m=c5[H]["troca_na_base"] if H in c5 else pd.NaT,
                             taxa_anterior=c1[H]["taxa_anterior"], taxa_nova=c1[H]["taxa_nova"]) for H in sorted(c1)])
    if len(tab) and not a.dry_run:
        tab.to_csv(DADOS_BTC / "funding_ciclos_corrigidos_20261103.csv", index=False)

    # cópias
    copias = [(DADOS_BTC / "dados_limpos_1h.csv", "1h", ["funding_zscore"])]
    for raiz in (DADOS_SQUEEZES, DADOS / "squeezes_corrigidos_entradas"):
        for p in sorted(raiz.rglob("*.csv")):
            partes = p.relative_to(raiz).parts
            if "1h" in partes or "5m" in partes:
                copias.append((p, "1h" if "1h" in partes else "5m", COLS))
    print("\ncópias das colunas de funding:")
    for p, f, cols in copias:
        r = atualizar_copias(p, res[f], cols, a.dry_run)
        if r["linhas_alteradas"]:
            print(f"   {r['arquivo']}: {r['linhas_alteradas']} linhas")
    print("\n(dry-run: nada foi gravado)" if a.dry_run else f"\noriginais em {BACKUP.relative_to(DADOS.parent)}/")


if __name__ == "__main__":
    main()
