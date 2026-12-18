# -*- coding: utf-8 -*-
"""Figura dos eventos reais do cap. 2 (`squeezes_treino_2x2`), com os squeezes corrigidos.

Reusa as funções de `squeezes_auditoria_visual.py` (velas, volume, funding, estilo, eixos), com três diferenças:
  1. a faixa laranja é a cascata da regra (início e fim em 5 min, `eventos_squeezes_corrigidos.csv`), não a busca horária;
  2. a janela é a cascata ± 24 h (o modo `focus`, com FOCUS_PAD_HOURS = 24);
  3. as datas do eixo saem em português, e o funding ganha a referência de 0,01 % por 8 h.
O painel do OI mostra o OI nocional, em dólares.
As 5 notícias sem cascata entram sem faixa, com a janela centrada na hora da notícia.
Saídas: `saidas/eventos/paineis/*.png|pdf`, galeria e a composição 2×2 proposta."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import RAIZ, COMUM, DADOS_BTC, DADOS_SQUEEZES, DADOS, RES_EXPERIMENTOS, saida  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(COMUM))
import squeezes_auditoria_visual as O          # só as funções (o main dele não roda)
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image

OUT = saida("eventos"); PAI = OUT/"paineis"; PAI.mkdir(parents=True, exist_ok=True)
PAD = pd.Timedelta(hours=24)

EV = pd.read_csv(DADOS/"squeezes_corrigidos/eventos_squeezes_corrigidos.csv", parse_dates=["inicio_cascata", "fim_cascata", "hora_noticia"])
EXC = pd.read_csv(DADOS/"squeezes_corrigidos/eventos_excluidos.csv")
LISTA_ANTIGA = pd.read_csv(DADOS_SQUEEZES/"metadados/eventos_squeezes.csv", parse_dates=["evento"])
TITULOS = {e.slug: e.title for e in O.EVENTS}
CAT = pd.read_csv(RES_EXPERIMENTOS/'catalogo_cascatas.csv', parse_dates=['inicio', 'fim'])
ACENTOS = {"ATH rejeitado e liquidacao de longs": "ATH rejeitado e liquidação de longs", "Rebote apos liquidacao de longs": "Rebote após liquidação de longs",   # acentos
           "BTC abaixo de 100k e longs liquidados": "BTC abaixo de US$ 100 mil e longs liquidados", "10/10: cascata historica de longs": "10/10: cascata histórica de longs",
           "Queda pos-Fed e longs liquidados": "Queda pós-Fed e longs liquidados", "Shorts correm para a saida": "Shorts correm para a saída"}
def eixo_tempo_pt(ax, view):                                                                                      # datas em português (o formatador do matplotlib sai em inglês em janelas curtas)
    import matplotlib.dates as mdates
    t0, t1 = view.index.min(), view.index.max(); ticks = [t for t in pd.date_range(t0.ceil("12h"), t1.floor("12h"), freq="12h")]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t.day:02d}/{O.MONTHS_PT[t.month]}\n{t.hour:02d}h" for t in ticks])

def _base5():
    d = pd.concat([pd.read_csv(f"{DADOS_BTC}/dataset_tese_btc_5m_{s}.csv", usecols=["date", "close", "sum_open_interest_value"], parse_dates=["date"]) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))
    d["oid"] = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close; return d
def maior_corrida(d5, tipo, lo, hi):
    """Maior corrida da regra (mesma definição do catálogo, sem os limiares de 1 %) no sentido da notícia, nos dias da notícia."""
    s = -1 if tipo == "long" else 1; r = np.log(d5.close).diff().values; dlo = np.log(d5.oid).diff().values; Hh = d5.index; OID, PX = d5.oid.values, d5.close.values
    casc = np.where((dlo < 0) & (s*r > 0))[0]; casc = casc[(Hh[casc] >= lo) & (Hh[casc] <= hi)]; best = None
    for g in np.split(casc, np.where(np.diff(casc) > 2)[0] + 1):
        if len(g) == 0: continue
        a, b = int(g[0]), int(g[-1]); Q = 100*(1 - OID[b]/OID[a-1]); M = 100*s*(PX[b]/PX[a-1] - 1)
        if best is None or Q > best["Q"]: best = dict(ini=Hh[a], fim=Hh[b] + pd.Timedelta(minutes=5), Q=Q, M=M)
    return best

def casos():
    out = []
    for _, e in EV.iterrows():
        out.append(dict(chave=f"{e.inicio_cascata:%Y-%m-%d_%H%M}_{e.tipo}", tipo=e.tipo, titulo=ACENTOS.get(e.titulo, e.titulo), split=e.split, noticia=e.hora_noticia, ini=e.inicio_cascata, fim=e.fim_cascata, Q=e.Q_pct, M=e.M_pct, excluido=False))
    d5 = _base5()
    for _, x in EXC.iterrows():
        row = LISTA_ANTIGA[LISTA_ANTIGA.slug.str.startswith(x.noticia) & (LISTA_ANTIGA.tipo == x.tipo)].iloc[0]
        mc = maior_corrida(d5, x.tipo, row.inicio, row.fim)
        out.append(dict(mini_ini=mc['ini'], mini_fim=mc['fim'], mini_Q=mc['Q'], mini_M=mc['M'], chave=f"{x.noticia}_excluida_{x.tipo}", tipo=x.tipo, titulo=ACENTOS.get(TITULOS.get(row.slug, row.slug), TITULOS.get(row.slug, row.slug)), split=x.split, noticia=row.evento, ini=None, fim=None, Q=np.nan, M=np.nan, excluido=True, motivo=x.motivo))
    return out

def painel(df, c, path):
    centro = c["ini"] if c["ini"] is not None else c["mini_ini"]                                                 # sem cascata: janela em torno da maior corrida no sentido
    fim_c = c["fim"] if c["fim"] is not None else c["mini_fim"]
    view = df.loc[(df.index >= centro.floor("h") - PAD) & (df.index <= fim_c.ceil("h") + PAD)].copy()       # janela = cascata ± 24 h
    width = O.candle_width_days(view)
    fig, axes = plt.subplots(3, 1, figsize=(11.6, 7.0), sharex=True, constrained_layout=True, gridspec_kw={"height_ratios": [2.25, 1.05, 0.90]})
    ax_p, ax_oi, ax_f = axes
    O.add_volume_overlay(ax_p, view, width)
    O.plot_candles(ax_p, view.index, view["open"].values, view["high"].values, view["low"].values, view["close"].values, width=width, alpha=0.90, linewidth=0.70)
    rot = "Long squeeze" if c["tipo"] == "long" else "Short squeeze"
    ax_p.set_title(f"{rot}: {c['titulo']}" + (f"  [sem cascata pela regra; faixa cinza: maior saída de vendidos, {c['mini_Q']:.2f} % dos contratos]".replace(".", ",") if c["excluido"] else ""))
    ax_p.set_ylabel("Preço (US$)"); ax_p.yaxis.set_major_formatter(FuncFormatter(O.usd_k)); O.clean_axis(ax_p)
    oi_ = view["sum_open_interest_value"]                                                                        # OI só em dólares
    ax_oi.fill_between(view.index, oi_, oi_.min()*0.995, color=O.COLORS["blue"], alpha=0.14); ax_oi.plot(view.index, oi_, color=O.COLORS["blue"], linewidth=1.9)
    ax_oi.set_ylim(oi_.min()*0.995, oi_.max()*1.005); ax_oi.set_ylabel("OI nocional"); ax_oi.yaxis.set_major_formatter(FuncFormatter(O.usd_bi)); O.clean_axis(ax_oi)
    cores = np.where(view["fundingRate"] >= 0, O.COLORS["green"], O.COLORS["red"])
    ax_f.bar(view.index, view["fundingRate"], color=cores, width=width, alpha=0.86); ax_f.axhline(0, color=O.COLORS["black"], linewidth=0.85)
    ax_f.axhline(0.0001, color=O.COLORS["gray"], linestyle="--", linewidth=0.8)                                 # referência: 0,01 % por 8 h, o padrão da Binance
    ax_f.set_ylabel("Funding"); ax_f.set_xlabel("Tempo (UTC)"); ax_f.yaxis.set_major_formatter(FuncFormatter(O.funding_fmt)); eixo_tempo_pt(ax_f, view); O.clean_axis(ax_f)
    # faixa = intervalos de squeeze pela regra no período mostrado: todas as cascatas do catálogo no sentido da notícia
    # dentro da janela, mais a cascata listada (em 10/10/2025 a regra rotula o sentido ao contrário)
    s_ = -1 if c["tipo"] == "long" else 1
    cats = CAT[(CAT.s == s_) & (CAT.fim >= view.index.min()) & (CAT.inicio <= view.index.max())]
    faixas = [(r.inicio, r.fim) for r in cats.itertuples()] + ([(c["ini"], c["fim"])] if c["ini"] is not None else [])
    for ax in axes:
        for a_, b_ in faixas:
            ax.axvspan(a_, b_, color=O.COLORS["orange"], alpha=0.30, zorder=1); ax.axvline(a_, color=O.COLORS["orange"], linestyle="--", linewidth=0.8, zorder=4); ax.axvline(b_, color=O.COLORS["orange"], linestyle="--", linewidth=0.8, zorder=4)
        if c["excluido"]: ax.axvspan(c["mini_ini"], c["mini_fim"], color=O.COLORS["gray"], alpha=0.30, zorder=1)
    O.save(fig, path); plt.close(fig)

def compor(arquivos_titulos, saida, ncol=2, largura=15.36, altura_linha=4.88):
    nl = int(np.ceil(len(arquivos_titulos)/ncol)); fig, axs = plt.subplots(nl, ncol, figsize=(largura, altura_linha*nl))
    for ax in np.atleast_1d(axs).ravel(): ax.axis("off")
    for ax, (f, t) in zip(np.atleast_1d(axs).ravel(), arquivos_titulos): ax.imshow(Image.open(f)); ax.set_title(t, fontsize=10, fontweight="bold", pad=2)
    fig.subplots_adjust(left=.01, right=.99, top=.965 if nl <= 2 else .985, bottom=.01, wspace=.03, hspace=.07 if nl <= 2 else .12)
    fig.savefig(saida.with_suffix(".pdf")); fig.savefig(saida.with_suffix(".png"), dpi=110); plt.close(fig)

if __name__ == "__main__":
    O.configure_style(); df = O.load_hourly_data(); C = casos()
    for c in C: painel(df, c, PAI/c["chave"])
    pd.DataFrame(C).to_csv(OUT/"casos.csv", index=False)
    gal = [(PAI/f"{c['chave']}.png", f"{c['ini']:%d/%m/%Y %H:%M} · {c['tipo']} · {c['split'].lower()} · Q {c['Q']:.1f} %".replace(".", ",") if c["ini"] is not None else f"notícia {c['noticia']:%d/%m/%Y} · {c['tipo']} · excluída") for c in C]
    compor(gal, OUT/"galeria_17", ncol=3, largura=21, altura_linha=4.6)
    print("ok:", len(C), "painéis")

# ---- composições 2×2 (proposta e alternativa só-treino); rodar depois dos painéis ----
def compor_2x2():
    P_ = lambda k: PAI/f"{k}.png"
    proposta = [(P_("2024-03-05_1555_long"), "A. ATH rejeitado (05/03/2024): funding alto, compradores liquidados"),
                (P_("2025-04-22_2135_short"), "B. Alta do BTC (22/04/2025): funding negativo, vendidos liquidados"),
                (P_("2025-10-10_2120_long"), "C. 10/10/2025: a maior cascata, com o funding em silêncio"),
                (P_("2025-10-26_excluida_short"), "D. 26/10/2025: noticiado como short squeeze, mas o OI sobe")]
    so_treino = [(P_("2024-03-05_1555_long"), "A. ATH rejeitado (05/03/2024)"), (P_("2024-08-05_0055_long"), "B. Black Monday cripto (05/08/2024)"),
                 (P_("2024-12-19_1440_long"), "C. BTC abaixo de US$100 mil (19/12/2024)"), (P_("2025-04-22_2135_short"), "D. Alta do BTC e shorts liquidados (22/04/2025)")]
    compor(proposta, OUT/"squeezes_2x2_proposta"); compor(so_treino, OUT/"squeezes_2x2_so_treino")

if __name__ == "__main__":
    compor_2x2(); print("2x2 ok")
