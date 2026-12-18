# -*- coding: utf-8 -*-
"""Mapa de risco para leigos: a tabela 3×3 da descritiva desenhada.
Pergunta: olhando a última hora do mercado, qual a chance de uma cascata começar na hora seguinte?
Medidas (janela causal de 1 h = 12 barras de 5 min terminando em t; janelas dentro de cascata em curso fora):
  desalavancagem = média de ι_t nas barras com queda do OI; agitação do preço = dp de r_t (pb). Tercis com cortes do TREINO.
  Alvo: uma cascata do catálogo começa em t+1..t+12.
Painel A — dois exemplos reais do treino (uma hora calma e uma agitada, nenhuma perto de cascata): preço e contratos que saíram.
Painel B — o mapa: em cada célula, "1 em cada N horas" e quanto das horas cai ali. Treino na figura; teste em mapa_risco.json.
Saídas em saidas/ponte_regime/:
  P1b_mapa_risco.{pdf,png}             versão principal: só o mapa bivariado (dispersão -> azul, intensidade -> vermelho,
                                       as duas -> roxo), sem título nem legenda, com ícones esquemáticos nos eixos;
  P1b_mapa_risco_com_exemplos.{pdf,png} o mapa com as duas horas de exemplo (Painel A);
  P1b_mapa_risco_v2_texto, _v3_dois_paineis, _v4_icones   variantes (texto em primeiro plano; glifos de horas reais
                                       e mapa limpo; ícones esquemáticos coloridos nos eixos);
  mapa_risco.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

import sys; sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum")); from caminhos import RAIZ, RES_EXPERIMENTOS, saida; MF = RAIZ
OUT = saida("ponte_regime"); OUT.mkdir(parents=True, exist_ok=True)
GRID, SPINE, TXT, TXT2 = "#d9d9d9", "#b8b8b8", "#2f2f2f", "#6b6b6b"; VERM = "#C62828"
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "xtick.labelsize": 8.8,
                     "ytick.labelsize": 8.8, "mathtext.fontset": "dejavuserif", "figure.dpi": 150, "savefig.dpi": 240, "savefig.facecolor": "white",
                     "axes.facecolor": "white", "grid.color": GRID, "grid.linewidth": 0.62, "grid.alpha": 0.68})
def econ(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_color(SPINE); ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(length=0); ax.grid(True, axis="y", color=GRID, lw=0.62, alpha=0.68); ax.grid(False, axis="x")
def virg(x, nd=1): return f"{x:.{nd}f}".replace(".", ",")

# ------------------------------------------------------------------ dados (mesma construção de hmm3_volatil.py)
d = pd.concat([pd.read_csv(MF/f"dados/btc/dataset_tese_btc_5m_{s}.csv", parse_dates=["date"]).assign(split=s) for s in ("TRAIN", "TEST")])
d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min")); d["split"] = d["split"].ffill(); H = d.index
d["oid"] = d["sum_open_interest_value"].where(d["sum_open_interest_value"] > 0)/d["close"]; d["dlo"] = np.log(d["oid"]).diff(); d["r"] = np.log(d["close"]).diff()
x = np.clip(-d["dlo"], 0, None)*d["volume"]; d["iota"] = np.log(x.where(x > 0))
C = pd.read_csv(RES_EXPERIMENTOS/"catalogo_cascatas.csv", parse_dates=["inicio", "fim"])
ini = pd.Series(0, index=H); ini[C.inicio[C.inicio.isin(H)]] = 1
Y = (ini[::-1].rolling(12, min_periods=1).max()[::-1].shift(-1)).fillna(0).values.astype(bool)
dentro = np.zeros(len(d), bool); perto = np.zeros(len(d), bool)
for _, c in C.iterrows():
    dentro[(H >= c.inicio) & (H < c.fim)] = True; perto[(H >= c.inicio - pd.Timedelta(hours=6)) & (H < c.fim + pd.Timedelta(hours=6))] = True
xi = pd.Series(d["iota"].values, index=H).rolling(12, min_periods=3).mean().values
sr = pd.Series(d["r"].values, index=H).rolling(12, min_periods=8).std().values*1e4
tr = (d["split"] == "TRAIN").values
qx = np.nanquantile(xi[tr & np.isfinite(xi)], [1/3, 2/3]); qy = np.nanquantile(sr[tr & np.isfinite(sr)], [1/3, 2/3])
bx = np.digitize(xi, qx); by = np.digitize(sr, qy); ok = np.isfinite(xi) & np.isfinite(sr) & ~dentro
res = dict(cortes_iota_treino=[round(float(v), 3) for v in qx], cortes_dp_r_pb_treino=[round(float(v), 2) for v in qy])
for sp in ("TRAIN", "TEST"):
    m = ok & (d["split"].values == sp)
    p = np.array([[Y[m & (bx == i) & (by == j)].mean() for j in range(3)] for i in range(3)]); f = np.array([[(m & (bx == i) & (by == j)).sum()/m.sum() for j in range(3)] for i in range(3)])
    n = np.array([[int((m & (bx == i) & (by == j)).sum()) for j in range(3)] for i in range(3)])
    res[sp] = dict(base=round(float(Y[m].mean()), 5), prob=np.round(p, 5).tolist(), fracao_janelas=np.round(f, 4).tolist(), n_janelas=n.tolist(), razao_canto=round(float(p[2, 2]/p[0, 0]), 1))
PT, FT, base = np.array(res["TRAIN"]["prob"]), np.array(res["TRAIN"]["fracao_janelas"]), res["TRAIN"]["base"]

# ------------------------------------------------------------------ duas horas reais do treino: o "centro" das células de canto, longe de cascatas, hora cheia (termina em :55)
cand = tr & ok & ~perto & (H.minute == 55)
def exemplo(i, j):
    m = cand & (bx == i) & (by == j); ix = np.where(m)[0]; mx, my = np.median(xi[ix]), np.median(np.log(sr[ix]))
    z = ((xi[ix] - mx)/np.std(xi[ix]))**2 + ((np.log(sr[ix]) - my)/np.std(np.log(sr[ix])))**2; return int(ix[np.argmin(z)])
EX = {"calma": exemplo(0, 0), "agitada": exemplo(2, 2)}
res["exemplos"] = {k: dict(fim=str(H[t]), media_iota=round(float(xi[t]), 2), dp_r_pb=round(float(sr[t]), 1)) for k, t in EX.items()}

# ------------------------------------------------------------------ o mapa (função usada nas duas versões)
cmap = LinearSegmentedColormap.from_list("risco", ["#fdf5f4", "#f7d3cf", "#e58a82", "#b52222", "#7a1414"]); norm = LogNorm(vmin=0.0018, vmax=0.075)
def lum(p): return float(np.array(cmap(norm(p))[:3]) @ [0.2126, 0.7152, 0.0722])
def mapa(ax, titulo, exemplos=False, anotar=True):
    ax.imshow(PT, origin="lower", cmap=cmap, norm=norm, extent=(-0.5, 2.5, -0.5, 2.5))
    for i in range(3):
        for j in range(3):
            p = PT[i, j]; esc = lum(p) < 0.45; c1 = "white" if esc else TXT; c3 = "#f3d6d3" if esc else ("#3d3d3d" if lum(p) < 0.7 else TXT2)
            n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
            ax.text(j, i + 0.10, f"1 em {n_}", ha="center", va="center", fontsize=16, fontweight="bold", color=c1, zorder=4)
            ax.text(j, i - 0.13, f"{virg(100*p, 1)} %", ha="center", va="center", fontsize=10.5, color=c1, zorder=4)
            ax.text(j, i - 0.32, f"{virg(100*FT[i, j], 0)} % das horas", ha="center", va="center", fontsize=8.0, color=c3, zorder=4)
    for v in (0.5, 1.5): ax.axhline(v, color="white", lw=2.5); ax.axvline(v, color="white", lw=2.5)
    if exemplos:
        for (i, j), ex in (((0, 0), "Ex. 1"), ((2, 2), "Ex. 2")):
            ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=TXT, lw=2.0, ls=(0, (4, 2)), zorder=5))
            ax.text(j - 0.40, i + 0.38, ex, ha="left", va="center", fontsize=9, fontweight="bold", color="white" if lum(PT[i, j]) < 0.45 else TXT, zorder=6)
    ax.set_xticks(range(3)); ax.set_xticklabels(["baixa", "média", "alta"], fontsize=10)
    ax.set_yticks(range(3)); ax.set_yticklabels(["baixa", "média", "alta"], fontsize=10)
    ax.tick_params(length=0); ax.grid(False); [sp_.set_visible(False) for sp_ in ax.spines.values()]
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5)
    # eixos: seta de direção + nome intuitivo + definição técnica menor
    kw_seta = dict(arrowstyle="-|>", color=TXT2, lw=1.4, mutation_scale=14)
    ax.annotate("", xy=(1.0, -0.085), xytext=(0.0, -0.085), xycoords="axes fraction", arrowprops=kw_seta, annotation_clip=False)
    ax.text(1.0, -0.115, "preço mais disperso", transform=ax.transAxes, ha="right", va="top", fontsize=8.6, color=TXT2, style="italic")
    ax.text(0.5, -0.16, "dispersão do preço na última hora", transform=ax.transAxes, ha="center", va="top", fontsize=11, color=TXT)
    ax.text(0.5, -0.205, r"dp de $r_t$ nas 12 barras de 5 min (pb)", transform=ax.transAxes, ha="center", va="top", fontsize=8.8, color=TXT2)
    ax.annotate("", xy=(-0.105, 1.0), xytext=(-0.105, 0.0), xycoords="axes fraction", arrowprops=kw_seta, annotation_clip=False)
    ax.text(-0.105, 1.012, "desalavancagem\nmais intensa", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.6, color=TXT2, style="italic")
    ax.text(-0.19, 0.5, "intensidade da desalavancagem na última hora", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=11, color=TXT)
    ax.text(-0.155, 0.5, r"média de $\iota_t$ nas barras com queda do OI", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=8.8, color=TXT2)
    if anotar:
        # cantos e diagonal: a mensagem principal
        ax.text(0, 0.38, "risco baixo", ha="center", va="center", fontsize=9, style="italic", color=TXT, zorder=4)
        ax.text(2, 0.38 + 2, "risco alto", ha="center", va="center", fontsize=9, style="italic", color="white", zorder=4)
        for a0 in (0, 1):
            ax.annotate("", xy=(a0 + 0.64, a0 + 0.64), xytext=(a0 + 0.30, a0 + 0.30), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=2.2, mutation_scale=16), zorder=6)
        ax.annotate(f"{virg(PT[2, 2]/PT[0, 0], 0)}× mais risco\ndo canto baixo-baixo\nao alto-alto", xy=(2.5, 2.42), xytext=(2.62, 2.42), xycoords="data", ha="left", va="top", fontsize=10, fontweight="bold", color=TXT,
                    annotation_clip=False)
    ax.set_title(titulo, loc="left", color=TXT, pad=62, fontsize=11.5)
    ax.text(0, 1.105, "Quando a última hora tem mais desalavancagem e mais turbulência no preço,\na próxima hora fica mais propensa a uma cascata.", transform=ax.transAxes, ha="left", va="center", fontsize=9.6, style="italic", color=TXT)
    ax.text(0, 1.035, r"célula: $P(\mathrm{cascata\ começar\ na\ próxima\ hora}\;\mid\;\mathrm{intensidade\ e\ dispersão\ na\ hora\ anterior})$" + f"   ·   numa hora qualquer: 1 em {int(round(1/base))}",
            transform=ax.transAxes, ha="left", va="center", fontsize=8.8, color=TXT2)

# ------------------------------------------------------------------ variante v2 (texto em primeiro plano)
fig, ax = plt.subplots(figsize=(9.4, 7.4), layout="constrained")
mapa(ax, "Chance de uma cascata começar na próxima hora")
fig.savefig(OUT/"P1b_mapa_risco_v2_texto.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_mapa_risco_v2_texto.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ variante v3: glifos de horas reais + mapa limpo
import matplotlib.patheffects as pe
ESC = "#2f2f2f"
def glifo_hora(var, k):
    """hora real do treino, longe de cascatas, terminando em :55, no centro do tercil k da variável var ('sr' ou 'xi')."""
    if var == "sr":
        alvo = np.median(sr[cand & (by == k)]); ix = np.where(cand & (by == k) & (bx == 1))[0]
        cam = np.array([np.cumsum(d["r"].values[t - 11:t + 1]) for t in ix])*1e4
        liq = np.abs(cam[:, -1])/(sr[ix]*np.sqrt(12)); amp = np.abs(cam).max(1)/(sr[ix]*np.sqrt(12))   # deriva líquida e afastamento relativos: prefere oscilar em torno de zero
        z = (np.log(sr[ix]) - np.log(alvo))**2 + 0.5*liq**2 + 0.3*amp**2
    else:
        tot = lambda t: float(np.nansum(np.clip(-d["dlo"].values[t - 11:t + 1], 0, None)))                  # saída total na hora
        base_k = np.where(cand & (bx == k))[0]; alvo = np.median(xi[base_k]); alvo_t = np.median([tot(t) for t in base_k[::7]])
        ix = np.where(cand & (bx == k) & (by == 1))[0]; tt = np.array([tot(t) for t in ix])
        z = (xi[ix] - alvo)**2 + (np.log(tt + 1e-9) - np.log(alvo_t))**2
    return int(ix[np.argmin(z)])
completa = (pd.Series(np.isfinite(d["r"].values) & np.isfinite(d["dlo"].values)).rolling(12).sum().values == 12)   # hora sem buracos
cand = cand & completa
GP = [glifo_hora("sr", k) for k in range(3)]; GO = [glifo_hora("xi", k) for k in range(3)]
caminhos = [1e4*np.r_[0, np.cumsum(d["r"].values[t - 11:t + 1])] for t in GP]; quedas = [100*np.clip(-d["dlo"].values[t - 11:t + 1], 0, None) for t in GO]
LP = 1.08*max(np.abs(c).max() for c in caminhos); LQ = 1.08*max(q.max() for q in quedas)
res["glifos"] = dict(preco=[dict(fim=str(H[t]), dp_r_pb=round(float(sr[t]), 1)) for t in GP], oi=[dict(fim=str(H[t]), media_iota=round(float(xi[t]), 2), barras_com_queda=int(np.sum(d["dlo"].values[t - 11:t + 1] < 0))) for t in GO])
def spark(a, k, lw=1.5):
    a.plot(range(13), caminhos[k], color=ESC, lw=lw, solid_joinstyle="round"); a.axhline(0, color=SPINE, lw=0.6, zorder=0); a.set_ylim(-LP, LP); a.set_xlim(-0.3, 12.3); a.axis("off")
def blocos(a, k):
    a.bar(np.arange(12), -quedas[k], width=0.72, color=ESC); a.axhline(0, color=SPINE, lw=0.6, zorder=0); a.set_ylim(-LQ, LQ*0.08); a.set_xlim(-0.8, 11.8); a.axis("off")
NIV = ["baixa", "média", "alta"]

fig = plt.figure(figsize=(13.4, 6.6), layout="constrained")
fig.suptitle("Mais contratos saindo + preço mais turbulento = maior risco de cascata na hora seguinte", x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TXT)
sfA, sfB = fig.subfigures(1, 2, width_ratios=[0.78, 1.0], wspace=0.06)
gAll = sfA.subplots(4, 3, gridspec_kw=dict(wspace=0.15, hspace=0.1, height_ratios=[0.16, 1, 0.16, 1])); gA = gAll[[1, 3]]
for a_ in gAll[[0, 2]].ravel(): a_.axis("off")
sfA.suptitle("Painel A — O que resumimos da última hora", x=0.02, ha="left", fontsize=11, fontweight="bold", color=TXT)
for k in range(3):
    spark(gA[0, k], k, lw=1.7); gA[0, k].set_title(NIV[k], fontsize=10, color=TXT2, pad=2, fontweight="normal")
    blocos(gA[1, k], k); gA[1, k].set_title(NIV[k], fontsize=10, color=TXT2, pad=2, fontweight="normal")
gAll[0, 0].text(0, 0.5, "dispersão do preço  →", transform=gAll[0, 0].transAxes, fontsize=10.5, color=TXT, ha="left", va="center").set_in_layout(False)
gAll[2, 0].text(0, 0.5, "intensidade da desalavancagem  →", transform=gAll[2, 0].transAxes, fontsize=10.5, color=TXT, ha="left", va="center").set_in_layout(False)

ax = sfB.subplots(); ax.imshow(PT, origin="lower", cmap=cmap, norm=norm, extent=(-0.5, 2.5, -0.5, 2.5))
for v in (0.5, 1.5): ax.axhline(v, color="white", lw=2.5); ax.axvline(v, color="white", lw=2.5)
for i in range(3):
    for j in range(3):
        p = PT[i, j]; c1 = "white" if lum(p) < 0.45 else TXT; n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
        ax.text(j - 0.43, i + 0.27, f"1 em {n_}", ha="left", va="center", fontsize=15, fontweight="bold", color=c1, zorder=4)
        ax.text(j - 0.43, i + 0.06, f"{virg(100*p, 1)} %", ha="left", va="center", fontsize=10, color=c1, zorder=4)
ax.annotate("", xy=(2.44, 2.29), xytext=(-0.29, -0.44), arrowprops=dict(arrowstyle="-|>", color=ESC, lw=3.2, mutation_scale=26, shrinkA=0, shrinkB=0,
            path_effects=[pe.Stroke(linewidth=6, foreground="white", alpha=0.55), pe.Normal()]), zorder=6)
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); [sp_.set_visible(False) for sp_ in ax.spines.values()]
for k in range(3):   # eixos definidos por desenhos: os mesmos glifos do Painel A
    spark(ax.inset_axes([k/3 + 0.06, -0.135, 1/3 - 0.12, 0.085]), k, lw=1.2); ax.text((k + 0.5)/3, -0.165, NIV[k], transform=ax.transAxes, ha="center", va="top", fontsize=9, color=TXT2)
    blocos(ax.inset_axes([-0.175, k/3 + 0.09, 0.13, 1/3 - 0.18]), k); ax.text(-0.11, k/3 + 0.075, NIV[k], transform=ax.transAxes, ha="center", va="top", fontsize=9, color=TXT2)
ax.text(0.5, -0.225, "dispersão do preço  →", transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=TXT)
ax.text(-0.215, 0.5, "intensidade da desalavancagem  →", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=10.5, color=TXT)
ax.set_title("Painel B — Chance de cascata na próxima hora", loc="left", fontsize=11, fontweight="bold", color=TXT, pad=20)
ax.text(1.0, 1.015, f"base: 1 em {int(round(1/base))}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=TXT2)
fig.savefig(OUT/"P1b_mapa_risco_v3_dois_paineis.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_mapa_risco_v3_dois_paineis.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ variante v4: só o mapa, ícones esquemáticos coloridos nos eixos, sem seta
# Os ícones NÃO são dados: são desenhos exagerados que dizem "mais para a direita = preço mais nervoso; mais para cima = mais desalavancagem".
ROXO = ["#cbb8e8", "#8f6ac8", "#4a2585"]; VERMS = ["#f4bcb8", "#d9534f", "#8b1414"]
ZIG = np.array([0, .55, -.45, .9, -.75, .35, -1.0, .8, -.25, .65, -.9, .45, 0])
AMP = [0.07, 0.38, 1.0]
QUEDA = [np.array([0, .10, 0, 0, .14, 0, 0, 0, .08, 0, 0, 0]),
         np.array([.22, 0, .38, .26, 0, .42, 0, .3, 0, .2, 0, .28]),
         np.array([.55, .85, .62, 1.0, .72, .92, .6, 1.0, .8, .5, .74, .95])]
def icone_preco(a, k):
    a.plot(range(13), AMP[k]*ZIG, color=ROXO[k], lw=2.4, solid_joinstyle="round", solid_capstyle="round"); a.set_ylim(-1.1, 1.1); a.set_xlim(-0.4, 12.4); a.axis("off")
def icone_oi(a, k):
    a.bar(np.arange(12), -QUEDA[k], width=0.68, color=VERMS[k]); a.axhline(0, color=SPINE, lw=0.8, zorder=0); a.set_ylim(-1.08, 0.06); a.set_xlim(-0.8, 11.8); a.axis("off")
fig, ax = plt.subplots(figsize=(9.2, 8.0), layout="constrained")
ax.imshow(PT, origin="lower", cmap=cmap, norm=norm, extent=(-0.5, 2.5, -0.5, 2.5))
for v in (0.5, 1.5): ax.axhline(v, color="white", lw=3); ax.axvline(v, color="white", lw=3)
for i in range(3):
    for j in range(3):
        p = PT[i, j]; c1 = "white" if lum(p) < 0.45 else TXT; n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
        ax.text(j, i + 0.08, f"1 em {n_}", ha="center", va="center", fontsize=18, fontweight="bold", color=c1)
        ax.text(j, i - 0.18, f"{virg(100*p, 1)} %", ha="center", va="center", fontsize=11, color=c1)
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); [sp_.set_visible(False) for sp_ in ax.spines.values()]
for k in range(3):
    icone_preco(ax.inset_axes([k/3 + 0.045, -0.15, 1/3 - 0.09, 0.115]), k)
    ax.text((k + 0.5)/3, -0.165, NIV[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=ROXO[2])
    icone_oi(ax.inset_axes([-0.205, k/3 + 0.09, 0.17, 1/3 - 0.17]), k)
    ax.text(-0.12, k/3 + 0.075, NIV[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=VERMS[2])
ax.text(0.5, -0.215, "dispersão do preço  →", transform=ax.transAxes, ha="center", va="top", fontsize=12, color=ROXO[2], fontweight="bold")
ax.text(-0.235, 0.5, "intensidade da desalavancagem  →", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=12, color=VERMS[2], fontweight="bold")
ax.set_title("Chance de uma cascata começar na próxima hora", loc="left", fontsize=13, fontweight="bold", color=TXT, pad=50)
ax.text(0, 1.052, "Mais contratos saindo + preço mais turbulento = maior risco de cascata na hora seguinte", transform=ax.transAxes, ha="left", va="bottom", fontsize=10, style="italic", color=TXT)
ax.text(0, 1.012, f"numa hora qualquer: 1 em {int(round(1/base))}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=TXT2)
fig.savefig(OUT/"P1b_mapa_risco_v4_icones.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_mapa_risco_v4_icones.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ versão alternativa (opção 1): com as duas horas de exemplo
fig = plt.figure(figsize=(14.2, 6.9), layout="constrained"); sf = fig.subfigures(1, 2, width_ratios=[1.0, 1.1], wspace=0.05)
axA = sf[0].subplots(2, 2, sharex=True, sharey="col")
sf[0].suptitle("Painel A — O que resumimos da última hora do mercado", x=0.02, ha="left", fontsize=11, fontweight="bold", color=TXT)
for row, (k, rot) in enumerate((("calma", "Ex. 1, hora calma"), ("agitada", "Ex. 2, hora agitada"))):
    t = EX[k]; jan = slice(t - 11, t + 1); mins = np.arange(5, 61, 5); px = d["close"].values[t - 12:t + 1]
    preco = 100*(px[1:]/px[0] - 1); saida = 100*np.clip(-d["dlo"].values[jan], 0, None)
    a = axA[row, 0]; a.plot(np.r_[0, mins], np.r_[0, preco], color=TXT, lw=2.0, marker="o", ms=3.5); a.axhline(0, color=SPINE, lw=0.8)
    a.set_ylabel("preço desde o início\nda hora (%)"); a.set_title(f"{rot}: preço", loc="left", fontsize=9.6, color=TXT); econ(a)
    a = axA[row, 1]; a.bar(mins - 2.5, saida, width=4.0, color=VERM if k == "agitada" else "#9aa0a6")
    a.set_ylabel("queda do OI deflacionado\nna barra (%)"); a.set_title(f"{rot}: queda do OI", loc="left", fontsize=9.6, color=TXT); econ(a)
for a in axA[1]: a.set_xlabel("minutos da hora"); a.set_xticks([0, 15, 30, 45, 60])
axA[0, 0].set_xlim(-2, 62)
mapa(sf[1].subplots(), "Painel B — Chance de uma cascata começar na próxima hora", exemplos=True, anotar=False)
fig.savefig(OUT/"P1b_mapa_risco_com_exemplos.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_mapa_risco_com_exemplos.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ versão principal (v5): mapa bivariado, minimalista
# A cor da célula codifica as DUAS dimensões (dispersão -> azul; intensidade -> vermelho; as duas -> roxo; baixa-baixa -> quase branco).
# O risco está nos números. Sem título, sem legenda, sem ícones: a legenda vai para o .tex.
AZUL, VERMB = np.array([0.22, 0.42, 0.86]), np.array([0.86, 0.22, 0.22]); NIVS = [0.0, 0.45, 0.9]
PAL_BI = [["#f2f0f0", "#b7c6ea", "#4f78d8"],     # intensidade baixa: quase branco -> azul (mais dispersão)
          ["#eab1ae", "#bba3cf", "#6a6acb"],     # intensidade média
          ["#d9524e", "#a9529f", "#6a2f9e"]]     # intensidade alta: vermelho -> roxo (as duas altas)
def cor_bi(i, j):   # i = tercil da intensidade (linha), j = tercil da dispersão (coluna); paleta bivariada 3x3 definida à mão
    h = PAL_BI[i][j].lstrip("#"); return np.array([int(h[k:k + 2], 16)/255 for k in (0, 2, 4)])
def lum_rgb(c): return float(c @ [0.2126, 0.7152, 0.0722])
fig, ax = plt.subplots(figsize=(7.4, 6.6), layout="constrained")
img = np.array([[cor_bi(i, j) for j in range(3)] for i in range(3)]); ax.imshow(img, origin="lower", extent=(-0.5, 2.5, -0.5, 2.5))
for v in (0.5, 1.5): ax.axhline(v, color="white", lw=3); ax.axvline(v, color="white", lw=3)
for i in range(3):
    for j in range(3):
        p = PT[i, j]; c1 = "white" if lum_rgb(img[i, j]) < 0.5 else TXT; n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
        ax.text(j, i + 0.07, f"1 em {n_}", ha="center", va="center", fontsize=17, fontweight="bold", color=c1)
        ax.text(j, i - 0.2, f"{virg(100*p, 1)} %", ha="center", va="center", fontsize=10.5, color=c1)
# eixos definidos pelos ícones esquemáticos da v4, nas cores das dimensões (azul = preço; vermelho = intensidade)
AZ_IC = ["#9fb2e2", "#5f84d9", "#2c55c2"]; VM_IC = ["#eaa9a6", "#d9524e", "#a3201c"]
def icone_preco_c(a, k):
    a.plot(range(13), AMP[k]*ZIG, color=AZ_IC[k], lw=2.4, solid_joinstyle="round", solid_capstyle="round"); a.set_ylim(-1.1, 1.1); a.set_xlim(-0.4, 12.4); a.axis("off")
def icone_oi_c(a, k):
    a.bar(np.arange(12), -QUEDA[k], width=0.68, color=VM_IC[k]); a.axhline(0, color=SPINE, lw=0.8, zorder=0); a.set_ylim(-1.08, 0.06); a.set_xlim(-0.8, 11.8); a.axis("off")
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); [sp_.set_visible(False) for sp_ in ax.spines.values()]
for k in range(3):
    icone_preco_c(ax.inset_axes([k/3 + 0.045, -0.14, 1/3 - 0.09, 0.11]), k)
    ax.text((k + 0.5)/3, -0.155, NIV[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=TXT)
    icone_oi_c(ax.inset_axes([-0.2, k/3 + 0.09, 0.165, 1/3 - 0.17]), k)
    ax.text(-0.118, k/3 + 0.075, NIV[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=TXT)
ax.text(0.5, -0.205, "dispersão do preço na última hora", transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=TXT)
ax.text(-0.225, 0.5, "intensidade da desalavancagem na última hora", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=10.5, color=TXT)
fig.savefig(OUT/"P1b_mapa_risco.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_mapa_risco.png", bbox_inches="tight"); plt.close(fig)
res["v5_cores_celulas"] = [[("#%02x%02x%02x" % tuple(int(round(255*x)) for x in cor_bi(i, j))) for j in range(3)] for i in range(3)]

(OUT/"mapa_risco.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res, indent=1, ensure_ascii=False))
