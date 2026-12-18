# -*- coding: utf-8 -*-
"""fig_tres_fases.py — a figura de três faixas (Parte 2).

Três camadas empilhadas, alinhadas pelos mesmos squeeze-horas no eixo x, com as
duas fronteiras de fase (+3,5 → −3,5 → 0) como linhas verticais cruzando tudo:

  (cima)  intensidade uniforme (teal) — o regime segue observável (99,97%) nas 3 fases.
  (meio)  β verdadeiro em degraus (tracejado) + β POSTERIOR do filtro online (trajetória);
          cada ponto marca a predição um-passo-à-frente (do PRIOR): quadrado verde = acertou
          o sinal do retorno, círculo vermelho = errou.
  (baixo) barras do acerto direcional por método × fase — fixo, online, informado —
          médias do Monte Carlo (tres_fases_mc.csv), acaso (50%) pontilhado.

Série = transformação determinística validada na Parte 1 (não re-rola, não re-audita).
Placar anotado = números do MONTE CARLO da Parte 1 (estáveis), não da realização única.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import ListedColormap
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))                  # canonico_sintetico.py
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import RES_EXPERIMENTOS, SAIDAS  # noqa: E402
import canonico_sintetico as cs  # noqa: E402

OUT_PDF = SAIDAS / "figuras" / "sintetico"
OUT_PNG = SAIDAS / "figuras-png" / "sintetico"
RES = RES_EXPERIMENTOS / "sintetico"
OUT_PDF.mkdir(parents=True, exist_ok=True); OUT_PNG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({"figure.dpi": 130, "savefig.dpi": 240, "font.size": 10.5,
                     "axes.spines.top": False, "axes.spines.right": False})
TEAL, INK, BLUE, LAT, REF = "#16a085", "#2c3e50", "#1f4e79", "#9aa0a6", "#555555"
GREEN, RED = "#27ae60", "#c0392b"

# placar MC (Parte 1): (fase1, fase2, fase3) por método
# nomes dos métodos: fixo · online · informado
MC = {"fixo":      (79.8, 19.0, 50.8),
      "online":    (74.0, 73.6, 48.8),
      "informado": (79.8, 81.0, 50.0)}


def episodios(s):
    e = np.diff(np.concatenate(([0], s, [0]))); return np.where(e == 1)[0], np.where(e == -1)[0]


def particao3(s):
    st, en = episodios(s); dur = en - st; cum = np.cumsum(dur); tot = dur.sum(); best = None
    for i in range(len(st) - 2):
        for j in range(i + 1, len(st) - 1):
            g = [cum[i], cum[j] - cum[i], tot - cum[j]]; sc = max(abs(x - tot / 3) for x in g)
            if best is None or sc < best[0]: best = (sc, i, j)
    _, i, j = best
    return int(st[i + 1]), int(st[j + 1])


def build():
    s = cs.gerar_regime(); funding = cs.gerar_funding(); intens = cs.gerar_intensidade(s)
    ruido = np.random.default_rng(cs.SEED_RETORNO).standard_normal(len(s))   # MESMO ruído canônico
    b1, b2 = particao3(s)                                                    # fronteiras validadas
    h = np.arange(len(s)); fase = np.ones(len(s), int); fase[h >= b1] = 2; fase[h >= b2] = 3
    beta_sq = np.where(fase == 1, 3.5, np.where(fase == 2, -3.5, 0.0))
    beta_t = np.where(s == 1, beta_sq, 0.0); sig = np.where(s == 1, cs.SIG_SQUEEZE, cs.SIG_CALMO)
    r3 = beta_t * funding + sig * ruido
    hs = np.where(s == 1)[0]                                                 # 77 squeeze-horas
    return dict(fase_sq=fase[hs], intens_sq=intens[hs], fund=funding[hs], r=r3[hs],
                bt=np.where(fase[hs] == 1, 3.5, np.where(fase[hs] == 2, -3.5, 0.0)))


def predicoes(d):
    fund, r, bt, fase_sq = d["fund"], d["r"], d["bt"], d["fase_sq"]
    truth = np.sign(r)
    # fixo: β da fase 1 (sinal +) -> prediz sign(funding)
    m1 = fase_sq == 1; bfroz = (fund[m1] @ r[m1]) / (fund[m1] @ fund[m1])
    hit_c = (np.sign(bfroz * fund) == truth).astype(int)
    # online: PRIOR um-passo-à-frente (predição) + POSTERIOR (trajetória), filtro contínuo
    beta = 0.0; P = 10.0; Q = 0.5; R = 1.0
    pred = np.empty(len(fund)); post = np.empty(len(fund))
    for k in range(len(fund)):
        bp = beta; Pp = P + Q; pred[k] = np.sign(bp * fund[k])               # <- prior, sem r_k
        S = fund[k] ** 2 * Pp + R; K = Pp * fund[k] / S
        beta = bp + K * (r[k] - bp * fund[k]); P = (1 - K * fund[k]) * Pp; post[k] = beta
    hit_o = (pred == truth).astype(int)
    # informado: sign(β_fase·funding); fase 3 (β=0) degenera p/ a aposta crua (sign funding) = acaso
    pred_or = np.where(bt != 0, np.sign(bt * fund), np.sign(fund))
    hit_or = (pred_or == truth).astype(int)
    return dict(bfroz=bfroz, post=post, hit_c=hit_c, hit_o=hit_o, hit_or=hit_or)


def main():
    d = build(); p = predicoes(d)
    fase_sq = d["fase_sq"]; nsq = len(fase_sq)
    n1 = int((fase_sq == 1).sum()); n2 = int((fase_sq == 2).sum()); n3 = int((fase_sq == 3).sum())
    x = np.arange(nsq); cut1, cut2 = n1 - 0.5, n1 + n2 - 0.5
    cen = [n1 / 2, n1 + n2 / 2, n1 + n2 + n3 / 2]
    flab = ["Fase 1", "Fase 2", "Fase 3"]
    # médias de Monte Carlo (268 mundos) para o painel (c)
    mc = np.loadtxt(RES / "tres_fases_mc.csv", delimiter=",", skiprows=1)
    cego_m, onl_m, orac_m = mc[:, 0:3].mean(0), mc[:, 3:6].mean(0), mc[:, 6:9].mean(0)

    # cores FORTES + redundância de forma/traço/tom (legível em cor e em P&B)
    G, R = "#2e9e3f", "#d62828"          # acerto (quadrado verde) / erro (círculo vermelho)
    VERD, ONL = "#8a8a8a", "#1f4e79"     # β verdadeiro (tracejado) / β online (sólido azul)

    fig = plt.figure(figsize=(12.6, 9.3))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.52, 1.3, 1.0], hspace=0.45)
    axA = fig.add_subplot(gs[0]); axB = fig.add_subplot(gs[1], sharex=axA)
    axC = fig.add_subplot(gs[2])
    axA.set_xlim(-0.5, nsq - 0.5)

    def fundo(ax):                       # divide as fases (B&W-safe): cinza alternado + linhas
        ax.axvspan(-0.5, cut1, color="#f3f3f3", lw=0, zorder=0)
        ax.axvspan(cut2, nsq - 0.5, color="#f3f3f3", lw=0, zorder=0)
        for cc in (cut1, cut2):
            ax.axvline(cc, color="#555555", lw=1.2, zorder=1)

    # ---------- (a) intensidade ----------
    fundo(axA)
    axA.vlines(x, 0, d["intens_sq"], color="#16a18a", lw=1.3, alpha=0.85, zorder=2)
    axA.plot(x, d["intens_sq"], "o", color="#0e6e5c", ms=3.0, zorder=3)
    axA.set_ylim(0, d["intens_sq"].max() * 1.32); axA.set_ylabel("intensidade", fontsize=9.5)
    axA.set_title("(a) TESTE B — detecção do regime: 99,97% (funciona)", loc="left", fontsize=10.5)
    for c, lb in zip(cen, flab):
        axA.text(c, d["intens_sq"].max() * 1.10, lb, ha="center", va="bottom",
                 fontsize=10.5, color=INK, fontweight="bold")
    plt.setp(axA.get_xticklabels(), visible=False)

    # ---------- (b) β + sinal recuperável (marcador = predição um-passo-à-frente) ----------
    fundo(axB); axB.axhline(0, color="#cccccc", lw=0.8, zorder=1)
    axB.step(x, d["bt"], where="mid", color=VERD, ls="--", lw=1.8, zorder=2, label="β verdadeiro")
    axB.plot(x, p["post"], color=ONL, lw=1.2, zorder=2, label="β online")
    hit = p["hit_o"].astype(bool)
    axB.scatter(x[hit], p["post"][hit], marker="s", s=46, facecolor=G, edgecolor="black",
                linewidths=0.6, zorder=4, label="acerto")
    axB.scatter(x[~hit], p["post"][~hit], marker="o", s=42, facecolor=R, edgecolor="black",
                linewidths=0.6, zorder=4, label="erro")
    axB.set_ylim(-6.6, 5.6); axB.set_ylabel("direção β", fontsize=9.5)
    axB.set_xlabel("squeeze-hora (em ordem de tempo)")
    axB.set_title("(b) TESTE A — direção: β e o sinal recuperável (fair game)", loc="left", fontsize=10.5)
    # legenda no canto superior-direito (fase 3 fica baixa ali → sem sobrepor dados), opaca
    leg = axB.legend(frameon=True, fontsize=8.2, loc="upper right", ncol=2, framealpha=1.0)
    leg.get_frame().set_edgecolor("#cccccc")

    # ---------- (c) histograma: acerto por método × fase (média de Monte Carlo) ----------
    xc = np.arange(3); w = 0.26
    # cores fortes COM luminância distinta (clara→escura) p/ funcionar também em P&B
    grupos = [("fixo", cego_m, "#f0b429"), ("online", onl_m, "#2980b9"),
              ("informado", orac_m, "#16505a")]
    for i, (nm, vals, col) in enumerate(grupos):
        axC.bar(xc + (i - 1) * w, vals, w, label=nm, color=col, edgecolor="black", linewidth=0.6)
    axC.axhline(50, color="#555555", ls=":", lw=1.5, label="acaso (50%)")
    axC.set_xticks(xc)
    axC.set_xticklabels(["Fase 1 (β=+3,5)", "Fase 2 (β=−3,5)", "Fase 3 (β=0)"])
    axC.set_ylim(0, 100); axC.set_ylabel("acerto direcional (%)")
    axC.set_title("(c) TESTE A — acerto direcional por método (MC, 268 mundos)",
                  loc="left", fontsize=10.5)
    axC.legend(frameon=False, fontsize=8.6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))

    fig.suptitle("Inversão em três fases — Teste A isola a direção com o regime conhecido",
                 fontsize=12.5, y=0.985)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.93, bottom=0.11, hspace=0.45)
    fig.savefig(OUT_PDF / "inversao.pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / "inversao.png", bbox_inches="tight"); plt.close(fig)
    print("salvo: inversao.pdf / .png")
    print(f"  n por fase: {n1}/{n2}/{n3} | MC fixo {cego_m.round(1)} "
          f"online {onl_m.round(1)} informado {orac_m.round(1)}")


if __name__ == "__main__":
    main()
