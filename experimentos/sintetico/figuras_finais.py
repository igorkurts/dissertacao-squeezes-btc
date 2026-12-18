# -*- coding: utf-8 -*-
"""figuras_finais.py — as 4 figuras finais do capítulo sintético.

Cada figura sai de um CSV canônico (gerado pelas seeds travadas em
canonico_sintetico.py / Parte A / Parte B). Saída em saidas/figuras/sintetico (PDF)
e saidas/figuras-png/sintetico (PNG). Rodar de qualquer lugar:

    python experimentos/sintetico/figuras_finais.py

Fontes (CSV) por figura (dados/ = dados/sintetico/, resultados/ = experimentos/resultados/sintetico/):
  fig1_regime       <- resultados/regime_detectado.csv (detecção ONLINE) + dados/dados_sinteticos_final.csv
  fig_convergencia  <- dados/dados_sinteticos_final.csv + resultados/regime_detectado.csv (β = passeio aleatório)
  fig6_seletor (INVERSÃO) <- dados/dados_quebra_inversao.csv + resultados/beta_filtrado.csv
  fig4_profecia     <- resultados/parteB2_mc.csv (+ parteB2_resultados.json) (detecção ONLINE)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_SINTETICO, RES_EXPERIMENTOS, SAIDAS   # noqa: E402

DADOS = DADOS_SINTETICO                             # dados/sintetico/
RES = RES_EXPERIMENTOS / "sintetico"
OUT_PDF = SAIDAS / "figuras" / "sintetico"
OUT_PNG = SAIDAS / "figuras-png" / "sintetico"
OUT_PDF.mkdir(parents=True, exist_ok=True)
OUT_PNG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))   # canonico_sintetico.py
import canonico_sintetico as cs                      # noqa: E402

mpl.rcParams.update({"figure.dpi": 130, "savefig.dpi": 240, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, BLUE, RED, GREY = "#2c3e50", "#1f4e79", "#c0392b", "#9aa0a6"
LIMIAR = 2.81


def episodios(s):
    e = np.diff(np.concatenate(([0], s, [0])))
    return np.where(e == 1)[0], np.where(e == -1)[0]


def salvar(fig, nome):
    fig.savefig(OUT_PDF / f"{nome}.pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / f"{nome}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  salvo: {nome}.pdf / .png")


# ====================================================================== #
# fig1_regime — o regime latente e o observável que o denuncia
# ====================================================================== #
def fig1_regime():
    dd = np.loadtxt(RES / "regime_detectado.csv", delimiter=",", skiprows=1)
    est_true = dd[:, 1].astype(int); est_det = dd[:, 2].astype(int)
    intens = np.loadtxt(DADOS / "dados_sinteticos_final.csv",
                        delimiter=",", skiprows=1)[:, 2]
    N = len(est_true)
    st, en = episodios(est_true)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.3),
                                   gridspec_kw={"width_ratios": [1, 1.7]})

    # ---- (a) a cadeia de Markov ----
    axL.set_xlim(-0.36, 1.36); axL.set_ylim(0.04, 0.96); axL.axis("off")
    c1, c2, r = (0.30, 0.5), (0.70, 0.5), 0.14
    axL.add_patch(Circle(c1, r, fc="#eaf1f8", ec=BLUE, lw=2.0, zorder=3))
    axL.add_patch(Circle(c2, r, fc="#fbeae8", ec=RED, lw=2.0, zorder=3))
    axL.text(*c1, "calmo", ha="center", va="center", fontsize=11, color=BLUE, zorder=4)
    axL.text(*c2, "squeeze", ha="center", va="center", fontsize=11, color=RED, zorder=4)

    def arc(p_to, p_from, rad, color):
        axL.annotate("", xy=p_to, xytext=p_from,
                     arrowprops=dict(arrowstyle="-|>", color=color, lw=1.7,
                                     mutation_scale=15,
                                     connectionstyle=f"arc3,rad={rad}"))

    arc((c2[0] - r, c2[1] + 0.045), (c1[0] + r, c1[1] + 0.045), -0.32, INK)   # 0->1
    arc((c1[0] + r, c1[1] - 0.045), (c2[0] - r, c2[1] - 0.045), -0.32, INK)   # 1->0
    arc((c1[0] - r * 0.97, c1[1] + 0.05), (c1[0] - r * 0.97, c1[1] - 0.05), -2.6, BLUE)
    arc((c2[0] + r * 0.97, c2[1] + 0.05), (c2[0] + r * 0.97, c2[1] - 0.05), 2.6, RED)
    axL.text(0.5, 0.715, r"$p_{01}$", ha="center", fontsize=12.5, color=INK)
    axL.text(0.5, 0.285, r"$p_{10}$", ha="center", fontsize=12.5, color=INK)
    axL.text(c1[0] - r - 0.20, 0.715, r"$p_{00}$", ha="center", va="center",
             fontsize=12.5, color=BLUE)
    axL.text(c2[0] + r + 0.20, 0.715, r"$p_{11}$", ha="center", va="center",
             fontsize=12.5, color=RED)
    axL.text(-0.34, 0.93, "(a)", fontsize=12, color=INK, fontweight="bold")

    # ---- (b) intensidade no tempo: regime verdadeiro (cinza), pico (vermelho), limiar ----
    j = int(np.argmax(en - st)); mid = (st[j] + en[j]) // 2
    lo, hi = max(0, mid - 700), min(N, mid + 700)
    t = np.arange(N)
    for a, b in zip(st, en):
        if b > lo and a < hi:
            axR.axvspan(a, b, color="#d9dde2", alpha=0.7, lw=0)
    calm = np.where(est_det == 0, intens, np.nan)
    sqz = np.where(est_det == 1, intens, np.nan)
    axR.plot(t[lo:hi], calm[lo:hi], color=BLUE, ls=":", lw=1.3)
    axR.plot(t[lo:hi], sqz[lo:hi], color=RED, ls="-", lw=1.9)
    axR.axhline(LIMIAR, color="#444444", ls=(0, (5, 4)), lw=1.2)
    # headroom para a legenda não cruzar as linhas da intensidade
    ymin = np.nanmin(intens[lo:hi]); ymax = np.nanmax(intens[lo:hi])
    axR.set_ylim(ymin - 0.4, ymax * 1.30)
    axR.set_xlim(lo, hi); axR.set_xlabel("hora"); axR.set_ylabel("intensidade")
    axR.text(0.012, 0.95, "(b)", transform=axR.transAxes, fontsize=12,
             color=INK, fontweight="bold")
    leg = axR.legend(handles=[Line2D([0], [0], color=RED, ls="-", lw=1.9, label="pico (squeeze)"),
                              Line2D([0], [0], color=BLUE, ls=":", lw=1.6, label="calmo"),
                              Patch(fc="#d9dde2", ec="none", label="regime verdadeiro"),
                              Line2D([0], [0], color="#444444", ls=(0, (5, 4)), lw=1.2,
                                     label="limiar 2,81")],
                     frameon=True, fontsize=8.5, loc="upper center", ncol=4,
                     handletextpad=0.5, columnspacing=1.2)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.92)

    fig.suptitle("Teste B — a intensidade delata o regime",
                 fontsize=12.5, y=1.0)
    fig.tight_layout()
    salvar(fig, "regime")


# ====================================================================== #
# fig_convergencia — a estrutura da direção é o regime (β passeio aleatório)
# ====================================================================== #
def beta_passeio_aleatorio(ret, fund, Q=0.6, R=1.0):
    """Sonda do β: passeio aleatório PURO — β_t = β_{t-1} + w_t (φ=1, SEM centro de reversão).
    Observação r_t = β_t·f_t + v_t com variância de v CONSTANTE (R). Atualiza em TODA hora,
    online; a sonda NÃO conhece o regime (sem gate, sem β fixado no calmo). O β EMERGE do
    dado: ~0 no calmo (lá não há relação funding↔retorno) e ~3,5 nos episódios (lá existe).
    A volta a 0 na saída é o filtro RELAXANDO porque o sinal sumiu — não uma cauda de
    reversão a um centro fixo (não há centro)."""
    n = len(ret); b = 0.0; P = 10.0
    bs = np.empty(n); Ps = np.empty(n)
    for tt in range(n):
        bp = b; Pp = P + Q                       # passeio aleatório: previsão = estado anterior
        F = fund[tt] ** 2 * Pp + R               # R constante (sonda cega ao regime)
        K = Pp * fund[tt] / F
        b = bp + K * (ret[tt] - bp * fund[tt]); P = (1 - K * fund[tt]) * Pp
        bs[tt] = b; Ps[tt] = P
    return bs, Ps


def fig_convergencia():
    BAND, GREEN = "#aec7e8", "#27ae60"
    d = np.loadtxt(DADOS / "dados_sinteticos_final.csv", delimiter=",", skiprows=1)
    estado = d[:, 1].astype(int); funding = d[:, 3]; retorno = d[:, 4]
    det = np.loadtxt(RES / "regime_detectado.csv", delimiter=",",
                     skiprows=1)[:, 2].astype(int)                 # detecção ONLINE
    N = len(estado); st, en = episodios(estado)
    ds, de = episodios(det)                                        # blocos detectados (online)
    # β = passeio aleatório SEM gate: estimado em todo lugar, sonda cega ao regime
    beta, P = beta_passeio_aleatorio(retorno, funding)
    lo_b = beta - 2 * np.sqrt(P); hi_b = beta + 2 * np.sqrt(P)
    verdade = np.where(estado == 1, cs.BETA_SQUEEZE, 0.0)
    t = np.arange(N)

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(12.5, 7.2))

    # (a) série inteira: banda primeiro; episódios de squeeze sombreados POR CIMA (verde),
    #     para o leitor ver onde o β acende mesmo com a banda larga.
    axA.fill_between(t, lo_b, hi_b, color=BAND, alpha=0.55, lw=0,
                     label="banda de credibilidade")
    for a, b in zip(ds, de):
        axA.axvspan(a, b, color=GREEN, alpha=0.30, lw=0, zorder=1.5)
    axA.plot(t, verdade, color=RED, lw=1.8, ls="--", drawstyle="steps-post",
             label="β verdadeiro (tracejado)", zorder=3)
    axA.plot(t, beta, color=BLUE, lw=0.8, label="β filtrado (sólido)", zorder=3)
    axA.set_xlim(0, N); axA.set_ylim(-3.5, 7.0)
    axA.set_xlabel("hora"); axA.set_ylabel("coeficiente de direção β")
    axA.set_title("(a) Série completa", loc="left")
    hh, ll = axA.get_legend_handles_labels()
    hh.append(Patch(fc=GREEN, alpha=0.30, ec="none")); ll.append("regime detectado (Teste B)")
    axA.legend(hh, ll, frameon=False, fontsize=9, loc="upper right", ncol=4)

    # (b) zoom no maior episódio: acende a ~3,5, apaga ao sair (sem reversão)
    j = int(np.argmax(en - st)); c0, c1 = st[j], en[j]
    plo, phi_ = max(0, c0 - 60), min(N, c1 + 120)
    for a, b in zip(ds, de):
        if b > plo and a < phi_:
            axB.axvspan(max(a, plo), min(b, phi_), color=GREEN, alpha=0.16, lw=0)
    axB.fill_between(t[plo:phi_], lo_b[plo:phi_], hi_b[plo:phi_], color=BAND,
                     alpha=0.55, lw=0)
    axB.plot(t[plo:phi_], verdade[plo:phi_], color=RED, lw=2.0, ls="--", drawstyle="steps-post")
    axB.plot(t[plo:phi_], beta[plo:phi_], color=BLUE, lw=1.8, marker="o", ms=3)
    axB.set_xlim(plo, phi_ - 1); axB.set_ylim(-3.5, 7.0)
    axB.set_xlabel("hora"); axB.set_ylabel("coeficiente de direção β")
    axB.set_title("(b) Detalhe de um episódio", loc="left")

    fig.suptitle("Teste A — recuperação do β online",
                 fontsize=12.5, y=1.0)
    fig.tight_layout()
    salvar(fig, "convergencia")
    pk = np.mean([np.abs(beta[a:b]).max() for a, b in zip(st, en)])
    print("    β filtrado: calmo=%.2f squeeze=%.2f | peak médio nos episódios=%.2f (verdade 3,5)"
          % (beta[estado == 0].mean(), beta[estado == 1].mean(), pk))


# ====================================================================== #
# fig6_seletor — a inobservabilidade desenhada (cenário INVERSÃO 3,5 -> -3,5)
# ====================================================================== #
def fig6_seletor():
    C_OBS, C_LAT, C_EST, C_REF = "#16a085", "#9aa0a6", "#1f4e79", "#666666"
    d = np.loadtxt(DADOS / "dados_quebra_inversao.csv", delimiter=",", skiprows=1)
    estado = d[:, 1].astype(int); intens = d[:, 2]
    funding = d[:, 3]; retorno = d[:, 4]; fase = d[:, 5].astype(int)
    # β = MESMO passeio aleatório da fig_convergencia (Kalman φ=1), rodando online por toda
    # a série de inversão — sem gate, cego ao regime. O Kalman corre e atualiza na fase 2.
    beta_full, _ = beta_passeio_aleatorio(retorno, funding)
    hs = np.where(estado == 1)[0]
    xi = np.arange(len(hs))
    inten_sq = intens[hs]; fase_sq = fase[hs]
    beta_est = beta_full[hs]                      # β do filtro Kalman nos squeezes
    beta_true = np.where(fase_sq == 1, 3.5, -3.5)
    n1 = int((fase_sq == 1).sum())
    xcut = n1 - 0.5

    fig, (axt, axb) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                                   gridspec_kw={"hspace": 0.28})

    # topo — intensidade (observável, gêmeos entre fases)
    axt.vlines(xi, 0, inten_sq, color=C_OBS, lw=1.4, alpha=0.45)
    axt.plot(xi, inten_sq, "o", color=C_OBS, ms=4.5)
    axt.axvline(xcut, color=C_REF, ls="--", lw=1.1)
    axt.set_ylim(0, inten_sq.max() * 1.15)
    axt.set_ylabel("intensidade")
    axt.set_title("(a) Intensidade por squeeze", loc="left")
    axt.text(n1 / 2, inten_sq.max() * 1.05, "fase 1", ha="center", color=C_REF, fontsize=9)
    axt.text(n1 + (len(hs) - n1) / 2, inten_sq.max() * 1.05, "fase 2",
             ha="center", color=C_REF, fontsize=9)

    # baixo — direção: verdadeira (vira) vs filtro Kalman (passeio aleatório) reagindo tarde
    axb.axhline(0, color="#cccccc", lw=0.8)
    axb.step(xi, beta_true, where="mid", color=C_LAT, ls="--", lw=1.8,
             label="verdadeira (latente)")
    axb.plot(xi, beta_true, "o", color=C_LAT, ms=5, mfc="white", mew=1.3)
    axb.plot(xi, beta_est, "-", color=C_EST, lw=1.9, marker="o", ms=2.5,
             label="estimada (Kalman, passeio aleatório)")
    axb.axvline(xcut, color=C_REF, ls="--", lw=1.1)
    axb.set_ylim(-7.0, 5.0)
    axb.set_ylabel("direção β (latente)")
    axb.set_xlabel("squeeze (em ordem de tempo)")
    axb.set_title("(b) Coeficiente de direção β: verdadeiro e estimado", loc="left")
    axb.legend(frameon=False, fontsize=9, loc="lower left", ncol=2)

    fig.suptitle("Inversão da direção e estimativa online (β 3,5 → −3,5)",
                 fontsize=12.5, y=1.0)
    fig.tight_layout()
    salvar(fig, "fig6_seletor")
    print("    intensidade média fase1=%.2f fase2=%.2f (gêmeas)"
          % (inten_sq[:n1].mean(), inten_sq[n1:].mean()))
    print("    β filtrado fase1=%.2f fase2=%.2f | verdade 3,5 / -3,5"
          % (beta_est[:n1].mean(), beta_est[n1:].mean()))


# ====================================================================== #
# fig4_profecia — a assimetria em números (detecção vs direção; oráculo vs cego)
# ====================================================================== #
def fig4_profecia():
    # detecção: fase-independente (intensidade) -> reutiliza a coluna do MC da Parte B
    det = np.loadtxt(RES / "parteB2_mc.csv", delimiter=",", skiprows=1)[:, 0]
    mc = np.loadtxt(RES / "tres_fases_mc.csv", delimiter=",", skiprows=1)
    cego = mc[:, 0:3]; orac = mc[:, 6:9]          # colunas por fase (1, 2, 3)
    C_CEGO, C_ORAC, C_REF, C_OK = "#5b8db8", "#7d1d1d", "#444444", "#27ae60"

    fig = plt.figure(figsize=(13.2, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.82, 1, 1, 1], wspace=0.18)
    a0 = fig.add_subplot(gs[0])
    a1 = fig.add_subplot(gs[1]); a2 = fig.add_subplot(gs[2], sharey=a1)
    a3 = fig.add_subplot(gs[3], sharey=a1)

    # (a) detecção do regime (~100%, igual em todas as fases)
    a0.hist(det, bins=np.linspace(98, 100, 16), color=C_OK)
    a0.set_xlim(98, 100.2); a0.set_xlabel("detecção (%)"); a0.set_ylabel("frequência")
    a0.set_title("(a) Detecção do regime", loc="left", fontsize=10)

    # (b/c/d) acerto direcional por fase: cego (distribuição), oráculo (média), nulo
    bins = np.linspace(0, 100, 26)
    paineis = [(a1, "(b) Fase 1  (β = +3,5)", 0), (a2, "(c) Fase 2  (β = −3,5)", 1),
               (a3, "(d) Fase 3  (β = 0)", 2)]
    for ax, tit, k in paineis:
        ax.hist(cego[:, k], bins=bins, color=C_CEGO, alpha=0.85, label="cego (distribuição)")
        ax.axvline(50, color=C_REF, ls="--", lw=1.8, label="nulo (50%)")
        ax.axvline(orac[:, k].mean(), color=C_ORAC, lw=2.4, label="oráculo (média)")
        ax.set_xlim(0, 100)
        ax.set_title(tit, loc="left", fontsize=10)
    a1.set_ylabel("frequência")
    for ax in (a2, a3):
        plt.setp(ax.get_yticklabels(), visible=False)

    fig.tight_layout(rect=[0, 0.13, 1, 0.97])
    fig.text(0.62, 0.085, "acerto direcional (%)", ha="center", fontsize=10)
    _h, _l = a1.get_legend_handles_labels()
    fig.legend(_h, _l, loc="lower center", bbox_to_anchor=(0.62, 0.005),
               ncol=3, fontsize=8.8, frameon=False)
    fig.suptitle("Detecção do regime e acerto direcional por fase", fontsize=12.5, y=1.0)
    salvar(fig, "fig4_profecia")
    print(f"    cego (méd) f1/f2/f3 = {cego.mean(0).round(1)} | "
          f"oráculo {orac.mean(0).round(1)} | det méd = {det.mean():.2f}")


if __name__ == "__main__":
    print("Gerando figuras finais ->", OUT_PDF)
    fig1_regime()
    fig_convergencia()
    # fig4_profecia() e fig6_seletor() não são chamadas: o placar de MC e a inversão aparecem na
    # fig_tres_fases. As funções ficam aqui para regenerar essas figuras (ex.: apêndice de robustez).
    print("OK.")
