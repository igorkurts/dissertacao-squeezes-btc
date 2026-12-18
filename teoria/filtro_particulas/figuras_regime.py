# -*- coding: utf-8 -*-
"""figuras_regime.py — filtro de partículas sem × com regime (barco no rio).

Gera em ``SAIDAS/teoria/filtro_particulas``:

    pf_regime_R4.pdf/.png   atualização em t = 8, um passo depois de a tempestade começar
    pf_regime.gif           sem regime × com regime lado a lado, t = 0 … 9

Cenário: rio em S com ilha, partida, número de partículas, erro do GPS e instante da
tempestade (t = 7) fixos, e dois filtros (o sem regime só conhece a corrente calma; o com
regime carrega o estado calmaria/tempestade com probabilidade de troca 0,06).

Escolhas da simulação:
  * a corrente da tempestade é mais forte que a calma (2,51 contra 2,0 por passo) e empurra o
    barco de volta, rio acima, para oés-noroeste (uma corrente forte para o norte tiraria o
    barco da água ou do fim do rio);
  * com a corrente calma de 2,0 por passo, as partículas calmas não chegam ao fim do rio
    (x = 20), e é o GPS, e não o mapa, que revela a tempestade;
  * os dois filtros usam o mesmo ruído (números aleatórios comuns, semente 11): o mesmo ruído
    de propagação, os mesmos sorteios para as trocas e para a reamostragem, a mesma
    perturbação.
O modo ``check`` compara os números com os valores de referência e imprime, em cada t, P(tempestade)
filtrada, a mesma probabilidade calculada só com o GPS (sem o mapa) e quantas partículas
calmas e de tempestade estão vivas ou além do fim do rio.

Codificação visual (igual no estático e no GIF):
  * cor/forma = regime da partícula (calmaria: ● azul; tempestade: ▲ vermelho);
  * opacidade = peso relativo da partícula (barras de opacidade com rótulo);
  * × cinza = partícula em terra (peso nulo); traço na cor do regime = propagação;
  * setas sobre a água = corrente do rio (azuis, para leste, na calmaria; vermelhas e mais
    longas na tempestade: o comprimento é proporcional à força da corrente); água mais
    escura = tempestade.

A figura é desenhada na largura de impressão (7 pol. → \\textwidth = 152 mm) e salva com
tamanho fixo; PDF e PNG a 300 dpi. O GIF tem 1800 px de largura.

Uso:
    python figuras_regime.py            -> check + figura + GIF
    python figuras_regime.py figura     -> só pf_regime_R4
    python figuras_regime.py gif        -> só pf_regime.gif
    python figuras_regime.py check      -> números-âncora
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))  # noqa: E501
from caminhos import MPL_CACHE, SAIDAS  # noqa: E402

import os  # noqa: E402
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.legend_handler import HandlerPatch, HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator  # noqa: E402

from estilo_figuras import aplicar_estilo, clean_axis, PALETA  # noqa: E402

OUT = SAIDAS / "teoria" / "filtro_particulas"

# =============================================================================
# 1. MUNDO E CENÁRIO
# =============================================================================
LIMITES = {"x_min": 0, "x_max": 20, "y_min": 0, "y_max": 15}
N_PARTICULAS = 800
SIGMA_SENSOR = 0.9

SEED_MUNDO, SEED_INIT, SEED_FILTROS = 158, 5, 11
T, T_STORM = 10, 7
CALMO = np.array([2.0, 0.0])         # corrente calma: leste, rio abaixo
TEMPEST = np.array([-2.2, 1.2])      # tempestade: mais forte, rio acima (oés-noroeste)
SIG_PROC = 0.10
SIG_PROP = 0.30
JITTER = 0.12
P_SWITCH = 0.06
FRAC_STORM0 = 0.10
ESS_THRESH = 0.5
RAIO_PRIOR = 2.2
T_FIG = T_STORM + 1                  # instante da figura estática (R4)


def mapa_rio_serpente(x, y):
    """Rio em S (meia-largura 4) com ilha; fora do mundo [0,20]×[0,15] é terra."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    canal = np.abs(y - (7.5 + 3.0 * np.sin(x / 3.0))) < 4.0
    ilha = ((x - 12.0) ** 2 + (y - 5.5) ** 2) < 1.5 ** 2
    fora = (x < LIMITES["x_min"]) | (x > LIMITES["x_max"]) | \
              (y < LIMITES["y_min"]) | (y > LIMITES["y_max"])
    return canal & ~ilha & ~fora


rng_mundo = np.random.default_rng(SEED_MUNDO)
truth = np.zeros((T, 2))
truth[0] = [2.0, 8.0]
regime_real = np.zeros(T, int)
for _t in range(1, T):
    regime_real[_t] = 0 if _t < T_STORM else 1
    _drift = CALMO if regime_real[_t] == 0 else TEMPEST
    truth[_t] = truth[_t - 1] + _drift + rng_mundo.normal(0, SIG_PROC, 2)
obs = truth + rng_mundo.normal(0, SIGMA_SENSOR, size=(T, 2))
assert mapa_rio_serpente(truth[:, 0], truth[:, 1]).all(), "verdade saiu da água"

# Ruído comum aos dois filtros (números aleatórios comuns): o mesmo ruído de propagação, os
# mesmos sorteios para as trocas de regime e para a reamostragem, a mesma perturbação. O filtro
# sem regime não usa as trocas.
_rng_filtros = np.random.default_rng(SEED_FILTROS)
U_TROCA = _rng_filtros.random((T, N_PARTICULAS))
RUIDO_PROP = _rng_filtros.normal(0, SIG_PROP, (T, N_PARTICULAS, 2))
U_REAMOSTRA = _rng_filtros.random((T, N_PARTICULAS))
RUIDO_JITTER = _rng_filtros.normal(0, JITTER, (T, N_PARTICULAS, 2))


def _pesos(parts, z):
    """Verossimilhança gaussiana do GPS × máscara do mapa (o mapa mata)."""
    d2 = np.sum((parts - z) ** 2, axis=1)
    w = np.exp(-0.5 * d2 / SIGMA_SENSOR ** 2)
    vivas = mapa_rio_serpente(parts[:, 0], parts[:, 1])
    w = w * vivas
    s = w.sum()
    w = np.ones(len(parts)) / len(parts) if s <= 0 else w / s
    return w, vivas


def _nuvem_prior(rng):
    """Disco uniforme de raio 2,2 em torno da PRIMEIRA leitura do GPS."""
    r = np.sqrt(rng.uniform(0, 1, N_PARTICULAS)) * RAIO_PRIOR
    a = rng.uniform(0, 2 * np.pi, N_PARTICULAS)
    return np.column_stack([obs[0, 0] + r * np.cos(a), obs[0, 1] + r * np.sin(a)])


def rodar_pf(regime=False):
    """PF bootstrap com o mapa; regime=True acrescenta o estado discreto calmaria/tempestade,
    com troca P_SWITCH. Os dois filtros usam o mesmo ruído (acima); os índices da reamostragem
    também são guardados (``idx``), para a animação."""
    init = _nuvem_prior(np.random.default_rng(SEED_INIT))
    parts = init.copy()
    s = np.zeros(N_PARTICULAS, int)
    if regime:
        s[np.random.default_rng(SEED_INIT).random(N_PARTICULAS) < FRAC_STORM0] = 1
    H = {k: [] for k in ("prev", "prop", "w", "vivas", "post", "s_prop", "s_post", "est",
                         "pstorm", "resampled", "idx")}
    w_uni = np.ones(N_PARTICULAS) / N_PARTICULAS
    H["prev"].append(init.copy()); H["prop"].append(init.copy()); H["w"].append(w_uni.copy())
    H["vivas"].append(mapa_rio_serpente(init[:, 0], init[:, 1]))
    H["post"].append(init.copy()); H["s_prop"].append(s.copy()); H["s_post"].append(s.copy())
    H["est"].append(init.mean(axis=0)); H["pstorm"].append(float(np.mean(s == 1)))
    H["resampled"].append(False); H["idx"].append(None)
    est_prev = H["est"][0]
    for t in range(1, T):
        prev = parts.copy()
        if regime:
            flip = U_TROCA[t] < P_SWITCH
            s = np.where(flip, 1 - s, s)
            drift = np.where(s[:, None] == 1, TEMPEST, CALMO)
        else:
            drift = CALMO
        parts = parts + drift + RUIDO_PROP[t]
        w, vivas = _pesos(parts, obs[t])
        est = est_prev.copy() if vivas.sum() == 0 else np.sum(parts * w[:, None], axis=0)
        est_prev = est
        ess = 1.0 / np.sum(w ** 2) / N_PARTICULAS
        H["prev"].append(prev); H["prop"].append(parts.copy())
        H["w"].append(w.copy()); H["vivas"].append(vivas.copy())
        H["s_prop"].append(s.copy()); H["est"].append(est)
        H["pstorm"].append(float(np.sum(w[s == 1])) if regime else 0.0)
        if ess < ESS_THRESH:
            cdf = np.cumsum(w)
            idx = np.searchsorted(cdf / cdf[-1], U_REAMOSTRA[t], side="right")  # multinomial
            parts = parts[idx] + RUIDO_JITTER[t]
            s = s[idx]
            H["resampled"].append(True); H["idx"].append(idx)
        else:
            H["resampled"].append(False); H["idx"].append(None)
        H["post"].append(parts.copy()); H["s_post"].append(s.copy())
    H["est"] = np.array(H["est"])
    H["pstorm"] = np.array(H["pstorm"])
    return H


ING = rodar_pf(regime=False)  # sem regime
REG = rodar_pf(regime=True)   # com regime
errI = np.linalg.norm(ING["est"] - truth, axis=1)
errR = np.linalg.norm(REG["est"] - truth, axis=1)

YB = np.linspace(0, 15, 40)              # classes da marginal de y


def _dmax():
    """Teto comum do eixo da marginal: inclui as nuvens ponderadas e as
    reamostradas (que aparecem no GIF)."""
    m = 0.0
    for t in range(T):
        for F in (ING, REG):
            h, _ = np.histogram(F["prop"][t][:, 1], YB, weights=F["w"][t], density=True)
            g, _ = np.histogram(F["post"][t][:, 1], YB, density=True)
            m = max(m, h.max(), g.max())
    return m * 1.08


DMAX = _dmax()

# =============================================================================
# 2. PALETA E SÍMBOLOS
# =============================================================================
TERRA = "#efede8"                    # cinza-claro quente
MAR, MAR_TEMP = "#d5e8f5", "#c4ccd6"        # água calma; água da tempestade, mais escura
COSTA = "#7f9fb6"
TINTA = "#1d2b3a"                    # azul-marinho: trajetória real e veleiro
EIXO = "#9aa3ab"
AZUL = "#2f6db5"                     # calmaria / filtro sem regime
VERM = "#d62728"                     # tempestade / filtro com regime; GPS
CORRENTE_CALMA = "#6f9cc0"           # setas da corrente calma (mais claras que as partículas)
EST = "#22b8d8"                      # estimativa (ciano um pouco mais escuro que o puro)
CINZA = "#9a9a9a"                    # partícula em terra
CINZA_ETAPA = "#b5b5b5"
ALPHA_UNI = 0.6                      # opacidade sem peso (a priori, pós-reamostragem)
XVIEW = 22.0                         # o quadro mostra o fim do rio (x > 20 é terra)
TIT = 10.5                           # títulos dos painéis "(a) ..."

TAM = dict(part=6.0, part_peso=10.0, morta=6.0, lw_morta=0.5, barco=12.0, gps_mais=9.5,
           mew_mais=1.7, gps_x=4.2, mew_x=1.0, lw_gps=0.9, lw_real=1.5, lw_filtro=1.6,
           est=6.5, lw_costa=0.9, lw_circ=1.0, lw_rastro=0.4)
ALPHA_RASTRO = {0: 0.16, 1: 0.30}    # traço da propagação, na cor do regime
MARC = {0: "o", 1: "^"}              # calmaria ●, tempestade ▲ (legível em P&B)
COR = {0: AZUL, 1: VERM}


def _caminhos_veleiro():
    """Veleiro pequeno de perfil: casco e mastro num caminho, as duas velas no outro. Os dois
    caminhos têm a mesma caixa (os dois cantos desenhados primeiro), e por isso os dois
    marcadores, um por cima do outro, mantêm as proporções."""
    casco = [(-0.95, 0.0), (1.05, 0.0), (0.66, -0.40), (-0.70, -0.40)]
    mastro = [(-0.04, 0.0), (0.04, 0.0), (0.04, 1.34), (-0.04, 1.34)]
    vela_mestra = [(0.10, 0.12), (0.10, 1.28), (0.88, 0.12)]
    bujarrona = [(-0.10, 0.12), (-0.10, 1.02), (-0.66, 0.12)]
    dx, dy = -0.05, -0.47                  # centro da caixa na posição do barco

    def montar(poligonos):
        verts, codigos = [(-1.0, -1.0), (1.0, 1.0)], [MPath.MOVETO, MPath.MOVETO]
        for poli in poligonos:
            p = [(x + dx, y + dy) for x, y in poli]
            verts += p + [p[0]]
            codigos += [MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY]
        return MPath(verts, codigos)

    return montar([vela_mestra, bujarrona]), montar([casco, mastro])


VELAS, CASCO = _caminhos_veleiro()


class Sobreposto(tuple):
    """Símbolo de legenda cujas partes são desenhadas uma por cima da outra (o veleiro)."""


def virgula(x, _pos=None):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s.replace(".", ",").replace("-", "−")


def lerp(a, b, f):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * f


def suave(n):
    u = np.linspace(0, 1, n + 1)[1:]
    return 0.5 - 0.5 * np.cos(np.pi * u)


def opacidade_peso(w):
    """Opacidade pelo peso: 0,15 + 0,85·(w/w_max)^0,4."""
    return np.clip(0.15 + 0.85 * np.power(w / (w.max() + 1e-12), 0.4), 0, 1)


def cmap_opacidade(cor):
    """A cor do regime com opacidade 0,15→1, composta sobre branco (para a barra)."""
    u = np.linspace(0, 1, 256)
    a = 0.15 + 0.85 * u
    rgb = np.array(mcolors.to_rgb(cor))
    return mcolors.ListedColormap((1 - a)[:, None] * 1.0 + a[:, None] * rgb[None, :])


# =============================================================================
# 3. DESENHO
# =============================================================================
def desenhar_mapa(ax, tempestade, k=1.0, eixo_y=True):
    xs = np.linspace(0, 20, 801)
    yc = 7.5 + 3.0 * np.sin(xs / 3.0)
    ax.set_facecolor(TERRA)
    ax.fill_between(xs, yc - 4.0, yc + 4.0, color=MAR_TEMP if tempestade else MAR, lw=0,
                    zorder=0.5)
    for borda in (yc - 4.0, yc + 4.0):
        ax.plot(xs, borda, color=COSTA, lw=TAM["lw_costa"] * k, zorder=1,
                solid_capstyle="round")
    ax.plot([20, 20], [yc[-1] - 4.0, yc[-1] + 4.0], color=COSTA, lw=TAM["lw_costa"] * k,
            zorder=1)                                    # fim do mundo: costa em x = 20
    ax.add_patch(mpatches.Circle((12.0, 5.5), 1.5, facecolor=TERRA, edgecolor=COSTA,
                                 lw=TAM["lw_costa"] * k, zorder=1))
    ax.set_xlim(0, XVIEW)
    ax.set_ylim(0, 15)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    ax.yaxis.set_major_locator(FixedLocator([0, 5, 10, 15]))
    ax.tick_params(length=2.5 * k, width=0.6 * k, color=EIXO, labelcolor="#555555",
                   labelsize=8.0 * k, pad=2 * k)
    ax.set_xlabel(r"Coordenada $x$", fontsize=9.0 * k, color="#333333", labelpad=2 * k)
    if eixo_y:
        ax.set_ylabel(r"Coordenada $y$", fontsize=9.0 * k, color="#333333", labelpad=2 * k)
    else:
        ax.tick_params(labelleft=False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(EIXO)
        sp.set_linewidth(0.7 * k)


def campo_corrente(ax, tempestade, k=1.0):
    """A corrente do rio como um campo de setas sobre a água (a deriva do modelo é a mesma em
    todo o rio): para leste e azul na calmaria, para oés-noroeste e vermelha na tempestade. O
    comprimento é proporcional à força da corrente (0,6 × a deriva por passo)."""
    d = TEMPEST if tempestade else CALMO
    tam = 0.6 * np.linalg.norm(d)
    u = d / np.linalg.norm(d)
    X, Y = np.meshgrid(np.arange(1.6, 20.0, 2.45), np.arange(1.2, 14.6, 1.9))
    X = X + (np.arange(X.shape[0])[:, None] % 2) * 1.2
    pts = np.column_stack([X.ravel(), Y.ravel()])
    a, b = pts - u * tam / 2, pts + u * tam / 2
    ok = (mapa_rio_serpente(a[:, 0], a[:, 1]) & mapa_rio_serpente(b[:, 0], b[:, 1])
          & mapa_rio_serpente(pts[:, 0], pts[:, 1]))
    cor = VERM if tempestade else CORRENTE_CALMA
    for p0 in a[ok]:
        ax.add_patch(mpatches.FancyArrowPatch(p0, p0 + u * tam, arrowstyle="-|>",
                                              mutation_scale=8.0 * k, lw=0.95 * k, color=cor,
                                              alpha=0.75 if tempestade else 0.55, zorder=1.5))


def _branco_por_baixo(k):
    return [pe.Stroke(linewidth=(TAM["lw_filtro"] + 1.3) * k, foreground="white"), pe.Normal()]


def veleiro(ax, pos, k=1.0):
    s = (TAM["barco"] * k) ** 2
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(VELAS), facecolors="white",
               edgecolors=TINTA, linewidths=0.55, zorder=12)
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(CASCO), facecolors=TINTA,
               edgecolors=TINTA, linewidths=0.3, zorder=12.1)


def desenhar_painel(ax, st, p, k=1.0):
    """st: estado comum (verdade, GPS, tempo); p: estado do filtro do painel."""
    ax.clear()
    desenhar_mapa(ax, st["tempestade"], k, eixo_y=p["eixo_y"])
    campo_corrente(ax, st["tempestade"], k)
    # propagação: cada traço na cor da corrente que a partícula usou
    if p.get("rastro") is not None and p.get("rastro_a", 0) > 0:
        A, B = p["rastro"]
        s_ = p["camadas"][0][1]
        for val in (0, 1):
            m = s_ == val
            if m.any():
                ax.add_collection(LineCollection(np.stack([A[m], B[m]], axis=1),
                                                 colors=COR[val],
                                                 linewidths=TAM["lw_rastro"] * k,
                                                 alpha=ALPHA_RASTRO[val] * p["rastro_a"], zorder=2))
    # trajetória real, GPS
    R = np.asarray(st["real"])
    if len(R) >= 2:
        ax.plot(R[:, 0], R[:, 1], color=TINTA, lw=TAM["lw_real"] * k, zorder=6,
                solid_capstyle="round")
    G = list(st["gps"]) + ([st["gps_atual"]] if st["gps_atual"] is not None else [])
    if len(G) >= 2:
        G = np.asarray(G)
        ax.plot(G[:, 0], G[:, 1], color=VERM, ls=(0, (1.2, 1.6)), lw=TAM["lw_gps"] * k,
                zorder=5)
    if len(st["gps"]):
        P_ = np.asarray(st["gps"])
        ax.plot(P_[:, 0], P_[:, 1], ls="none", marker="x", color=VERM,
                ms=TAM["gps_x"] * k, mew=TAM["mew_x"] * k, zorder=5)
    if st["gps_atual"] is not None and st["gps_a"] > 0:
        z = st["gps_atual"]
        if st["circ"]:
            ax.add_patch(mpatches.Circle(z, SIGMA_SENSOR, fill=False, edgecolor=VERM,
                                         ls=(0, (3.0, 1.6)), lw=TAM["lw_circ"] * k, zorder=8,
                                         alpha=st["gps_a"]))
        ax.plot(z[0], z[1], ls="none", marker="+", color=VERM, ms=TAM["gps_mais"] * k,
                mew=TAM["mew_mais"] * k, zorder=9, alpha=st["gps_a"])
    # trajetória estimada
    E = np.asarray(p["est_traj"])
    if len(E) >= 2:
        ax.plot(E[:, 0], E[:, 1], color=EST, ls=(0, (3.0, 1.5)), lw=TAM["lw_filtro"] * k,
                zorder=7, path_effects=_branco_por_baixo(k))
    # partículas em terra
    if p.get("X") is not None and len(p["X"]) and p["XA"] > 0:
        ax.scatter(p["X"][:, 0], p["X"][:, 1], s=TAM["morta"] * k ** 2, marker="x",
                   color=CINZA, linewidths=TAM["lw_morta"] * k, alpha=p["XA"], zorder=3)
    # partículas vivas: uma camada por regime (cor + forma)
    for P, s_, a, tam in p["camadas"]:
        for val in (0, 1):
            m = (s_ == val) & (np.asarray(a) > 0.003)
            if m.any():
                C = np.tile(mcolors.to_rgba(COR[val]), (m.sum(), 1))
                C[:, 3] = np.asarray(a)[m]
                ax.scatter(P[m, 0], P[m, 1], s=tam * k ** 2, c=C, marker=MARC[val],
                           edgecolors="none", zorder=4)
    # barco e estimativa (a estimativa fica por cima do veleiro)
    veleiro(ax, st["barco"], k)
    if p.get("est") is not None:
        e = p["est"]
        ax.plot(e[0], e[1], ls="none", marker="o", color=EST, mec=TINTA, mew=0.8 * k,
                ms=TAM["est"] * k, zorder=13)


def celulas_tempestade(ax, t_agora):
    """Células do regime real de tempestade (t ≥ T_STORM), sombreadas até o instante atual."""
    if t_agora >= T_STORM:
        ax.axvspan(T_STORM - 0.5, min(t_agora, T - 1) + 0.5, color=MAR_TEMP, alpha=0.65, lw=0,
                   zorder=0)


def desenhar_inferiores(axE, axM, axP, st, k=1.0):
    """(c) erro, (d) marginal de y, (e) P(tempestade) filtrada até o instante st['t_serie']."""
    t = st["t_serie"]
    tt = np.arange(t + 1)
    for ax in (axE, axM, axP):
        ax.clear()
    # (c)
    celulas_tempestade(axE, t)
    axE.plot(tt, errI[:t + 1], color=AZUL, lw=1.4 * k, marker="o", ms=3.4 * k, zorder=3)
    axE.plot(tt, errR[:t + 1], color=VERM, lw=1.4 * k, marker="s", ms=3.2 * k, zorder=4)
    axE.set_xlim(-0.5, T - 0.5)
    axE.set_ylim(0, max(errI.max(), errR.max()) * 1.08)
    axE.set_title("(c) Erro de posição", fontsize=TIT * k)
    axE.set_xlabel(r"Tempo $t$", fontsize=9.5 * k)
    axE.set_ylabel("Distância ao barco", fontsize=9.5 * k)
    # (d)
    ti, wi, tr, wr = st["marg"]
    axM.hist(tr, bins=YB, weights=wr, density=True, color=VERM, alpha=0.55, zorder=3,
             histtype="stepfilled", lw=0)
    axM.hist(ti, bins=YB, weights=wi, density=True, facecolor=mcolors.to_rgba(AZUL, 0.30),
             edgecolor=AZUL, hatch="//////", histtype="stepfilled", lw=0.6 * k, zorder=2)
    axM.axvline(st["y_real"], color=TINTA, ls=":", lw=1.3 * k, zorder=4)
    axM.set_xlim(0, 15)
    axM.set_ylim(0, DMAX)
    axM.set_title(r"(d) Marginal de $y$", fontsize=TIT * k)
    axM.set_xlabel(r"Coordenada $y$", fontsize=9.5 * k)
    axM.set_ylabel("Densidade", fontsize=9.5 * k)
    # (e) filtrada: em cada t, só as leituras do GPS até t
    celulas_tempestade(axP, t)
    axP.plot(tt, REG["pstorm"][:t + 1], color=VERM, lw=1.4 * k, marker="s", ms=3.2 * k,
             zorder=3)
    axP.fill_between(tt, REG["pstorm"][:t + 1], color=VERM, alpha=0.12, lw=0, zorder=2)
    axP.set_xlim(-0.5, T - 0.5)
    axP.set_ylim(0, 1.04)
    axP.set_title(r"(e) $P$(tempestade)", fontsize=TIT * k)
    axP.set_xlabel(r"Tempo $t$", fontsize=9.5 * k)
    axP.set_ylabel(r"$P$(tempestade $\mid$ GPS até $t$)", fontsize=9.5 * k)
    for ax in (axE, axP):
        ax.xaxis.set_major_locator(FixedLocator(range(T)))
    for ax in (axE, axM, axP):
        clean_axis(ax)
        ax.grid(False, axis="x")     # clean_axis(xgrid=False) liga a grade em x no mpl 3.10
        ax.yaxis.set_major_formatter(FuncFormatter(virgula))
        ax.tick_params(labelsize=8.5 * k)
    axE.yaxis.set_major_locator(MaxNLocator(4))
    axM.yaxis.set_major_locator(MaxNLocator(4))
    axP.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))


# ------------------------------------------------------------ legendas ----- #
def _circulo_leg(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return mpatches.Circle((width / 2 - xdescent, height / 2 - ydescent), 0.42 * height)


def _seta_leg(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """Seta na direção da corrente que ela representa (fica dentro da caixa da legenda)."""
    ang = getattr(orig_handle, "_angulo", 0.0)
    L = 0.8 * width
    dxy = np.array([np.cos(ang), np.sin(ang)])
    cx, cy = width / 2 - xdescent, height / 2 - ydescent
    if abs(dxy[1]) > 0.1:
        L = min(L, 1.35 * height / abs(dxy[1]))
    inicio = np.array([cx, cy]) - dxy * L / 2
    return mpatches.FancyArrow(inicio[0], inicio[1], *(dxy * L), width=0.10 * height,
                               head_width=0.50 * height, head_length=0.30 * L,
                               length_includes_head=True)


def alca_seta(cor, drift):
    a = mpatches.FancyArrow(0, 0, 1, 0, color=cor)
    a._angulo = np.arctan2(drift[1], drift[0])
    return a


HANDLERS = {mpatches.Circle: HandlerPatch(patch_func=_circulo_leg),
            mpatches.FancyArrow: HandlerPatch(patch_func=_seta_leg),
            tuple: HandlerTuple(ndivide=None, pad=0.4),
            Sobreposto: HandlerTuple(ndivide=1, pad=0.0)}


def elementos_mapa(t_rot):
    return {
        "real": (Line2D([], [], color=TINTA, lw=TAM["lw_real"]), "Trajetória real"),
        "barco": (Sobreposto((Line2D([], [], ls="none", marker=MarkerStyle(VELAS), mfc="white",
                                     mec=TINTA, mew=0.55, ms=10.0),
                              Line2D([], [], ls="none", marker=MarkerStyle(CASCO), mfc=TINTA,
                                     mec=TINTA, mew=0.3, ms=10.0))), "Posição do barco"),
        "gps": (Line2D([], [], color=VERM, ls=(0, (1.2, 1.6)), lw=TAM["lw_gps"], marker="x",
                       ms=4.0, mew=0.9), "Observações do GPS"),
        "gpst": (Line2D([], [], ls="none", marker="+", color=VERM, ms=8.5, mew=1.5),
                 rf"Observação do GPS ($t={t_rot}$)" if t_rot is not None
                 else "Observação atual do GPS"),
        "circ": (mpatches.Circle((0, 0), 1, fill=False, edgecolor=VERM, ls=(0, (3.0, 1.6)),
                                 lw=0.9), "Desvio-padrão do GPS"),
        "filtro": (Line2D([], [], color=EST, ls=(0, (3.0, 1.5)), lw=1.5,
                          path_effects=_branco_por_baixo(1.0)), "Trajetória estimada"),
        "est": (Line2D([], [], ls="none", marker="o", color=EST, mec=TINTA, mew=0.8, ms=6.0),
                "Posição estimada"),
        "calma": (Line2D([], [], ls="none", marker="o", color=AZUL, mec="none", ms=3.6),
                  "Partículas (calmaria)"),
        "temp": (Line2D([], [], ls="none", marker="^", color=VERM, mec="none", ms=4.0),
                 "Partículas (tempestade)"),
        "morta": (Line2D([], [], ls="none", marker="x", color=CINZA, ms=3.6, mew=0.7),
                  "Partículas em terra"),
        "rastro": ((Line2D([], [], color=AZUL, lw=1.0, alpha=0.6),
                    Line2D([], [], color=VERM, lw=1.0, alpha=0.8)),
                   "Propagação (calma, tempestade)"),
        "corrente": ((alca_seta(CORRENTE_CALMA, CALMO), alca_seta(VERM, TEMPEST)),
                     "Corrente (calma, tempestade)"),
    }


def legenda_mapa(fig, chaves, x, y, t_rot, fontsize=7.6, **kw):
    el = elementos_mapa(t_rot)
    return fig.legend([el[c][0] for c in chaves], [el[c][1] for c in chaves],
                      loc="upper left", bbox_to_anchor=(x, y), ncol=3, frameon=False,
                      fontsize=fontsize, handlelength=2.0, columnspacing=0.7,
                      handletextpad=0.4, borderaxespad=0.0, labelspacing=0.42,
                      handler_map=HANDLERS, **kw)


def legenda_inferior(fig, x, y, fontsize=7.9):
    hI = (Line2D([], [], color=AZUL, lw=1.4, marker="o", ms=3.4),
          mpatches.Patch(facecolor=mcolors.to_rgba(AZUL, 0.30), edgecolor=AZUL, hatch="//////",
                         lw=0.6))
    hR = (Line2D([], [], color=VERM, lw=1.4, marker="s", ms=3.2),
          mpatches.Patch(facecolor=VERM, alpha=0.55, lw=0))
    hV = Line2D([], [], color=TINTA, ls=":", lw=1.3)
    hS = mpatches.Patch(facecolor=MAR_TEMP, alpha=0.65, lw=0)
    return fig.legend([hI, hR, hV, hS],
                      ["Filtro sem regime", "Filtro com regime", r"Posição real ($y$)",
                       rf"Tempestade (regime real, $t \geq {T_STORM}$)"],
                      loc="upper center", bbox_to_anchor=(x, y), ncol=4, frameon=False,
                      fontsize=fontsize, handlelength=2.6, columnspacing=1.3,
                      handletextpad=0.5, borderaxespad=0.0, handler_map=HANDLERS)


def barras_opacidade(fig, leg, y_topo_pol, regimes, rotulo, fontsize=7.6):
    """Uma barra por regime (cor do regime com a opacidade do peso relativo),
    posicionada à direita da legenda do mapa depois de medi-la."""
    W, H = fig.get_size_inches()
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    x0 = bb.x1 / fig.dpi + 0.16
    larg = W - DIR - 0.05 - x0
    alt = 0.07
    caixas = [fig.add_axes([x0 / W, (y_topo_pol - 0.12 - i * (alt + 0.05)) / H, larg / W,
                            alt / H]) for i in range(len(regimes))]
    norma = mcolors.PowerNorm(gamma=0.4, vmin=0.0, vmax=1.0)
    for i, (cax, val) in enumerate(zip(caixas, regimes)):
        sm = plt.cm.ScalarMappable(cmap=cmap_opacidade(COR[val]), norm=norma)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.outline.set_edgecolor(EIXO)
        cb.outline.set_linewidth(0.6)
        cb.set_ticks([0, 0.1, 0.5, 1.0])
        cb.ax.tick_params(length=2.0, width=0.6, color=EIXO, labelsize=fontsize,
                          labelcolor="#555555")
        cb.ax.xaxis.set_major_formatter(FuncFormatter(virgula))
        if i < len(caixas) - 1:
            cb.ax.tick_params(labelbottom=False)
        else:
            cb.set_label(rotulo, fontsize=7.9)
    return caixas


# =============================================================================
# 4. ESTADOS (o que cada quadro mostra) — a figura R4 é um deles
# =============================================================================
def _comum(t, barco_pos, real, gps, gps_atual=None, circ=False, gps_a=1.0, t_serie=None,
           marg=None, y_real=None, etapa="", tempestade=None):
    return dict(t=t, barco=barco_pos, real=real, gps=gps, gps_atual=gps_atual, circ=circ,
                gps_a=gps_a, t_serie=t if t_serie is None else t_serie, marg=marg,
                y_real=truth[t, 1] if y_real is None else y_real, etapa=etapa,
                tempestade=(t >= T_STORM) if tempestade is None else tempestade)


def _marg_post(t):
    u = np.ones(N_PARTICULAS) / N_PARTICULAS
    return (ING["post"][t][:, 1], u, REG["post"][t][:, 1], u)


def _marg_peso(t):
    return (ING["prop"][t][:, 1], ING["w"][t], REG["prop"][t][:, 1], REG["w"][t])


def _painel_post(F, t, eixo_y, est_traj, est):
    """Nuvem após a reamostragem (ou a priori): opacidade uniforme; em terra = ×."""
    P = F["post"][t]
    s = F["s_post"][t]
    agua = mapa_rio_serpente(P[:, 0], P[:, 1]) if t > 0 else np.ones(N_PARTICULAS, bool)
    return dict(eixo_y=eixo_y, camadas=[(P, s, np.where(agua, ALPHA_UNI, 0.0), TAM["part"])],
                X=P[~agua], XA=0.35, est_traj=est_traj, est=est)


def _painel_peso(F, t, eixo_y, f=1.0, rastro_a=1.0):
    """Atualização em t: f = fração da transição (0 = sem peso, 1 = com peso)."""
    P = F["prop"][t]
    s = F["s_prop"][t]
    vivas = F["vivas"][t]
    a_peso = np.where(vivas, opacidade_peso(np.where(vivas, F["w"][t], 0.0)), 0.0)
    a_uni = np.full(N_PARTICULAS, ALPHA_UNI)
    camadas = [(P, s, a_uni * (1 - f), TAM["part"]),
               (P, s, a_peso * f, TAM["part_peso"])]
    return dict(eixo_y=eixo_y, camadas=camadas, X=P[~vivas], XA=0.35 * f,
                rastro=(F["prev"][t], P), rastro_a=rastro_a,
                est_traj=F["est"][:t + 1], est=F["est"][t])


def estado_atualizacao(t, f=1.0):
    st = _comum(t, truth[t], truth[:t + 1], obs[:t], gps_atual=obs[t], circ=True,
                marg=_marg_peso(t), etapa="atualizacao")
    return st, _painel_peso(ING, t, True, f), _painel_peso(REG, t, False, f)


# =============================================================================
# 5. FIGURA ESTÁTICA pf_regime_R4 (t = 8)
# =============================================================================
W_R4 = 7.0
ESQ, MAPA_W, GAP_MAPA, DIR = 0.52, 3.12, 0.16, 0.08
MAPA_H = MAPA_W * 15 / XVIEW
INF_W, INF_GAP, INF_H = (W_R4 - ESQ - DIR - 2 * 0.66) / 3, 0.66, 1.42
CHAVES_MAPA = ["real", "barco", "gps", "gpst", "circ", "filtro", "est", "calma", "temp",
               "morta", "rastro", "corrente"]


def montar_layout(topo_extra=0.0):
    """Figura de tamanho fixo (polegadas); devolve fig e eixos. topo_extra = faixa da linha da
    etapa do GIF. Acima dos mapas, uma vez, a comparação justa."""
    faixas = [topo_extra + 0.30, 0.42, MAPA_H, 0.42, 0.92, 0.30, INF_H, 0.44, 0.26]
    H = sum(faixas)
    fig = plt.figure(figsize=(W_R4, H))
    y = H - faixas[0] - faixas[1] - MAPA_H
    axL = fig.add_axes([ESQ / W_R4, y / H, MAPA_W / W_R4, MAPA_H / H])
    axR = fig.add_axes([(ESQ + MAPA_W + GAP_MAPA) / W_R4, y / H, MAPA_W / W_R4, MAPA_H / H])
    y_leg = y - faixas[3]
    y_inf = y_leg - faixas[4] - faixas[5] - INF_H
    eixos_inf = [fig.add_axes([(ESQ + i * (INF_W + INF_GAP)) / W_R4, y_inf / H,
                               INF_W / W_R4, INF_H / H]) for i in range(3)]
    fig.text(0.5, (H - topo_extra - 0.15) / H,
             "Os dois filtros têm as mesmas leituras do GPS, as mesmas partículas iniciais e "
             "o mesmo ruído aleatório", ha="center", va="center", fontsize=8.6,
             style="italic", color="#555555")
    return dict(fig=fig, H=H, axL=axL, axR=axR, bottom=eixos_inf, y_leg_pol=y_leg,
                y_leg=y_leg / H, y_leg_inf=(y_inf - faixas[7] + 0.03) / H,
                y_titulos=(y + MAPA_H) / H)


def titulos_mapas(L):
    """Título de cada mapa e, abaixo dele, o modelo do filtro."""
    fig, H = L["fig"], L["H"]
    for ax, titulo, modelo in ((L["axL"], "(a) Filtro sem regime",
                                "modelo: só a corrente calma"),
                               (L["axR"], "(b) Filtro com regime",
                                "modelo: corrente calma ou de tempestade")):
        bb = ax.get_position()
        xc = (bb.x0 + bb.x1) / 2
        fig.text(xc, L["y_titulos"] + 0.25 / H, titulo, ha="center", va="bottom",
                 fontsize=TIT, fontweight="bold", color=TINTA)
        fig.text(xc, L["y_titulos"] + 0.07 / H, modelo, ha="center", va="bottom", fontsize=8.4,
                 color="#666666")


def figura_r4():
    L = montar_layout()
    st, pI, pR = estado_atualizacao(T_FIG)
    desenhar_painel(L["axL"], st, pI)
    desenhar_painel(L["axR"], st, pR)
    titulos_mapas(L)
    desenhar_inferiores(*L["bottom"], st)
    leg = legenda_mapa(L["fig"], CHAVES_MAPA, (ESQ - 0.05) / W_R4, L["y_leg"], t_rot=T_FIG)
    barras_opacidade(L["fig"], leg, L["y_leg_pol"], [0, 1], "Peso relativo\nda partícula")
    legenda_inferior(L["fig"], 0.5, L["y_leg_inf"])
    OUT.mkdir(parents=True, exist_ok=True)
    L["fig"].savefig(OUT / "pf_regime_R4.pdf", dpi=300, facecolor="white")
    L["fig"].savefig(OUT / "pf_regime_R4.png", dpi=300, facecolor="white")
    plt.close(L["fig"])
    print(f"OK -> {OUT / 'pf_regime_R4'}.pdf / .png  (t = {T_FIG})")


# =============================================================================
# 6. ANIMAÇÃO pf_regime.gif
# =============================================================================
FPS = 12
GIF_LARG_PX = 1800


class PillowWriterPaleta(PillowWriter):
    """PillowWriter com UMA paleta para todos os quadros (o padrão quantiza cada
    quadro por conta própria e as cores cintilam) e que funde quadros
    repetidos numa pausa mais longa (menos memória, arquivo menor)."""

    def setup(self, fig, outfile, dpi=None):
        super().setup(fig, outfile, dpi=dpi)
        self._quadros, self._duracoes, self._ultimo = [], [], None

    def grab_frame(self, **savefig_kwargs):
        from io import BytesIO
        from PIL import Image
        buf = BytesIO()
        self.fig.savefig(buf, **{**savefig_kwargs, "format": "rgba", "dpi": self.dpi})
        dados = bytes(buf.getbuffer())
        passo = int(round(1000 / self.fps))
        if dados == self._ultimo:
            self._duracoes[-1] += passo
            return
        self._ultimo = dados
        self._quadros.append(Image.frombuffer("RGBA", self.frame_size, dados, "raw", "RGBA",
                                              0, 1).convert("RGB"))
        self._duracoes.append(passo)

    def finish(self):
        from PIL import Image
        Q = self._quadros
        amostra = Q[:: max(1, len(Q) // 16)]
        w, h = amostra[0].size
        mosaico = Image.new("RGB", (w, h * len(amostra)), "white")
        for i, q in enumerate(amostra):
            mosaico.paste(q, (0, i * h))
        # 24 entradas para as cores chapadas mais frequentes, EXATAS (branco,
        # terra, água, tinta...); as outras 232 vêm da mediana sobre a amostra.
        frequentes = sorted(mosaico.getcolors(maxcolors=w * h * len(amostra)), reverse=True)
        exatas = [c for _, c in frequentes[:24]]
        base = mosaico.quantize(colors=232, method=Image.Quantize.MEDIANCUT)
        tabela = base.getpalette()[: 232 * 3]
        tabela += [v for c in exatas for v in c]
        tabela += [0] * (768 - len(tabela))
        cores_pal = np.array(tabela, float).reshape(256, 3)
        P = []
        for q in Q:                      # vizinho mais próximo exato (sem o cache do Pillow)
            a = np.asarray(q).reshape(-1, 3)
            chave = (a[:, 0].astype(np.uint32) << 16) | (a[:, 1].astype(np.uint32) << 8) | a[:, 2]
            unicas, inv = np.unique(chave, return_inverse=True)
            rgb = np.column_stack([(unicas >> 16) & 255, (unicas >> 8) & 255,
                                   unicas & 255])
            d2 = ((rgb[:, None, :].astype(float) - cores_pal[None, :, :]) ** 2).sum(axis=2)
            idx = d2.argmin(axis=1).astype(np.uint8)[inv].reshape(h, w)
            im = Image.fromarray(idx, mode="P")
            im.putpalette(tabela)
            P.append(im)
        P[0].save(self.outfile, save_all=True, append_images=P[1:], duration=self._duracoes,
                  loop=0, disposal=1)
        self.n_quadros = len(P)


def roteiro_regime():
    """(estado comum, painel sem regime, painel com regime) por quadro."""
    Q = []

    def pausa(seg):
        return [Q[-1]] * int(round(seg * FPS))

    # t = 0: a priori (disco em torno da 1ª leitura; 10 % de hipóteses de tempestade)
    st = _comum(0, truth[0], truth[:1], [], gps_atual=obs[0], marg=_marg_post(0),
                etapa="priori")
    Q.append((st, _painel_post(ING, 0, True, [], None), _painel_post(REG, 0, False, [], None)))
    Q += pausa(2.0)
    for t in range(1, T):
        estI_traj, estR_traj = ING["est"][:t], REG["est"][:t]
        # --- previsão: estados trocam (com regime) e a nuvem anda -----------
        for f in suave(7):
            b = lerp(truth[t - 1], truth[t], f)
            st = _comum(t, b, list(truth[:t]) + [b], obs[:t], t_serie=t - 1,
                        marg=_marg_post(t - 1), y_real=truth[t - 1, 1], etapa="previsao")
            pan = []
            for F, ey, et in ((ING, True, estI_traj), (REG, False, estR_traj)):
                P = lerp(F["post"][t - 1], F["prop"][t], f)
                pan.append(dict(eixo_y=ey, camadas=[(P, F["s_prop"][t],
                                                     np.full(N_PARTICULAS, ALPHA_UNI),
                                                     TAM["part"])],
                                rastro=(F["prev"][t], P), rastro_a=1.0, est_traj=et, est=None))
            Q.append((st, *pan))
        Q += pausa(0.25)
        # --- atualização: o GPS chega; opacidade = peso; em terra = × -------
        for f in suave(5):
            Q.append(estado_atualizacao(t, f))
        Q += pausa(1.6 if t in (T_STORM, T_STORM + 1) else 0.8)
        # --- reamostragem (quando ESS/N < 0,5) ---------------------------
        if REG["resampled"][t] or ING["resampled"][t]:
            for f in suave(4):                         # (a) esmaecem as não escolhidas
                st, pI, pR = estado_atualizacao(t)
                st = dict(st, gps_a=1 - f, etapa="reamostragem")
                novos = []
                for F, p in ((ING, pI), (REG, pR)):
                    if F["resampled"][t]:
                        esc = np.zeros(N_PARTICULAS, bool)
                        esc[np.unique(F["idx"][t])] = True
                        P, s, a, tam = p["camadas"][1]
                        p = dict(p, camadas=[(P, s, np.where(esc, a, a * (1 - f)), tam)],
                                 XA=0.35 * (1 - f), rastro_a=1 - f)
                    novos.append(p)
                Q.append((st, *novos))
            for f in suave(5):                         # (b) clones nascem e se espalham
                st = _comum(t, truth[t], truth[:t + 1], obs[:t + 1], marg=_marg_post(t),
                            etapa="reamostragem")
                novos = []
                for F, ey in ((ING, True), (REG, False)):
                    if F["resampled"][t]:
                        P = lerp(F["prop"][t][F["idx"][t]], F["post"][t], f)
                        a = np.full(N_PARTICULAS, ALPHA_UNI)
                        novos.append(dict(eixo_y=ey,
                                          camadas=[(P, F["s_post"][t], a, TAM["part"])],
                                          est_traj=F["est"][:t + 1], est=F["est"][t]))
                    else:
                        novos.append(_painel_post(F, t, ey, F["est"][:t + 1], F["est"][t]))
                Q.append((st, *novos))
            Q += pausa(0.3)
        else:
            st = _comum(t, truth[t], truth[:t + 1], obs[:t + 1], marg=_marg_post(t),
                        etapa="reamostragem")
            Q.append((st, _painel_post(ING, t, True, ING["est"][:t + 1], ING["est"][t]),
                      _painel_post(REG, t, False, REG["est"][:t + 1], REG["est"][t])))
            Q += pausa(0.3)
    Q += pausa(3.0)
    return Q


ETAPAS = [("previsao", "Previsão"), ("atualizacao", "Atualização"),
          ("reamostragem", "Reamostragem")]


def rotulo_etapa(ax, t, etapa, tempestade):
    """Rótulo da etapa, acima dos mapas (t = k · Previsão → Atualização → Reamostragem), e, à
    direita, o estado do rio, na cor da sua corrente."""
    ax.clear()
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 0.5, f"$t = {t}$", fontsize=12.5, ha="left", va="center", color=TINTA)
    if etapa == "priori":
        ax.text(0.11, 0.5, "Distribuição a priori", fontsize=10.5, fontweight="bold",
                ha="left", va="center", color=TINTA)
    else:
        rend = ax.figure.canvas.get_renderer()
        inv = ax.transAxes.inverted()
        x = 0.11
        for i, (chave, nome) in enumerate(ETAPAS):
            ativo = chave == etapa
            partes = [(nome, "bold" if ativo else "normal", TINTA if ativo else CINZA_ETAPA)]
            if i < len(ETAPAS) - 1:
                partes.append(("→", "normal", CINZA_ETAPA))
            for txt, peso, cor in partes:
                tx = ax.text(x, 0.5, txt, fontsize=10.5, fontweight=peso, ha="left",
                             va="center", color=cor)
                x = inv.transform((tx.get_window_extent(rend).x1, 0))[0] + 0.012
    ax.text(1.0, 0.5, "Rio: tempestade, rio acima" if tempestade
            else "Rio: calmaria, para leste", fontsize=10.0,
            fontweight="bold" if tempestade else "normal", ha="right", va="center",
            color=VERM if tempestade else CORRENTE_CALMA)


def animacao_regime(nome="pf_regime.gif"):
    Q = roteiro_regime()
    L = montar_layout(topo_extra=0.30)
    fig = L["fig"]
    ax_et = fig.add_axes([ESQ / W_R4, (L["H"] - 0.30) / L["H"],
                          (W_R4 - ESQ - DIR) / W_R4, 0.26 / L["H"]])
    leg = legenda_mapa(fig, CHAVES_MAPA, (ESQ - 0.05) / W_R4, L["y_leg"], t_rot=None)
    barras_opacidade(fig, leg, L["y_leg_pol"], [0, 1], "Peso relativo\nda partícula")
    legenda_inferior(fig, 0.5, L["y_leg_inf"])
    titulos_mapas(L)

    def quadro(i):
        st, pI, pR = Q[i]
        desenhar_painel(L["axL"], st, pI)
        desenhar_painel(L["axR"], st, pR)
        desenhar_inferiores(*L["bottom"], st)
        rotulo_etapa(ax_et, st["t"], st["etapa"], st["tempestade"])
        return []

    dpi = GIF_LARG_PX / W_R4
    anim = FuncAnimation(fig, quadro, frames=len(Q), interval=1000 / FPS, blit=False)
    escritor = PillowWriterPaleta(fps=FPS)
    OUT.mkdir(parents=True, exist_ok=True)
    anim.save(OUT / nome, writer=escritor, dpi=dpi, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)
    mb = (OUT / nome).stat().st_size / 2 ** 20
    print(f"OK -> {OUT / nome}  ({len(Q)} quadros a {FPS} q/s = {len(Q) / FPS:.1f} s; "
          f"{escritor.n_quadros} quadros distintos no arquivo; {mb:.2f} MB)")


# =============================================================================
# 7. CHECK (números de referência)
# =============================================================================
ANCORAS = {
    "errI": [0.5896, 1.2192, 1.3601, 0.7028, 1.0652, 0.0538, 0.2135, 2.8707, 5.892, 9.3296],
    "errR": [0.5896, 1.2821, 1.3785, 0.6532, 1.0154, 0.1305, 0.2388, 0.2639, 0.7861, 0.8353],
    "pstorm": [0.115, 0.0, 0.0, 0.0518, 0.0003, 0.0, 0.0, 0.9884, 0.9935, 1.0],
    "vivasI": [746, 674, 783, 795, 749, 488, 776, 792, 800, 800],
    "vivasR": [746, 586, 784, 790, 754, 539, 777, 796, 760, 761],
}


def tabela_tempestade():
    """Em cada t: P(tempestade) filtrada; a mesma só com o GPS (verossimilhança sem o mapa: se
    as duas batem, não é o mapa que revela a tempestade); partículas calmas e de tempestade
    vivas no filtro com regime; partículas além do fim do rio (x > 20) em cada filtro; erros."""
    print("   t  P(temp.)    só GPS  calm.vivas  temp. vivas  além x=20 (com, sem)"
          "  erro (sem, com)")
    for t in range(1, T):
        P, s, vivas = REG["prop"][t], REG["s_prop"][t], REG["vivas"][t]
        veros = np.exp(-0.5 * np.sum((P - obs[t]) ** 2, axis=1) / SIGMA_SENSOR ** 2)
        p_gps = float(np.sum(veros[s == 1]) / np.sum(veros))
        alem_R = int(np.sum(P[:, 0] > LIMITES["x_max"]))
        alem_I = int(np.sum(ING["prop"][t][:, 0] > LIMITES["x_max"]))
        calmas, tempestade = int(np.sum(vivas & (s == 0))), int(np.sum(vivas & (s == 1)))
        print(f"  {t:2d}  {REG['pstorm'][t]:8.3f}  {p_gps:8.3f}  {calmas:10d}  {tempestade:11d}"
              f"  {alem_R:9d} {alem_I:4d}  {errI[t]:13.2f} {errR[t]:5.2f}")


def check():
    r = {"errI": [round(float(v), 4) for v in errI], "errR": [round(float(v), 4) for v in errR],
         "pstorm": [round(float(v), 4) for v in REG["pstorm"]],
         "vivasI": [int(v.sum()) for v in ING["vivas"]],
         "vivasR": [int(v.sum()) for v in REG["vivas"]]}
    ok = True
    for k_, ref in ANCORAS.items():
        igual = np.allclose(r[k_], ref, atol=1e-4)
        ok &= bool(igual)
        print(f"  {k_:7s} {'ok' if igual else 'DIVERGE'}  {r[k_]}")
    print(f"  t = {T_FIG}: erro sem regime = {errI[T_FIG]:.2f}, "
          f"com regime = {errR[T_FIG]:.2f}; P(tempestade) = {REG['pstorm'][T_FIG]:.3f}")
    print(f"  reamostragens: sem regime {[t for t in range(T) if ING['resampled'][t]]},"
          f" com regime {[t for t in range(T) if REG['resampled'][t]]}")
    print(f"  teto da marginal: {DMAX:.3f}")
    tabela_tempestade()
    if not ok:
        raise SystemExit("ERRO: a simulação não dá os números desta versão.")
    print("check: cenário do regime pronto")


if __name__ == "__main__":
    aplicar_estilo()
    modo = sys.argv[1] if len(sys.argv) > 1 else "tudo"
    if modo in ("check", "tudo"):
        check()
    if modo in ("figura", "tudo"):
        figura_r4()
    if modo in ("gif", "tudo"):
        animacao_regime()
