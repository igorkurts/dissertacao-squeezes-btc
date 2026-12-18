# -*- coding: utf-8 -*-
"""figuras_barco.py — cenas didáticas do filtro de partículas (barco no rio).

Gera em ``SAIDAS/teoria/filtro_particulas``:

    f1.pdf/.png   distribuição a priori (t = 0)
    f3.pdf/.png   atualização: verossimilhança (t = 1)
    f4.pdf/.png   reamostragem por importância (t = 1)
    f8.pdf/.png   convergência do estimador (t = 2, chegada)
    pf_barco.gif  o ciclo previsão → atualização → reamostragem até a chegada

A matemática, a semente (42) e a ORDEM dos sorteios são as do script original destas
cenas (``gerar_f1_f8.py``): as cenas contam a mesma história e têm os mesmos números
(o modo ``check`` confere contra os valores daquele script). Dois detalhes do original
foram mantidos de propósito:
  * o peso é (verossimilhança × mapa)², o "truque" que exagera as diferenças;
  * a nuvem a priori é um disco uniforme de raio 4 em torno da posição real,
    sem descartar as hipóteses que caem em terra.

Formato: as quatro cenas têm o MESMO tamanho (3,7 pol. de largura, impressas a
0,48\\textwidth ≈ 73 mm, e a mesma altura, para se alinharem na grade 2 × 2 da tese; a f1
não tem barra de pesos e deixa o lugar dela em branco), o mapa na mesma posição e escala
(x de 0 a 20, y de 0 a 15) e os mesmos símbolos. Por isso salvam com tamanho fixo (sem
``bbox_inches="tight"``, que mudaria o tamanho de cena para cena), PDF e PNG a 300 dpi.

As cenas impressas e o GIF usam paletas diferentes (seção 2); nos dois, o barco é desenhado
como um veleiro. O GIF tem 1800 × 960 px.

Uso:
    python figuras_barco.py            -> check + figuras + GIF
    python figuras_barco.py figuras    -> só f1, f3, f4, f8
    python figuras_barco.py gif        -> só pf_barco.gif
    python figuras_barco.py check      -> números-âncora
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
from matplotlib.legend_handler import HandlerPatch, HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402
import scipy.stats as stats  # noqa: E402

from estilo_figuras import aplicar_estilo, PALETA  # noqa: E402

OUT = SAIDAS / "teoria" / "filtro_particulas"

# =============================================================================
# 1. MUNDO E FILTRO — mesma matemática e mesmos sorteios do script original
# =============================================================================
LIMITES_MUNDO = {"x_min": 0, "x_max": 20, "y_min": 0, "y_max": 15}
SEMENTE = 42
N_PARTICULAS = 800
SIGMA_SENSOR = 0.9
COV_SENSOR = [[SIGMA_SENSOR ** 2, 0], [0, SIGMA_SENSOR ** 2]]
RAIO_ESPALHAMENTO = 4.0
SIGMA_MOVIMENTO = 0.4
SIGMA_JITTER = 0.15

POS_T0 = np.array([2.0, 9.0])
COMANDO_T1 = np.array([6.0, -3.0])
COMANDO_T2 = np.array([5.0, -3.5])
GPS_T1 = np.array([8.0, 2.5])
GPS_T2 = np.array([13.0, 5.0])          # cai dentro da ilha (de propósito)


def mapa_rio_serpente(x_points, y_points):
    """Água (True) × terra (False): rio em S de meia-largura 4 com uma ilha."""
    x_points = np.asarray(x_points, float)
    y_points = np.asarray(y_points, float)
    y_centro_rio = 7.5 + 3.0 * np.sin(x_points / 3.0)
    esta_no_canal = np.abs(y_points - y_centro_rio) < 4.0
    na_ilha = (x_points - 12.0) ** 2 + (y_points - 5.5) ** 2 < 1.5 ** 2
    eh_agua = esta_no_canal & (~na_ilha)
    fora_mundo = ((x_points < LIMITES_MUNDO["x_min"]) | (x_points > LIMITES_MUNDO["x_max"])
                  | (y_points < LIMITES_MUNDO["y_min"]) | (y_points > LIMITES_MUNDO["y_max"]))
    eh_agua[fora_mundo] = False
    return eh_agua


def mover_particulas(particulas, vetor_comando):
    ruido = np.random.normal(0, SIGMA_MOVIMENTO, size=(len(particulas), 2))
    return particulas + vetor_comando + ruido


def calcular_pesos_bayesianos(particulas, leitura_sensor):
    """Verossimilhança gaussiana do GPS × máscara do mapa, ELEVADA AO QUADRADO
    (como no original) e normalizada."""
    pesos_sensor = stats.multivariate_normal(leitura_sensor, COV_SENSOR).pdf(particulas)
    mask_agua = mapa_rio_serpente(particulas[:, 0], particulas[:, 1])
    pesos = (pesos_sensor * mask_agua.astype(float)) ** 2
    soma = np.sum(pesos)
    pesos = pesos / soma if soma > 0 else np.ones(len(particulas)) / len(particulas)
    return pesos, mask_agua


def reamostrar_roleta(particulas, pesos):
    n = len(particulas)
    indices = np.random.choice(np.arange(n), size=n, p=pesos)
    novas = particulas[indices]
    novas += np.random.normal(0, SIGMA_JITTER, size=(n, 2))
    return novas, indices


def cores_por_peso(pesos):
    """Cor e opacidade pelo peso relativo (gerar_cores_com_fog do original):
    cor = Reds((w/w_max)^0,4), opacidade = 0,15 + 0,85·(w/w_max)^0,4."""
    boost = np.power(pesos / np.max(pesos), 0.4)
    cores = plt.cm.Reds(boost)
    cores[:, 3] = np.clip(0.15 + 0.85 * boost, 0, 1)
    return cores


def simular():
    """Mesma sequência de sorteios do original (np.random.seed(42), API legada)."""
    np.random.seed(SEMENTE)
    raios = np.sqrt(np.random.uniform(0, 1, N_PARTICULAS)) * RAIO_ESPALHAMENTO
    angulos = np.random.uniform(0, 2 * np.pi, N_PARTICULAS)
    prior = np.column_stack([POS_T0[0] + raios * np.cos(angulos),
                             POS_T0[1] + raios * np.sin(angulos)])
    gps_t0 = POS_T0 + np.random.normal(0, SIGMA_SENSOR, 2)
    # t = 1
    pos_t1 = POS_T0 + COMANDO_T1
    pred_t1 = mover_particulas(prior, COMANDO_T1)
    pesos_t1, agua_t1 = calcular_pesos_bayesianos(pred_t1, GPS_T1)
    reamostr_t1, idx_t1 = reamostrar_roleta(pred_t1, pesos_t1)
    # t = 2
    pos_t2 = pos_t1 + COMANDO_T2
    pred_t2 = mover_particulas(reamostr_t1, COMANDO_T2)
    pesos_t2, agua_t2 = calcular_pesos_bayesianos(pred_t2, GPS_T2)
    reamostr_t2, idx_t2 = reamostrar_roleta(pred_t2, pesos_t2)

    cores_t1 = cores_por_peso(pesos_t1)
    cores_t2 = cores_por_peso(pesos_t2)
    cores_fim = cores_t2[idx_t2].copy()
    cores_fim[:, 3] = 0.8                 # f8 original: alpha=0.8 sobre as cores herdadas
    return dict(
        prior=prior, gps=[gps_t0, GPS_T1, GPS_T2], real=[POS_T0, pos_t1, pos_t2],
        pred_t1=pred_t1, pesos_t1=pesos_t1, agua_t1=agua_t1, cores_t1=cores_t1,
        reamostr_t1=reamostr_t1, idx_t1=idx_t1,
        pred_t2=pred_t2, pesos_t2=pesos_t2, agua_t2=agua_t2, cores_t2=cores_t2,
        reamostr_t2=reamostr_t2, idx_t2=idx_t2, cores_fim=cores_fim,
        est=[prior.mean(axis=0), reamostr_t1.mean(axis=0), reamostr_t2.mean(axis=0)],
    )


SIM = simular()

# =============================================================================
# 2. PALETA E SÍMBOLOS
# =============================================================================
# Dois visuais dividem as funções de desenho:
#   IMPRESSO  as cenas impressas f1, f3, f4 e f8: terra em cinza quente, água clara sem
#             transparência, tinta azul-marinho, vermelho mais suave no GPS e ciano mais
#             fechado na estimativa;
#   ANIMACAO  a animação usa as cores das cenas originais.
# Nos dois, o barco é um veleiro (casco e mastro azul-marinho, velas brancas).
TINTA = "#1d2b3a"
IMPRESSO = dict(terra="#efede8", agua="#d5e8f5", agua_alpha=1.0, costa="#7f9fb6", lw_costa=0.9,
                spine="#9aa3ab", lw_spine=0.7, tinta=TINTA, lw_real=1.5, gps="#d62728",
                gps_ls=(0, (1.2, 1.6)), mew_x=1.0, gps_mais=9.5, mew_mais=1.7, est="#22b8d8",
                est_borda=TINTA, est_contorno="white", contorno_extra=1.3, lw_filtro=1.6,
                est_ls=(0, (3.0, 1.5)), part=mcolors.to_rgba("#2f6db5", 0.55), morta="#9a9a9a",
                morta_s=6.0, lw_morta=0.5, morta_alpha=0.45, morta_alpha_legenda=1.0,
                barco_legenda=11.0,
                marcas=dict(length=2.5, width=0.6, color="#9aa3ab", labelcolor="#555555",
                            labelsize=8.0, pad=2),
                rotulos=dict(fontsize=9.0, color="#333333", labelpad=2),
                barra_rotulo=dict(fontsize=8.3, color="#333333", labelpad=2),
                barra_marcas=dict(length=2.0, width=0.6, color="#9aa3ab", labelsize=7.6,
                                  labelcolor="#555555", pad=1.5))
ANIMACAO = dict(terra="#e6e6e6", agua="#b3e0ff", agua_alpha=0.5, costa="#666666", lw_costa=1.0,
                spine=PALETA["spine"], lw_spine=0.8, tinta="black", lw_real=1.4, gps="red",
                gps_ls=":", mew_x=0.9, gps_mais=9.0, mew_mais=1.5, est="cyan",
                est_borda="black", est_contorno="black", contorno_extra=1.1, lw_filtro=1.3,
                est_ls=(0, (3.2, 1.6)), part=mcolors.to_rgba("tab:blue", 0.6), morta="gray",
                morta_s=7.0, lw_morta=0.55, morta_alpha=0.4, morta_alpha_legenda=0.7,
                barco_legenda=10.0,
                marcas={}, rotulos={}, barra_rotulo=dict(fontsize=9.5),
                barra_marcas=dict(length=2.5, width=0.6, color=PALETA["spine"]))
CMAP_PESO = plt.cm.Reds
NORM_PESO = mcolors.PowerNorm(gamma=0.4, vmin=0.0, vmax=1.0)   # = (w/w_max)^0,4
TICKS_PESO = [0, 0.01, 0.1, 0.5, 1.0]

# Tamanhos para o mapa estático de 3,05 pol. de largura; k reescala (GIF).
TAM = dict(part=5.0, part_peso=9.0, barco=13.0, gps_x=4.2, lw_gps=0.9, est=6.5, lw_circ=1.0)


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
    """Decimal com vírgula, sem zeros supérfluos."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s.replace(".", ",").replace("-", "−")


def lerp(a, b, f):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * f


def suave(n):
    """n frações em (0, 1] com aceleração/desaceleração suave."""
    u = np.linspace(0, 1, n + 1)[1:]
    return 0.5 - 0.5 * np.cos(np.pi * u)


# =============================================================================
# 3. DESENHO (funções reusadas pelas figuras e pelo GIF; visual = IMPRESSO ou ANIMACAO)
# =============================================================================
def desenhar_mapa(ax, visual, k=1.0):
    """Rio em S e ilha desenhados pelas curvas analíticas da máscara (bordas
    lisas, vetoriais)."""
    L = visual
    xs = np.linspace(0, 20, 801)
    yc = 7.5 + 3.0 * np.sin(xs / 3.0)
    ax.set_facecolor(L["terra"])
    ax.fill_between(xs, yc - 4.0, yc + 4.0, color=L["agua"], alpha=L["agua_alpha"], lw=0,
                    zorder=0.5)
    for borda in (yc - 4.0, yc + 4.0):
        ax.plot(xs, borda, color=L["costa"], lw=L["lw_costa"] * k, zorder=1)
    ax.add_patch(mpatches.Circle((12.0, 5.5), 1.5, facecolor=L["terra"], edgecolor=L["costa"],
                                 lw=L["lw_costa"] * k, zorder=1))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 15)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    ax.yaxis.set_major_locator(FixedLocator([0, 5, 10, 15]))
    ax.tick_params(**L["marcas"])
    ax.set_xlabel(r"Coordenada $x$", **L["rotulos"])
    ax.set_ylabel(r"Coordenada $y$", **L["rotulos"])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(L["spine"])
        sp.set_linewidth(L["lw_spine"])


def trajeto_real(ax, pts, visual, k=1.0):
    pts = np.asarray(pts)
    if len(pts) >= 2:
        ax.plot(pts[:, 0], pts[:, 1], color=visual["tinta"], lw=visual["lw_real"] * k,
                solid_capstyle="round", zorder=6)


def barco(ax, pos, k=1.0, alpha=1.0):
    """Veleiro; fica abaixo da posição estimada, que tem de aparecer na chegada."""
    s = (TAM["barco"] * k) ** 2
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(VELAS), facecolors="white",
               edgecolors=TINTA, linewidths=0.55, zorder=10.5, alpha=alpha)
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(CASCO), facecolors=TINTA,
               edgecolors=TINTA, linewidths=0.3, zorder=10.6, alpha=alpha)


def gps_anteriores(ax, pts, visual, atual=None, k=1.0, alpha=1.0):
    """Observações do GPS: × ligadas por pontilhado; a linha segue até a atual (+)."""
    pts = [np.asarray(p) for p in pts]
    linha = pts + ([np.asarray(atual)] if atual is not None else [])
    if len(linha) >= 2:
        L = np.array(linha)
        ax.plot(L[:, 0], L[:, 1], color=visual["gps"], ls=visual["gps_ls"],
                lw=TAM["lw_gps"] * k, zorder=5, alpha=alpha)
    if pts:
        P = np.array(pts)
        ax.plot(P[:, 0], P[:, 1], ls="none", marker="x", color=visual["gps"],
                ms=TAM["gps_x"] * k, mew=visual["mew_x"] * k, zorder=5, alpha=alpha)


def gps_atual(ax, z, visual, k=1.0, circulo=True, alpha=1.0):
    if circulo:
        ax.add_patch(mpatches.Circle(z, SIGMA_SENSOR, fill=False, edgecolor=visual["gps"],
                                     ls=(0, (3.0, 1.6)), lw=TAM["lw_circ"] * k, zorder=8,
                                     alpha=alpha))
    ax.plot(z[0], z[1], ls="none", marker="+", color=visual["gps"], ms=visual["gps_mais"] * k,
            mew=visual["mew_mais"] * k, zorder=9, alpha=alpha)


def _efeito_contorno(visual, k):
    return [pe.Stroke(linewidth=(visual["lw_filtro"] + visual["contorno_extra"]) * k,
                      foreground=visual["est_contorno"]), pe.Normal()]


def trajeto_estimado(ax, pts, visual, k=1.0):
    pts = np.asarray(pts)
    if len(pts) >= 2:
        ax.plot(pts[:, 0], pts[:, 1], color=visual["est"], ls=visual["est_ls"],
                lw=visual["lw_filtro"] * k, zorder=7, path_effects=_efeito_contorno(visual, k))


def posicao_estimada(ax, pos, visual, k=1.0, alpha=1.0):
    ax.plot(pos[0], pos[1], ls="none", marker="o", color=visual["est"], mec=visual["est_borda"],
            mew=0.8 * k, ms=TAM["est"] * k, zorder=11, alpha=alpha)


def particulas(ax, P, cores, s, k=1.0, zorder=4):
    if len(P):
        cores = np.atleast_2d(np.asarray(cores, float))
        ax.scatter(P[:, 0], P[:, 1], s=np.asarray(s) * k ** 2, c=cores,
                   edgecolors="none", zorder=zorder)


def mortas(ax, P, visual, k=1.0, alpha=None):
    alpha = visual["morta_alpha"] if alpha is None else alpha
    if len(P) and alpha > 0:
        ax.scatter(P[:, 0], P[:, 1], s=visual["morta_s"] * k ** 2, marker="x",
                   color=visual["morta"], linewidths=visual["lw_morta"] * k, alpha=alpha, zorder=3)


# ---------------------------------------------------------------- legenda --- #
def _circulo_legenda(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return mpatches.Circle((width / 2 - xdescent, height / 2 - ydescent), 0.42 * height)


def elementos_legenda(visual, k_leg=1.0):
    """Artistas-proxy: um por elemento, com rótulo formal."""
    L, k = visual, k_leg
    mais = dict(ls="none", marker="+", color=L["gps"], ms=L["gps_mais"] * k,
                mew=L["mew_mais"] * k)
    veleiro = Sobreposto((Line2D([], [], ls="none", marker=MarkerStyle(VELAS), mfc="white",
                                 mec=TINTA, mew=0.55, ms=L["barco_legenda"]),
                          Line2D([], [], ls="none", marker=MarkerStyle(CASCO), mfc=TINTA,
                                 mec=TINTA, mew=0.3, ms=L["barco_legenda"])))
    return {
        "real": (Line2D([], [], color=L["tinta"], lw=L["lw_real"] * k), "Trajetória real"),
        "barco": (veleiro, "Posição do barco"),
        "gps": (Line2D([], [], color=L["gps"], ls=L["gps_ls"], lw=TAM["lw_gps"] * k, marker="x",
                       ms=TAM["gps_x"] * k, mew=L["mew_x"] * k), "Observações do GPS"),
        "gps0": (Line2D([], [], **mais), r"Observação do GPS ($t=0$)"),
        "gps1": (Line2D([], [], **mais), r"Observação do GPS ($t=1$)"),
        "gpsk": (Line2D([], [], **mais), "Observação atual do GPS"),
        "circ": (mpatches.Circle((0, 0), 1, fill=False, edgecolor=L["gps"],
                                 ls=(0, (3.0, 1.6)), lw=TAM["lw_circ"] * k),
                 "Desvio-padrão do GPS"),
        "filtro": (Line2D([], [], color=L["est"], ls=L["est_ls"], lw=L["lw_filtro"] * k,
                          path_effects=_efeito_contorno(L, k)), "Trajetória estimada"),
        "est": (Line2D([], [], ls="none", marker="o", color=L["est"], mec=L["est_borda"],
                       mew=0.8 * k, ms=TAM["est"] * k), "Posição estimada"),
        "part": (Line2D([], [], ls="none", marker="o", color=L["part"], mec="none",
                        ms=3.6 * k), "Partículas"),
        "peso": (Line2D([], [], ls="none", marker="o", color=CMAP_PESO(0.8), mec="none",
                        ms=3.6 * k), "Partículas ponderadas"),
        "reamostr": (Line2D([], [], ls="none", marker="o", color=CMAP_PESO(0.8), mec="none",
                            ms=3.6 * k), "Partículas reamostradas"),
        "morta": (Line2D([], [], ls="none", marker="x", color=L["morta"],
                         alpha=L["morta_alpha_legenda"], ms=3.6 * k, mew=L["lw_morta"] * 1.4 * k),
                  "Partículas em terra"),
    }


def legenda(fig, chaves, x, topo_y, ncol, visual, k_leg=1.0, loc="upper center", **kw):
    el = elementos_legenda(visual, k_leg)
    hs = [el[c][0] for c in chaves]
    ls = [el[c][1] for c in chaves]
    return fig.legend(hs, ls, loc=loc, bbox_to_anchor=(x, topo_y),
                      ncol=ncol, frameon=False, handlelength=2.0, columnspacing=1.0,
                      handletextpad=0.5, borderaxespad=0.0,
                      labelspacing=kw.pop("labelspacing", 0.45),
                      handler_map={mpatches.Circle: HandlerPatch(patch_func=_circulo_legenda),
                                   Sobreposto: HandlerTuple(ndivide=1, pad=0.0)},
                      **kw)


def barra_pesos(fig, cax, rotulo, visual, orientation="horizontal"):
    sm = plt.cm.ScalarMappable(cmap=CMAP_PESO, norm=NORM_PESO)
    cb = fig.colorbar(sm, cax=cax, orientation=orientation)
    cb.set_ticks(TICKS_PESO)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(virgula))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(virgula))
    cb.set_label(rotulo, **visual["barra_rotulo"])
    cb.outline.set_edgecolor(visual["spine"])
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(**visual["barra_marcas"])
    return cb


# =============================================================================
# 4. FIGURAS ESTÁTICAS (layout fixo, em polegadas)
# =============================================================================
L_FIG = 3.70           # largura de todas as cenas
MAPA_ESQ, MAPA_L = 0.52, 3.05
MAPA_A = MAPA_L * 15 / 20
TOPO = 0.08
FAIXA_EIXO_X = 0.38    # rótulos e nome do eixo x
LINHA_LEG = 0.165
LINHAS_LEG = 4         # o máximo que uma cena usa (f3); as outras deixam o resto em branco
FAIXA_BARRA = 0.52     # barra de cores horizontal + rótulo
BASE = 0.06
A_FIG = TOPO + MAPA_A + FAIXA_EIXO_X + LINHAS_LEG * LINHA_LEG + 0.08 + FAIXA_BARRA + BASE
FONTE_LEG = 7.8        # corpo da legenda nas cenas de meia largura


def nova_cena(com_barra):
    """Figura de tamanho fixo, o mesmo nas quatro cenas (elas se alinham na grade 2 × 2 da
    tese); devolve (fig, ax_mapa, cax_ou_None, y_legenda). Sem a barra (f1), o lugar dela
    fica em branco."""
    fig = plt.figure(figsize=(L_FIG, A_FIG))
    y_mapa = A_FIG - TOPO - MAPA_A
    ax = fig.add_axes([MAPA_ESQ / L_FIG, y_mapa / A_FIG, MAPA_L / L_FIG, MAPA_A / A_FIG])
    y_legenda = y_mapa - FAIXA_EIXO_X
    cax = None
    if com_barra:
        larg = 0.62 * MAPA_L
        cx = MAPA_ESQ + (MAPA_L - larg) / 2
        y_barra = y_legenda - LINHAS_LEG * LINHA_LEG - 0.08 - 0.20
        cax = fig.add_axes([cx / L_FIG, y_barra / A_FIG, larg / L_FIG, 0.085 / A_FIG])
    return fig, ax, cax, y_legenda / A_FIG


def salvar_fixo(fig, nome):
    """PDF e PNG a 300 dpi, tamanho fixo."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{nome}.pdf", dpi=300, facecolor="white")
    fig.savefig(OUT / f"{nome}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"OK -> {OUT / nome}.pdf / .png")


def figura_f1():
    """t = 0: nuvem a priori (disco uniforme de raio 4 em torno da posição real)."""
    S = SIM
    fig, ax, _, y_leg = nova_cena(com_barra=False)
    desenhar_mapa(ax, IMPRESSO)
    particulas(ax, S["prior"], IMPRESSO["part"], TAM["part"])
    barco(ax, S["real"][0])
    gps_atual(ax, S["gps"][0], IMPRESSO, circulo=False)
    legenda(fig, ["barco", "gps0", "part"], 0.5, y_leg, ncol=2, visual=IMPRESSO,
            fontsize=FONTE_LEG)
    salvar_fixo(fig, "f1")


def figura_f3():
    """t = 1, atualização: cor e opacidade = peso; em terra = peso nulo."""
    S = SIM
    fig, ax, cax, y_leg = nova_cena(com_barra=True)
    desenhar_mapa(ax, IMPRESSO)
    agua = S["agua_t1"]
    trajeto_real(ax, S["real"][:2], IMPRESSO)
    gps_anteriores(ax, S["gps"][:1], IMPRESSO, atual=S["gps"][1])
    gps_atual(ax, S["gps"][1], IMPRESSO)
    particulas(ax, S["pred_t1"][agua], S["cores_t1"][agua], TAM["part_peso"])
    mortas(ax, S["pred_t1"][~agua], IMPRESSO)
    barco(ax, S["real"][1])
    barra_pesos(fig, cax, "Peso relativo da partícula", IMPRESSO)
    legenda(fig, ["real", "barco", "gps", "gps1", "circ", "peso", "morta"], 0.5, y_leg,
            ncol=2, visual=IMPRESSO, fontsize=FONTE_LEG)
    salvar_fixo(fig, "f3")


def figura_f4():
    """t = 1, reamostragem: clones herdam a cor (peso) da partícula de origem."""
    S = SIM
    fig, ax, cax, y_leg = nova_cena(com_barra=True)
    desenhar_mapa(ax, IMPRESSO)
    trajeto_real(ax, S["real"][:2], IMPRESSO)
    gps_anteriores(ax, S["gps"][:2], IMPRESSO)
    particulas(ax, S["reamostr_t1"], S["cores_t1"][S["idx_t1"]], TAM["part"])
    barco(ax, S["real"][1])
    barra_pesos(fig, cax, "Peso relativo da partícula de origem", IMPRESSO)
    legenda(fig, ["real", "barco", "gps", "reamostr"], 0.5, y_leg, ncol=2, visual=IMPRESSO,
            fontsize=FONTE_LEG)
    salvar_fixo(fig, "f4")


def figura_f8():
    """t = 2, chegada: trajetória estimada × real e nuvem final."""
    S = SIM
    fig, ax, cax, y_leg = nova_cena(com_barra=True)
    desenhar_mapa(ax, IMPRESSO)
    trajeto_real(ax, S["real"], IMPRESSO)
    gps_anteriores(ax, S["gps"], IMPRESSO)
    trajeto_estimado(ax, S["est"], IMPRESSO)
    particulas(ax, S["reamostr_t2"], S["cores_fim"], TAM["part"])
    barco(ax, S["real"][2])
    posicao_estimada(ax, S["est"][2], IMPRESSO)
    barra_pesos(fig, cax, "Peso relativo da partícula de origem", IMPRESSO)
    legenda(fig, ["real", "barco", "gps", "filtro", "reamostr", "est"], 0.5, y_leg,
            ncol=2, visual=IMPRESSO, fontsize=FONTE_LEG)
    salvar_fixo(fig, "f8")


# =============================================================================
# 5. ANIMAÇÃO (pf_barco.gif)
# =============================================================================
FPS = 12
GIF_L, GIF_A, GIF_DPI = 7.5, 4.0, 240           # 1800 × 960 px
GIF_MAPA = (0.55, 0.45, 4.55)                   # esquerda, base, largura (pol.)
K_GIF = GIF_MAPA[2] / MAPA_L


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
        self._quadros.append(Image.frombuffer("RGBA", self.frame_size, dados, "raw", "RGBA", 0, 1)
                             .convert("RGB"))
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
            rgb = np.column_stack([(unicas >> 16) & 255, (unicas >> 8) & 255, unicas & 255])
            d2 = ((rgb[:, None, :].astype(float) - cores_pal[None, :, :]) ** 2).sum(axis=2)
            idx = d2.argmin(axis=1).astype(np.uint8)[inv].reshape(h, w)
            im = Image.fromarray(idx, mode="P")
            im.putpalette(tabela)
            P.append(im)
        P[0].save(self.outfile, save_all=True, append_images=P[1:], duration=self._duracoes,
                  loop=0, disposal=1)
        self.n_quadros = len(P)


def camada(P, C, S=TAM["part"]):
    return (np.asarray(P), np.atleast_2d(np.asarray(C, float)), S)


def com_alpha(C, a):
    """Cópia das cores RGBA com a opacidade multiplicada por a (escalar ou vetor)."""
    C = np.array(np.broadcast_to(np.atleast_2d(np.asarray(C, float)),
                                 (N_PARTICULAS, 4)), copy=True)
    C[:, 3] *= a
    return C


def _estado(**kw):
    base = dict(camadas=[], X=None, XA=0.0, barco=None, real=[], gps=[], gps_atual=None,
                circ=False, gps_a=1.0, est_traj=[], est=None, t=0, etapa="priori")
    base.update(kw)
    return base


def roteiro_barco():
    """Lista de estados (um por quadro). Quadros repetidos viram pausas no GIF.
    As trocas de cor são fusões de duas camadas (uma some, a outra aparece),
    para não criar cores intermediárias que não existem nas figuras."""
    S = SIM
    azul = np.tile(ANIMACAO["part"], (N_PARTICULAS, 1))
    Q = []
    real0, real1, real2 = S["real"]
    g0, g1, g2 = S["gps"]
    e0, e1, e2 = S["est"]

    def previsao(P_de, P_para, b_de, b_para, real_ant, gps_ant, est_traj, t):
        out = []
        for f in suave(12):
            b = lerp(b_de, b_para, f)
            out.append(_estado(camadas=[camada(lerp(P_de, P_para, f), azul)], barco=b,
                               real=real_ant + [b], gps=gps_ant, est_traj=est_traj,
                               t=t, etapa="previsao"))
        return out + [out[-1]] * int(0.5 * FPS)

    def atualizacao(P, cores, agua, b, real, gps_ant, z, est_traj, t):
        out = []
        alvo = com_alpha(cores, agua.astype(float))     # em terra: o ponto some...
        for f in suave(8):
            out.append(_estado(camadas=[camada(P, com_alpha(azul, 1 - f)),
                                        camada(P, com_alpha(alvo, f), TAM["part_peso"])],
                               X=P[~agua], XA=0.4 * f,       # ...e vira × cinza
                               barco=b, real=real, gps=gps_ant, gps_atual=z, circ=True,
                               est_traj=est_traj, t=t, etapa="atualizacao"))
        return out + [out[-1]] * int(1.8 * FPS)

    def reamostragem(P, cores, agua, idx, P_novo, cores_novo, b, real, gps_todos,
                     est_traj, t):
        out = []
        escolhidas = np.zeros(N_PARTICULAS, bool)
        escolhidas[np.unique(idx)] = True
        vivas = com_alpha(cores, agua.astype(float))
        # (a) as não escolhidas somem; × em terra e a observação atual esmaecem
        for f in suave(6):
            out.append(_estado(camadas=[camada(P, com_alpha(vivas, np.where(escolhidas, 1, 1 - f)),
                                               TAM["part_peso"])],
                               X=P[~agua], XA=0.4 * (1 - f), barco=b, real=real,
                               gps=gps_todos, gps_atual=gps_todos[-1], circ=True,
                               gps_a=1 - f, est_traj=est_traj, t=t, etapa="reamostragem"))
        # (b) os clones nascem no lugar da mãe e se espalham (jitter)
        P_mae = P[idx]
        for f in suave(10):
            out.append(_estado(camadas=[camada(lerp(P_mae, P_novo, f), cores_novo,
                                               TAM["part_peso"] + (TAM["part"] - TAM["part_peso"]) * f)],
                               barco=b, real=real, gps=gps_todos, est_traj=est_traj,
                               t=t, etapa="reamostragem"))
        return out + [out[-1]] * int(1.5 * FPS)

    # --- t = 0: priori (= f1) -----------------------------------------------
    Q += [_estado(camadas=[camada(S["prior"], azul)], barco=real0, gps_atual=g0,
                  t=0, etapa="priori")] * int(1.8 * FPS)
    # --- t = 1 (atualização = f3; reamostragem = f4) -----------------------
    Q += previsao(S["prior"], S["pred_t1"], real0, real1, [real0], [g0], [], 1)
    Q += atualizacao(S["pred_t1"], S["cores_t1"], S["agua_t1"], real1, [real0, real1],
                     [g0], g1, [], 1)
    cores_h1 = S["cores_t1"][S["idx_t1"]]
    Q += reamostragem(S["pred_t1"], S["cores_t1"], S["agua_t1"], S["idx_t1"],
                      S["reamostr_t1"], cores_h1, real1, [real0, real1], [g0, g1], [], 1)
    # estimativa de t = 1; a nuvem reamostrada volta ao azul (é a nova priori)
    for f in suave(6):
        Q.append(_estado(camadas=[camada(S["reamostr_t1"], com_alpha(cores_h1, 1 - f)),
                                  camada(S["reamostr_t1"], com_alpha(azul, f))],
                         barco=real1, real=[real0, real1], gps=[g0, g1],
                         est_traj=[e0, e1], est=e1, t=1, etapa="reamostragem"))
    Q += [Q[-1]] * int(0.8 * FPS)
    # --- t = 2 ---------------------------------------------------------------
    Q += previsao(S["reamostr_t1"], S["pred_t2"], real1, real2, [real0, real1],
                  [g0, g1], [e0, e1], 2)
    Q += atualizacao(S["pred_t2"], S["cores_t2"], S["agua_t2"], real2,
                     [real0, real1, real2], [g0, g1], g2, [e0, e1], 2)
    Q += reamostragem(S["pred_t2"], S["cores_t2"], S["agua_t2"], S["idx_t2"],
                      S["reamostr_t2"], S["cores_fim"], real2, [real0, real1, real2],
                      [g0, g1, g2], [e0, e1], 2)
    # --- chegada: estimativa final (= f8) -----------------------------------
    Q += [_estado(camadas=[camada(S["reamostr_t2"], S["cores_fim"])], barco=real2,
                  real=[real0, real1, real2], gps=[g0, g1, g2], est_traj=[e0, e1, e2],
                  est=e2, t=2, etapa="chegada")] * int(3.5 * FPS)
    return Q


ETAPAS = [("previsao", "Previsão"), ("atualizacao", "Atualização"),
          ("reamostragem", "Reamostragem")]


def painel_etapa(ax, t, etapa):
    """Rótulo discreto da etapa, fora do mapa."""
    ax.clear()
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 0.97, f"$t = {t}$", fontsize=14, ha="left", va="top", color=PALETA["tinta"])
    fixos = {"priori": "Distribuição a priori", "chegada": "Chegada"}
    if etapa in fixos:
        ax.text(0.0, 0.50, fixos[etapa], fontsize=10.5, fontweight="bold",
                ha="left", va="center", color=PALETA["tinta"])
        return
    for i, (chave, nome) in enumerate(ETAPAS):
        ativo = chave == etapa
        ax.text(0.0, 0.56 - 0.24 * i, ("▶ " if ativo else "    ") + nome, fontsize=10.5,
                fontweight="bold" if ativo else "normal", ha="left", va="center",
                color=PALETA["tinta"] if ativo else "#b5b5b5")


def desenhar_estado(ax, st, k):
    ax.clear()
    desenhar_mapa(ax, ANIMACAO, k)
    trajeto_real(ax, st["real"], ANIMACAO, k)
    if st["gps"] or st["gps_atual"] is not None:
        gps_anteriores(ax, st["gps"], ANIMACAO, atual=st["gps_atual"], k=k)
    if st["gps_atual"] is not None and st["gps_a"] > 0:
        gps_atual(ax, st["gps_atual"], ANIMACAO, k=k, circulo=st["circ"], alpha=st["gps_a"])
    trajeto_estimado(ax, st["est_traj"], ANIMACAO, k)
    if st["X"] is not None:
        mortas(ax, st["X"], ANIMACAO, k, alpha=st["XA"])
    for P, C, S_ in st["camadas"]:
        particulas(ax, P, C, S_, k)
    barco(ax, st["barco"], k)
    if st["est"] is not None:
        posicao_estimada(ax, st["est"], ANIMACAO, k)


def animacao_barco(nome="pf_barco.gif"):
    Q = roteiro_barco()
    fig = plt.figure(figsize=(GIF_L, GIF_A))
    e, b, w = GIF_MAPA
    ax = fig.add_axes([e / GIF_L, b / GIF_A, w / GIF_L, w * 0.75 / GIF_A])
    x_col = (e + w + 0.28) / GIF_L
    ax_et = fig.add_axes([x_col, (GIF_A - 1.02) / GIF_A, 1.0 - x_col - 0.01, 0.94 / GIF_A])
    legenda(fig, ["real", "barco", "gps", "gpsk", "circ", "filtro", "est", "part", "peso",
                  "morta"], x_col - 0.01, (GIF_A - 1.08) / GIF_A, ncol=1, visual=ANIMACAO,
            k_leg=1.2,
            loc="upper left", fontsize=8.3, labelspacing=0.32)
    cax = fig.add_axes([x_col + 0.005, 0.62 / GIF_A, (GIF_L - 0.25) / GIF_L - x_col - 0.005,
                        0.075 / GIF_A])
    barra_pesos(fig, cax, "Peso relativo da partícula", ANIMACAO)
    cax.xaxis.label.set_size(8.5)
    cax.tick_params(labelsize=7.8)

    def quadro(i):
        st = Q[i]
        desenhar_estado(ax, st, K_GIF)
        painel_etapa(ax_et, st["t"], st["etapa"])
        return []

    anim = FuncAnimation(fig, quadro, frames=len(Q), interval=1000 / FPS, blit=False)
    OUT.mkdir(parents=True, exist_ok=True)
    escritor = PillowWriterPaleta(fps=FPS)
    anim.save(OUT / nome, writer=escritor, dpi=GIF_DPI, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)
    mb = (OUT / nome).stat().st_size / 2 ** 20
    print(f"OK -> {OUT / nome}  ({len(Q)} quadros a {FPS} q/s = {len(Q) / FPS:.1f} s; "
          f"{escritor.n_quadros} quadros distintos no arquivo; {mb:.2f} MB)")


# =============================================================================
# 6. CONFERÊNCIA (números do script original)
# =============================================================================
ANCORAS = {
    "gps_t0": (1.4765, 8.0867),
    "est_t1": (9.289382569886692, 3.901946497459515),
    "est_t2": (12.820269803154265, 2.2774917578881797),
    "vivas_t1": 501, "vivas_t2": 296, "pais_t1": 47, "pais_t2": 26, "prior_na_agua": 603,
}


def check():
    S = SIM
    np.set_printoptions(precision=4, suppress=True)
    r = {
        "gps_t0": S["gps"][0], "est_t1": S["est"][1], "est_t2": S["est"][2],
        "vivas_t1": int(S["agua_t1"].sum()), "vivas_t2": int(S["agua_t2"].sum()),
        "pais_t1": len(np.unique(S["idx_t1"])), "pais_t2": len(np.unique(S["idx_t2"])),
        "prior_na_agua": int(mapa_rio_serpente(S["prior"][:, 0], S["prior"][:, 1]).sum()),
    }
    ok = True
    for chave, ref in ANCORAS.items():
        v = r[chave]
        igual = np.allclose(v, ref, atol=1e-4) if isinstance(ref, tuple) else v == ref
        ok &= bool(igual)
        print(f"  {chave:14s} = {np.round(v, 4) if isinstance(ref, tuple) else v}"
              f"   (antigo: {ref})  {'ok' if igual else 'DIVERGE'}")
    ess = [1 / np.sum(S[f"pesos_t{t}"] ** 2) for t in (1, 2)]
    erro = np.linalg.norm(S["est"][2] - S["real"][2])
    print(f"  ESS t1 = {ess[0]:.2f}, ESS t2 = {ess[1]:.2f}; erro da chegada = {erro:.3f}")
    print(f"  prior: {N_PARTICULAS - r['prior_na_agua']} de {N_PARTICULAS} hipóteses fora "
          f"d'água; {(S['prior'][:, 0] < 0).sum()} com x < 0 (fora do quadro)")
    if not ok:
        raise SystemExit("ERRO: a simulação não reproduz o script antigo.")
    print("check: cenário do barco pronto")


if __name__ == "__main__":
    aplicar_estilo()
    modo = sys.argv[1] if len(sys.argv) > 1 else "tudo"
    if modo in ("check", "tudo"):
        check()
    if modo in ("figuras", "tudo"):
        figura_f1()
        figura_f3()
        figura_f4()
        figura_f8()
    if modo in ("gif", "tudo"):
        animacao_barco()
