from pathlib import Path
import os
import sys
import warnings

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import MPL_CACHE, SAIDAS  # noqa: E402

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(MPL_CACHE),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.stats import norm, pearsonr, ttest_1samp
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, adfuller, kpss


OUT_DIR = SAIDAS / "fundamentos" / "resultados"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Figuras: saidas/fundamentos/fama.
FIG_DIR = SAIDAS / "fundamentos" / "fama"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.autolayout": True,
    }
)

AZUL = "#1f77b4"
VERDE = "#16833a"
VERDE_ESCURO = "#0f5f2a"
VERDE_CLARO = "#41ab5d"
VERMELHO = "#c23b3b"
AMARELO = "#d8a100"
LARANJA = "#ff7f0e"
MARROM = "#8b5a2b"
CINZA = "#444444"


def pvalor(valor):
    if valor is None or not np.isfinite(valor):
        return "n/a"
    if valor < 0.001:
        return "<0.001"
    return f"{valor:.3f}"


def diagnosticos_random_walk(retornos, log_preco):
    lb_ret_10 = acorr_ljungbox(retornos, lags=[10], return_df=True)
    lb_ret_20 = acorr_ljungbox(retornos, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(retornos**2, lags=[20], return_df=True)
    arch_lm = het_arch(retornos, nlags=10)
    adf_preco = adfuller(log_preco, regression="c", autolag="AIC")
    adf_ret = adfuller(retornos, regression="c", autolag="AIC")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            kpss_preco = kpss(log_preco, regression="c", nlags="auto")
        except Exception:
            kpss_preco = (np.nan, np.nan)

    return {
        "ljung_box_ret_lag10_p": float(lb_ret_10["lb_pvalue"].iloc[-1]),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "adf_log_preco_p": float(adf_preco[1]),
        "adf_retornos_p": float(adf_ret[1]),
        "kpss_log_preco_p": float(kpss_preco[1]),
    }


def pontuar_tigela_com_rompimento(precos):
    esquerda = np.max(precos[:, 30:75], axis=1)
    fundo = np.min(precos[:, 95:165], axis=1)
    fundo_idx = 95 + np.argmin(precos[:, 95:165], axis=1)
    direita = np.max(precos[:, 190:235], axis=1)
    handle_fundo = np.min(precos[:, 230:265], axis=1)
    rompimento = np.percentile(precos[:, 275:315], 90, axis=1)
    fechamento = precos[:, -1]

    resistencia = np.maximum(esquerda, direita)
    profundidade = (resistencia - fundo) / resistencia
    simetria_bordas = np.abs(esquerda - direita) / resistencia
    recuperacao_direita = direita / resistencia
    handle_recuo = (resistencia - handle_fundo) / resistencia
    rompimento_rel = (rompimento - resistencia) / resistencia
    fechamento_rel = (fechamento - resistencia) / resistencia

    score = (
        5.0 * profundidade
        - 9.0 * np.abs(profundidade - 0.25)
        - 7.0 * simetria_bordas
        + 2.0 * recuperacao_direita
        - 8.0 * np.abs(handle_recuo - 0.07)
        + 8.0 * rompimento_rel
        + 2.0 * fechamento_rel
    )

    score = np.where((profundidade > 0.16) & (profundidade < 0.38), score, score - 4.0)
    score = np.where(simetria_bordas < 0.08, score, score - 3.0)
    score = np.where((handle_recuo > 0.025) & (handle_recuo < 0.16), score, score - 3.0)
    score = np.where(rompimento_rel > 0.14, score, score - 5.0)
    score = np.where(fechamento_rel > 0.10, score, score - 3.0)
    score = np.where((fundo_idx >= 115) & (fundo_idx <= 155), score, score - 2.0)
    return score


def selecionar_random_walk_tigela(
    seed=20260602,
    n=320,
    sigma=0.016,
    n_simulacoes=450000,
    lote=5000,
):
    rng = np.random.default_rng(seed)
    melhor = None
    melhores = []

    for _ in range(n_simulacoes // lote):
        retornos = rng.normal(0.0, sigma, size=(lote, n))
        log_precos = np.cumsum(np.column_stack([np.zeros(lote), retornos]), axis=1)
        precos = 100 * np.exp(log_precos)
        scores = pontuar_tigela_com_rompimento(precos)

        for idx in np.argpartition(scores, -12)[-12:]:
            r = retornos[idx].copy()
            lp = log_precos[idx].copy()
            diag = diagnosticos_random_walk(r, lp)
            passa = (
                diag["ljung_box_ret_lag20_p"] > 0.05
                and diag["ljung_box_ret2_lag20_p"] > 0.05
                and diag["arch_lm_lag10_p"] > 0.05
                and diag["adf_log_preco_p"] > 0.05
                and diag["adf_retornos_p"] < 0.05
            )
            registro = (float(scores[idx]), r, lp, precos[idx].copy(), diag, passa)
            melhores.append(registro)
            if passa and (melhor is None or registro[0] > melhor[0]):
                melhor = registro

    if melhor is None:
        melhor = max(melhores, key=lambda item: item[0])

    score, retornos, log_precos, precos, diagnosticos, passa = melhor
    return {
        "score": score,
        "retornos": retornos,
        "log_precos": log_precos,
        "precos": precos,
        "diagnosticos": diagnosticos,
        "passa_filtros": passa,
        "seed": seed,
        "n_simulacoes": n_simulacoes,
        "sigma": sigma,
    }


def salvar_figura(fig, nome_base):
    for ext, dpi in (("pdf", 300), ("png", 180)):
        fig.savefig(FIG_DIR / f"{nome_base}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def desenhar_curva_tigela(ax, x, y, stop_idx):
    janela = slice(35, 232)
    coef = np.polyfit(x[janela], y[janela], deg=2)
    fim = min(stop_idx, 232)
    trecho = slice(35, fim + 1)
    y_fit = np.polyval(coef, x[trecho])
    ax.plot(
        x[trecho],
        y_fit,
        color=AMARELO,
        linewidth=3.2,
        linestyle=(0, (8, 4)),
        alpha=0.95,
        zorder=5,
    )
    return coef


def construir_ohlc(precos, seed=9301):
    rng = np.random.default_rng(seed)
    abertura = precos[:-1]
    fechamento = precos[1:]
    corpo = np.abs(np.log(fechamento / abertura))
    pavio = 0.0035 + 0.45 * corpo + rng.uniform(0.0005, 0.0040, size=len(fechamento))
    maxima = np.maximum(abertura, fechamento) * (1 + pavio)
    minima = np.minimum(abertura, fechamento) * (1 - pavio)
    return abertura, maxima, minima, fechamento


def desenhar_candles(ax, x, abertura, maxima, minima, fechamento, largura=0.72):
    for xi, o, h, l, c in zip(x, abertura, maxima, minima, fechamento):
        alta = c >= o
        cor = VERDE if alta else VERMELHO
        face = VERDE if alta else VERMELHO
        ax.vlines(xi, l, h, color=cor, linewidth=0.75, alpha=0.26, zorder=1)
        base = min(o, c)
        altura = max(abs(c - o), 0.08)
        if abs(c - o) < 0.08:
            base -= altura / 2
        ax.add_patch(
            Rectangle(
                (xi - largura / 2, base),
                largura,
                altura,
                facecolor=face,
                edgecolor=cor,
                linewidth=0.85,
                alpha=0.19,
                zorder=2,
            )
        )


def pontos_tecnicos(precos):
    esquerda_idx = 30 + int(np.argmax(precos[30:75]))
    fundo_idx = 95 + int(np.argmin(precos[95:165]))
    direita_idx = 190 + int(np.argmax(precos[190:235]))
    resistencia = max(precos[esquerda_idx], precos[direita_idx])
    candidatos = np.flatnonzero(precos[220:] > resistencia * 1.03)
    breakout_idx = int(candidatos[0] + 220) if len(candidatos) else 275 + int(np.argmax(precos[275:315]))
    return {
        "esquerda_idx": esquerda_idx,
        "fundo_idx": fundo_idx,
        "direita_idx": direita_idx,
        "resistencia": resistencia,
        "breakout_idx": breakout_idx,
    }


def desenhar_linhas_trader(ax, precos):
    pontos = pontos_tecnicos(precos)
    resistencia = pontos["resistencia"]
    breakout_idx = pontos["breakout_idx"]
    suporte = precos[pontos["fundo_idx"]]

    ax.axhspan(
        suporte * 0.985,
        suporte * 1.040,
        color=VERDE,
        alpha=0.15,
        linewidth=0,
        zorder=0,
    )
    ax.axhspan(
        resistencia * 0.988,
        resistencia * 1.012,
        color=VERMELHO,
        alpha=0.15,
        linewidth=0,
        zorder=0,
    )

    ax.annotate(
        "",
        xy=(breakout_idx + 7, precos[-1] * 1.03),
        xytext=(breakout_idx + 7, resistencia * 1.03),
        arrowprops={
            "arrowstyle": "-|>",
            "color": AMARELO,
            "lw": 3.0,
            "mutation_scale": 21,
            "connectionstyle": "arc3,rad=0.00",
        },
        zorder=7,
    )
    return pontos


def desenhar_fechamento(ax, x, precos, breakout_idx):
    ax.plot(
        x[: breakout_idx + 1],
        precos[: breakout_idx + 1],
        color=AZUL,
        linewidth=1.85,
        alpha=0.92,
        zorder=8,
    )
    ax.plot(
        x[breakout_idx:],
        precos[breakout_idx:],
        color=AZUL,
        linewidth=2.45,
        linestyle=(0, (2.2, 3.0)),
        alpha=0.98,
        zorder=8,
    )


def figura_random_walk_tigela():
    resultado = selecionar_random_walk_tigela()
    retornos = resultado["retornos"]
    precos = resultado["precos"]
    x_preco = np.arange(len(precos))
    x_ret = np.arange(1, len(precos))
    abertura, maxima, minima, fechamento = construir_ohlc(precos)
    x_candles = np.arange(1, len(precos))

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12.5, 8.2),
        gridspec_kw={"height_ratios": [2.35, 1.0]},
    )

    ax = axes[0]
    desenhar_candles(ax, x_candles, abertura, maxima, minima, fechamento)
    pontos = desenhar_linhas_trader(ax, precos)
    breakout_idx = pontos["breakout_idx"]
    desenhar_curva_tigela(ax, x_preco, precos, breakout_idx)
    desenhar_fechamento(ax, x_preco, precos, breakout_idx)
    ax.set_title("Painel A — Preço sintético com padrão de tigela", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Preço sintético")
    ax.set_xlim(30, len(precos) - 1)

    ax = axes[1]
    pre_break = x_ret <= breakout_idx
    pos_break = x_ret >= breakout_idx
    ax.plot(x_ret[pre_break], retornos[pre_break], color=AZUL, linewidth=0.95)
    ax.plot(
        x_ret[pos_break],
        retornos[pos_break],
        color=AZUL,
        linewidth=1.05,
        linestyle=(0, (2, 3)),
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.65)
    desvio = np.std(retornos, ddof=1)
    ax.axhline(2 * desvio, color=CINZA, linestyle=":", linewidth=1.0, alpha=0.65)
    ax.axhline(-2 * desvio, color=CINZA, linestyle=":", linewidth=1.0, alpha=0.65)
    ax.set_title(r"Painel B — Retornos $\Delta \log(P_t)=\varepsilon_t$", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno logarítmico")
    ax.set_xlim(30, len(precos) - 1)

    salvar_figura(fig, "fama_01_random_walk_tigela")
    escrever_relatorio(resultado)
    return resultado


def escrever_relatorio(resultado):
    diagnosticos = resultado["diagnosticos"]
    linhas = [
        "# Diagnósticos - Random Walk com tigela e rompimento",
        "",
        "Modelo gerador:",
        "",
        r"$\log P_t = \log P_{t-1} + \varepsilon_t$, com $\varepsilon_t \sim iid(0,\sigma^2)$.",
        "",
        "A trajetória foi selecionada ex post entre simulações independentes de passeio aleatório.",
        "O objetivo é mostrar uma formação visual forte, parecida com tigela e rompimento de resistência,",
        "sem que os retornos tenham sido gerados por um mecanismo preditivo.",
        "",
        "## Configuração",
        "",
        f"- Semente: `{resultado['seed']}`.",
        f"- Simulações candidatas: `{resultado['n_simulacoes']}`.",
        f"- Desvio-padrão dos choques: `{resultado['sigma']}`.",
        f"- Passou nos filtros diagnósticos: `{resultado['passa_filtros']}`.",
        "",
        "## Testes",
        "",
        "| Diagnóstico | p-valor | Leitura |",
        "|---|---:|---|",
        f"| Ljung-Box dos retornos, lag 10 | {pvalor(diagnosticos['ljung_box_ret_lag10_p'])} | autocorrelação linear dos retornos |",
        f"| Ljung-Box dos retornos, lag 20 | {pvalor(diagnosticos['ljung_box_ret_lag20_p'])} | autocorrelação linear dos retornos |",
        f"| Ljung-Box dos retornos ao quadrado, lag 20 | {pvalor(diagnosticos['ljung_box_ret2_lag20_p'])} | dependência simples de variância |",
        f"| ARCH-LM, lag 10 | {pvalor(diagnosticos['arch_lm_lag10_p'])} | heterocedasticidade condicional |",
        f"| ADF do log-preço | {pvalor(diagnosticos['adf_log_preco_p'])} | raiz unitária no nível |",
        f"| ADF dos retornos | {pvalor(diagnosticos['adf_retornos_p'])} | estacionariedade dos incrementos |",
        f"| KPSS do log-preço | {pvalor(diagnosticos['kpss_log_preco_p'])} | checagem complementar da não estacionariedade do nível |",
        "",
    ]
    (OUT_DIR / "fama_01_random_walk_testes.md").write_text("\n".join(linhas), encoding="utf-8")


def simular_martingale_volatilidade(seed=1000, n=260):
    rng = np.random.default_rng(seed)
    tempo = np.arange(n)
    sigma = np.full(n, 0.006)
    sigma += 0.018 * np.exp(-0.5 * ((tempo - 78) / 14) ** 2)
    sigma += 0.022 * np.exp(-0.5 * ((tempo - 176) / 18) ** 2)
    sigma += 0.014 * np.exp(-0.5 * ((tempo - 222) / 10) ** 2)

    retornos = sigma * rng.normal(0.0, 1.0, size=n)
    retornos = np.clip(retornos, -0.11, 0.11)
    precos = 100 * np.cumprod(1 + retornos)
    precos = np.r_[100.0, precos]
    return {
        "retornos": retornos,
        "precos": precos,
        "sigma": sigma,
        "seed": seed,
    }


def diagnosticos_martingale(retornos):
    lb_ret_20 = acorr_ljungbox(retornos, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(retornos**2, lags=[20], return_df=True)
    arch_lm = het_arch(retornos, nlags=10)
    return {
        "media_retornos": float(np.mean(retornos)),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
    }


def simular_leque_martingale(preco_t, sigma_futuro, seed=271828, n_traj=120):
    rng = np.random.default_rng(seed)
    choques = rng.normal(0.0, sigma_futuro, size=(n_traj, len(sigma_futuro)))
    choques = np.clip(choques, -0.11, 0.11)
    trajetorias = preco_t * np.cumprod(1 + choques, axis=1)
    return np.column_stack([np.full(n_traj, preco_t), trajetorias])


NIVEIS_IC = (
    (0.99, 0.055),
    (0.95, 0.075),
    (0.90, 0.095),
    (0.75, 0.125),
)


def desenhar_bandas_ic_preco(ax, tempo, precos, sigma):
    centro = precos[1:]
    for nivel, alpha in NIVEIS_IC:
        z = norm.ppf((1 + nivel) / 2)
        ax.fill_between(
            tempo,
            centro * (1 - z * sigma),
            centro * (1 + z * sigma),
            color=LARANJA,
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def desenhar_bandas_ic_retorno(ax, tempo, sigma):
    for nivel, alpha in NIVEIS_IC:
        z = norm.ppf((1 + nivel) / 2)
        ax.fill_between(
            tempo,
            -z * sigma,
            z * sigma,
            color=LARANJA,
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def legenda_ic(ax, loc="upper left"):
    handles = [
        Patch(facecolor=LARANJA, alpha=0.125, label="IC 75%"),
        Patch(facecolor=LARANJA, alpha=0.095, label="IC 90%"),
        Patch(facecolor=LARANJA, alpha=0.075, label="IC 95%"),
        Patch(facecolor=LARANJA, alpha=0.055, label="IC 99%"),
        Patch(facecolor=MARROM, alpha=0.16, label="janela condicional"),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        ncol=3,
        fontsize=8,
        framealpha=0.90,
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.45,
    )


def desenhar_bandas_retorno(ax, tempo, centro, sigma, cor, zorder=0):
    for nivel, alpha in NIVEIS_IC:
        z = norm.ppf((1 + nivel) / 2)
        ax.fill_between(
            tempo,
            centro - z * sigma,
            centro + z * sigma,
            color=cor,
            alpha=alpha,
            linewidth=0,
            zorder=zorder,
        )


def legenda_ic_verde(ax, loc="upper left"):
    handles = [
        Patch(facecolor=VERDE, alpha=0.125, label="IC 75%"),
        Patch(facecolor=VERDE, alpha=0.095, label="IC 90%"),
        Patch(facecolor=VERDE, alpha=0.075, label="IC 95%"),
        Patch(facecolor=VERDE, alpha=0.055, label="IC 99%"),
        Patch(facecolor=MARROM, alpha=0.16, label="janela condicional"),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        ncol=3,
        fontsize=8,
        framealpha=0.90,
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.45,
    )


def legenda_ic_verde_erro(ax, loc="upper left"):
    handles = [
        Patch(facecolor=VERDE, alpha=0.125, label="IC 75%"),
        Patch(facecolor=VERDE, alpha=0.095, label="IC 90%"),
        Patch(facecolor=VERDE, alpha=0.075, label="IC 95%"),
        Patch(facecolor=VERDE, alpha=0.055, label="IC 99%"),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        ncol=4,
        fontsize=8,
        framealpha=0.90,
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.45,
    )


def desenhar_fechamento_martingale(ax, x, precos, t0, t1):
    ax.plot(
        x[: t0 + 1],
        precos[: t0 + 1],
        color=LARANJA,
        linewidth=1.9,
        alpha=0.95,
        zorder=8,
    )
    ax.plot(
        x[t0 : t1 + 1],
        precos[t0 : t1 + 1],
        color=MARROM,
        linewidth=2.25,
        alpha=0.95,
        zorder=9,
    )
    ax.plot(
        x[t1:],
        precos[t1:],
        color=LARANJA,
        linewidth=1.55,
        alpha=0.82,
        zorder=8,
    )


def figura_martingale_condicional():
    resultado = simular_martingale_volatilidade()
    retornos = resultado["retornos"]
    precos = resultado["precos"]
    sigma = resultado["sigma"]
    diagnosticos = diagnosticos_martingale(retornos)

    t0 = 170
    horizonte = 36
    t1 = t0 + horizonte
    tempo_preco = np.arange(len(precos))
    tempo_ret = np.arange(1, len(precos))

    abertura, maxima, minima, fechamento = construir_ohlc(precos, seed=1701)
    x_candles = np.arange(1, len(precos))

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12.5, 8.2),
        gridspec_kw={"height_ratios": [2.35, 1.0]},
    )

    ax = axes[0]
    desenhar_bandas_ic_preco(ax, tempo_ret, precos, sigma)
    ax.axvspan(t0, t1, color=MARROM, alpha=0.12, linewidth=0, zorder=1)
    desenhar_candles(ax, x_candles, abertura, maxima, minima, fechamento)
    desenhar_fechamento_martingale(ax, tempo_preco, precos, t0, t1)

    ax.axvline(t0, color=MARROM, linewidth=1.2, alpha=0.55, zorder=5)
    ax.axvline(t1, color=MARROM, linewidth=1.2, alpha=0.55, zorder=5)
    x_centro = (t0 + t1) / 2
    ax.text(
        x_centro,
        91.2,
        r"$E[P_{t+h}\mid\mathcal{F}_t]=P_t$",
        color=LARANJA,
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.86, "edgecolor": "none"},
    )

    ax.set_title("Painel A — Preço e previsão condicional", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Preço sintético")
    ax.set_xlim(25, len(precos) - 1)
    ax.scatter(
        [t0, t1],
        [precos[t0], precos[t1]],
        color=VERMELHO,
        edgecolor="white",
        linewidth=1.3,
        s=70,
        zorder=10,
    )
    ax.text(
        t0,
        -0.085,
        r"$t$",
        transform=ax.get_xaxis_transform(),
        color=MARROM,
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="top",
        clip_on=False,
    )
    ax.text(
        t1,
        -0.085,
        r"$t+h$",
        transform=ax.get_xaxis_transform(),
        color=MARROM,
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="top",
        clip_on=False,
    )
    legenda_ic(ax, loc="upper left")

    ax = axes[1]
    desenhar_bandas_ic_retorno(ax, tempo_ret, sigma)
    ax.axvspan(t0, t1, color=MARROM, alpha=0.12, linewidth=0, zorder=1)
    ax.plot(tempo_ret, retornos, color=LARANJA, linewidth=0.92, zorder=6)
    cond = (tempo_ret > t0) & (tempo_ret <= t1)
    ax.plot(tempo_ret[cond], retornos[cond], color=MARROM, linewidth=1.18, alpha=0.88, zorder=7)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.axvline(t0, color=MARROM, linewidth=1.2, alpha=0.55)
    ax.axvline(t1, color=MARROM, linewidth=1.2, alpha=0.55)
    ax.set_title("Painel B — Retornos", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno simples")
    ax.set_xlim(25, len(precos) - 1)
    legenda_ic(ax, loc="upper left")

    salvar_figura(fig, "fama_02_martingale_condicional")
    escrever_relatorio_martingale(resultado, diagnosticos, t0, t1)
    return resultado, diagnosticos


def escrever_relatorio_martingale(resultado, diagnosticos, t0, t1):
    linhas = [
        "# Diagnósticos - Martingale com volatilidade condicional",
        "",
        "Modelo gerador:",
        "",
        r"$P_t=P_{t-1}(1+r_t)$, com $E[r_t\mid\mathcal{F}_{t-1}]=0$ e variância condicional variável.",
        "",
        "A figura usa bandas laranja de 75%, 90%, 95% e 99% ao longo de toda a série,",
        "tanto no preço quanto nos retornos. A janela marrom destaca o intervalo",
        "condicional entre `t0` e `t1`; nesse trecho, a média condicional do preço",
        "permanece ancorada em `P_t`.",
        "",
        "## Configuração",
        "",
        f"- Semente: `{resultado['seed']}`.",
        f"- Início do intervalo condicional: `{t0}`.",
        f"- Fim do intervalo condicional: `{t1}`.",
        "",
        "## Testes",
        "",
        "| Diagnóstico | Valor | Leitura |",
        "|---|---:|---|",
        f"| Média dos retornos | {diagnosticos['media_retornos']:.5f} | próxima de zero na simulação |",
        f"| Ljung-Box dos retornos, lag 20 | {pvalor(diagnosticos['ljung_box_ret_lag20_p'])} | autocorrelação linear dos retornos |",
        f"| Ljung-Box dos retornos ao quadrado, lag 20 | {pvalor(diagnosticos['ljung_box_ret2_lag20_p'])} | persistência da magnitude/risco |",
        f"| ARCH-LM, lag 10 | {pvalor(diagnosticos['arch_lm_lag10_p'])} | heterocedasticidade condicional |",
        "",
    ]
    (OUT_DIR / "fama_02_martingale_testes.md").write_text("\n".join(linhas), encoding="utf-8")


def simular_fair_game(seed=473, n=280):
    rng = np.random.default_rng(seed)
    tempo = np.arange(n)
    mu = -0.0075 + 0.000070 * tempo + 0.0018 * np.sin(2 * np.pi * (tempo - 18) / 118)
    sigma = np.full(n, 0.0065)
    sigma += 0.015 * np.exp(-0.5 * ((tempo - 74) / 13) ** 2)
    sigma += 0.019 * np.exp(-0.5 * ((tempo - 188) / 17) ** 2)
    sigma += 0.012 * np.exp(-0.5 * ((tempo - 232) / 11) ** 2)

    inovacao = sigma * rng.normal(0.0, 1.0, size=n)
    inovacao = np.clip(inovacao, -0.09, 0.09)
    retornos = mu + inovacao

    preco_realizado = 100 * np.cumprod(1 + retornos)
    preco_esperado = 100 * np.cumprod(1 + mu)
    preco_realizado = np.r_[100.0, preco_realizado]
    preco_esperado = np.r_[100.0, preco_esperado]

    return {
        "tempo": tempo,
        "retornos": retornos,
        "mu": mu,
        "inovacao": inovacao,
        "sigma": sigma,
        "preco_realizado": preco_realizado,
        "preco_esperado": preco_esperado,
        "seed": seed,
    }


def diagnosticos_fair_game(resultado):
    inovacao = resultado["inovacao"]
    mu = resultado["mu"]
    sigma = resultado["sigma"]
    teste_media = ttest_1samp(inovacao, 0.0)
    lb_inov = acorr_ljungbox(inovacao, lags=[20], return_df=True)
    lb_inov2 = acorr_ljungbox(inovacao**2, lags=[20], return_df=True)
    arch_lm = het_arch(inovacao, nlags=10)
    corr_mu = pearsonr(inovacao, mu)
    corr_sigma = pearsonr(inovacao, sigma)
    corr_abs_sigma = pearsonr(np.abs(inovacao), sigma)
    return {
        "media_inovacao": float(np.mean(inovacao)),
        "teste_media_zero_p": float(teste_media.pvalue),
        "ljung_box_inov_lag20_p": float(lb_inov["lb_pvalue"].iloc[-1]),
        "ljung_box_inov2_lag20_p": float(lb_inov2["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "corr_inov_mu": float(corr_mu.statistic),
        "corr_inov_mu_p": float(corr_mu.pvalue),
        "corr_inov_sigma": float(corr_sigma.statistic),
        "corr_inov_sigma_p": float(corr_sigma.pvalue),
        "corr_abs_inov_sigma": float(corr_abs_sigma.statistic),
        "corr_abs_inov_sigma_p": float(corr_abs_sigma.pvalue),
    }


def desenhar_fechamento_fair_game(ax, tempo, serie, t0, t1, cor=VERDE):
    ax.plot(tempo[: t0 + 1], serie[: t0 + 1], color=cor, linewidth=1.85, alpha=0.93, zorder=8)
    ax.plot(tempo[t0 : t1 + 1], serie[t0 : t1 + 1], color=MARROM, linewidth=2.2, alpha=0.92, zorder=9)
    ax.plot(tempo[t1:], serie[t1:], color=cor, linewidth=1.55, alpha=0.84, zorder=8)


def figura_fair_game():
    resultado = simular_fair_game()
    diagnosticos = diagnosticos_fair_game(resultado)

    retornos = resultado["retornos"]
    mu = resultado["mu"]
    inovacao = resultado["inovacao"]
    sigma = resultado["sigma"]
    preco = resultado["preco_realizado"]
    preco_esperado = resultado["preco_esperado"]

    tempo_preco = np.arange(len(preco))
    tempo_ret = np.arange(1, len(preco))

    abertura, maxima, minima, fechamento = construir_ohlc(preco, seed=3303)
    x_candles = np.arange(1, len(preco))

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12.5, 8.9),
        gridspec_kw={"height_ratios": [1.70, 1.0, 1.0]},
    )

    ax = axes[0]
    desenhar_candles(ax, x_candles, abertura, maxima, minima, fechamento)
    ax.plot(
        tempo_preco,
        preco,
        color=VERDE_CLARO,
        linewidth=1.65,
        alpha=0.88,
        zorder=8,
        label="preço realizado",
    )
    ax.plot(
        tempo_preco,
        preco_esperado,
        color="white",
        linewidth=6.2,
        linestyle=(0, (10, 4)),
        alpha=0.95,
        zorder=10,
    )
    ax.plot(
        tempo_preco,
        preco_esperado,
        color=VERDE_ESCURO,
        linewidth=3.6,
        linestyle=(0, (10, 4)),
        alpha=0.98,
        zorder=11,
        label=r"tendência esperada",
    )
    ax.set_title("Painel A — Preço e tendência esperada", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Preço sintético")
    ax.set_xlim(25, len(preco) - 1)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.90)

    ax = axes[1]
    ax.plot(
        tempo_ret,
        retornos,
        color=VERDE_CLARO,
        linewidth=0.95,
        alpha=0.88,
        zorder=6,
        label="retorno realizado",
    )
    ax.plot(
        tempo_ret,
        mu,
        color="white",
        linewidth=5.8,
        linestyle=(0, (10, 4)),
        alpha=0.92,
        zorder=8,
    )
    ax.plot(
        tempo_ret,
        mu,
        color=VERDE_ESCURO,
        linewidth=3.5,
        linestyle=(0, (10, 4)),
        zorder=9,
        label=r"$E[r_t\mid\mathcal{F}_{t-1}]=\mu_t$",
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(r"Painel B — Retornos e $\mu_t$", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno simples")
    ax.set_xlim(25, len(preco) - 1)
    ax.set_ylim(-0.055, 0.060)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.90)

    ax = axes[2]
    zeros = np.zeros_like(inovacao)
    desenhar_bandas_retorno(ax, tempo_ret, zeros, sigma, VERDE)
    ax.vlines(tempo_ret, zeros, inovacao, color=VERDE, linewidth=0.78, alpha=0.48, zorder=6)
    ax.scatter(
        tempo_ret,
        inovacao,
        color=VERDE_ESCURO,
        s=9,
        alpha=0.68,
        linewidth=0,
        zorder=7,
    )
    ax.axhline(0, color=VERDE_ESCURO, linewidth=1.9, alpha=0.92)
    ax.set_title("Painel C — Erro de previsão", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Erro/inovação")
    ax.set_xlim(25, len(preco) - 1)
    ax.set_ylim(-0.080, 0.080)
    legenda_ic_verde_erro(ax, loc="upper left")

    salvar_figura(fig, "fama_03_fair_game_inovacao")
    escrever_relatorio_fair_game(resultado, diagnosticos)
    return resultado, diagnosticos


def escrever_relatorio_fair_game(resultado, diagnosticos):
    linhas = [
        "# Diagnósticos - Fair Game com tendência e risco variável",
        "",
        "Modelo gerador:",
        "",
        r"$r_t=\mu_t+\varepsilon_t$, com $\mu_t=E[r_t\mid\mathcal{F}_{t-1}]$ e $E[\varepsilon_t\mid\mathcal{F}_{t-1}]=0$.",
        "",
        "A figura permite tendência no preço, retorno esperado variável e volatilidade variável.",
        "A propriedade de Fair Game é avaliada na inovação: depois de remover o componente",
        "esperado, o erro de previsão permanece centrado em zero e sem previsibilidade linear",
        "relevante.",
        "",
        "## Configuração",
        "",
        f"- Semente: `{resultado['seed']}`.",
        "- A trajetória esperada é gerada por `mu_t`, uma média condicional variável no tempo.",
        "- As bandas verdes do erro usam a volatilidade condicional `sigma_t`.",
        "",
        "## Testes",
        "",
        "| Diagnóstico | Valor | Leitura |",
        "|---|---:|---|",
        f"| Média da inovação | {diagnosticos['media_inovacao']:.5f} | estimativa amostral do erro médio |",
        f"| Teste t, média da inovação = 0 | {pvalor(diagnosticos['teste_media_zero_p'])} | não rejeita erro médio nulo |",
        f"| Ljung-Box da inovação, lag 20 | {pvalor(diagnosticos['ljung_box_inov_lag20_p'])} | previsibilidade linear da inovação |",
        f"| Correlação inovação vs. retorno esperado | {diagnosticos['corr_inov_mu']:.3f} (p={pvalor(diagnosticos['corr_inov_mu_p'])}) | inovação não explicada pelo componente esperado |",
        f"| Correlação inovação vs. volatilidade | {diagnosticos['corr_inov_sigma']:.3f} (p={pvalor(diagnosticos['corr_inov_sigma_p'])}) | média condicional não depende do risco |",
        f"| Ljung-Box da inovação ao quadrado, lag 20 | {pvalor(diagnosticos['ljung_box_inov2_lag20_p'])} | dependência da magnitude/risco permitida |",
        f"| ARCH-LM da inovação, lag 10 | {pvalor(diagnosticos['arch_lm_lag10_p'])} | heterocedasticidade condicional permitida |",
        f"| Correlação |inovação| vs. volatilidade | {diagnosticos['corr_abs_inov_sigma']:.3f} (p={pvalor(diagnosticos['corr_abs_inov_sigma_p'])}) | clusters de volatilidade |",
        "",
    ]
    (OUT_DIR / "fama_03_fair_game_testes.md").write_text("\n".join(linhas), encoding="utf-8")


def coeficiente_ar1(serie):
    serie = np.asarray(serie, dtype=float)
    centrada = serie - np.mean(serie)
    x = centrada[:-1]
    y = centrada[1:]
    denominador = np.dot(x, x)
    if denominador <= 0:
        return 0.0
    return float(np.dot(x, y) / denominador)


def diagnostico_impulso_acf(serie, lags_teste=20, lags_plot=40):
    serie = np.asarray(serie, dtype=float)
    valores_acf = acf(serie, nlags=lags_plot, fft=False)
    valores_acf_quadrado = acf(serie**2, nlags=lags_plot, fft=False)
    lb_serie = acorr_ljungbox(serie, lags=[lags_teste], return_df=True)
    lb_quadrado = acorr_ljungbox(serie**2, lags=[lags_teste], return_df=True)
    return {
        "phi_ar1": coeficiente_ar1(serie),
        "max_abs_acf_lag40": float(np.max(np.abs(valores_acf[1:]))),
        "max_abs_acf2_lag40": float(np.max(np.abs(valores_acf_quadrado[1:]))),
        "ljung_box_lag20_p": float(lb_serie["lb_pvalue"].iloc[-1]),
        "ljung_box_quadrado_lag20_p": float(lb_quadrado["lb_pvalue"].iloc[-1]),
    }


def desenhar_acf_manual(ax, serie, cor, titulo, lags=40, ylim=(-0.18, 0.62)):
    serie = np.asarray(serie, dtype=float)
    valores = acf(serie, nlags=lags, fft=False)[1:]
    x = np.arange(1, lags + 1)
    ic = 1.96 / np.sqrt(len(serie))

    ax.axhspan(-ic, ic, color=cor, alpha=0.12, linewidth=0, zorder=0)
    ax.vlines(x, 0, valores, color=cor, linewidth=1.1, alpha=0.55, zorder=2)
    ax.scatter(x, valores, color=cor, s=16, alpha=0.88, linewidth=0, zorder=3)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Defasagem")
    ax.set_ylabel("Autocorrelação")
    ax.set_xlim(0.5, lags + 0.5)
    ax.set_ylim(*ylim)


def desenhar_impulso(ax, serie, cor, titulo, rotulo_serie, h_max=24):
    phi = coeficiente_ar1(serie)
    h = np.arange(h_max + 1)
    impulso_serie = np.array([phi**hi for hi in h])
    impulso_preco = np.ones_like(h, dtype=float)

    ax.plot(
        h,
        impulso_preco,
        color=cor,
        linewidth=3.0,
        linestyle=(0, (8, 4)),
        alpha=0.96,
        label="impacto no preço",
    )
    ax.plot(
        h,
        impulso_serie,
        color=cor,
        linewidth=1.75,
        marker="o",
        markersize=3.2,
        alpha=0.88,
        label=rotulo_serie,
    )
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.55)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Horizonte")
    ax.set_ylabel("Resposta")
    ax.set_xlim(0, h_max)
    ax.set_ylim(-0.18, 1.16)
    ax.legend(loc="upper right", fontsize=7.7, framealpha=0.90)


def figura_impulso_autocorrelacao(rw, martingale, fair_game):
    dados = [
        {
            "nome": "Random Walk",
            "subtitulo": "retornos i.i.d.",
            "cor": AZUL,
            "serie_teste": rw["retornos"],
            "serie_plot": rw["retornos"],
            "rotulo_plot": r"retorno $r_t$",
            "rotulo_teste": r"retorno $r_t$",
        },
        {
            "nome": "Martingale",
            "subtitulo": "direção justa, risco agrupado",
            "cor": LARANJA,
            "serie_teste": martingale["retornos"],
            "serie_plot": martingale["retornos"],
            "rotulo_plot": r"retorno $r_t$",
            "rotulo_teste": r"retorno $r_t$",
        },
        {
            "nome": "Fair Game",
            "subtitulo": "tendência esperada + erro justo",
            "cor": VERDE,
            "serie_teste": fair_game["inovacao"],
            "serie_plot": fair_game["retornos"],
            "mu": fair_game["mu"],
            "rotulo_plot": r"retorno $r_t$",
            "rotulo_teste": r"erro $\varepsilon_t$",
        },
    ]

    diagnosticos = {
        item["nome"]: diagnostico_impulso_acf(item["serie_teste"]) for item in dados
    }

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(16.0, 9.4),
        gridspec_kw={"width_ratios": [1.25, 1.0, 1.0, 1.0]},
    )

    for linha, item in enumerate(dados):
        cor = item["cor"]
        serie_teste = item["serie_teste"]
        serie_plot = item["serie_plot"]
        tempo = np.arange(1, len(serie_plot) + 1)

        ax = axes[linha, 0]
        ax.plot(tempo, serie_plot, color=cor, linewidth=0.95, alpha=0.88, label=item["rotulo_plot"])
        if item["nome"] == "Fair Game":
            ax.plot(
                tempo,
                item["mu"],
                color=VERDE_ESCURO,
                linewidth=2.65,
                linestyle=(0, (8, 4)),
                alpha=0.96,
                label=r"$\mu_t$",
            )
        ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
        ax.set_title(f"{item['nome']}: {item['subtitulo']}", fontweight="bold")
        ax.set_xlabel("Tempo")
        ax.set_ylabel("Retorno/erro")
        ax.set_xlim(25, len(serie_plot))
        ax.legend(loc="upper left", fontsize=7.7, framealpha=0.90)

        ax = axes[linha, 1]
        desenhar_impulso(
            ax,
            serie_teste,
            cor,
            "Resposta ao choque",
            item["rotulo_teste"],
        )

        ax = axes[linha, 2]
        titulo_acf = "FAC: retorno" if item["nome"] != "Fair Game" else "FAC: erro"
        desenhar_acf_manual(ax, serie_teste, cor, titulo_acf)

        ax = axes[linha, 3]
        titulo_acf2 = "FAC: retorno²" if item["nome"] != "Fair Game" else "FAC: erro²"
        desenhar_acf_manual(ax, serie_teste**2, cor, titulo_acf2, ylim=(-0.18, 0.78))

    fig.suptitle(
        "Hierarquia de Fama: impulso, autocorrelação e testes visuais",
        fontsize=15,
        fontweight="bold",
    )
    salvar_figura(fig, "fama_04_impulso_autocorrelacao")
    escrever_relatorio_impulso_autocorrelacao(diagnosticos)
    return diagnosticos


def escrever_relatorio_impulso_autocorrelacao(diagnosticos):
    linhas = [
        "# Diagnósticos - Impulso e autocorrelação na hierarquia de Fama",
        "",
        "A figura usa as mesmas séries sintéticas dos três gráficos anteriores:",
        "",
        "- Random Walk: retornos da série com tigela e rompimento.",
        "- Martingale: retornos com volatilidade condicional variável.",
        "- Fair Game: inovação depois de remover o retorno esperado `mu_t`.",
        "",
        "A coluna de impulso mostra duas memórias: o impacto acumulado no preço",
        "e a resposta direcional do retorno/erro. As colunas de ACF mostram a",
        "previsibilidade linear da direção e da magnitude.",
        "",
        "## Testes",
        "",
        "| Definição | Série testada | AR(1) | Ljung-Box Q(20) | Ljung-Box Q(20) da série² | Maior ACF abs. | Maior ACF² abs. |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    series_testadas = {
        "Random Walk": "retornos",
        "Martingale": "retornos",
        "Fair Game": "inovação",
    }
    for nome, diag in diagnosticos.items():
        linhas.append(
            "| "
            + f"{nome} | {series_testadas[nome]} | "
            + f"{diag['phi_ar1']:.3f} | "
            + f"{pvalor(diag['ljung_box_lag20_p'])} | "
            + f"{pvalor(diag['ljung_box_quadrado_lag20_p'])} | "
            + f"{diag['max_abs_acf_lag40']:.3f} | "
            + f"{diag['max_abs_acf2_lag40']:.3f} |"
        )
    linhas.extend(
        [
            "",
            "Leitura esperada:",
            "",
            "- Random Walk: baixa autocorrelação nos retornos e nos retornos ao quadrado.",
            "- Martingale: baixa autocorrelação direcional, mas autocorrelação forte na magnitude.",
            "- Fair Game: depois de retirar `mu_t`, a inovação permanece sem memória direcional; a magnitude ainda pode ter clusters.",
            "",
        ]
    )
    (OUT_DIR / "fama_04_impulso_autocorrelacao_testes.md").write_text(
        "\n".join(linhas),
        encoding="utf-8",
    )


def diagnosticos_fac_hierarquia(rw, martingale, fair_game):
    series = {
        "Random Walk": {
            "direcao": rw["retornos"],
            "magnitude": rw["retornos"] ** 2,
            "serie_direcao": "retornos",
            "serie_magnitude": "retornos^2",
        },
        "Martingale": {
            "direcao": martingale["retornos"],
            "magnitude": martingale["retornos"] ** 2,
            "serie_direcao": "retornos",
            "serie_magnitude": "retornos^2",
        },
        "Fair Game": {
            "direcao": fair_game["retornos"],
            "magnitude": fair_game["inovacao"],
            "serie_direcao": "retorno antes de remover mu_t",
            "serie_magnitude": "inovação",
            "inovacao2": fair_game["inovacao"] ** 2,
        },
    }
    diagnosticos = {}
    for nome, item in series.items():
        lb_direcao = acorr_ljungbox(item["direcao"], lags=[20], return_df=True)
        lb_magnitude = acorr_ljungbox(item["magnitude"], lags=[20], return_df=True)
        registro = {
            "serie_direcao": item["serie_direcao"],
            "serie_magnitude": item["serie_magnitude"],
            "ljung_direcao_p": float(lb_direcao["lb_pvalue"].iloc[-1]),
            "ljung_magnitude_p": float(lb_magnitude["lb_pvalue"].iloc[-1]),
        }
        if nome == "Fair Game":
            lb_inovacao2 = acorr_ljungbox(item["inovacao2"], lags=[20], return_df=True)
            registro["ljung_inovacao2_p"] = float(lb_inovacao2["lb_pvalue"].iloc[-1])
        diagnosticos[nome] = registro
    return diagnosticos


def figura_fac_hierarquia(rw, martingale, fair_game):
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.0))
    lags = 40

    # Random Walk
    tempo_rw = np.arange(1, len(rw["retornos"]) + 1)
    ax = axes[0, 0]
    ax.plot(tempo_rw, rw["retornos"], color=AZUL, linewidth=0.90, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel A — Random Walk", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno")
    ax.set_xlim(0, len(rw["retornos"]))

    desenhar_acf_manual(
        axes[0, 1],
        rw["retornos"],
        AZUL,
        "Painel B — FAC dos retornos",
        lags=lags,
        ylim=(-0.16, 0.52),
    )
    desenhar_acf_manual(
        axes[0, 2],
        rw["retornos"] ** 2,
        AZUL,
        "Painel C — FAC dos retornos²",
        lags=lags,
        ylim=(-0.16, 0.52),
    )

    # Martingale
    tempo_m = np.arange(1, len(martingale["retornos"]) + 1)
    ax = axes[1, 0]
    ax.plot(tempo_m, martingale["retornos"], color=LARANJA, linewidth=0.95, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel D — Martingale", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno")
    ax.set_xlim(0, len(martingale["retornos"]))

    desenhar_acf_manual(
        axes[1, 1],
        martingale["retornos"],
        LARANJA,
        "Painel E — FAC dos retornos",
        lags=lags,
        ylim=(-0.16, 0.52),
    )
    desenhar_acf_manual(
        axes[1, 2],
        martingale["retornos"] ** 2,
        LARANJA,
        "Painel F — FAC dos retornos²",
        lags=lags,
        ylim=(-0.16, 0.62),
    )

    # Fair Game
    tempo_fg = np.arange(1, len(fair_game["retornos"]) + 1)
    ax = axes[2, 0]
    ax.plot(
        tempo_fg,
        fair_game["retornos"],
        color=CINZA,
        linewidth=0.92,
        alpha=0.52,
        label=r"retorno $r_t$",
    )
    ax.plot(
        tempo_fg,
        fair_game["mu"],
        color=VERDE_ESCURO,
        linewidth=2.45,
        linestyle=(0, (8, 4)),
        alpha=0.96,
        label=r"componente esperado $\mu_t$",
    )
    ax.plot(
        tempo_fg,
        fair_game["inovacao"],
        color=VERDE,
        linewidth=0.88,
        alpha=0.82,
        label=r"inovação $\varepsilon_t$",
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel G — Fair Game", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno/erro")
    ax.set_xlim(0, len(fair_game["retornos"]))
    ax.legend(loc="upper left", fontsize=7.7, framealpha=0.90)

    desenhar_acf_manual(
        axes[2, 1],
        fair_game["retornos"],
        CINZA,
        "Painel H — FAC do retorno com $\\mu_t$",
        lags=lags,
        ylim=(-0.28, 0.52),
    )
    desenhar_acf_manual(
        axes[2, 2],
        fair_game["inovacao"],
        VERDE,
        "Painel I — FAC da inovação $\\varepsilon_t$",
        lags=lags,
        ylim=(-0.16, 0.52),
    )

    salvar_figura(fig, "fama_04_fac_hierarquia")
    diagnosticos = diagnosticos_fac_hierarquia(rw, martingale, fair_game)
    escrever_relatorio_fac_hierarquia(diagnosticos)
    return diagnosticos


def escrever_relatorio_fac_hierarquia(diagnosticos):
    linhas = [
        "# Diagnósticos - FAC na hierarquia de Fama",
        "",
        "A figura replica a estrutura do painel antigo de FAC, agora usando as mesmas séries sintéticas",
        "dos gráficos anteriores da hierarquia.",
        "",
        "Para Random Walk e Martingale, a leitura visual fica nos retornos e nos retornos ao quadrado.",
        "Para Fair Game, o painel mostra primeiro o retorno com componente esperado `mu_t`; o teste",
        "da propriedade de jogo justo aparece na inovação `epsilon_t = r_t - mu_t`.",
        "",
        "## Ljung-Box Q(20)",
        "",
        "| Definição | Painel central | p-valor | Painel direito | p-valor |",
        "|---|---|---:|---|---:|",
    ]
    for nome, diag in diagnosticos.items():
        linhas.append(
            "| "
            + f"{nome} | {diag['serie_direcao']} | {pvalor(diag['ljung_direcao_p'])} | "
            + f"{diag['serie_magnitude']} | {pvalor(diag['ljung_magnitude_p'])} |"
        )
    linhas.extend(
        [
            "",
            "No Fair Game, o retorno bruto pode carregar estrutura previsível porque contém `mu_t`.",
            "A restrição relevante é que a inovação restante não apresente dependência linear.",
        ]
    )
    if "Fair Game" in diagnosticos:
        linhas.extend(
            [
                "",
                f"Ljung-Box Q(20) da inovação ao quadrado no Fair Game: {pvalor(diagnosticos['Fair Game']['ljung_inovacao2_p'])}.",
                "Isso preserva a possibilidade de clusters de volatilidade mesmo quando a direção do erro permanece justa.",
            ]
        )
    (OUT_DIR / "fama_04_fac_hierarquia_testes.md").write_text(
        "\n".join(linhas),
        encoding="utf-8",
    )


def main():
    rw = figura_random_walk_tigela()
    martingale, diag_martingale = figura_martingale_condicional()
    fair_game, diag_fair_game = figura_fair_game()
    diag_acf = figura_fac_hierarquia(rw, martingale, fair_game)
    diagnosticos = rw["diagnosticos"]
    print("Figura gerada em:", FIG_DIR / "fama_01_random_walk_tigela.png")
    print("Random Walk - diagnósticos principais:")
    print(f"  Ljung-Box retornos lag 20 p={pvalor(diagnosticos['ljung_box_ret_lag20_p'])}")
    print(f"  Ljung-Box retornos^2 lag 20 p={pvalor(diagnosticos['ljung_box_ret2_lag20_p'])}")
    print(f"  ARCH-LM lag 10 p={pvalor(diagnosticos['arch_lm_lag10_p'])}")
    print(f"  ADF log-preço p={pvalor(diagnosticos['adf_log_preco_p'])}")
    print(f"  ADF retornos p={pvalor(diagnosticos['adf_retornos_p'])}")
    print("Figura gerada em:", FIG_DIR / "fama_02_martingale_condicional.png")
    print("Martingale - diagnósticos principais:")
    print(f"  Média dos retornos {diag_martingale['media_retornos']:.5f}")
    print(f"  Ljung-Box retornos lag 20 p={pvalor(diag_martingale['ljung_box_ret_lag20_p'])}")
    print(f"  Ljung-Box retornos^2 lag 20 p={pvalor(diag_martingale['ljung_box_ret2_lag20_p'])}")
    print(f"  ARCH-LM lag 10 p={pvalor(diag_martingale['arch_lm_lag10_p'])}")
    print("Figura gerada em:", FIG_DIR / "fama_03_fair_game_inovacao.png")
    print("Fair Game - diagnósticos principais:")
    print(f"  Média da inovação {diag_fair_game['media_inovacao']:.5f}")
    print(f"  Teste t média zero p={pvalor(diag_fair_game['teste_media_zero_p'])}")
    print(f"  Ljung-Box inovação lag 20 p={pvalor(diag_fair_game['ljung_box_inov_lag20_p'])}")
    print(f"  Corr inovação vs retorno esperado p={pvalor(diag_fair_game['corr_inov_mu_p'])}")
    print(f"  Corr inovação vs volatilidade p={pvalor(diag_fair_game['corr_inov_sigma_p'])}")
    print(f"  ARCH-LM inovação lag 10 p={pvalor(diag_fair_game['arch_lm_lag10_p'])}")
    print("Figura gerada em:", FIG_DIR / "fama_04_fac_hierarquia.png")
    print("FAC - Ljung-Box Q(20):")
    for nome, diag in diag_acf.items():
        print(
            f"  {nome}: painel central p={pvalor(diag['ljung_direcao_p'])}; "
            f"painel direito p={pvalor(diag['ljung_magnitude_p'])}"
        )


if __name__ == "__main__":
    main()
