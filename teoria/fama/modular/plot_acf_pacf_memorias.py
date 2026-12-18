import numpy as np
from statsmodels.tsa.stattools import acf, pacf

from config import FIG_BASE, LARANJA, OUT_DIR, ROXO, VERDE
import matplotlib.pyplot as plt


FIG_DIR = FIG_BASE / "memoria"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def simular_ar1(choques, phi):
    y = np.zeros_like(choques, dtype=float)
    for t in range(1, len(choques)):
        y[t] = phi * y[t - 1] + choques[t]
    return y


def simular_ma1(choques, theta):
    y = np.zeros_like(choques, dtype=float)
    y[0] = choques[0]
    for t in range(1, len(choques)):
        y[t] = choques[t] + theta * choques[t - 1]
    return y


def acf_pacf_amostrais(serie, lags):
    serie = np.asarray(serie, dtype=float)
    serie = (serie - np.mean(serie)) / np.std(serie)
    return (
        acf(serie, nlags=lags, fft=False)[1:],
        pacf(serie, nlags=lags, method="ywmle")[1:],
    )


def desenhar_correlograma(ax, valores, cor, titulo, intervalo, lags=12):
    x = np.arange(1, lags + 1)
    ax.axhspan(-intervalo, intervalo, color=cor, alpha=0.12, linewidth=0, zorder=0)
    ax.vlines(x, 0, valores, color=cor, linewidth=1.1, alpha=0.55, zorder=2)
    ax.scatter(x, valores, color=cor, s=16, alpha=0.88, linewidth=0, zorder=3)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Defasagem")
    ax.set_ylabel("Autocorrelação")
    ax.set_xlim(0.5, lags + 0.5)
    ax.set_ylim(-0.38, 1.02)
    ax.set_xticks([1, 4, 8, 12])


def salvar_figura(fig):
    for ext, dpi in (("pdf", 300), ("png", 180)):
        fig.savefig(FIG_DIR / f"fama_acf_pacf_memorias.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def escrever_relatorio(phi, theta, diagnosticos):
    linhas = [
        "# Diagnosticos - ACF/PACF de AR(1), MA(1) e raiz unitaria",
        "",
        f"- AR(1): phi = {phi:.2f}. ACF decai; PACF corta apos lag 1.",
        f"- MA(1): theta = {theta:.2f}. ACF corta apos lag 1; PACF decai.",
        "- Raiz unitaria: ACF/PACF amostrais no nivel, usadas como alerta de nao estacionariedade.",
        "- Faixa de confianca: +/- 1.96/sqrt(n), com n = 700.",
        "",
        "| Processo | ACF(1) | PACF(1) | Leitura |",
        "|---|---:|---:|---|",
    ]
    for nome, diag in diagnosticos.items():
        linhas.append(f"| {nome} | {diag['acf1']:.3f} | {diag['pacf1']:.3f} | {diag['leitura']} |")
    (OUT_DIR / "fama_acf_pacf_memorias_testes.md").write_text("\n".join(linhas), encoding="utf-8")


def gerar_plot_acf_pacf_memorias():
    lags = 12
    phi = 0.72
    theta = 0.90
    n = 700
    burn = 300
    intervalo = 1.96 / np.sqrt(n)

    rng = np.random.default_rng(20260601)
    ar1 = simular_ar1(rng.normal(0.0, 1.0, size=n + burn), phi)[burn:]
    ma1 = simular_ma1(rng.normal(0.0, 1.0, size=n + burn), theta)[burn:]
    raiz_unitaria = np.cumsum(rng.normal(0.0, 1.0, size=n))

    ar_acf, ar_pacf = acf_pacf_amostrais(ar1, lags=lags)
    ma_acf, ma_pacf = acf_pacf_amostrais(ma1, lags=lags)
    ru_acf, ru_pacf = acf_pacf_amostrais(raiz_unitaria, lags=lags)

    fig, axes = plt.subplots(3, 2, figsize=(11.8, 7.8), sharex=True, sharey=True)

    linhas = [
        ("AR(1)", ar_acf, ar_pacf, VERDE, "Painel A — FAC do AR(1)", "Painel B — FACP do AR(1)"),
        ("MA(1)", ma_acf, ma_pacf, LARANJA, "Painel C — FAC do MA(1)", "Painel D — FACP do MA(1)"),
        ("Raiz unitária", ru_acf, ru_pacf, ROXO, "Painel E — FAC da raiz unitária", "Painel F — FACP da raiz unitária"),
    ]
    for i, (nome, acf_vals, pacf_vals, cor, titulo_acf, titulo_pacf) in enumerate(linhas):
        desenhar_correlograma(axes[i, 0], acf_vals, cor, titulo_acf, intervalo, lags)
        desenhar_correlograma(axes[i, 1], pacf_vals, cor, titulo_pacf, intervalo, lags)

    fig.subplots_adjust(top=0.94, bottom=0.08, hspace=0.36, wspace=0.14)

    diagnosticos = {
        "AR(1)": {"acf1": float(ar_acf[0]), "pacf1": float(ar_pacf[0]), "leitura": "ACF decai; PACF corta"},
        "MA(1)": {"acf1": float(ma_acf[0]), "pacf1": float(ma_pacf[0]), "leitura": "ACF corta; PACF decai"},
        "Raiz unitaria": {
            "acf1": float(ru_acf[0]),
            "pacf1": float(ru_pacf[0]),
            "leitura": "persistencia no nivel; diferenciar antes",
        },
    }
    salvar_figura(fig)
    escrever_relatorio(phi, theta, diagnosticos)
    return diagnosticos


if __name__ == "__main__":
    gerar_plot_acf_pacf_memorias()
