# -*- coding: utf-8 -*-
"""Figuras da parte 2 (direção, resíduos e regime). Descritivas; nada é estimado.
F1 direção: a virada de perto e o acerto contra a média. F2 resíduos: QQ com mapa de calor das horas de cascata. F3 cadeia em círculos.
F4 os três estados em velas. Uso: python fig_direcao_residuos_regime.py [f1 f2 f3 f4] (sem argumento: todas)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle, FancyArrowPatch, Rectangle
from matplotlib import colors as mcolors
from matplotlib.ticker import FuncFormatter
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum")); from estilo_tese import aplicar, PALETA
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum")); from caminhos import COMUM, DADOS_BTC, DADOS, RES_EXPERIMENTOS, RES_MODELO, SAIDAS_JSON, saida
virg = lambda v, nd=1: f"{v:.{nd}f}".replace(".", ",").replace("-", "−")
VERDE, VERM, TINTA = "#2E7D32", "#C62828", PALETA["tinta"]
OUTJ = SAIDAS_JSON/"figuras_parte2.json"; RES = json.load(open(OUTJ)) if OUTJ.exists() else {}

def f1():
    J = json.load(open(RES_MODELO/"direcao_catalogo.json"))["catalogo_357"]; T = J["traj"]; ntr = J["n_train"]
    y = np.array(T["y"]); B = {k: np.array(T[k]) for k in ("kalman", "tstudent", "suavizador")}; n = len(y)
    # x sem arredondar (o JSON guarda 3 casas; uma cascata do treino vira 0,000): recalculado como em direcao_catalogo.py
    sys.path.insert(0, str(COMUM)); from _comum import load_real
    df = load_real(); ev = pd.read_csv(DADOS/"entradas_funding/catalogo/metadados/eventos_squeezes.csv", parse_dates=["evento"]).sort_values("evento").reset_index(drop=True)
    ev["fz24"] = [df["fz24"].get(t, np.nan) for t in ev.evento]; ev = ev.dropna(subset=["fz24"]).reset_index(drop=True); x = ev.fz24.values
    if len(x) != n or np.abs(np.round(x, 3) - np.array(T["x"])).max() > 1e-9: raise SystemExit("F1: x recalculado não bate com o JSON — PARAR")
    maj = -1.0 if (y[:ntr] == -1).mean() > 0.5 else 1.0
    hit = {"média (sempre comprados)": y == maj, **{k: np.sign(B[k]*x) == y for k in B}}
    k_ = {nome: (int(h[:ntr].sum()), int(h[ntr:].sum())) for nome, h in hit.items()}
    esp = {"kalman": (J["acc_train"]["kalman"]["k"], J["acc_test"]["kalman"]["k"]), "tstudent": (J["acc_train"]["tstudent"]["k"], J["acc_test"]["tstudent"]["k"]),
           "suavizador": (J["acc_train"]["suavizador"]["k"], J["acc_test"]["suavizador"]["k"])}
    print("F1 ÂNCORA (treino, teste):", k_, "| JSON:", esp)
    if any(k_[k] != esp[k] for k in esp) or k_["média (sempre comprados)"] != (187, 24): raise SystemExit("F1: ÂNCORA NÃO BATE — PARAR")
    aplicar(); fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.75, 1]}, layout="constrained")
    a = ax[0]; i0 = ntr - 40; e = np.arange(i0, n); xe = e - ntr + 0.5
    a.axvspan(0, n - ntr, color=PALETA["squeeze_viz"], alpha=0.13, lw=0); a.axhline(0, color="#777", lw=0.8); a.axvline(0, color=VERM, ls="--", lw=1.2)
    a.plot(xe, B["suavizador"][e], color=PALETA["retorno"], lw=2.0, ls="--"); a.plot(xe, B["kalman"][e], color=PALETA["kalman_normal"], lw=1.6)
    h = hit["kalman"][e]
    a.scatter(xe[h], B["kalman"][e][h], s=26, color=VERDE, zorder=4, lw=0); a.scatter(xe[~h], B["kalman"][e][~h], s=30, marker="v", color=VERM, zorder=4, lw=0)
    a.set_xlim(xe.min() - 1, xe.max() + 1); a.set_xlabel("Cascatas antes (−) e depois (+) do início do teste (04/07/2025)"); a.set_ylabel("Coeficiente β")
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: virg(v, 1))); a.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: virg(v, 0)))
    a.set_title("(a) As últimas 40 cascatas do treino e as 39 do teste", loc="left")
    H = [Line2D([], [], color=PALETA["kalman_normal"], lw=1.6), Line2D([], [], color=PALETA["retorno"], lw=2.0, ls="--"), Line2D([], [], color=VERDE, marker="o", ls="none", ms=5),
         Line2D([], [], color=VERM, marker="v", ls="none", ms=5), Patch(color=PALETA["squeeze_viz"], alpha=0.3)]
    a.legend(H, ["Filtro (só o passado)", "Suavizador (usa o futuro)", "Acerto do filtro", "Erro do filtro", "Teste"], loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, frameon=False, fontsize=9)
    a = ax[1]; nomes = ["média (sempre comprados)", "kalman", "tstudent", "suavizador"]; rot = ["Média", "Filtro\ngaussiano", "Filtro\nt-Student", "Suavizador"]
    xx = np.arange(4); w = 0.38
    for j, (sp, nn, hatch, cor) in enumerate((("treino", ntr, "", "#c4c7cc"), ("teste", n - ntr, "///", PALETA["retorno"]))):
        v = [100*k_[nm][j]/nn for nm in nomes]
        bars = a.bar(xx + (j - 0.5)*w, v, w, color=cor, edgecolor="white" if not hatch else TINTA, hatch=hatch, lw=0.6, label=f"{sp.capitalize()} ({nn} cascatas)")
        for b_, vv, nm in zip(bars, v, nomes): a.text(b_.get_x() + b_.get_width()/2, vv + 1, f"{vv:.0f}", ha="center", va="bottom", fontsize=8.5)
    a.axhline(50, color=TINTA, ls="--", lw=1.1, label="Acaso (50 %)")
    a.set_xticks(xx); a.set_xticklabels(rot, fontsize=9); a.set_ylim(0, 85); a.set_ylabel("Acerto do lado (%)"); a.set_title("(b) Acerto contra a média", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, frameon=False, fontsize=9)
    out = saida("direcao"); fig.savefig(out/"direcao_virada_media.pdf", bbox_inches="tight"); fig.savefig(out/"direcao_virada_media.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F1"] = dict(acertos_treino_teste=k_, n=[ntr, n - ntr], lado_mais_comum_treino="comprados" if maj == -1 else "vendidos",
                     frac_comprados=[float((y[:ntr] == -1).mean()), float((y[ntr:] == -1).mean())])

def f2():
    sys.path.insert(0, str(COMUM))
    from _comum import load_real, fit_rw_hyper
    from scipy.stats import t as student, norm, probplot
    from statsmodels.stats.diagnostic import acorr_ljungbox
    df = load_real(); m = np.isfinite(df["ret"].values) & np.isfinite(df["fz24"].values)
    y = df["ret"].values[m]; x = df["fz24"].values[m]; tr = df["tr"].values[m]; dts = pd.DatetimeIndex(df.index[m])
    se, sn, _ = fit_rw_hyper(y[tr], x[tr])
    b = 0.0; P = sn**2; z = np.empty(len(y))                       # mesmo kalman_rw_z do script original
    for t in range(len(y)):
        bp = b; Pp = P + sn**2; F = x[t]**2*Pp + se**2; e_ = y[t] - bp*x[t]; z[t] = e_/np.sqrt(F); K = Pp*x[t]/F; b = bp + K*e_; P = Pp*(1 - K*x[t])
    fin = np.isfinite(z); z, tr, dts = z[fin], tr[fin], dts[fin]
    Q = float(acorr_ljungbox(z[tr]**2, lags=[10], return_df=True)["lb_stat"].iloc[0]); print("F2 ÂNCORA: n", len(z), "Q", round(Q, 1))
    if len(z) != 17331 or abs(Q - 1473.6) > 0.1: raise SystemExit("F2: ÂNCORA NÃO BATE — PARAR")
    nu, _, sc = student.fit(z[tr], floc=0.0)
    C = pd.read_csv(RES_EXPERIMENTOS/"catalogo_cascatas.csv", parse_dates=["inicio", "fim"])
    horas = set()
    for r in C.itertuples(): horas.update(pd.date_range(r.inicio.floor("h"), (r.fim - pd.Timedelta(minutes=5)).floor("h"), freq="h"))
    cas = np.array([d in horas for d in dts]); base = cas.mean()
    ordem = np.argsort(z); faixa = np.empty(len(z), int); faixa[ordem] = (np.arange(len(z))*50)//len(z)
    frac = np.array([cas[faixa == k].mean() for k in range(50)])
    aplicar(); fig = plt.figure(figsize=(12.4, 6.2)); G = fig.add_gridspec(2, 2, height_ratios=[1, 0.07], hspace=0.42, wspace=0.18)
    dec = (np.argsort(np.argsort(z))*10)//len(z)                                   # decil de cada hora (0 = 10 % menores resíduos)
    dist = np.array([cas[dec == k].sum() for k in range(10)])/cas.sum()*100         # % de todas as horas de cascata em cada decil (soma 100)
    cmap = plt.get_cmap("Reds"); nrm = mcolors.Normalize(vmin=0, vmax=50); corf = [cmap(0.08 + 0.92*nrm(v)) for v in dist]
    for j, (dist_, sp, tit, xl) in enumerate((("norm", (), "(a) Contra a Normal", "Quantis teóricos da Normal"), ("t", (nu,), f"(b) Contra a t-Student (ν ≈ {virg(nu, 1)})", "Quantis teóricos da t-Student"))):
        a = fig.add_subplot(G[0, j]); (th, da), _ = probplot(z if dist_ == "norm" else z/sc, dist=dist_, sparams=sp)
        fa = np.sort(dec[np.argsort(z)])                                             # probplot ordena: a i-ésima é a i-ésima menor
        a.scatter(th, da, s=7, c=[corf[k] for k in fa], lw=0, zorder=2)
        lim = [min(th.min(), da.min()), max(th.max(), da.max())]; a.plot(lim, lim, "--", color=TINTA, lw=1.0, zorder=1)
        a.set_title(tit, loc="left"); a.set_ylabel("Quantis do resíduo" if j == 0 else ""); a.set_xlabel(xl)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",").replace("-", "−")))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",").replace("-", "−")))
        s_ = fig.add_subplot(G[1, j]); s_.bar(np.arange(10), np.ones(10), width=1.0, color=corf, edgecolor="white", lw=1.0); s_.set_xlim(-0.5, 9.5); s_.set_ylim(0, 1)
        for k in range(10): s_.text(k, 0.5, f"{virg(dist[k], 0)} %", ha="center", va="center", fontsize=9, fontweight="bold", color="white" if nrm(dist[k]) > 0.45 else TINTA)
        s_.set_yticks([]); s_.set_xticks(range(10)); s_.set_xticklabels([f"{10*k}–{10*k+10}" for k in range(10)], fontsize=7.8); s_.grid(False)
        for sp_ in ("top", "right", "left"): s_.spines[sp_].set_visible(False)
        s_.set_xlabel("Decis do resíduo, do menor ao maior (%)", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=mcolors.LinearSegmentedColormap.from_list("c", [cmap(0.08), cmap(1.0)]), norm=mcolors.Normalize(0, 50))
    cb = fig.colorbar(sm, ax=fig.axes, orientation="horizontal", fraction=0.035, pad=0.13, aspect=45)
    cb.set_label("Das horas de cascata, quantas caem em cada decil do resíduo (se estivessem espalhadas: 10 % em cada)", fontsize=9); cb.outline.set_visible(False)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: virg(v, 0) + " %"))
    out = saida("residuos"); out.mkdir(exist_ok=True); fig.savefig(out/"qq_mapa_calor.pdf", bbox_inches="tight"); fig.savefig(out/"qq_mapa_calor.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F2"] = dict(pct_por_decil=dist.round(2).tolist(), pct_miolo_80=float(dist[1:9].sum()), n_horas=int(len(z)), ljung_box=Q, nu=float(nu), horas_cascata=int(cas.sum()), frac_media=float(base), frac_por_faixa=frac.round(4).tolist(),
                     frac_2pct_inferior=float(frac[0]), frac_2pct_superior=float(frac[-1]), frac_miolo_40_60=float(cas[(faixa >= 20) & (faixa < 30)].mean()))
    print("F2: horas de cascata", int(cas.sum()), "média", round(100*base, 2), "% | pontas", round(100*frac[0], 1), round(100*frac[-1], 1), "| miolo", round(100*RES["F2"]["frac_miolo_40_60"], 2))

def f3():
    H = json.load(open(RES_MODELO/"hmm3_volatil.json")); print("F3: chaves", list(H.keys())[:12])
    frac = [0.553, 0.371, 0.075]                                      # distribuição estacionária da cadeia de três estados
    aplicar(); fig, a = plt.subplots(figsize=(10.4, 3.9)); a.set_xlim(0, 10); a.set_ylim(0, 4); a.set_aspect("equal"); a.axis("off")
    cx = [1.7, 5.0, 8.3]; cy = 1.9; r = [1.25*np.sqrt(f/frac[0]) for f in frac]; r[2] = max(r[2], 0.78)
    cores = ["#8ab8d8", "#f0b887", "#c9574c"]; nomes = ["Calmo", "Intenso", "Volátil"]
    for c, rr, cor, nm, j in zip(cx, r, cores, nomes, range(3)):
        a.add_patch(Circle((c, cy), rr, fc=cor, ec="#444", lw=1.3, hatch=["", "", "////"][j]))
        a.text(c, cy, nm, ha="center", va="center", fontsize=13 if j < 2 else 11.5, fontweight="bold", color="#111" if j < 2 else "white",
               bbox=dict(fc=cor, ec="none", pad=0.6) if j == 2 else None)
        a.add_patch(FancyArrowPatch((c - 0.35, cy + rr - 0.02), (c + 0.35, cy + rr - 0.02), connectionstyle="arc3,rad=-1.6", arrowstyle="-|>", mutation_scale=13, color="#333", lw=1.3))
    for i in (0, 1):
        x0, x1 = cx[i] + r[i], cx[i + 1] - r[i + 1]
        a.add_patch(FancyArrowPatch((x0 + 0.08, cy + 0.18), (x1 - 0.08, cy + 0.18), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.4))
        a.add_patch(FancyArrowPatch((x1 - 0.08, cy - 0.18), (x0 + 0.08, cy - 0.18), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.4))
    out = saida("hmm"); fig.savefig(out/"H1_circulos.pdf", bbox_inches="tight"); fig.savefig(out/"H1_circulos.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F3"] = dict(fracao_tempo=frac, area_proporcional=True, nota="raio do volátil com mínimo de 0,78 para o nome caber dentro (área não proporcional só nele)")

def f4():
    E = json.load(open(RES_MODELO/"H0_estados_simples.json"))["janelas"]
    d = pd.read_csv(DADOS_BTC/"dataset_tese_btc_5m_TRAIN.csv", usecols=["date", "open", "high", "low", "close", "sum_open_interest_value"], parse_dates=["date"]).drop_duplicates("date").set_index("date")
    oid = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close
    aplicar(); fig, ax = plt.subplots(2, 3, figsize=(12.6, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.10, "wspace": 0.16})
    cores = {"Calmo": "#8ab8d8", "Intenso": "#f0b887", "Volátil": "#c9574c"}; lims = []
    for j, (nome, e) in enumerate(E.items()):
        w = d.loc[pd.Timestamp(e["inicio"]): pd.Timestamp(e["fim"])]; p0 = float(d.close.loc[:pd.Timestamp(e["inicio"])].iloc[-2]); k = np.arange(len(w))
        a = ax[0, j]
        for kk, (o, h_, l_, c_) in enumerate(zip(*(100*(w[c]/p0 - 1) for c in ("open", "high", "low", "close")))):
            cor = VERDE if c_ >= o else VERM; a.vlines(kk, l_, h_, color=cor, lw=1.0)
            a.add_patch(Rectangle((kk - 0.32, min(o, c_)), 0.64, max(abs(c_ - o), 0.004), fc="white" if c_ >= o else cor, ec=cor, lw=1.1))
        a.axhline(0, color="#999", lw=0.7); a.set_title(f"{nome}: {pd.Timestamp(e['inicio']):%d/%m/%Y, %Hh%M}", loc="left", fontsize=10.5, pad=8)
        lims.append((100*(w.low/p0 - 1)).min()); lims.append((100*(w.high/p0 - 1)).max())
        b = ax[1, j]; o0 = float(oid.loc[:pd.Timestamp(e["inicio"])].iloc[-2]); ct = 100*(oid.loc[w.index]/o0 - 1)
        b.axhline(0, color="#999", lw=0.7); b.plot(k, ct.values, color=TINTA, lw=1.6, marker="s", ms=3)
        b.set_xticks([0, 6, 11]); b.set_xticklabels(["0", "30", "55"]); b.set_xlabel("Minutos desde o início")
    lo, hi = min(lims) - 0.1, max(lims) + 0.1
    for a in ax[0]: a.set_ylim(lo, hi); a.set_xlim(-0.8, 11.8); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: virg(v, 1)))
    blo = min(a.get_ylim()[0] for a in ax[1]); bhi = max(a.get_ylim()[1] for a in ax[1])
    for b in ax[1]: b.set_ylim(blo, bhi); b.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: virg(v, 1)))
    ax[0, 0].set_ylabel("Preço (%)"); ax[1, 0].set_ylabel("Contratos em\naberto (%)")
    H = [Rectangle((0, 0), 1, 1, fc="white", ec=VERDE), Rectangle((0, 0), 1, 1, fc=VERM, ec=VERM), Line2D([], [], color=TINTA, marker="s", ms=4)]
    fig.legend(H, ["Vela de alta", "Vela de baixa", "Contratos em aberto (deflacionados), desde o início"], loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=3, frameon=False, fontsize=9.2)
    out = saida("hmm"); fig.savefig(out/"H0_estados_velas.pdf", bbox_inches="tight"); fig.savefig(out/"H0_estados_velas.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F4"] = dict(janelas=E)

if __name__ == "__main__":
    qual = sys.argv[1:] or ["f1", "f2", "f3", "f4"]
    for q in qual: globals()[q]()
    OUTJ.parent.mkdir(parents=True, exist_ok=True)
    json.dump(RES, open(OUTJ, "w"), indent=1, ensure_ascii=False); print("ok", qual)
