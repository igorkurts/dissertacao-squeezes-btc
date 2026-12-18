# -*- coding: utf-8 -*-
"""Sazonalidade e memória (cap. 4, fig:sazonalidade): (a) padrão intradiário e (b) semanal de volume, intensidade e ocorrência;
(c) autocorrelação e (d) autocorrelação sem o padrão de hora e dia.
Âncora: FAC (lag 1, 24, 168), picos de hora e amplitude iguais a `experimentos/resultados/sazonalidade_v4.json`; se não baterem, o script para.
Saída: `saidas/memoria/sazonalidade_volume.{pdf,png,json}`."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import sys; sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import RAIZ, RES_EXPERIMENTOS, saida  # noqa: E402
MF = RAIZ; OUT = saida("memoria")
COR_VOL, COR_INT, COR_OCOR, COR_RES = "#1F77B4", "#F28E2B", "#7f7f7f", "#2f2f2f"
COR_5M, COR_SIG, COR_T0 = "#9aa0a6", "#1F77B4", "#2f2f2f"
GRID, SPINE = "#d9d9d9", "#b8b8b8"; DIAS = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]; NL = 168
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "xtick.labelsize": 8.8,
                     "ytick.labelsize": 8.8, "mathtext.fontset": "dejavuserif", "figure.dpi": 150, "savefig.dpi": 240, "savefig.facecolor": "white",
                     "axes.facecolor": "white", "grid.color": GRID, "grid.linewidth": 0.62, "grid.alpha": 0.68})
def econ(ax, xgrid=True):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_color(SPINE); ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(length=0); ax.grid(True, axis="y", color=GRID, lw=0.62, alpha=0.68)
    if xgrid: ax.grid(True, axis="x", color=GRID, lw=0.5, alpha=0.40)
    else: ax.grid(False, axis="x")
def salva(fig, nome): fig.savefig(OUT/f"{nome}.pdf", bbox_inches="tight"); fig.savefig(OUT/f"{nome}.png", bbox_inches="tight", dpi=180); plt.close(fig)

def carrega(suf):
    d = pd.concat([pd.read_csv(MF/f"dados/btc/dataset_tese_btc{suf}_{s}.csv", parse_dates=["date"]) for s in ("TRAIN", "TEST")]).sort_values("date").drop_duplicates("date").set_index("date")
    oi = d["sum_open_interest_value"].where(d["sum_open_interest_value"] > 0)/d["close"]; d["oi_defl"] = oi
    q = np.clip(-np.log(oi).diff(), 0, None); x = q*d["volume"]
    d["D"] = (x > 0).astype(float).where(x.notna()); d["iota"] = np.log(x.where(x > 0)); d["logV"] = np.log(d["volume"])
    return d

# ======================================================================= 1) sazonalidade
d = carrega("")
d = d[d["D"].notna()].copy(); h, w = d.index.hour, d.index.dayofweek
def norm_med(s):  med = s.median(); iqr = s.quantile(.75) - s.quantile(.25); return (s - med)/iqr
d["V_z"] = norm_med(d["logV"]); d["I_z"] = norm_med(d["iota"])                 # intensidade só nas horas com queda (NaN nas outras)
rate = d["D"].mean()
def perfil(chave):
    g = d.groupby(chave)
    return pd.DataFrame({"vol": g["V_z"].median(), "int": g["I_z"].median(), "ocor_pp": 100*(g["D"].mean() - rate),
                         "ocor": (g["D"].mean() - rate)/d["D"].std()})   # ocorrência: desvio da proporção média, em desvios-padrão de D
ph, pw = perfil(h), perfil(w)
def sem_cal(s, how="median"): return s - s.groupby([s.index.dayofweek, s.index.hour]).transform(how)
lm = d["iota"].notna(); b = np.polyfit(d.loc[lm, "logV"], d.loc[lm, "iota"], 1); d["resid"] = (d["iota"] - (b[0]*d["logV"] + b[1]))
def fac(s):
    out = []
    for k in range(1, NL + 1):
        a_, c_ = s, s.shift(k); m = a_.notna() & c_.notna(); out.append(float(np.corrcoef(a_[m], c_[m])[0, 1]))
    return np.array(out)
F = {"bruta": {"volume": fac(d["logV"]), "ocorrência": fac(d["D"]), "intensidade": fac(d["iota"])},
     "sem_cal": {"volume": fac(sem_cal(d["logV"])), "ocorrência": fac(sem_cal(d["D"], "mean")), "intensidade": fac(sem_cal(d["iota"]))}}
F_resid = fac(sem_cal(d["resid"]))                                     # intensidade descontado o volume: não desenhada, vai para o texto
fig, ax = plt.subplots(2, 2, figsize=(12.6, 7.4), layout="constrained")
# A intradiário e B semanal: volume, intensidade e ocorrência, no mesmo eixo normalizado
for a, pf, xl in ((ax[0, 0], ph, "Hora (UTC)"), (ax[0, 1], pw, None)):
    a.plot(pf.index, pf["vol"], color=COR_VOL, lw=2.0); a.plot(pf.index, pf["int"], color=COR_INT, lw=2.0, ls="--"); a.plot(pf.index, pf["ocor"], color=COR_OCOR, lw=1.9, ls=":")
    a.axhline(0, color="#555555", lw=0.8, ls=(0, (3, 3)), alpha=0.65); a.set_ylabel("Desvio normalizado"); econ(a)
ax[0, 0].set_xlim(0, 23); ax[0, 0].set_xticks([0, 4, 8, 12, 16, 20, 23]); ax[0, 0].set_xlabel("Hora (UTC)")
ax[0, 0].set_title("(a) Padrão intradiário", loc="left", color="#2f2f2f", pad=10)
ax[0, 1].axvspan(4.5, 6.5, color="#000000", alpha=0.045, lw=0); ax[0, 1].set_xlim(0, 6); ax[0, 1].set_xticks(range(7)); ax[0, 1].set_xticklabels(DIAS)
ax[0, 1].set_title("(b) Padrão semanal", loc="left", color="#2f2f2f", pad=10)
# C e D
estilo = {"volume": (COR_VOL, "-", 1.6), "ocorrência": (COR_OCOR, ":", 1.9), "intensidade": (COR_INT, "--", 1.6)}
for a, chave, tit in ((ax[1, 0], "bruta", "(c) Autocorrelação"), (ax[1, 1], "sem_cal", "(d) Autocorrelação sem o padrão de hora e dia")):
    for nome, v in F[chave].items():
        cor, ls, lw = estilo[nome]; a.plot(range(1, NL + 1), v, color=cor, ls=ls, lw=lw, zorder=3)
    a.set_xlim(1, NL); a.set_ylim(-0.1, 0.8); a.set_xticks([1, 24, 48, 72, 96, 120, 144, 168]); econ(a, xgrid=False)
    for k, lag in enumerate(range(24, NL + 1, 24), start=1):
        a.axvline(lag, color=SPINE, lw=0.8, ls=(0, (2, 3)), alpha=0.9, zorder=1); a.text(lag + 1.5, 0.76, f"{k}d", ha="left", va="top", color="#888888", fontsize=7)
    a.axhline(0, color=SPINE, lw=0.8, ls=(0, (2, 3)), alpha=0.8, zorder=1); a.set_xlabel("Defasagem (horas)"); a.set_title(tit, loc="left", color="#2f2f2f", pad=10)
ax[1, 0].set_ylabel("Autocorrelação")
from matplotlib.lines import Line2D
H = [Line2D([], [], color=c, ls=l, lw=w) for c, l, w in estilo.values()]
fig.legend(H, ["log do volume", r"ocorrência $D_t$", r"intensidade $\iota_t$ (horas com queda)"],
           loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
for a in ax.flat: a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}".replace(".", ",").replace("-", "−")))   # vírgula decimal (guia da tese)
salva(fig, "sazonalidade_volume")
res = dict(fac_intensidade_descontado_volume_sem_cal=dict(lag1=float(F_resid[0]), lag24=float(F_resid[23])), pico_hora=dict(volume=int(ph["vol"].idxmax()), intensidade=int(ph["int"].idxmax()), ocorrencia=int(ph["ocor_pp"].idxmax())),
           amplitude_ocorrencia_pp=float(ph["ocor_pp"].max() - ph["ocor_pp"].min()), fim_de_semana=dict(vol=float(pw.loc[[5, 6], "vol"].mean()), int=float(pw.loc[[5, 6], "int"].mean()), ocor_pp=float(pw.loc[[5, 6], "ocor_pp"].mean())),
           fac={c: {n: dict(lag1=float(v[0]), lag24=float(v[23]), lag168=float(v[167])) for n, v in F[c].items()} for c in F}, regressao_iota_logV=dict(inclinacao=float(b[0]), intercepto=float(b[1])))


ref = json.load(open(RES_EXPERIMENTOS/"sazonalidade_v4.json"))
dif = max(abs(res["fac"][c][n][k] - ref["fac"][c][n][k]) for c in res["fac"] for n in res["fac"][c] for k in ("lag1", "lag24", "lag168"))
ok = dif < 1e-10 and res["pico_hora"] == ref["pico_hora"] and abs(res["amplitude_ocorrencia_pp"] - ref["amplitude_ocorrencia_pp"]) < 1e-10
print("ÂNCORA contra sazonalidade_v4.json: maior diferença da FAC", dif, "| picos", res["pico_hora"], "| ok", ok)
if not ok: raise SystemExit("ÂNCORA NÃO BATE — PARAR")
json.dump(res, open(OUT/"sazonalidade_volume.json", "w"), indent=1, ensure_ascii=False); print("ok")
