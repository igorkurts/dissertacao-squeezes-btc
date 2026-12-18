# -*- coding: utf-8 -*-
"""Como o alarme da cadeia de três estados funciona. Descritivo; usa a série de alarme salva.
Antecipação pontual (âncora) e acumulada, acaso da acumulada, destino dos episódios de alarme (antes, durante, falso), antecedência."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import matplotlib.dates as mdates
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum")); from estilo_tese import aplicar, PALETA
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum")); from caminhos import RES_EXPERIMENTOS, RES_MODELO, SAIDAS_JSON, saida
virg = lambda v, nd=0: f"{v:.{nd}f}".replace(".", ",").replace("-", "−")
W = [1, 2, 3, 6, 12]; VOL = "#c9574c"

Pr = pd.read_csv(RES_MODELO/"probabilidades_hmm3_volatil_5m.csv.gz", parse_dates=["date"]).set_index("date")
al = Pr.alarme_q95.values.astype(bool); idx = Pr.index; sp = Pr.split.values
C = pd.read_csv(RES_EXPERIMENTOS/"catalogo_cascatas.csv", parse_dates=["inicio", "fim"])
pos = idx.get_indexer(C.inicio); assert (pos >= 0).all()
Hj = json.load(open(RES_MODELO/"hmm3_volatil.json"))["Q2"]["antes"]["h_q95"]
R = {}
# âncoras
taxa = {s: float(al[sp == s].mean()) for s in ("TRAIN", "TEST")}
pont = {s: {k: float(np.mean(al[pos[(C.split == s).values] - k])) for k in (1, 6)} for s in ("TRAIN", "TEST")}
print("ÂNCORA taxa", taxa, "| pontual", pont)
ok = abs(taxa["TRAIN"] - 0.05) < 0.001 and abs(taxa["TEST"] - 0.020) < 0.001 and all(abs(pont[s][k] - Hj[f"k={k}"][s]["frac"]) < 0.002 for s in pont for k in (1, 6))
if not ok: raise SystemExit("ÂNCORA NÃO BATE — PARAR")
# acumulada e acaso
acum, acaso = {}, {}
for s in ("TRAIN", "TEST"):
    ps = pos[(C.split == s).values]; m = sp == s
    acum[s] = {w: float(np.mean([al[p - w:p].any() for p in ps])) for w in W}
    janela = {w: pd.Series(al.astype(float)).rolling(w).max().shift(1).fillna(0).values.astype(bool) for w in W}   # aceso em t−w..t−1
    acaso[s] = {w: float(janela[w][m].mean()) for w in W}
if any(abs(acum[s][1] - pont[s][1]) > 1e-9 for s in acum): raise SystemExit("acumulada w=1 ≠ pontual k=1 — PARAR")
# episódios de alarme
d = np.diff(np.r_[0, al.astype(int), 0]); ini = np.where(d == 1)[0]; fim = np.where(d == -1)[0] - 1
dentro = np.zeros(len(idx), bool)
for p, f_ in zip(pos, idx.get_indexer(C.fim - pd.Timedelta(minutes=5))): dentro[p:f_ + 1] = True
starts = np.zeros(len(idx), bool); starts[pos] = True; cs = np.r_[0, np.cumsum(starts)]
cls = []
for a, b in zip(ini, fim):
    if dentro[a]: c = "durante"
    elif cs[min(b + 12, len(idx) - 1) + 1] - cs[a] > 0: c = "antes"
    else: c = "falso"
    cls.append((sp[a], c, b - a + 1))
E = pd.DataFrame(cls, columns=["split", "classe", "velas"])
dias = {s: (sp == s).sum()/288 for s in ("TRAIN", "TEST")}
epi = {s: dict(n=int((E.split == s).sum()), por_dia=float((E.split == s).sum()/dias[s]), duracao_media_min=float(5*E[E.split == s].velas.mean()),
               **{c: float((E[E.split == s].classe == c).mean()) for c in ("antes", "durante", "falso")}) for s in ("TRAIN", "TEST")}
# antecedência
lead = {}
for s in ("TRAIN", "TEST"):
    v = []
    for p in pos[(C.split == s).values]:
        w_ = al[p - 12:p]
        if w_.any(): v.append(5*(12 - int(np.argmax(w_))))
    lead[s] = dict(n=len(v), mediana_min=float(np.median(v)) if v else None, quartis=[float(np.percentile(v, 25)), float(np.percentile(v, 75))] if v else None)
# precisão por vela: alarme seguido de início nas 12 velas seguintes
prox = np.array([cs[min(t + 13, len(idx))] - cs[t + 1] > 0 for t in range(len(idx))])
prec = {s: float(prox[al & (sp == s)].mean()) for s in ("TRAIN", "TEST")}
R = dict(taxa_alarme=taxa, pontual=pont, acumulada=acum, acaso_acumulada=acaso, episodios=epi, antecedencia=lead, precisao_por_vela_12=prec)
SAIDAS_JSON.mkdir(parents=True, exist_ok=True); json.dump(R, open(SAIDAS_JSON/"alarme_didatico.json", "w"), indent=1, ensure_ascii=False, default=float); print(json.dumps(R, indent=1, ensure_ascii=False, default=float))

# figura
aplicar(); fig = plt.figure(figsize=(12.6, 8.2)); G = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.22)
a = fig.add_subplot(G[0, :]); t0, t1 = pd.Timestamp("2025-10-10 13:30"), pd.Timestamp("2025-10-10 16:30"); w = Pr.loc[t0:t1]
cw = C[(C.inicio >= t0) & (C.inicio <= t1)]
for _, c in cw.iterrows(): a.axvspan(c.inicio, c.fim, color=PALETA["squeeze_viz"], alpha=0.35, lw=0)
a.plot(w.index + pd.Timedelta(minutes=5), w.h_pred, color=VOL, lw=1.8, marker="o", ms=2.5); a.axhline(0.555, color="#333", ls="--", lw=1.0)
c1 = cw.iloc[0]; p1 = idx.get_loc(c1.inicio); w12 = al[p1 - 12:p1]
if w12.any():
    tf = idx[p1 - 12 + int(np.argmax(w12))]; mins = int((c1.inicio - tf).total_seconds()/60)
    a.annotate(f"o alarme acende às {tf + pd.Timedelta(minutes=5):%Hh%M},\n{mins - 5} minutos antes da cascata", xy=(tf + pd.Timedelta(minutes=5), 0.6), xytext=(tf - pd.Timedelta(minutes=70), 0.82),
               arrowprops=dict(arrowstyle="->", color="#333"), fontsize=9.5)
a.set_ylim(0, 1); a.set_ylabel("Previsão de volátil\nna vela seguinte ($\\kappa_t$)"); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: virg(v, 1)))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Hh%M")); a.set_xlabel("10/10/2025, horário (UTC)"); a.set_title("(a) Um exemplo: o alarme antes da cascata das 15h15", loc="left")
a.legend([Line2D([], [], color=VOL, lw=1.8), Line2D([], [], color="#333", ls="--"), Patch(color=PALETA["squeeze_viz"], alpha=0.5)],
         ["Previsão $\\kappa_t$ (só o passado)", "Limiar do alarme (0,555): acima dele, o alarme acende", "Cascata"], loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, frameon=False, fontsize=9)
b = fig.add_subplot(G[1, 0]); mins = [5*w for w in W]
for s, cor, mk, rot in (("TRAIN", "#555", "o", "Treino"), ("TEST", VOL, "s", "Teste")):
    b.plot(mins, [100*acum[s][w] for w in W], color=cor, marker=mk, lw=2.0, label=rot)
b.set_xticks(mins); b.set_xlabel("Janela antes do início da cascata (minutos)"); b.set_ylabel("Cascatas com o alarme aceso\nem algum momento da janela (%)")
b.set_title("(b) Antecipação acumulada", loc="left"); b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8.6); b.set_ylim(0, 60)
c_ = fig.add_subplot(G[1, 1]); cores = {"antes": VOL, "durante": PALETA["squeeze_viz"], "falso": "#c4c7cc"}; hatch = {"antes": "", "durante": "///", "falso": ""}
for j, s in enumerate(("TRAIN", "TEST")):
    acc = 0
    for cl in ("antes", "durante", "falso"):
        v = 100*epi[s][cl]; c_.barh(j, v, left=acc, color=cores[cl], hatch=hatch[cl], edgecolor="white", lw=0.8)
        if v > 3.5: c_.text(acc + v/2, j, f"{virg(v)} %", ha="center", va="center", fontsize=9, color="white" if cl == "antes" else "#111")
        acc += v
c_.set_yticks([0, 1]); c_.set_yticklabels([f"Treino\n({epi['TRAIN']['n']} alarmes)", f"Teste\n({epi['TEST']['n']} alarmes)"]); c_.set_xlim(0, 100); c_.invert_yaxis()
c_.set_xlabel("Episódios de alarme (%)"); c_.set_title("(c) O que acontece depois de cada alarme", loc="left"); c_.grid(axis="y", alpha=0)
c_.legend([Patch(color=cores["antes"]), Patch(fc=cores["durante"], hatch="///", ec="white"), Patch(color=cores["falso"])],
          ["Uma cascata começa em até 1 hora", "Acende durante uma cascata", "Nenhuma cascata (falso alarme)"], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=8.6)
out = saida("hmm"); fig.savefig(out/"H5_alarme.pdf", bbox_inches="tight"); fig.savefig(out/"H5_alarme.png", bbox_inches="tight", dpi=180); plt.close(fig); print("ok")
