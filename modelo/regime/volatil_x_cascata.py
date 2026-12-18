# -*- coding: utf-8 -*-
"""Episódios do estado volátil × cascatas da regra. Descritivo; só o treino."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
sys.path.insert(0, str(Path(__file__).resolve().parent)); from rbpf_comum_hmm3 import carrega
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum")); from estilo_tese import aplicar, PALETA
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum")); from caminhos import RES_EXPERIMENTOS, RES_MODELO, SAIDAS_JSON, saida; OUTF = saida("hmm")
virg = lambda v, nd=1: f"{v:.{nd}f}".replace(".", ",").replace("-", "−")
VERDE, VERM, TINTA, VOL, CASC, NEUT = "#2E7D32", "#C62828", PALETA["tinta"], "#c9574c", "#1f4e79", "#9aa0a6"

d = carrega("_5m"); H = d.index; n = len(H); tr = (d["split"] == "TRAIN").values
OID, PX, V = d["oid"].values, d["close"].values, d["volume"].values
vrel = (d["volume"]/d["volume"].rolling(288, min_periods=144).median().shift(1)).values
Pr = pd.read_csv(RES_MODELO/"probabilidades_hmm3_volatil_5m.csv.gz", parse_dates=["date"]).set_index("date").reindex(H); S = Pr.P_volatil.values
C = pd.read_csv(RES_EXPERIMENTOS/"catalogo_cascatas.csv", parse_dates=["inicio", "fim"]); Ct = C[C.split == "TRAIN"].reset_index(drop=True)
ci, cf = H.get_indexer(Ct.inicio), H.get_indexer(Ct.fim - pd.Timedelta(minutes=5)); assert (ci >= 0).all() and (cf >= 0).all()
def medidas(a, b):
    Q = 100*(1 - OID[b]/OID[a - 1]); M = 100*abs(PX[b]/PX[a - 1] - 1); Qmax = float(np.nanmax(100*(1 - OID[a:b + 1]/OID[a - 1])))
    return dict(Q=float(Q), M=float(M), dur=5*(b - a + 1), vrel=float(np.nanmean(vrel[a:b + 1])), Qmax=Qmax)
# âncora: cascatas recalculadas contra o catálogo
mc = pd.DataFrame([medidas(a, b) for a, b in zip(ci, cf)])
dQ, dM = np.nanmax(np.abs(mc.Q - Ct.Q)), np.nanmax(np.abs(mc.M - Ct.M.abs()))
print("ÂNCORA cascatas treino:", len(Ct), "| máx |ΔQ|", round(dQ, 4), "| máx |ΔM|", round(dM, 4))
if len(Ct) != 318 or dQ > 0.01 or dM > 0.01: raise SystemExit("ÂNCORA NÃO BATE — PARAR")
# episódios voláteis
on = (np.nan_to_num(S) > 0.5) & tr
dd = np.diff(np.r_[0, on.astype(int), 0]); ini = np.where(dd == 1)[0]; fim = np.where(dd == -1)[0] - 1
emc = np.zeros(n, bool)
for a, b in zip(ci, cf): emc[a:b + 1] = True
starts = np.zeros(n, bool); starts[ci] = True; cs = np.r_[0, np.cumsum(starts)]
E = []
for a, b in zip(ini, fim):
    if a == 0: continue
    com = bool(emc[a:b + 1].any() or cs[b + 1] - cs[a] > 0)
    E.append(dict(a=int(a), b=int(b), com=com, **medidas(a, b)))
E = pd.DataFrame(E); E2 = E[E.dur >= 10]; sem = E2[~E2.com].reset_index(drop=True); com = E2[E2.com]
# acaso: mesma duração, começo fora de episódios voláteis e de cascatas
rng = np.random.default_rng(20261027); livre = np.where(tr & ~on & ~emc)[0]; livre = livre[(livre > 300) & (livre < n - 300)]; Ac = []
for _, e in sem.iterrows():
    L = (e.b - e.a)
    for _ in range(50):
        a = int(rng.choice(livre)); b = a + L
        if b < n and tr[b] and not on[a:b + 1].any() and not emc[a:b + 1].any(): Ac.append(medidas(a, b)); break
Ac = pd.DataFrame(Ac)
def resumo(df):
    return {k: dict(mediana=float(df[k].median()), q25=float(df[k].quantile(.25)), q75=float(df[k].quantile(.75))) for k in ("Q", "M", "dur", "vrel")} | dict(n=int(len(df)))
R = dict(cascatas=resumo(mc), episodios_com_cascata=resumo(com), episodios_sem_cascata=resumo(sem), acaso=resumo(Ac),
         quase_05=float(((sem.Q >= 0.5) & (sem.M >= 0.5)).mean()), liquido_1=float(((sem.Q >= 1) & (sem.M >= 1)).mean()),
         acaso_quase_05=float(((Ac.Q >= 0.5) & (Ac.M >= 0.5)).mean()),
         sensibilidade_todas_as_sequencias=dict(n=int(len(E)), sem=int((~E.com).sum()), quase_05=float(((E[~E.com].Q >= 0.5) & (E[~E.com].M >= 0.5)).mean()),
                                               mediana_Q=float(E[~E.com].Q.median()), mediana_M=float(E[~E.com].M.median())),
         contratos_caem_sem_cascata=float((sem.Q > 0).mean()), contratos_caem_acaso=float((Ac.Q > 0).mean()),
         comecou=dict(cascatas=float((mc.Qmax >= 0.5).mean()), sem=float((sem.Qmax >= 0.5).mean()), sem_devolveu=float(((sem.Qmax >= 0.5) & (sem.Q < 0.5)).mean()),
                      acaso=float((Ac.Qmax >= 0.5).mean()), acaso_devolveu=float(((Ac.Qmax >= 0.5) & (Ac.Q < 0.5)).mean()),
                      contagens=dict(cascatas=[int((mc.Qmax >= 0.5).sum()), int(len(mc))], sem=[int((sem.Qmax >= 0.5).sum()), int(len(sem))],
                                     sem_devolveu=int(((sem.Qmax >= 0.5) & (sem.Q < 0.5)).sum()), acaso=[int((Ac.Qmax >= 0.5).sum()), int(len(Ac))]),
                      # descritivo pós-hoc: o que acontece com os que começam
                      entre_os_que_comecaram=dict(Qmax_mediana=float(sem[sem.Qmax >= 0.5].Qmax.median()), chegam_a_1=float((sem[sem.Qmax >= 0.5].Qmax >= 1).mean()),
                                                  M_fim_ge_1=float((sem[sem.Qmax >= 0.5].M >= 1).mean())),
                      Qmax_mediana_cascatas=float(mc.Qmax.median())))
AQ = json.load(open(RES_MODELO/"volatil_x_cascata.json")).get("adendo_quase", {})
if AQ:
    print("ÂNCORA adendo:", round(R["comecou"]["sem"], 4), AQ["sem_comecou"], "|", round(R["comecou"]["sem_devolveu"], 4), AQ["sem_comecou_e_devolveu"], "|", round(R["comecou"]["acaso"], 4), AQ["acaso_comecou"])
    if abs(R["comecou"]["sem"] - AQ["sem_comecou"]) > 1e-9 or abs(R["comecou"]["acaso"] - AQ["acaso_comecou"]) > 1e-9: raise SystemExit("ÂNCORA adendo NÃO BATE — PARAR")
    R["adendo_quase"] = AQ
# exemplos típicos
def tipico(df):
    lq, lm = np.log(df.Q.clip(lower=1e-3)), np.log(df.M.clip(lower=1e-3)); z = (lq - lq.median())**2 + (lm - lm.median())**2; return int(z.idxmin())
ke, kc = tipico(sem[sem.Q > 0]), tipico(mc)
ex_e, ex_c = sem.loc[ke], (int(ci[kc]), int(cf[kc]))
R["exemplo_volatil"] = dict(inicio=str(H[int(ex_e.a)]), fim=str(H[int(ex_e.b)]), Q=float(ex_e.Q), M=float(ex_e.M), dur=int(ex_e.dur))
R["exemplo_cascata"] = dict(inicio=str(H[ex_c[0]]), fim=str(H[ex_c[1]]), Q=float(mc.Q[kc]), M=float(mc.M[kc]), dur=int(mc.dur[kc]))
SAIDAS_JSON.mkdir(parents=True, exist_ok=True); json.dump(R, open(SAIDAS_JSON/"volatil_x_cascata.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))

# figura
aplicar(); fig = plt.figure(figsize=(13.0, 5.6)); G = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[1.5, 1], wspace=0.42, hspace=0.12)
sub = G[:, 0].subgridspec(3, 1, hspace=0.75); grupos = ["Cascatas da regra", "Volátil sem cascata", "Ao acaso"]; cores = [CASC, VOL, NEUT]; yy = np.arange(3)[::-1]
cm_ = R["comecou"]; ax = fig.add_subplot(sub[0])
ax.barh(yy[0], 100*cm_["cascatas"], color=CASC, height=0.6)
ax.barh(yy[1], 100*cm_["sem"], color=VOL, height=0.6)
ax.barh(yy[2], 100*cm_["acaso"], color=NEUT, height=0.6)
for y_, v in zip(yy, (cm_["cascatas"], cm_["sem"], cm_["acaso"])): ax.text(100*v + 2, y_, f"{virg(100*v, 0)} %", va="center", fontsize=9)
ax.set_xlim(0, 125); ax.set_title("(a) Contratos começam a sair\n(≥ 0,5 % em algum momento do episódio)", loc="left", fontsize=9.6)
for k, (med, tit, fm) in enumerate((("M", "Movimento do preço (mediana, %)", lambda v: f"{virg(v, 2)} %"), ("vrel", "Volume (mediana, × o normal)", lambda v: f"{virg(v, 1)} ×"))):
    ax_ = fig.add_subplot(sub[k + 1]); vals = [R["cascatas"][med]["mediana"], R["episodios_sem_cascata"][med]["mediana"], R["acaso"][med]["mediana"]]
    ax_.barh(yy, vals, color=cores, height=0.6); mx = max(vals)
    for y_, v in zip(yy, vals): ax_.text(v + 0.02*mx, y_, fm(v), va="center", fontsize=9)
    ax_.set_xlim(0, 1.3*mx); ax_.set_title(tit, loc="left", fontsize=9.6); ax = [ax, ax_][0]
for a_ in fig.axes:
    a_.set_yticks(yy); a_.set_yticklabels(grupos, fontsize=8.8); a_.tick_params(axis="x", labelbottom=False, length=0); a_.grid(False)
    for sp_ in ("top", "right", "bottom"): a_.spines[sp_].set_visible(False)
def painel(col, a0, b0, titulo, cor):
    w = slice(a0 - 7, b0 + 7); p0 = PX[a0 - 1]; o0 = OID[a0 - 1]; idx = np.arange(a0 - 7, b0 + 7)
    ax1 = fig.add_subplot(G[0, col]); ax2 = fig.add_subplot(G[1, col], sharex=ax1)
    ax1.axvspan(a0 - 0.5, b0 + 0.5, color=cor, alpha=0.12, lw=0); ax2.axvspan(a0 - 0.5, b0 + 0.5, color=cor, alpha=0.12, lw=0)
    o_, h_, l_, c_ = (100*(d[k].values[w]/p0 - 1) for k in ("open", "high", "low", "close"))
    for k, (oo, hh, ll, cc) in zip(idx, zip(o_, h_, l_, c_)):
        cc_ = VERDE if cc >= oo else VERM; ax1.vlines(k, ll, hh, color=cc_, lw=1.0)
        ax1.add_patch(Rectangle((k - 0.32, min(oo, cc)), 0.64, max(abs(cc - oo), 0.004), fc="white" if cc >= oo else cc_, ec=cc_, lw=1.0))
    ax2.plot(idx, 100*(OID[w]/o0 - 1), color=TINTA, marker="s", ms=2.5, lw=1.4); ax2.axhline(0, color="#bbb", lw=0.7); ax1.axhline(0, color="#bbb", lw=0.7)
    ax1.set_title(titulo, loc="left", fontsize=10); ax1.tick_params(axis="x", labelbottom=False)
    ax2.set_xticks([a0 - 1, b0]); ax2.set_xticklabels([f"{H[a0 - 1]:%Hh%M}", f"{H[b0]:%Hh%M}"])
    for ax in (ax1, ax2): ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: virg(v, 1)))
    return ax1, ax2
e1 = painel(1, int(ex_e.a), int(ex_e.b), f"(b) Estado volátil sem cascata\n{H[int(ex_e.a)]:%d/%m/%Y}: contratos −{virg(ex_e.Q)} %, preço {virg(ex_e.M)} %", VOL)
e2 = painel(2, ex_c[0], ex_c[1], f"(c) Cascata da regra\n{H[ex_c[0]]:%d/%m/%Y}: contratos −{virg(mc.Q[kc])} %, preço {virg(mc.M[kc])} %", CASC)
e1[0].set_ylabel("Preço (%)"); e1[1].set_ylabel("Contratos (%)")
lo = min(e1[0].get_ylim()[0], e2[0].get_ylim()[0]); hi = max(e1[0].get_ylim()[1], e2[0].get_ylim()[1]); [x.set_ylim(lo, hi) for x in (e1[0], e2[0])]
lo = min(e1[1].get_ylim()[0], e2[1].get_ylim()[0]); hi = max(e1[1].get_ylim()[1], e2[1].get_ylim()[1]); [x.set_ylim(lo, hi) for x in (e1[1], e2[1])]
fig.savefig(OUTF/"volatil_x_cascata.pdf", bbox_inches="tight"); fig.savefig(OUTF/"volatil_x_cascata.png", bbox_inches="tight", dpi=180); plt.close(fig); print("ok")
