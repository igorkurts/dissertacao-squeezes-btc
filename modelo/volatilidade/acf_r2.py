# -*- coding: utf-8 -*-
"""B2 — a ponte: FAC do retorno (jogo justo) vs FAC do retorno ao quadrado
(agrupamento de volatilidade). Grava PNG e PDF.

Fonte/numero: o retorno TRAIN vem DIRETO do `canonico` (carrega_dados_1h, split
2025-07-01) — sem dlm_narrativa, sem AR(1). A FAC e a banda de BARTLETT 95% sao as
canonicas (acf_formal). Sem
lag 0. Mesmo numero do Teste A. Alinhamento
contemporaneo (t): r_t em t.

Layout espelha a gramatica visual de `acf_residuo_quadrado.pdf` (dois paineis lado
a lado), porem na PALETA DA VOLATILIDADE (ouro -> vermelho); azul fica reservado ao
Teste A. Numeros (lag1 de r^2) vao no caption do LaTeX, nunca dentro da figura.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-acfr2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import SAIDAS
VF = SAIDAS  # saidas/
from estilo_figuras import aplicar_estilo, clean_axis, acf_formal, PALETA_VOL

OUT = VF / "figuras-png" / "modelo"                 # PNG (prévia)
OUT_PDF = VF / "figuras" / "modelo"                 # PDF
OUT.mkdir(parents=True, exist_ok=True); OUT_PDF.mkdir(parents=True, exist_ok=True)

# ---- serie canonica: retorno TRAIN — direto do canonico (sem dlm_narrativa/AR(1)) ----
import canonico as C
_df = C.carrega_dados_1h()
rtr = pd.to_numeric(_df.loc[_df["split"] == "TRAIN", "target_return"], errors="coerce").dropna().to_numpy()
n_tr = len(rtr)

aplicar_estilo()
# espectro de volatilidade (NAO azul = Teste A):
#   retorno r_t = ouro (calmo, jogo justo) ; retorno^2 = vermelho (enfase, a memoria)
COR_R, COR_R2 = PALETA_VOL["ouro"], PALETA_VOL["vermelho"]

fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.6), sharex=True)

# (a) FAC do retorno r_t — jogo justo (dentro da banda de Bartlett)
ar, _ = acf_formal(ax[0], rtr, n_tr, COR_R, r"FAC do retorno $r_t$")
ax[0].set_ylim(-0.05, 0.05)
ax[0].set_ylabel("autocorrelação")
ax[0].set_title("Painel A — FAC do retorno  $r_t$", loc="left")
ax[0].legend(loc="upper right", frameon=True, framealpha=1.0)

# (b) FAC do retorno ao quadrado r_t^2 — agrupamento de volatilidade
ar2, _ = acf_formal(ax[1], rtr ** 2, n_tr, COR_R2, r"FAC do retorno² $r_t^2$")
ax[1].set_ylim(-0.03, 0.26)
ax[1].set_ylabel("")
ax[1].set_title("Painel B — FAC do retorno²  $r_t^2$", loc="left")
ax[1].legend(loc="upper right", frameon=True, framealpha=1.0)

for a in ax:
    clean_axis(a)

# Sem título geral (ABNT): o título fica no \caption.
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "acf_r2.png", bbox_inches="tight")        # PNG (prévia)
fig.savefig(OUT_PDF / "acf_r2.pdf", bbox_inches="tight")    # PDF
plt.close(fig)
print("salvo:", OUT / "acf_r2.png", "+ PDF")
band = 1.96 / np.sqrt(n_tr)
print(f"   n_TRAIN={n_tr} | lag1 r_t^2 = {ar2[1]:.4f} (ref. ~0,23) | "
      f"maior|FAC r|={np.abs(ar[1:]).max():.4f} | "
      f"r_t dentro da banda flat = {int((np.abs(ar[1:])<=band).sum())}/48")
