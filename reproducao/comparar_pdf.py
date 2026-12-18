#!/usr/bin/env python3
"""Compara uma figura de referência (a aprovada) com a regenerada.

Renderiza PDF -> PNG com o `sips` do macOS (mesma largura nas duas), mede a fração de
pixels diferentes e, se pedido, grava uma imagem lado a lado (referência | regenerada |
diferença em vermelho). PNG entra direto.

    python reproducao/comparar_pdf.py REF.pdf NOVA.pdf [--lado-a-lado saida.png] [--largura 1600]

Saída (uma linha JSON): {"tamanho_ref", "tamanho_nova", "mesmo_tamanho", "frac_pixels_diferentes", "veredito"}
veredito: "idêntica" (0 pixels), "quase idêntica" (< 0,1 %), "diferente".
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LIMIAR_CANAL = 24      # diferença por canal (0-255) abaixo disso é antisserrilhamento
QUASE = 1e-3           # < 0,1 % dos pixels


def rasterizar(caminho: Path, largura: int, pasta: Path) -> Image.Image:
    if caminho.suffix.lower() == ".pdf":
        png = pasta / f"{caminho.stem}_{abs(hash(str(caminho)))}.png"
        subprocess.run(["sips", "-s", "format", "png", "--resampleWidth", str(largura), str(caminho), "--out", str(png)],
                       check=True, capture_output=True)
        img = Image.open(png)
    else:
        img = Image.open(caminho)
        if img.width != largura:
            img = img.resize((largura, round(img.height * largura / img.width)), Image.LANCZOS)
    fundo = Image.new("RGB", img.size, "white")
    fundo.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
    return fundo


def comparar(ref: Path, nova: Path, largura: int = 1600, lado: Path | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        a = rasterizar(ref, largura, Path(tmp))
        b = rasterizar(nova, largura, Path(tmp))
    res = {"tamanho_ref": list(a.size), "tamanho_nova": list(b.size), "mesmo_tamanho": a.size == b.size}
    h = max(a.height, b.height)
    A = np.full((h, largura, 3), 255, np.uint8); A[:a.height] = np.asarray(a)
    B = np.full((h, largura, 3), 255, np.uint8); B[:b.height] = np.asarray(b)
    dif = (np.abs(A.astype(int) - B.astype(int)).max(axis=2) > LIMIAR_CANAL)
    frac = float(dif.mean())
    res["frac_pixels_diferentes"] = frac
    # tolerante: um pixel só conta se não houver pixel parecido a até 2 px na outra imagem
    # (separa deslocamento de desenho/antisserrilhamento de mudança de conteúdo)
    Ai, Bi = A.astype(np.int16), B.astype(np.int16)
    m1 = np.full(A.shape[:2], 255, np.int16); m2 = np.full(A.shape[:2], 255, np.int16)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            Bs = np.roll(np.roll(Bi, dy, 0), dx, 1); As = np.roll(np.roll(Ai, dy, 0), dx, 1)
            m1 = np.minimum(m1, np.abs(Ai - Bs).max(axis=2)); m2 = np.minimum(m2, np.abs(Bi - As).max(axis=2))
    frac_tol = float(((m1 > 3 * LIMIAR_CANAL) | (m2 > 3 * LIMIAR_CANAL)).mean())
    res["frac_diferente_tolerante"] = frac_tol
    if frac == 0:
        res["veredito"] = "idêntica"
    elif frac_tol < QUASE:
        res["veredito"] = "igual (deslocamento ≤ 2 px)"
    else:
        res["veredito"] = "diferente"
    if lado:
        D = (0.25 * A + 0.75 * 255).astype(np.uint8)          # referência esmaecida
        D[dif] = (220, 30, 30)                                # pixels diferentes em vermelho
        gap = 24
        tela = Image.new("RGB", (3 * largura + 2 * gap, h + 40), "white")
        for i, (img, rot) in enumerate([(A, "APROVADA (referência)"), (B, "REGENERADA (repositório)"),
                                        (D, f"DIFERENÇA: {100 * frac:.3f} % dos pixels")]):
            tela.paste(Image.fromarray(img), (i * (largura + gap), 40))
            ImageDraw.Draw(tela).text((i * (largura + gap) + 8, 10), rot, fill=(0, 0, 0))
        lado.parent.mkdir(parents=True, exist_ok=True)
        tela.save(lado)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref", type=Path); p.add_argument("nova", type=Path)
    p.add_argument("--lado-a-lado", type=Path); p.add_argument("--largura", type=int, default=1600)
    a = p.parse_args()
    print(json.dumps(comparar(a.ref, a.nova, a.largura, a.lado_a_lado), ensure_ascii=False))
