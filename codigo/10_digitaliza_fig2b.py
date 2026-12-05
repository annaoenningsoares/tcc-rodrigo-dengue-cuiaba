# -*- coding: utf-8 -*-
"""
Digitalização da Figura 2B de Siraj et al. (2017), PLOS NTD 11(7):e0005797.

Lê a linha grossa contínua (intervalo de geração MÉDIO) do painel B, por análise
da imagem da página 8 do PDF publicado, e compara com a interpolação linear entre
os dois pontos citados no texto do artigo (30 dias a 25 °C, 15 dias a 35 °C).

Calibração: marcas de escala do próprio painel (x: 25, 30, 35 °C; y: 0..50 dias).
Traçado: por coluna de pixels, a primeira sequência escura contígua com espessura
>= 5 px a partir do topo. A linha tracejada (mediana) fica abaixo da contínua em
toda a faixa lida, de modo que a sequência superior é a média.

NÃO altera nenhum parâmetro do modelo. É leitura de fonte, não reajuste.

Uso: python 10_digitaliza_fig2b.py --pdf <artigo.pdf> --saida <dir>
"""
import argparse, subprocess, tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

COR_OBS, COR_MOD, COR_ALT = "#52514e", "#2a78d6", "#eb6834"
TINTA_2, GRADE = "#52514e", "#d9d8d4"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.edgecolor": TINTA_2, "axes.linewidth": 0.6,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.dpi": 120, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def renderiza(pdf, pagina=8, dpi=400):
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png",
                    "-f", str(pagina), "-l", str(pagina), pdf, str(tmp / "p")],
                   check=True)
    return np.asarray(Image.open(sorted(tmp.glob("p-*.png"))[0]).convert("RGB")).astype(int)


def localiza_painel(a):
    H, W, _ = a.shape
    quente = (a[:, :, 0] > 180) & (a[:, :, 2] < 110)
    sub = np.zeros_like(quente)
    sub[int(H * .24):int(H * .46), int(W * .30):int(W * .66)] = True
    ys, xs = np.nonzero(quente & sub)
    return xs.min(), xs.max(), ys.min(), ys.max()


def ticks(escuro, x0, x1, y0, y1):
    def grupos(idx):
        g, cur = [], [idx[0]]
        for v in idx[1:]:
            if v - cur[-1] <= 3: cur.append(v)
            else: g.append(int(np.mean(cur))); cur = [v]
        g.append(int(np.mean(cur)))
        return g
    cx = escuro[y1 + 4:y1 + 18, x0 - 30:x1 + 30].sum(0)
    tx = grupos(np.nonzero(cx > 6)[0] + (x0 - 30))
    cy = escuro[y0 - 30:y1 + 30, x0 - 18:x0 - 4].sum(1)
    ty = grupos(np.nonzero(cy > 6)[0] + (y0 - 30))
    return tx, ty


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", required=True)
    p.add_argument("--saida", default="/home/claude/fig-sir")
    a_ = p.parse_args()
    saida = Path(a_.saida); saida.mkdir(parents=True, exist_ok=True)

    a = renderiza(a_.pdf)
    escuro = a.sum(2) < 250
    x0, x1, y0, y1 = localiza_painel(a)
    tx, ty = ticks(escuro, x0, x1, y0, y1)
    assert len(tx) == 3 and len(ty) == 6, (tx, ty)
    px_por_grau = (tx[2] - tx[0]) / 10.0            # 25 -> 35 C
    px_por_dia = (ty[-1] - ty[0]) / 50.0            # 0 -> 50 dias
    col = lambda T: int(round(tx[0] + (T - 25) * px_por_grau))
    dia = lambda py: (ty[-1] - py) / px_por_dia

    def media_em(T):
        c = col(T)
        if not (x0 <= c <= x1): return np.nan
        i = y0
        while i <= y1:
            if escuro[i, c]:
                j = i
                while j + 1 <= y1 and escuro[j + 1, c]: j += 1
                if j - i + 1 >= 5: return (dia(i) + dia(j)) / 2
                i = j + 1
            else: i += 1
        return np.nan

    Ts = np.arange(22.0, 37.01, 0.25)
    curva = np.array([media_em(T) for T in Ts])
    ok = ~np.isnan(curva)
    Ts, curva = Ts[ok], curva[ok]

    linear = lambda T: 30 - 1.5 * (T - 25)
    T_CBA = 26.1
    lido = float(np.interp(T_CBA, Ts, curva))

    # ---- figura ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(Ts, curva, color=COR_MOD, lw=1.6,
            label="lido da Fig 2B de Siraj et al. (2017)")
    Tl = np.array([25, 35])
    ax.plot(Tl, linear(Tl), color=COR_ALT, lw=1.4, ls="--",
            label="interpolação linear entre 30 e 15 dias")
    ax.plot([25, 35], [30, 15], "o", color=COR_ALT, ms=4.5,
            markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.axvline(T_CBA, color=TINTA_2, lw=0.7, ls=":")
    ax.plot([T_CBA, T_CBA], [lido, linear(T_CBA)], color=TINTA_2, lw=0.9)
    ax.plot([T_CBA], [lido], "o", color=COR_MOD, ms=4.5,
            markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.annotate(f"{lido:.1f} d = {lido/7:.2f} sem", (T_CBA, lido),
                xytext=(9, -17), textcoords="offset points", fontsize=8, color=COR_MOD)
    ax.annotate(f"{linear(T_CBA):.1f} d = {linear(T_CBA)/7:.2f} sem", (T_CBA, linear(T_CBA)),
                xytext=(7, 4), textcoords="offset points", fontsize=8, color=COR_ALT)
    ax.set_xlabel("temperatura (°C)")
    ax.set_ylabel("intervalo de geração médio (dias)")
    ax.set_xlim(22, 37); ax.set_ylim(10, 45)
    ax.grid(axis="y", color=GRADE, lw=0.5)
    ax.set_axisbelow(True)
    for lado in ("top", "right"): ax.spines[lado].set_visible(False)
    ax.legend(loc="upper right")
    fig.savefig(saida / "fig-siraj-fig2b-digitalizada.pdf")
    plt.close(fig)

    # ---- relatório -------------------------------------------------------
    L = ["DIGITALIZAÇÃO DA FIGURA 2B — Siraj et al. (2017)", ""]
    L.append(f"calibração: {px_por_grau:.2f} px/°C, {px_por_dia:.2f} px/dia (400 dpi)")
    L.append(f"resolução vertical: 1 px = {1/px_por_dia:.3f} dia; linha com 7-9 px de espessura")
    L.append("")
    L.append("Pontos lidos na linha MÉDIA (contínua grossa):")
    for T in (25, 26, 26.1, 27, 28, 30, 32, 35):
        L.append(f"  {T:5.1f} °C : {float(np.interp(T, Ts, curva)):6.2f} dias")
    L.append("")
    L.append(f"Extremos citados no texto : 30 dias a 25 °C, 15 dias a 35 °C")
    L.append(f"Extremos lidos na figura  : "
             f"{float(np.interp(25, Ts, curva)):.2f} e {float(np.interp(35, Ts, curva)):.2f} dias "
             f"(razão {float(np.interp(25,Ts,curva))/float(np.interp(35,Ts,curva)):.2f})")
    L.append("")
    L.append(f"EM 26,1 °C (mediana de Cuiabá):")
    L.append(f"  figura              : {lido:6.2f} dias = {lido/7:.2f} semanas")
    L.append(f"  interpolação linear : {linear(T_CBA):6.2f} dias = {linear(T_CBA)/7:.2f} semanas")
    L.append(f"  viés da interpolação: {linear(T_CBA)-lido:+.2f} dias "
             f"({100*(linear(T_CBA)-lido)/lido:+.1f}%) — SUPERESTIMA")
    L.append("")
    L.append("Inclinação local (dias por °C), confirmando a não linearidade declarada:")
    for T in (25, 27, 30, 33, 35):
        d = float(np.interp(T+0.5, Ts, curva) - np.interp(T-0.5, Ts, curva))
        L.append(f"  {T:5.1f} °C : {d:+.2f}")
    txt = "\n".join(L)
    (saida / "resumo-fig2b.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
