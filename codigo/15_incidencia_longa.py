# -*- coding: utf-8 -*-
"""
15_incidencia_longa.py — a incidência semanal prevista, yhat_k = C(k+1) - C(k),
                         para os dois ajustes do SIR (resíduo em log e em casos).

MOTIVO: Anna quis ver a própria incidência, e não S(t)/N, e observou que a
curva do ajuste em casos parece perder amplitude. Esta figura separa as duas
leituras: em eixo LINEAR a amplitude em casos de fato encolhe; em eixo LOG a
razão máx/mín por ano fica praticamente constante. As duas coisas são
verdadeiras ao mesmo tempo e a figura mostra por quê.

O envelope (máximo e mínimo de cada ano) é desenhado por cima para tornar o
argumento visual em vez de verbal.

ISTO NÃO É PREVISÃO: parâmetros congelados, população constante, sem
sorotipos, sem intervenção. É o comportamento do modelo.

Nada é reajustado; o conjunto de teste não é lido.

Saída: fig-incidencia-longa.pdf + tabela do envelope no terminal.
"""

import numpy as np
from pathlib import Path
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAIDA = Path("/home/claude")

MU = 1.0 / (76.6 * 52.18)
GAMMA = 1.0 / 4.0
N = 624978.0
ANOS = 60                      # janela onde o transiente acontece
SEM = ANOS * 52
SEM_COM_DADOS = 661            # 2014 até a SE 2026-34

AJUSTES = {
    "log":   dict(b0=0.3428, b1=0.3355, phi=5.44, s0=0.7188, i0=2.721e-4,
                  cor="#1f77b4", ls="-",
                  rot=r"resíduo em escala log (oficial)"),
    "casos": dict(b0=0.2650, b1=0.2503, phi=2.14, s0=0.9500, i0=2.779e-4,
                  cor="#d62728", ls="--",
                  rot=r"resíduo em casos"),
}


def campo(t, estado, b0, b1, phi):
    S, I, R, C = estado
    b = b0 * (1.0 + b1 * np.cos(2.0 * np.pi * (t - phi) / 52.0))
    forca = b * S * I / N
    return [MU * N - forca - MU * S, forca - (GAMMA + MU) * I,
            GAMMA * I - MU * R, forca]


def incidencia(p, n_sem):
    """Devolve yhat_k = C(k+1) - C(k), uma entrada por semana."""
    S0, I0 = p["s0"] * N, p["i0"] * N
    grade = np.arange(n_sem + 1, dtype=float)
    sol = solve_ivp(campo, (0.0, float(n_sem)),
                    [S0, I0, max(N - S0 - I0, 0.0), 0.0],
                    t_eval=grade, args=(p["b0"], p["b1"], p["phi"]),
                    method="LSODA", rtol=1e-8, atol=1e-6, max_step=2.0)
    assert sol.success, sol.message
    return np.diff(sol.y[3])          # <- exatamente C(k+1) - C(k)


def envelope(inc):
    """Máximo e mínimo de cada ano civil de 52 semanas."""
    n = len(inc) // 52
    bloco = inc[:n * 52].reshape(n, 52)
    return bloco.max(axis=1), bloco.min(axis=1), np.arange(n) + 0.5


def main():
    res = {}
    for k, p in AJUSTES.items():
        inc = incidencia(p, SEM)
        mx, mn, anos_env = envelope(inc)
        res[k] = dict(inc=inc, mx=mx, mn=mn, anos=anos_env, **p)

    print(f"yhat_k = C(k+1) - C(k), {SEM} semanas ({ANOS} anos).")
    print("NÃO é previsão — é o comportamento do modelo com parâmetros fixos.\n")
    print("ENVELOPE ANUAL — máximo, mínimo e razão")
    print(f"{'ano':>4s} | {'log: máx':>9s} {'mín':>7s} {'razão':>6s} "
          f"| {'casos: máx':>11s} {'mín':>7s} {'razão':>6s}")
    for a in (0, 5, 10, 20, 30, 40, 50, 59):
        L, C = res["log"], res["casos"]
        print(f"{a:4d} | {L['mx'][a]:9.1f} {L['mn'][a]:7.2f} "
              f"{L['mx'][a]/L['mn'][a]:6.2f} | {C['mx'][a]:11.1f} "
              f"{C['mn'][a]:7.2f} {C['mx'][a]/C['mn'][a]:6.2f}")

    print("\nLeitura: a coluna 'máx' cai muito; a coluna 'razão' quase não muda.")
    print("A amplitude EM CASOS encolhe porque o NÍVEL cai; a amplitude")
    print("RELATIVA (a sazonalidade propriamente dita) se mantém.")

    # ---- figura -----------------------------------------------------------
    anos = np.arange(SEM) / 52.0
    fig, eixos = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)

    for ax, esc in zip(eixos, ("linear", "log")):
        ax.axvspan(0, SEM_COM_DADOS / 52.0, color="0.90", zorder=0)
        for k in ("log", "casos"):
            d = res[k]
            ax.plot(anos, np.clip(d["inc"], 1e-3, None), color=d["cor"],
                    ls=d["ls"], lw=0.6, alpha=0.75, zorder=2)
            ax.plot(d["anos"], d["mx"], color=d["cor"], lw=1.8, zorder=3)
            ax.plot(d["anos"], d["mn"], color=d["cor"], lw=1.8, zorder=3)
        ax.set_yscale(esc)
        ax.grid(alpha=0.25, lw=0.5)
    eixos[0].set_ylabel(r"$\hat{y}_k = C(k{+}1)-C(k)$   (eixo linear)")
    eixos[1].set_ylabel(r"$\hat{y}_k = C(k{+}1)-C(k)$   (eixo log)")
    eixos[1].set_xlabel("anos desde o início da série (2014)")
    eixos[1].set_xlim(0, ANOS)

    eixos[0].annotate("as duas curvas se encostam:\né isto que parece\n"
                      "\"perder amplitude\"",
                      xy=(30, res["casos"]["mx"][30]), xytext=(33, 78),
                      fontsize=8.5, color="0.25",
                      arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    eixos[1].annotate("mesmo trecho: as duas seguem\nparalelas — a razão "
                      "máx/mín\nnão muda (3,2)",
                      xy=(30, res["casos"]["mn"][30]), xytext=(41, 2.2),
                      fontsize=8.5, color="0.25",
                      arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=AJUSTES[k]["cor"], ls=AJUSTES[k]["ls"],
                      lw=1.2, label=AJUSTES[k]["rot"]) for k in AJUSTES]
    handles += [Line2D([], [], color="0.3", lw=1.8,
                       label="envelope (máx e mín de cada ano)"),
                Patch(facecolor="0.90", label="janela com dados (2014–2026)")]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, frameon=False, fontsize=9, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(SAIDA / "fig-incidencia-longa.pdf", format="pdf")
    print(f"\nfigura: {SAIDA / 'fig-incidencia-longa.pdf'}")


if __name__ == "__main__":
    main()
