# -*- coding: utf-8 -*-
"""
Figuras didáticas da solução do SIR sazonal ajustado (fase 4).
Mostra I(t), C(t) e a incidência semanal y_k = C(k+1) - C(k), que é a
única das três comparável aos casos notificados.

Uso: python 08_figura_solucao.py --saida /home/claude/fig-sir
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# ---- parâmetros do ajuste da fase 4 -------------------------------------
BETA0, BETA1, PHI = 0.3428, 0.3355, 5.44
S0F, I0F = 0.7188, 2.721e-4
GAMMA = 1.0 / 4.0
MU = 1.0 / (76.6 * 52.18)
N = 624978
SEMANAS = 522

COR_OBS = "#52514e"
COR_MOD = "#2a78d6"
COR_ALT = "#eb6834"
TINTA, TINTA_2, GRADE = "#1a1a19", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA, "axes.linewidth": 0.6,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.dpi": 120, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def limpa(ax):
    ax.grid(axis="y", color=GRADE, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


def beta(t):
    return BETA0 * (1.0 + BETA1 * np.cos(2.0 * np.pi * (t - PHI) / 52.0))


def campo(t, y):
    S, I, R, C = y
    forca = beta(t) * S * I / N
    return [MU * N - forca - MU * S,
            forca - (GAMMA + MU) * I,
            GAMMA * I - MU * R,
            forca]


def resolver():
    t_eval = np.arange(0.0, SEMANAS + 1.0)
    sol = solve_ivp(campo, (0.0, SEMANAS), [S0F * N, I0F * N,
                                            N - S0F * N - I0F * N, 0.0],
                    t_eval=t_eval, method="LSODA",
                    rtol=1e-7, atol=1e-4, max_step=2.0)
    if not sol.success:
        raise SystemExit("integração falhou")
    return sol.y[1], sol.y[3]          # I(t) e C(t) nos 523 instantes


def paineis(fig, eixos, I, C, inc, obs, t0, t1, marcar=False):
    sem = np.arange(t0, t1)

    ax = eixos[0]
    ax.plot(sem, I[t0:t1], color=COR_MOD, linewidth=1.4)
    ax.set_ylabel("$I(t)$\npessoas")
    ax.set_ylim(0, I[t0:t1].max() * (1.22 if marcar else 1.08))
    limpa(ax)

    ax = eixos[1]
    ax.plot(sem, C[t0:t1] / 1000.0, color=COR_ALT, linewidth=1.4)
    ax.set_ylabel("$C(t)$\nmilhares")
    ax.set_ylim(bottom=C[t0] / 1000.0)
    limpa(ax)

    ax = eixos[2]
    ax.plot(sem, obs[t0:t1], color=COR_OBS, linewidth=0.8,
            label="casos notificados")
    ax.plot(sem, inc[t0:t1], color=COR_MOD, linewidth=1.4,
            label=r"$\hat{y}_k = C(k{+}1)-C(k)$")
    ax.set_ylabel(r"$\hat{y}_k$" + "\ncasos/semana")
    ax.set_xlabel("semana desde a SE 201401")
    topo = max(obs[t0:t1].max(), inc[t0:t1].max())
    ax.set_ylim(0, topo * 1.30)
    ax.legend(loc="upper right", ncol=2)
    limpa(ax)

    if marcar:
        kI = int(t0 + np.argmax(I[t0:t1]))
        kY = int(t0 + np.argmax(inc[t0:t1]))
        for ax, k, v, txt in ((eixos[0], kI, I[kI], f"pico de $I$: semana {kI}"),
                              (eixos[2], kY, inc[kY], f"pico de $\\hat{{y}}$: semana {kY}")):
            ax.plot([k], [v], "o", color=COR_MOD, markersize=4.5,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=5)
            ax.annotate(txt, (k, v), xytext=(10, 9), textcoords="offset points",
                        fontsize=8, color=COR_MOD, va="bottom")
        # a mesma semana marcada nos três painéis, por linha vertical leve
        for ax in eixos:
            ax.axvline(kY, color=COR_MOD, linewidth=0.6, alpha=0.35, zorder=0)
            ax.axvline(kI, color=COR_MOD, linewidth=0.6, alpha=0.35,
                       linestyle=(0, (3, 3)), zorder=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="/home/claude/fase3b/chuva/base_completa.csv")
    p.add_argument("--saida", default="/home/claude/fig-sir")
    a = p.parse_args()
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(a.base, parse_dates=["data_iniSE"]).sort_values("data_iniSE")
    obs = base[base["data_iniSE"] < "2024-01-01"]["casos_est"].to_numpy()[:SEMANAS]

    I, C = resolver()
    inc = np.diff(C)                   # 522 valores

    # ---- figura 1: série completa ---------------------------------------
    fig, eixos = plt.subplots(3, 1, figsize=(7.2, 6.0), sharex=True)
    paineis(fig, eixos, I, C, inc, obs, 0, SEMANAS)
    fig.align_ylabels(eixos)
    fig.savefig(saida / "fig-sir-solucao.pdf")
    plt.close(fig)

    # ---- figura 2: primeiras 78 semanas, com os picos marcados ----------
    fig, eixos = plt.subplots(3, 1, figsize=(7.2, 6.0), sharex=True)
    paineis(fig, eixos, I, C, inc, obs, 0, 78, marcar=True)
    fig.align_ylabels(eixos)
    fig.savefig(saida / "fig-sir-solucao-zoom.pdf")
    plt.close(fig)

    # ---- números de apoio ------------------------------------------------
    L = ["FIGURA DA SOLUÇÃO DO SIR — números de apoio", ""]
    L.append(f"C ao final das {SEMANAS} semanas : {C[-1]:,.0f} infecções acumuladas"
             .replace(",", "."))
    L.append(f"razão C_final / N                : {C[-1] / N:.2f}")
    L.append(f"I máximo                         : {I.max():.1f} na semana {int(np.argmax(I))}")
    L.append(f"incidência máxima                : {inc.max():.1f} na semana {int(np.argmax(inc))}")
    L.append(f"razão média I / incidência       : {np.mean(I[40:500] / inc[40:500]):.2f}"
             f"   (1/gamma = {1/GAMMA:.0f} semanas)")
    kI1, kY1 = int(np.argmax(I[:52])), int(np.argmax(inc[:52]))
    L.append(f"ano 1: pico de y na semana {kY1}, pico de I na semana {kI1} "
             f"(defasagem {kI1 - kY1} semanas)")
    L.append(f"semanas com dI < 0               : {int((np.diff(I) < 0).sum())} de {SEMANAS}")
    txt = "\n".join(L)
    (saida / "resumo-figura-solucao.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
