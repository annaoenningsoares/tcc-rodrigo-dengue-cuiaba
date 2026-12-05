# -*- coding: utf-8 -*-
"""
Figura de acompanhamento: o SIR com os parâmetros da FASE 4 (ajustados em
2014-2023) projetado sem reajuste até 2026, contra os casos notificados.

NÃO reajusta nada. Os cinco parâmetros são os da fase 4, congelados.
A linha vertical marca o fim da janela de ajuste; tudo à direita é projeção.

Uso: python 09_figura_projecao2026.py --saida /home/claude/fig-sir
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

BETA0, BETA1, PHI = 0.3428, 0.3355, 5.44      # fase 4 — congelados
S0F, I0F = 0.7188, 2.721e-4
GAMMA, MU = 1.0 / 4.0, 1.0 / (76.6 * 52.18)
N = 624978
FIM_AJUSTE = 522                               # semanas usadas no ajuste
DESCARTE = 4                                   # atraso de notificação

COR_OBS, COR_MOD, COR_ALT = "#52514e", "#2a78d6", "#eb6834"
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


def campo(t, y):
    S, I, R, C = y
    b = BETA0 * (1.0 + BETA1 * np.cos(2.0 * np.pi * (t - PHI) / 52.0))
    f = b * S * I / N
    return [MU * N - f - MU * S, f - (GAMMA + MU) * I, GAMMA * I - MU * R, f]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="/home/claude/fase3b/chuva/base_completa.csv")
    p.add_argument("--saida", default="/home/claude/fig-sir")
    a = p.parse_args()
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(a.base, parse_dates=["data_iniSE"]).sort_values("data_iniSE")
    base = base.iloc[:len(base) - DESCARTE]
    obs = base["casos_est"].to_numpy()
    datas = base["data_iniSE"].to_numpy()
    n = len(obs)

    t_eval = np.arange(0.0, n + 1.0)
    sol = solve_ivp(campo, (0.0, float(n)),
                    [S0F * N, I0F * N, N - S0F * N - I0F * N, 0.0],
                    t_eval=t_eval, method="LSODA", rtol=1e-7, atol=1e-4,
                    max_step=2.0)
    if not sol.success:
        raise SystemExit("integração falhou")
    mod = np.diff(sol.y[3])

    corte = datas[FIM_AJUSTE]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)

    for ax in (ax1, ax2):
        ax.axvspan(datas[0], corte, color=GRADE, alpha=0.35, lw=0)
        ax.plot(datas, obs, color=COR_OBS, linewidth=0.8, label="casos notificados")
        ax.plot(datas, mod, color=COR_MOD, linewidth=1.4,
                label="SIR (parâmetros da fase 4)")
        ax.axvline(corte, color=COR_ALT, linewidth=1.0)
        limpa(ax)

    ax1.set_ylabel("casos por semana")
    ax1.set_ylim(0, max(obs.max(), mod.max()) * 1.18)
    ax1.legend(loc="upper left", ncol=2)
    ax1.annotate("janela de ajuste (2014\u20132023)",
                 (datas[FIM_AJUSTE // 2], ax1.get_ylim()[1] * 0.78),
                 ha="center", fontsize=8, color=TINTA_2)
    ax1.text(0.985, 0.60, "projeção,\nsem reajuste", transform=ax1.transAxes,
             ha="right", va="top", fontsize=8, color=COR_ALT, linespacing=1.3)

    ax2.set_yscale("log")
    ax2.set_ylim(1, max(obs.max(), mod.max()) * 3)
    ax2.set_ylabel("casos por semana (log)")
    ax2.set_xlabel("semana epidemiológica")

    fig.align_ylabels((ax1, ax2))
    fig.savefig(saida / "fig-sir-projecao-2026.pdf")
    plt.close(fig)

    # ---- números de apoio ----------------------------------------------
    proj_mod, proj_obs = mod[FIM_AJUSTE:], obs[FIM_AJUSTE:]
    L = ["PROJEÇÃO DO SIR DA FASE 4 ATÉ 2026 — sem reajuste", ""]
    L.append(f"semanas totais               : {n}  (últimas {DESCARTE} descartadas)")
    L.append(f"fim da janela de ajuste      : {pd.Timestamp(corte).date()} (semana {FIM_AJUSTE})")
    L.append(f"semanas de projeção          : {len(proj_mod)}")
    L.append("")
    L.append(f"pico do modelo na projeção   : {proj_mod.max():.1f} "
             f"(semana {FIM_AJUSTE + int(np.argmax(proj_mod))})")
    L.append(f"pico observado na projeção   : {proj_obs.max():.0f} "
             f"(semana {FIM_AJUSTE + int(np.argmax(proj_obs))})")
    L.append(f"razão pico obs/modelo        : {proj_obs.max()/proj_mod.max():.1f}x")
    L.append("")
    L.append(f"média semanal modelo (proj.) : {proj_mod.mean():.1f}")
    L.append(f"média semanal observada      : {proj_obs.mean():.1f}")
    L.append(f"total modelo (proj.)         : {proj_mod.sum():.0f}")
    L.append(f"total observado (proj.)      : {proj_obs.sum():.0f}")
    L.append("")
    for ano in (2024, 2025, 2026):
        m = pd.DatetimeIndex(datas).year == ano
        if m.sum():
            L.append(f"{ano}: observado total {obs[m].sum():6.0f} pico {obs[m].max():5.0f}"
                     f"   |   modelo total {mod[m].sum():6.0f} pico {mod[m].max():5.1f}")
    txt = "\n".join(L)
    (saida / "resumo-projecao-2026.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
