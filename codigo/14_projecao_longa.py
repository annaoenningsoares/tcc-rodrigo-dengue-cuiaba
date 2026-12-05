# -*- coding: utf-8 -*-
"""
14_projecao_longa.py — comportamento assintótico dos dois ajustes do SIR.

MOTIVO: Anna notou que a curva do ajuste em casos perde amplitude ao longo
do tempo. Este script projeta os dois conjuntos de parâmetros por 200 anos
para mostrar para onde cada um converge, e compara o resultado numérico
com o equilíbrio endêmico calculado analiticamente.

ISTO NÃO É PREVISÃO. É exploração do comportamento do modelo com os
parâmetros congelados. Nenhuma leitura epidemiológica de 2100 é válida:
população constante, sem sorotipos, sem mudança de comportamento, sem
intervenção, sem mudança climática. Serve para entender a ESTRUTURA do
modelo, não o futuro de Cuiabá.

Parâmetros: os dois ajustes da fase 4 / do script 13, congelados.
Nada é reajustado e o conjunto de teste não é lido.

Saída: fig-projecao-longa.pdf + números no terminal.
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
ANOS = 200
SEM = int(ANOS * 52)

# Os dois ajustes (script 13; o primeiro é o oficial da fase 4).
AJUSTES = {
    "log":   dict(b0=0.3428, b1=0.3355, phi=5.44, s0=0.7188, i0=2.721e-4,
                  cor="#1f77b4", ls="-",  rot="ajustado em escala log (oficial)"),
    "casos": dict(b0=0.2650, b1=0.2503, phi=2.14, s0=0.9500, i0=2.779e-4,
                  cor="#d62728", ls="--", rot="ajustado em casos (ilustração)"),
}


def campo(t, estado, b0, b1, phi):
    S, I, R, C = estado
    b = b0 * (1.0 + b1 * np.cos(2.0 * np.pi * (t - phi) / 52.0))
    forca = b * S * I / N
    return [MU * N - forca - MU * S, forca - (GAMMA + MU) * I,
            GAMMA * I - MU * R, forca]


def integrar(p, n_sem):
    S0, I0 = p["s0"] * N, p["i0"] * N
    grade = np.arange(n_sem + 1, dtype=float)
    sol = solve_ivp(campo, (0.0, float(n_sem)),
                    [S0, I0, max(N - S0 - I0, 0.0), 0.0],
                    t_eval=grade, args=(p["b0"], p["b1"], p["phi"]),
                    method="LSODA", rtol=1e-8, atol=1e-6, max_step=2.0)
    assert sol.success, sol.message
    inc = np.diff(sol.y[3])                 # incidência semanal
    return inc, sol.y[0][:-1] / N           # e a fração de suscetíveis


def analitico(p):
    """Equilíbrio endêmico do SIR com demografia, para beta MÉDIO (b1 ignorado).

    dI/dt = 0  ->  S*/N = (gamma+mu)/beta0 = 1/R0
    dS/dt = 0  ->  I*/N = mu (1 - 1/R0) / (gamma+mu)
    incidência semanal no equilíbrio = (gamma+mu) I*
    """
    r0 = p["b0"] / (GAMMA + MU)
    s_eq = 1.0 / r0
    i_eq = MU * (1.0 - s_eq) / (GAMMA + MU)
    inc_eq = (GAMMA + MU) * i_eq * N
    # tempo de amortecimento e período intrínseco (Keeling & Rohani, cap. 2)
    t_amort = 2.0 / (MU * r0) / 52.0                       # anos
    idade_media = 1.0 / (MU * (r0 - 1.0))                  # semanas
    periodo = 2 * np.pi * np.sqrt(idade_media / (GAMMA + MU)) / 52.0   # anos
    return r0, s_eq, inc_eq, t_amort, periodo


def main():
    print(f"Projeção de {ANOS} anos ({SEM} semanas), parâmetros congelados.")
    print("NÃO é previsão — é o comportamento assintótico do modelo.\n")

    res = {}
    for k, p in AJUSTES.items():
        inc, s = integrar(p, SEM)
        r0, s_eq, inc_eq, t_am, per = analitico(p)
        res[k] = dict(inc=inc, s=s, r0=r0, s_eq=s_eq, inc_eq=inc_eq,
                      t_am=t_am, per=per, **p)

    rot = ["R0", "S*/N analítico", "S/N ao fim da simulação",
           "incidência de equilíbrio (casos/sem)",
           "incidência média no último ano", "amplitude no 1o ano (máx/mín)",
           "amplitude no último ano (máx/mín)",
           "tempo de amortecimento (anos)", "período intrínseco (anos)"]
    print(f"{'':40s} {'log':>14s} {'casos':>14s}")
    for i, r in enumerate(rot):
        v = []
        for k in ("log", "casos"):
            d = res[k]
            pri, ult = d["inc"][:52], d["inc"][-52:]
            val = [d["r0"], d["s_eq"], d["s"][-1], d["inc_eq"], ult.mean(),
                   pri.max() / max(pri.min(), 1e-9),
                   ult.max() / max(ult.min(), 1e-9), d["t_am"], d["per"]][i]
            v.append(f"{val:,.2f}" if abs(val) >= 1 else f"{val:.4f}")
        print(f"{r:40s} {v[0]:>14s} {v[1]:>14s}")

    # ---- figura -----------------------------------------------------------
    anos = np.arange(SEM) / 52.0
    fig, eixos = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for k in ("log", "casos"):
        d = res[k]
        eixos[0].plot(anos, np.clip(d["inc"], 1e-3, None), color=d["cor"],
                      ls=d["ls"], lw=0.7, label=d["rot"])
        eixos[0].axhline(d["inc_eq"], color=d["cor"], lw=0.8, ls=":", alpha=0.8)
        eixos[1].plot(anos, d["s"], color=d["cor"], ls=d["ls"], lw=0.9)
        eixos[1].axhline(d["s_eq"], color=d["cor"], lw=0.8, ls=":", alpha=0.8)

    for ax in eixos:
        ax.axvspan(0, 661 / 52.0, color="0.90", zorder=0)
        ax.grid(alpha=0.25, lw=0.5)
    eixos[0].set_yscale("log")
    eixos[0].set_ylabel("casos por semana  (eixo log)")
    eixos[1].set_ylabel("fração de suscetíveis  $S(t)/N$")
    eixos[1].set_xlabel("anos desde o início da série (2014)")
    eixos[1].set_xlim(0, ANOS)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=AJUSTES[k]["cor"], ls=AJUSTES[k]["ls"],
                      lw=1.2, label=AJUSTES[k]["rot"]) for k in AJUSTES]
    handles += [Line2D([], [], color="0.4", ls=":", lw=1.0,
                       label="equilíbrio endêmico analítico"),
                Patch(facecolor="0.90", label="janela com dados (2014–2026)")]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, frameon=False, fontsize=9, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(SAIDA / "fig-projecao-longa.pdf", format="pdf")
    print(f"\nfigura: {SAIDA / 'fig-projecao-longa.pdf'}")


if __name__ == "__main__":
    main()
