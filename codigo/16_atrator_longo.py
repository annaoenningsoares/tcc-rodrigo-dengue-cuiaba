# -*- coding: utf-8 -*-
"""
16_atrator_longo.py — projeção de 1000 anos: a convergência para o atrator.

MOTIVO: com 60 e 200 anos o transiente ainda não terminou. O tempo de
amortecimento do SIR com demografia é 2/(mu*R0) — 112 anos para o ajuste
oficial e 145 para o ajuste em casos —, e convergir de fato exige várias
vezes isso. Aqui vão 1000 anos, o suficiente para o sistema assentar.

Como 52.000 semanas viram um borrão se plotadas cru, a figura mostra o
ENVELOPE: máximo e mínimo de cada ano. O terceiro painel mostra a razão
máx/mín, que é a "sazonalidade relativa", e verifica que ela converge.

Verificações embutidas:
  - o nível final é comparado ao equilíbrio endêmico analítico;
  - testa-se se o atrator é um ciclo ANUAL simples (período 1) comparando
    dois anos consecutivos no fim da simulação.

ISTO NÃO É PREVISÃO. Mil anos de população constante, sem sorotipos, sem
intervenção e sem mudança climática não descrevem Cuiabá — descrevem o
modelo. O valor do exercício é entender a estrutura.

Nada é reajustado; o conjunto de teste não é lido.

Saída: fig-atrator-longo.pdf + relatório no terminal.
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
ANOS = 1000
SEM = ANOS * 52

AJUSTES = {
    "log":   dict(b0=0.3428, b1=0.3355, phi=5.44, s0=0.7188, i0=2.721e-4,
                  cor="#1f77b4", ls="-", rot="resíduo em escala log (oficial)"),
    "casos": dict(b0=0.2650, b1=0.2503, phi=2.14, s0=0.9500, i0=2.779e-4,
                  cor="#d62728", ls="--", rot="resíduo em casos"),
}


def campo(t, estado, b0, b1, phi):
    S, I, R, C = estado
    b = b0 * (1.0 + b1 * np.cos(2.0 * np.pi * (t - phi) / 52.0))
    forca = b * S * I / N
    return [MU * N - forca - MU * S, forca - (GAMMA + MU) * I,
            GAMMA * I - MU * R, forca]


def simular(p, n_sem):
    S0, I0 = p["s0"] * N, p["i0"] * N
    sol = solve_ivp(campo, (0.0, float(n_sem)),
                    [S0, I0, max(N - S0 - I0, 0.0), 0.0],
                    t_eval=np.arange(n_sem + 1, dtype=float),
                    args=(p["b0"], p["b1"], p["phi"]),
                    method="LSODA", rtol=1e-9, atol=1e-6, max_step=2.0)
    assert sol.success, sol.message
    return np.diff(sol.y[3]), sol.y[0][:-1] / N


def endemico(p):
    r0 = p["b0"] / (GAMMA + MU)
    s_eq = 1.0 / r0
    i_eq = MU * (1.0 - s_eq) / (GAMMA + MU)
    return r0, s_eq, (GAMMA + MU) * i_eq * N, 2.0 / (MU * r0) / 52.0


def main():
    print(f"Projeção de {ANOS} anos ({SEM:,} semanas). NÃO é previsão.\n"
          .replace(",", "."))
    res = {}
    for k, p in AJUSTES.items():
        inc, s = simular(p, SEM)
        bloco = inc.reshape(ANOS, 52)
        mx, mn, med = bloco.max(1), bloco.min(1), bloco.mean(1)
        r0, s_eq, inc_eq, t_am = endemico(p)
        # o atrator é um ciclo anual simples? compara os dois últimos anos
        a, b = bloco[-2], bloco[-1]
        desvio = float(np.max(np.abs(a - b)) / max(np.max(b), 1e-12))
        res[k] = dict(inc=inc, mx=mx, mn=mn, med=med, s=s, r0=r0, s_eq=s_eq,
                      inc_eq=inc_eq, t_am=t_am, desvio=desvio, **p)

    rot = [("R0", "r0", "{:.3f}"),
           ("tempo de amortecimento (anos)", "t_am", "{:.0f}"),
           ("S*/N analítico", "s_eq", "{:.4f}")]
    print(f"{'':38s} {'log':>13s} {'casos':>13s}")
    for r, ch, f in rot:
        print(f"{r:38s} {f.format(res['log'][ch]):>13s} "
              f"{f.format(res['casos'][ch]):>13s}")
    for r, val in (("S/N ao fim", lambda d: d["s"][-1]),
                   ("incidência média no ano 1000", lambda d: d["med"][-1]),
                   ("incidência de equilíbrio (analít.)", lambda d: d["inc_eq"]),
                   ("razão máx/mín no ano 1000", lambda d: d["mx"][-1]/d["mn"][-1]),
                   ("mín anual no ano 1000", lambda d: d["mn"][-1])):
        print(f"{r:38s} {val(res['log']):13.4f} {val(res['casos']):13.4f}")

    print()
    for k in ("log", "casos"):
        d = res[k]
        print(f"[{k}] diferença relativa entre os anos 999 e 1000: "
              f"{d['desvio']:.2e}  ->  "
              f"{'ciclo anual simples (período 1)' if d['desvio'] < 1e-4 else 'NÃO convergiu / período > 1'}")

    # quando cada um chega a 1% do nível assintótico
    print()
    for k in ("log", "casos"):
        d = res[k]
        alvo = d["med"][-1]
        dentro = np.abs(d["med"] - alvo) / alvo < 0.01
        # primeiro ano a partir do qual fica sempre dentro de 1%
        ano = next((i for i in range(ANOS) if dentro[i:].all()), None)
        print(f"[{k}] entra em 1% do nível final no ano {ano} "
              f"({ano/d['t_am']:.1f} tempos de amortecimento)")

    # ---- figura -----------------------------------------------------------
    anos = np.arange(ANOS) + 0.5
    fig, eixos = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    for k in ("log", "casos"):
        d = res[k]
        eixos[0].fill_between(anos, d["mn"], d["mx"], color=d["cor"],
                              alpha=0.22, lw=0)
        eixos[0].plot(anos, d["mx"], color=d["cor"], ls=d["ls"], lw=1.0)
        eixos[0].plot(anos, d["mn"], color=d["cor"], ls=d["ls"], lw=1.0)
        eixos[0].axhline(d["inc_eq"], color=d["cor"], lw=0.8, ls=":")
        eixos[1].plot(anos, d["s"].reshape(ANOS, 52).mean(1), color=d["cor"],
                      ls=d["ls"], lw=1.0)
        eixos[1].axhline(d["s_eq"], color=d["cor"], lw=0.8, ls=":")
        eixos[2].plot(anos, d["mx"] / d["mn"], color=d["cor"], ls=d["ls"],
                      lw=1.0)

    eixos[0].set_yscale("log")
    eixos[0].set_ylabel(r"$\hat{y}_k=C(k{+}1)-C(k)$" "\nenvelope anual (log)")
    eixos[1].set_ylabel("fração de suscetíveis\nmédia anual  $S/N$")
    eixos[2].set_ylabel("razão máx/mín do ano\n(sazonalidade relativa)")
    eixos[2].set_xlabel("anos desde o início da série (2014)")
    eixos[2].set_xlim(0, ANOS)
    for ax in eixos:
        ax.grid(alpha=0.25, lw=0.5)
        ax.axvspan(0, 661 / 52.0, color="0.85", zorder=0)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=AJUSTES[k]["cor"], ls=AJUSTES[k]["ls"], lw=1.2,
                label=AJUSTES[k]["rot"]) for k in AJUSTES]
    h += [Line2D([], [], color="0.4", ls=":", lw=1.0,
                 label="equilíbrio endêmico analítico"),
          Patch(facecolor="0.85", label="janela com dados (2014–2026)")]
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.legend(handles=h, frameon=False, fontsize=9, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(SAIDA / "fig-atrator-longo.pdf", format="pdf")
    print(f"\nfigura: {SAIDA / 'fig-atrator-longo.pdf'}")


if __name__ == "__main__":
    main()
