# -*- coding: utf-8 -*-
"""
13_escala_objetivo.py — o que muda no ajuste do SIR se a funcao-objetivo
                        estiver em casos (escala original) em vez de log.

MOTIVO: Anna perguntou se a escala natural "acertaria melhor os picos".
Este script mede, em vez de supor. Reajusta a fase 4 duas vezes, com as
mesmas seis partidas e os mesmos limites, trocando apenas o residuo.

IMPORTANTE — PROTOCOLO: isto e' ILUSTRACAO, nao recalibracao. Usa somente
o periodo de treino (2014-2023). O conjunto de teste (2024 em diante) nao
e' lido, nao e' avaliado e nenhum modelo reportado e' substituido. O ajuste
oficial continua sendo o da escala log, SQR = 314,76.

Semente: nao ha nada aleatorio; as seis partidas sao deterministas.

Saida: tabela comparativa no terminal + figura fig-escala-objetivo.pdf
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path("/home/claude")

MU = 1.0 / (76.6 * 52.18)
GAMMA = 1.0 / 4.0
ANO_FIM_TREINO = 2023

LIMITES = ([0.05, 0.0, -26.0, 1e-4, 1e-9],
           [3.00, 0.99, 26.0, 0.95, 1e-2])

PARTIDAS = [
    ("A (phi=13, base da fase 3a)", [0.5, 0.3, 13.0, 0.50, 1e-4]),
    ("B (phi=13, beta alto)",       [1.5, 0.3, 13.0, 0.50, 1e-4]),
    ("C (phi=13, S0 grande)",       [0.5, 0.3, 13.0, 0.90, 1e-4]),
    ("D (phi=0)",                   [0.5, 0.3,  0.0, 0.50, 1e-4]),
    ("E (phi=26, oposto)",          [0.5, 0.3, 26.0, 0.50, 1e-4]),
    ("F (sazonalidade fraca)",      [0.5, 0.05, 13.0, 0.50, 1e-4]),
]


def campo(t, estado, beta0, beta1, phi, gamma, N):
    S, I, R, C = estado
    b = beta0 * (1.0 + beta1 * np.cos(2.0 * np.pi * (t - phi) / 52.0))
    forca = b * S * I / N
    return [MU * N - forca - MU * S, forca - (gamma + MU) * I,
            gamma * I - MU * R, forca]


def incidencia(par, semanas, gamma, N):
    beta0, beta1, phi, s0, i0 = par
    S0, I0 = s0 * N, i0 * N
    sol = solve_ivp(campo, (semanas[0], semanas[-1] + 1.0),
                    [S0, I0, max(N - S0 - I0, 0.0), 0.0],
                    t_eval=np.append(semanas, semanas[-1] + 1.0),
                    args=(beta0, beta1, phi, gamma, N),
                    method="LSODA", rtol=1e-7, atol=1e-4, max_step=2.0)
    if not sol.success:
        return None
    return np.diff(sol.y[3])


def faz_residuos(escala):
    """Devolve a funcao de residuo na escala pedida."""
    def r(par, semanas, y_obs, gamma, N):
        inc = incidencia(par, semanas, gamma, N)
        if inc is None or not np.all(np.isfinite(inc)):
            return np.full_like(y_obs, 1e3 if escala == "log" else 1e6)
        inc = np.clip(inc, 0, None)
        if escala == "log":
            return np.log1p(inc) - np.log1p(y_obs)
        return inc - y_obs                      # escala original, em casos
    return r


def ajustar(escala, semanas, y, N):
    res = faz_residuos(escala)
    melhor = None
    for nome, p0 in PARTIDAS:
        try:
            r = least_squares(res, p0, bounds=LIMITES, method="trf",
                              args=(semanas, y, GAMMA, N),
                              xtol=1e-12, ftol=1e-12, max_nfev=4000)
            sqr = float(np.sum(r.fun ** 2))
            if melhor is None or sqr < melhor["sqr"]:
                melhor = {"partida": nome, "x": r.x, "sqr": sqr}
        except Exception:
            continue
    return melhor


SEMANAS_DESCARTADAS = 4          # atraso de notificacao, igual a fase 7


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100

    # AJUSTE: somente treino. PROJECAO: serie inteira, com os mesmos
    # parametros congelados. Nenhum modelo e' reajustado com dado de 2024+.
    tr = b[b["ano"] <= ANO_FIM_TREINO].reset_index(drop=True)
    y = tr["casos_est"].to_numpy(dtype=float)
    semanas = np.arange(len(y), dtype=float)
    N = float(tr["pop"].mean())

    y_all = b["casos_est"].to_numpy(dtype=float)
    sem_all = np.arange(len(y_all), dtype=float)

    print(f"Ajuste  : {len(y)} semanas (2014-{ANO_FIM_TREINO}) | "
          f"N = {N:,.0f}".replace(",", "."))
    print(f"Projeção: {len(y_all)} semanas, até a SE {b['SE'].iloc[-1]}")
    print(f"          (as {SEMANAS_DESCARTADAS} últimas ficam sombreadas — "
          "atraso de notificação)")
    print()

    saidas = {}
    for escala in ("log", "casos"):
        m = ajustar(escala, semanas, y, N)
        inc = np.clip(incidencia(m["x"], semanas, GAMMA, N), 0, None)
        inc_all = np.clip(incidencia(m["x"], sem_all, GAMMA, N), 0, None)
        # As duas metricas, calculadas para os DOIS ajustes, para comparar.
        sqr_log = float(np.sum((np.log1p(inc) - np.log1p(y)) ** 2))
        sqr_cas = float(np.sum((inc - y) ** 2))
        b0, b1, phi, s0, i0 = m["x"]
        saidas[escala] = dict(inc=inc, inc_all=inc_all, b0=b0, b1=b1, phi=phi,
                              s0=s0, i0=i0, r0=b0 / (GAMMA + MU),
                              sqr_log=sqr_log, sqr_cas=sqr_cas,
                              partida=m["partida"])

    print(f"{'':28s} {'ajuste em log':>16s} {'ajuste em casos':>16s}")
    linhas = [("melhor partida", "partida", "{}"),
              ("beta0", "b0", "{:.4f}"), ("beta1", "b1", "{:.4f}"),
              ("phi (semanas)", "phi", "{:.2f}"),
              ("S0/N", "s0", "{:.4f}"), ("I0/N", "i0", "{:.3e}"),
              ("R0", "r0", "{:.3f}"),
              ("SQR na escala log", "sqr_log", "{:,.2f}"),
              ("SQR em casos", "sqr_cas", "{:,.0f}")]
    for rot, ch, fmt in linhas:
        a = fmt.format(saidas["log"][ch]); c = fmt.format(saidas["casos"][ch])
        print(f"{rot:28s} {a:>16s} {c:>16s}")

    # ---- desempenho por temporada -----------------------------------------
    print()
    print("TOTAL POR TEMPORADA — observado x cada ajuste")
    print("(2024 em diante é PROJEÇÃO: parâmetros congelados no treino)")
    print(f"{'ano':>5s} {'obs':>8s} {'log':>8s} {'razao':>6s} "
          f"{'casos':>8s} {'razao':>6s}  origem")
    a = b.copy()
    a["log"] = saidas["log"]["inc_all"]
    a["cas"] = saidas["casos"]["inc_all"]
    g = a.groupby("ano")[["casos_est", "log", "cas"]].sum()
    for ano, r in g.iterrows():
        origem = "ajuste" if ano <= ANO_FIM_TREINO else "PROJEÇÃO"
        obs = r["casos_est"]
        nota = "  (ano incompleto)" if ano == int(a["ano"].iloc[-1]) else ""
        print(f"{ano:5d} {obs:8.0f} {r['log']:8.0f} {r['log']/obs:6.2f} "
              f"{r['cas']:8.0f} {r['cas']/obs:6.2f}  {origem}{nota}")

    # ---- figura ------------------------------------------------------------
    d = a["data_iniSE"]
    corte = a.loc[a["ano"] > ANO_FIM_TREINO, "data_iniSE"].iloc[0]
    ini_desc = d.iloc[-SEMANAS_DESCARTADAS]

    fig, eixos = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, esc in zip(eixos, ("linear", "log")):
        ax.axvspan(corte, d.iloc[-1], color="0.93", zorder=0)
        ax.axvspan(ini_desc, d.iloc[-1], color="#f2d9d9", zorder=0)
        ax.axvline(corte, color="0.45", lw=0.9, ls=":", zorder=1)
        ax.plot(d, y_all, color="0.35", lw=0.9, label="observado", zorder=3)
        ax.plot(d, saidas["log"]["inc_all"], color="#1f77b4", lw=1.3,
                label="ajustado em escala log (oficial)", zorder=4)
        ax.plot(d, saidas["casos"]["inc_all"], color="#d62728", lw=1.3,
                ls="--", label="ajustado em casos (ilustração)", zorder=4)
        ax.set_yscale(esc)
        ax.set_ylabel("casos por semana" + ("  (eixo log)" if esc == "log" else ""))
        ax.grid(alpha=0.25, lw=0.5, zorder=0)
    if eixos[1].get_ylim()[0] <= 0:
        eixos[1].set_ylim(bottom=0.5)

    # Legenda única, fora dos eixos, para não cobrir a série.
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color="0.35", lw=0.9, label="observado"),
        Line2D([], [], color="#1f77b4", lw=1.3,
               label="ajustado em escala log (oficial)"),
        Line2D([], [], color="#d62728", lw=1.3, ls="--",
               label="ajustado em casos (ilustração)"),
        Patch(facecolor="0.93", label="projeção (2024→), fora do ajuste"),
        Patch(facecolor="#f2d9d9",
              label=f"{SEMANAS_DESCARTADAS} últimas semanas (atraso de notificação)"),
    ]
    eixos[1].set_xlabel("semana epidemiológica")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.legend(handles=handles, frameon=False, fontsize=9, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(SAIDA / "fig-escala-objetivo.pdf", format="pdf")
    print(f"\nfigura: {SAIDA / 'fig-escala-objetivo.pdf'}")


if __name__ == "__main__":
    main()
