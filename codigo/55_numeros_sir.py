#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
55_numeros_sir.py — números derivados do SIR sazonal citados nas Seções 2.3 e 3.2 do TCC.

O QUE FAZ
    Refaz o ajuste da fase 4 (script 04, mesmas funções, mesmos limites, partidas B e C,
    que são as que chegaram ao ótimo) e, a partir dele, calcula:
      - a trajetória da fração de suscetíveis S(t)/N no período de treino (2014–2023);
      - quanto os nascimentos repõem e quanto as infecções consomem, em % de N;
      - o número de reprodução efetivo, Re = R0 [1 + beta1 cos(...)] S/N, no vale,
        no pico e na média do ciclo, com S/N aproximado por 0,72 (como no texto).
    Não é um experimento novo: nada é escolhido aqui, só se registram em arquivo números
    que antes eram calculados a partir do ajuste da fase 4 sem ficar gravados.

CONFERÊNCIA
    O SQR do ajuste precisa reproduzir o da fase 4 (314,76) com tolerância de 0,01;
    caso contrário, a execução para.

USO
    python 55_numeros_sir.py PASTA
    PASTA contém dengue_cuiaba_semanal_corrigido.csv e 04_sir_sazonal.py.
    A saída vai para PASTA/resumo-numeros-sir.txt.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

PASTA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

# ---- reaproveita as funções do script 04, sem copiá-las -------------------------------
spec = importlib.util.spec_from_file_location("sir04", PASTA / "04_sir_sazonal.py")
sir04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sir04)
GAMMA, MU = sir04.GAMMA_PADRAO, sir04.MU

# ---- mesmos dados de treino da fase 4 -------------------------------------------------
base = pd.read_csv(PASTA / "dengue_cuiaba_semanal_corrigido.csv",
                   parse_dates=["data_iniSE"]).sort_values("SE")
base["ano"] = base["SE"] // 100
treino = base[base["ano"] <= sir04.ANO_FIM_TREINO].reset_index(drop=True)
N = float(treino["pop"].mean())
semanas = np.arange(len(treino), dtype=float)
y_obs = treino["casos_est"].to_numpy(dtype=float)

# ---- ajuste: as duas partidas que chegaram ao ótimo na fase 4 --------------------------
partidas = [("B (phi=13, beta alto)", [1.20, 0.80, 13.0, 0.10, 1e-4]),
            ("C (phi=13, S0 grande)", [0.35, 0.30, 13.0, 0.70, 1e-6])]
melhor = sir04.ajustar(semanas, y_obs, GAMMA, N, partidas)[0]
beta0, beta1, phi, s0f, i0f = melhor["x"]
assert abs(melhor["sqr"] - 314.76) < 0.01, f"SQR {melhor['sqr']:.2f} não reproduz a fase 4"

# ---- trajetória de S(t)/N e balanço de nascimentos e infecções -------------------------
S0, I0 = s0f * N, i0f * N
sol = solve_ivp(sir04.campo, (semanas[0], semanas[-1] + 1.0),
                [S0, I0, max(N - S0 - I0, 0.0), 0.0],
                t_eval=np.append(semanas, semanas[-1] + 1.0),
                args=(beta0, beta1, phi, GAMMA, N),
                method="LSODA", rtol=1e-7, atol=1e-4, max_step=2.0)
s_frac = sol.y[0] / N
duracao = semanas[-1] + 1.0 - semanas[0]          # semanas integradas
nascimentos = MU * N * duracao / N                 # entradas em S, em fração de N
infeccoes = sol.y[3][-1] / N                       # infecções do modelo, em fração de N
notificados = y_obs.sum() / N                      # casos observados no treino, em fração de N

# ---- números de reprodução ------------------------------------------------------------
R0 = beta0 / (GAMMA + MU)
S_APROX = 0.72                                     # valor usado no texto (Equação 6)
re_vale, re_pico = R0 * (1 - beta1) * S_APROX, R0 * (1 + beta1) * S_APROX
re_medio = R0 * S_APROX                            # a média do cosseno no ciclo é zero

L = ["NÚMEROS DERIVADOS DO SIR SAZONAL (Seções 2.3 e 3.2 do TCC)", "",
     f"Ajuste refeito (partida {melhor['partida']}): SQR {melhor['sqr']:.2f} "
     f"(fase 4: 314,76)",
     f"  beta0 {beta0:.4f}  beta1 {beta1:.4f}  phi {phi:.2f}  S0/N {s0f:.4f}  "
     f"I0/N {i0f:.3e}", "",
     "FRAÇÃO DE SUSCETÍVEIS S(t)/N NO TREINO (2014–2023)",
     f"  início {s_frac[0]:.5f}   fim {s_frac[-1]:.5f}   "
     f"mínimo {s_frac.min():.5f} (semana {int(np.argmin(s_frac))} do treino)   "
     f"máximo {s_frac.max():.5f}",
     f"  nascimentos repõem {100 * nascimentos:.1f}% de N; "
     f"infecções do modelo consomem {100 * infeccoes:.1f}% de N",
     f"  (casos notificados no treino: {y_obs.sum():.0f}, isto é, {100 * notificados:.1f}% de N)",
     "",
     "NÚMEROS DE REPRODUÇÃO",
     f"  R0 = beta0/(gamma+mu) = {R0:.3f}",
     f"  Re com S/N = {S_APROX}: vale {re_vale:.2f}   pico {re_pico:.2f}   "
     f"média no ciclo {re_medio:.3f}"]
texto = "\n".join(L)
print(texto)
(PASTA / "resumo-numeros-sir.txt").write_text(texto + "\n", encoding="utf-8")
