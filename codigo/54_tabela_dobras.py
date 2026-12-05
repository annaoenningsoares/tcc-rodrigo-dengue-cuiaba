"""
54_tabela_dobras.py — tabela do desempenho nas sete dobras de origem móvel (2017–2023) para os
modelos da Tabela 2 do TCC: RMSE mediano, mediana da razão RMSE/RMSE da persistência
(calculada dobra a dobra) e número de dobras em que o modelo vence a persistência.

Nenhum modelo é reajustado: só lê resultados já registrados.
  tabela_rmse_dobras.csv  persistência, sazonal-ingênuo, climatologia (script 25)
  tabela_sir_dobras.csv   SIR sazonal (script 36)
  tabela_v1_clima.csv     florestas original, original com clima, V1, V1 com clima (script 38)
  tabela_combinacao.csv   V1 + persistência, peso 0,5 (script 33)

Confere as vitórias já citadas no texto (original 3/7 e V1 5/7 em h=4; combinação 5/7 e 6/7).

Uso: python 54_tabela_dobras.py PASTA_DE_RESULTADOS
"""
import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1])
DOBRAS = r"20(1[7-9]|2[0-3])"                       # 2017 a 2023 (sem a janela 2022–2023)


def dobras(arq):
    t = pd.read_csv(R / arq)
    return t[t["janela"].astype(str).str.fullmatch(DOBRAS)]


d, s, v = dobras("tabela_rmse_dobras.csv"), dobras("tabela_sir_dobras.csv"), dobras("tabela_v1_clima.csv")
c = dobras("tabela_combinacao.csv")
c = c[c["floresta_de"] == "V1"]

ORDEM = ["Persistência", "Sazonal-ingênuo", "Climatologia semanal", "SIR sazonal",
         "Floresta original", "Original com clima", "V1", "V1 com clima", "V1 + persistência"]
res = {m: [] for m in ORDEM}
for h in (1, 4):
    D, S, V, C = (x[x["h"] == h].set_index("janela") for x in (d, s, v, c))
    P = D["Persistência"]
    series = {"Persistência": P, "Sazonal-ingênuo": D["Sazonal-ingênuo"],
              "Climatologia semanal": D["Climatologia"], "SIR sazonal": S["RMSE_SIR sazonal"],
              "Floresta original": V["Atual"], "Original com clima": V["Atual com clima"],
              "V1": V["V1"], "V1 com clima": V["V1 com clima"], "V1 + persistência": C["RMSE_w0.5"]}
    for m, x in series.items():
        assert len(x) == 7, (m, h)
        res[m].append((x.median(), (x / P).median(), int((x < P).sum())))

assert res["Floresta original"][1][2] == 3 and res["V1"][1][2] == 5
assert res["V1 + persistência"][0][2] == 5 and res["V1 + persistência"][1][2] == 6

br = lambda v, k: f"{v:.{k}f}".replace(".", ",")
for m in ORDEM:
    cel = []
    for rm, rp, vit in res[m]:
        cel += [br(rm, 1), br(rp, 2), "--" if m == "Persistência" else f"{vit}/7"]
    print(f"{m} & " + " & ".join(cel) + r"\\")
