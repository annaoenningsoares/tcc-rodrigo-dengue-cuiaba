# -*- coding: utf-8 -*-
"""
24_risco_por_temporada.py — dá para prever o tamanho da temporada?

DUAS FORMULACOES, ambas no nivel da TEMPORADA (SE 1 a 26, que e' onde cai
a onda em Cuiaba):

  (A) IDEIA DE ANNA — associar o total da temporada ao clima daquele ano.
      Preditores: chuva acumulada, temperatura media e umidade media da
      estacao chuvosa ANTERIOR (SE 40-52 do ano anterior), que e' o unico
      recorte estritamente anterior a onda.

  (B) ALTERNATIVA — prever o tamanho da temporada pelo seu proprio INICIO.
      Preditor: casos acumulados ate a SE 8 ou a SE 10.

ARMADILHA CENTRAL, E ELA QUASE PASSOU. O acumulado inicial FAZ PARTE do
total da temporada. Correlacionar acum10 com o total da' r = 0,81, e isso
e' quase todo tautologia. A formulacao honesta preve apenas o que vem
DEPOIS: acum10 contra a soma das SE 11 a 26. Este script reporta as duas
para deixar a diferenca visivel.

n = 12 temporadas. Com esse tamanho, a faixa ingenua de significancia e'
+-0,57: so correlacoes muito fortes seriam detectaveis.

PROTOCOLO. Agregacao descritiva sobre a serie inteira; nenhum modelo e'
ajustado nem substituido. O conjunto de teste nao e' avaliado.
"""

import numpy as np
import pandas as pd
from pathlib import Path

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
FIM_ONDA = 26          # a onda cai entre as SE 1 e 26 em todos os 13 anos


def main():
    d = pd.read_csv(ENTRADA)
    d["ano"] = d["SE"] // 100
    d["semana"] = d["SE"] % 100          # 'sem' colidiria com DataFrame.sem()

    completos = d[d["semana"] <= FIM_ONDA].groupby("ano")["casos_est"].size()
    anos = completos[completos >= FIM_ONDA].index

    linhas = []
    for a in anos:
        s = d[d["ano"] == a]
        reg = {"ano": a,
               "total": s[s["semana"] <= FIM_ONDA]["casos_est"].sum(),
               "pico": s[s["semana"] <= FIM_ONDA]["casos_est"].max()}
        reg["sem_pico"] = int(s.loc[s[s["semana"] <= FIM_ONDA]["casos_est"].idxmax(),
                                    "semana"])
        for k in (8, 10):
            reg[f"acum{k}"] = s[s["semana"] <= k]["casos_est"].sum()
            reg[f"resto{k}"] = s[(s["semana"] > k) &
                                 (s["semana"] <= FIM_ONDA)]["casos_est"].sum()
        linhas.append(reg)
    t = pd.DataFrame(linhas).set_index("ano")

    # clima da estação chuvosa anterior — indexado pela temporada seguinte
    pre = d[d["semana"] >= 40].groupby("ano").agg(
        chuva=("chuva_semana", "sum"), temp=("tempmed", "mean"),
        umid=("umidmed", "mean"))
    pre.index = pre.index + 1
    t = t.join(pre, how="inner").dropna()

    lim = 1.96 / np.sqrt(len(t))
    print(f"n = {len(t)} temporadas   |   faixa ingênua: ±{lim:.3f}\n")
    print(t.round(1).to_string())

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1])

    print("\n(A) CLIMA DA ESTAÇÃO CHUVOSA ANTERIOR -> log(total da temporada)")
    for c in ("chuva", "temp", "umid"):
        r = corr(t[c], np.log(t["total"]))
        print(f"    {c:6s} r = {r:+.3f}   r² = {r*r*100:4.1f}%"
              f"{'   <-- fora da faixa' if abs(r) > lim else ''}")

    print("\n(B) INÍCIO DA TEMPORADA -> total  [COM TAUTOLOGIA — não usar]")
    for k in (8, 10):
        r = corr(np.log(t[f"acum{k}"]), np.log(t["total"]))
        print(f"    acum até SE {k:2d}  r = {r:+.3f}   r² = {r*r*100:4.1f}%")
    print("    (inflado: o acumulado é PARTE do total)")

    print("\n(B') INÍCIO DA TEMPORADA -> o que vem DEPOIS  [formulação honesta]")
    for k in (8, 10):
        r = corr(np.log(t[f"acum{k}"]), np.log(t[f"resto{k}"]))
        print(f"    acum até SE {k:2d} -> SE {k+1}–{FIM_ONDA}:  r = {r:+.3f}"
              f"   r² = {r*r*100:4.1f}%"
              f"{'   <-- fora da faixa' if abs(r) > lim else ''}")

    print("\nCLASSIFICAÇÃO acima/abaixo da mediana, deixando-um-ano-de-fora:")
    for k in (8, 10):
        acertos = 0
        for a in t.index:
            tr = t.drop(a)
            prev = t.loc[a, f"acum{k}"] > np.median(tr[f"acum{k}"])
            real = t.loc[a, f"resto{k}"] > np.median(tr[f"resto{k}"])
            acertos += int(prev == real)
        print(f"    usando SE 1–{k:2d}: {acertos} de {len(t)} corretas "
              f"(acaso: {len(t)//2})")

    print("\nSEMANA DO PICO por temporada:",
          ", ".join(f"{a}:{int(r.sem_pico)}" for a, r in t.iterrows()))


if __name__ == "__main__":
    main()
