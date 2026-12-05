#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCC — Modelagem dos casos de dengue em Cuiabá-MT
FASE 1 (correção) — mascarar os valores climáticos interpolados pelo InfoDengue

POR QUE ESTE SCRIPT EXISTE
--------------------------
Nas semanas em que a estação meteorológica falhou, o InfoDengue devolve NaN em
`tempmed`, `tempmax`, `umidmin` e `umidmed`, mas devolve valores em `tempmin` e
`umidmax` — valores que não são medição, e sim interpolação linear entre a
última e a próxima semana com dado real. O padrão é inequívoco: em julho e
agosto de 2016, `tempmin` avança exatamente +0,033333 °C por semana durante seis
semanas seguidas, e `umidmax` recua exatos −0,633333 pontos por semana.

O efeito colateral é perigoso: um relatório de faltantes mostra 0% em `tempmin`
e `umidmax`, o que convida a escolher justamente essas duas colunas. Os modelos
então aprenderiam uma relação suave e falsa exatamente nas semanas em que não
houve medição.

O QUE ESTE SCRIPT FAZ
---------------------
1. marca como ausente (NaN) `tempmin` e `umidmax` nas semanas em que as colunas
   irmãs admitem NaN;
2. cria a coluna `clima_ausente`, booleana, indicando quais semanas não têm
   medição climática de verdade;
3. grava a base corrigida em um arquivo novo, preservando o original.

Este script NÃO imputa nada. A imputação é decisão da Fase 3, e deve ser feita
com o método escolhido lá e relatada no artigo com o número de semanas afetadas.

Uso:
    python 02_corrigir_clima.py                       # usa os caminhos padrão
    python 02_corrigir_clima.py --entrada base.csv --saida base_corrigida.csv

Dependências: pandas
"""

import argparse
from pathlib import Path

import pandas as pd

# Colunas que o InfoDengue preenche por interpolação quando falta medição.
COLUNAS_INTERPOLADAS = ["tempmin", "umidmax"]

# Colunas que admitem o NaN honestamente. Servem de referência: onde estas são
# nulas, não houve medição climática naquela semana.
COLUNAS_REFERENCIA = ["tempmed", "tempmax", "umidmin", "umidmed"]


def marcar_clima_ausente(base):
    """Devolve (base_corrigida, resumo) com os valores interpolados mascarados."""
    base = base.copy()

    # Uma semana é considerada sem medição quando QUALQUER coluna de referência
    # é nula. Na prática as quatro faltam juntas, mas a regra é conservadora de
    # propósito: na dúvida, tratar como ausente.
    sem_medicao = base[COLUNAS_REFERENCIA].isna().any(axis=1)

    resumo = {
        "semanas_sem_medicao": int(sem_medicao.sum()),
        "valores_mascarados": {},
    }

    for coluna in COLUNAS_INTERPOLADAS:
        antes = int(base[coluna].isna().sum())
        base.loc[sem_medicao, coluna] = pd.NA
        depois = int(base[coluna].isna().sum())
        resumo["valores_mascarados"][coluna] = depois - antes

    # Marcador explícito, para a Fase 3 saber quais semanas foram imputadas e
    # para o artigo poder informar o número.
    base["clima_ausente"] = sem_medicao

    return base, resumo


def blocos_contiguos(datas):
    """Agrupa datas semanais em blocos contíguos, para o relato."""
    datas = pd.to_datetime(pd.Series(datas)).sort_values()
    if datas.empty:
        return []
    blocos, inicio, anterior = [], datas.iloc[0], datas.iloc[0]
    for data in datas.iloc[1:]:
        if (data - anterior).days > 7:
            blocos.append((inicio, anterior))
            inicio = data
        anterior = data
    blocos.append((inicio, anterior))
    return blocos


def main():
    parser = argparse.ArgumentParser(
        description="Mascara os valores climáticos interpolados pelo InfoDengue."
    )
    parser.add_argument("--entrada", type=Path,
                        default=Path("dengue_cuiaba_semanal.csv"))
    parser.add_argument("--saida", type=Path,
                        default=Path("dengue_cuiaba_semanal_corrigido.csv"))
    args = parser.parse_args()

    base = pd.read_csv(args.entrada, parse_dates=["data_iniSE"])
    corrigida, resumo = marcar_clima_ausente(base)

    corrigida.to_csv(args.saida, index=False, encoding="utf-8")

    print(f"Entrada: {args.entrada} ({len(base)} semanas)")
    print(f"Saída:   {args.saida}\n")
    print(f"Semanas sem medição climática: {resumo['semanas_sem_medicao']} "
          f"({resumo['semanas_sem_medicao'] / len(base) * 100:.2f}% da série)")
    for coluna, n in resumo["valores_mascarados"].items():
        print(f"  {coluna:9s} {n:3d} valores interpolados marcados como ausentes")

    print("\nBlocos sem medição:")
    for inicio, fim in blocos_contiguos(corrigida.loc[corrigida.clima_ausente,
                                                      "data_iniSE"]):
        n = int((fim - inicio).days / 7) + 1
        print(f"  {inicio.date()} a {fim.date()}  ({n} semanas)")

    print("\nFaltantes por coluna climática, depois da correção (%):")
    clima = COLUNAS_INTERPOLADAS + COLUNAS_REFERENCIA
    for coluna in clima:
        print(f"  {coluna:9s} {corrigida[coluna].isna().mean() * 100:5.2f}")


if __name__ == "__main__":
    main()
