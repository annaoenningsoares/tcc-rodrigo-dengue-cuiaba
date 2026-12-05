#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCC — Modelagem dos casos de dengue em Cuiabá-MT
FASE 1 — Construção da base de dados semanal

O que este script faz, na ordem:
  1. baixa da API do InfoDengue a série de dengue de Cuiabá, ano a ano;
  2. concatena, ordena por semana epidemiológica e remove duplicatas;
  3. grava a base em CSV;
  4. gera um relatório de qualidade (período, lacunas, faltantes por coluna).

Uso:
    python 01_base_dados.py                    # 2014 até o ano corrente
    python 01_base_dados.py --inicio 2010      # outro ano inicial
    python 01_base_dados.py --saida dados/     # outro diretório

Saídas (em --saida, por padrão ./dados):
    dengue_cuiaba_semanal.csv   base final, ordenada da semana mais antiga
                                para a mais recente
    bruto/dengue_<ano>.csv      resposta crua da API, um arquivo por ano
                                (guardar: é a cópia de segurança da fonte)
    relatorio_qualidade.md      relatório da etapa (c) da Fase 1

Dependências: requests, pandas
    pip install requests pandas

Autor: Rodrigo | Orientadora: Profa. Dra. Anna Lígia Oenning Soares
UFMT — Departamento de Matemática
"""

import argparse
import io
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

# --------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------

GEOCODE = 5103403          # código IBGE do município de Cuiabá-MT
DOENCA = "dengue"          # a API também aceita "chikungunya" e "zika"
ANO_INICIAL_PADRAO = 2014
URL = "https://info.dengue.mat.br/api/alertcity"

# Semente fixa — este script não usa aleatoriedade, mas a convenção vale para
# todos os scripts do trabalho.
SEMENTE = 42

# Colunas de interesse para o TCC, agrupadas por papel no trabalho.
# A API devolve 30 colunas; estas são as que os modelos vão usar.
COLUNAS_ALVO = ["casos", "casos_est", "casos_est_min", "casos_est_max"]
COLUNAS_CLIMA = ["tempmin", "tempmed", "tempmax", "umidmin", "umidmed", "umidmax"]
COLUNAS_EPIDEMIO = ["p_rt1", "Rt", "p_inc100k", "nivel", "receptivo",
                    "transmissao", "nivel_inc"]
COLUNAS_CONTEXTO = ["data_iniSE", "SE", "pop", "municipio_nome"]

# Dicionário de dados — o que cada coluna significa. Reproduzir esta tabela na
# seção "Dados" do artigo. Definições conforme a documentação da API:
# https://info.dengue.mat.br/services/api/doc
DICIONARIO = {
    "data_iniSE":   "data do primeiro dia da semana epidemiológica",
    "SE":           "semana epidemiológica no formato AAAASS (ex.: 202634)",
    "casos":        "casos notificados na semana (consolidado)",
    "casos_est":    "casos estimados pelo modelo de nowcasting, já corrigidos "
                    "pelo atraso de notificação — VARIÁVEL-ALVO do trabalho",
    "casos_est_min": "limite inferior do intervalo de credibilidade de casos_est",
    "casos_est_max": "limite superior do intervalo de credibilidade de casos_est",
    "p_rt1":        "probabilidade de o número de reprodução efetivo ser maior que 1",
    "Rt":           "número de reprodução efetivo estimado",
    "p_inc100k":    "incidência estimada por 100 mil habitantes",
    "nivel":        "nível de alerta do InfoDengue (1 verde a 4 vermelho)",
    "receptivo":    "indicador de receptividade climática do município",
    "transmissao":  "indicador de evidência de transmissão sustentada",
    "nivel_inc":    "nível de incidência estimada",
    "tempmin":      "temperatura mínima média da semana (°C)",
    "tempmed":      "temperatura média da semana (°C)",
    "tempmax":      "temperatura máxima média da semana (°C)",
    "umidmin":      "umidade relativa mínima média da semana (%)",
    "umidmed":      "umidade relativa média da semana (%)",
    "umidmax":      "umidade relativa máxima média da semana (%)",
    "pop":          "população residente estimada do município",
}


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

def baixar_ano(ano, tentativas=4, espera=3):
    """Baixa a série de um único ano epidemiológico e devolve o texto CSV.

    A API é consultada ano a ano em vez de num intervalo único: respostas
    menores falham menos, e assim uma queda de rede não obriga a refazer
    o download inteiro.

    Repete a requisição em caso de erro transitório, com espera crescente.
    """
    parametros = {
        "geocode": GEOCODE,
        "disease": DOENCA,
        "format": "csv",
        "ew_start": 1,
        "ew_end": 53,
        "ey_start": ano,
        "ey_end": ano,
    }
    for tentativa in range(1, tentativas + 1):
        try:
            resposta = requests.get(URL, params=parametros, timeout=90)
            resposta.raise_for_status()
            texto = resposta.text.strip()
            if not texto or texto.count("\n") < 1:
                raise ValueError("resposta vazia ou sem linhas de dados")
            return texto
        except Exception as erro:
            if tentativa == tentativas:
                raise RuntimeError(
                    f"falha ao baixar o ano {ano} após {tentativas} tentativas: {erro}"
                ) from erro
            print(f"    tentativa {tentativa} falhou ({erro}); repetindo…",
                  file=sys.stderr)
            time.sleep(espera * tentativa)


def montar_base(ano_inicial, ano_final, dir_bruto):
    """Baixa todos os anos, salva as respostas cruas e devolve o DataFrame."""
    dir_bruto.mkdir(parents=True, exist_ok=True)
    partes = []

    for ano in range(ano_inicial, ano_final + 1):
        print(f"  baixando {ano}…", flush=True)
        texto = baixar_ano(ano)

        # Guarda a resposta crua: é a cópia de segurança da fonte. Se a API
        # mudar de formato ou sair do ar, o trabalho continua a partir daqui.
        (dir_bruto / f"dengue_{ano}.csv").write_text(texto, encoding="utf-8")

        parte = pd.read_csv(io.StringIO(texto))
        print(f"    {len(parte)} semanas", flush=True)
        partes.append(parte)

    base = pd.concat(partes, ignore_index=True)

    # A API devolve da semana mais recente para a mais antiga. Ordenar em
    # ordem cronológica é essencial: toda a modelagem depende disso.
    base = base.drop_duplicates(subset="SE").sort_values("SE").reset_index(drop=True)
    base["data_iniSE"] = pd.to_datetime(base["data_iniSE"])

    return base


# --------------------------------------------------------------------------
# Qualidade dos dados
# --------------------------------------------------------------------------

def detectar_lacunas(base):
    """Encontra as semanas ausentes na série.

    A checagem é feita sobre as DATAS de início de semana, não sobre o número
    da semana epidemiológica. O motivo: o InfoDengue numera as semanas pelo
    padrão MMWR, em que alguns anos têm 53 semanas — 2014 é um deles — e esse
    padrão não coincide com o das semanas ISO do Python. Contar de 7 em 7 dias
    entre a primeira e a última data da série não depende de convenção nenhuma
    e não produz falsas lacunas.

    Devolve (datas_esperadas, lacunas), ambas como DatetimeIndex.
    """
    datas = pd.to_datetime(base["data_iniSE"]).sort_values()
    esperadas = pd.date_range(start=datas.min(), end=datas.max(), freq="7D")
    lacunas = esperadas.difference(pd.DatetimeIndex(datas))
    return esperadas, lacunas


def relatorio(base, caminho_csv):
    """Monta o relatório de qualidade em Markdown (entrega (c) da Fase 1)."""
    se_ini, se_fim = int(base["SE"].min()), int(base["SE"].max())
    esperadas, lacunas = detectar_lacunas(base)

    colunas = COLUNAS_ALVO + COLUNAS_CLIMA + COLUNAS_EPIDEMIO
    colunas = [c for c in colunas if c in base.columns]
    faltantes = (base[colunas].isna().mean() * 100).round(2).sort_values(ascending=False)

    # Diagnóstico do atraso de notificação: nas semanas recentes ainda não
    # consolidadas, casos_est costuma ser bem maior que casos, e o intervalo
    # de credibilidade se abre. É por isso que o projeto manda descartar as
    # últimas semanas da série.
    cauda = base.tail(8)[["SE", "casos", "casos_est", "casos_est_min", "casos_est_max"]]

    linhas = [
        "# Relatório de qualidade — base de dengue de Cuiabá-MT",
        "",
        f"Gerado em {date.today().isoformat()} · fonte: InfoDengue, "
        f"município {GEOCODE} (Cuiabá-MT)",
        "",
        "## Cobertura",
        "",
        f"- Período: SE {se_ini} a SE {se_fim} "
        f"({base['data_iniSE'].min().date()} a {base['data_iniSE'].max().date()})",
        f"- Semanas presentes: **{len(base)}**",
        f"- Semanas esperadas na grade: {len(esperadas)}",
        f"- Semanas ausentes: **{len(lacunas)}** "
        f"({len(lacunas) / len(esperadas) * 100:.1f}% da grade)",
        "",
        "## Semanas com lacuna",
        "",
    ]
    if len(lacunas):
        linhas += ["Datas de início das semanas ausentes:", "",
                   "```",
                   ", ".join(d.date().isoformat() for d in lacunas),
                   "```"]
    else:
        linhas.append("Nenhuma. A série é contínua em todo o período.")

    linhas += [
        "",
        "## Faltantes por coluna (%)",
        "",
        "| Coluna | % faltante | Papel no trabalho |",
        "|---|---:|---|",
    ]
    papel = {}
    papel.update({c: "alvo" for c in COLUNAS_ALVO})
    papel.update({c: "clima" for c in COLUNAS_CLIMA})
    papel.update({c: "epidemiológica" for c in COLUNAS_EPIDEMIO})
    for coluna, pct in faltantes.items():
        linhas.append(f"| `{coluna}` | {pct:.2f} | {papel.get(coluna, '—')} |")

    linhas += [
        "",
        "## Atraso de notificação — últimas 8 semanas",
        "",
        "Quanto maior a diferença entre `casos` e `casos_est`, e quanto mais",
        "largo o intervalo `[min, max]`, menos consolidada está a semana.",
        "",
        "| SE | casos | casos_est | min | max |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in cauda.iterrows():
        linhas.append(
            f"| {int(r['SE'])} | {r['casos']:.0f} | {r['casos_est']:.0f} | "
            f"{r['casos_est_min']:.0f} | {r['casos_est_max']:.0f} |"
        )

    linhas += [
        "",
        "## Dicionário de dados",
        "",
        "| Coluna | Significado |",
        "|---|---|",
    ]
    for coluna, sentido in DICIONARIO.items():
        if coluna in base.columns:
            linhas.append(f"| `{coluna}` | {sentido} |")

    linhas += [
        "",
        "## Observações",
        "",
        "- O InfoDengue **não fornece precipitação**: só temperatura "
        "(mín./méd./máx.) e umidade relativa (mín./méd./máx.). Para incluir "
        "chuva nos modelos será preciso o INMET (BDMEP, estação de Cuiabá).",
        "- A variável-alvo do trabalho é `casos_est`, que já incorpora a "
        "correção do atraso de notificação.",
        "- As 4 últimas semanas da série devem ser descartadas nas avaliações, "
        "conforme a Seção 4.2 do projeto.",
        "",
        f"Base gravada em `{caminho_csv}`.",
        "",
    ]
    return "\n".join(linhas)


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fase 1 do TCC: monta a base semanal de dengue de Cuiabá."
    )
    parser.add_argument("--inicio", type=int, default=ANO_INICIAL_PADRAO,
                        help=f"ano inicial (padrão: {ANO_INICIAL_PADRAO})")
    parser.add_argument("--fim", type=int, default=date.today().year,
                        help="ano final (padrão: ano corrente)")
    parser.add_argument("--saida", type=Path, default=Path("dados"),
                        help="diretório de saída (padrão: ./dados)")
    args = parser.parse_args()

    args.saida.mkdir(parents=True, exist_ok=True)
    caminho_csv = args.saida / "dengue_cuiaba_semanal.csv"

    print(f"Baixando dengue em Cuiabá ({GEOCODE}), {args.inicio}–{args.fim}")
    base = montar_base(args.inicio, args.fim, args.saida / "bruto")

    base.to_csv(caminho_csv, index=False, encoding="utf-8")
    print(f"\nBase gravada: {caminho_csv} ({len(base)} semanas, "
          f"{len(base.columns)} colunas)")

    texto = relatorio(base, caminho_csv)
    caminho_rel = args.saida / "relatorio_qualidade.md"
    caminho_rel.write_text(texto, encoding="utf-8")
    print(f"Relatório gravado: {caminho_rel}\n")

    # Resumo no terminal, para conferência imediata.
    print(texto.split("## Faltantes")[0])


if __name__ == "__main__":
    main()
