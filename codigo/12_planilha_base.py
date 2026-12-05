# -*- coding: utf-8 -*-
"""
12_planilha_base.py — exporta a base semanal consolidada para planilha .xlsx.

Entrada : base_completa.csv  (saida da fase 3b; ja inclui chuva do INMET)
Saida   : base-dengue-cuiaba-semanal.xlsx

Nao recalcula, nao imputa e nao altera nenhum valor: apenas reorganiza,
renomeia e documenta as colunas que ja existiam. As unicas colunas criadas
sao 'ano' (derivada da SE) e 'periodo', que rotula cada semana segundo a
particao temporal ja fixada no protocolo (treino 2014-2021, validacao
2022-2023, teste 2024 em diante).

Semente fixa nao se aplica (nao ha nada aleatorio aqui).
"""

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: F401

ENTRADA = "/mnt/user-data/outputs/base_completa.csv"
SAIDA = "/home/claude/base-dengue-cuiaba-semanal.xlsx"

FONTE = "Arial"
AZUL = "1F3864"       # cabecalho
CINZA = "F2F2F2"      # faixa alternada
AMARELO = "FFF2CC"    # semanas com clima ausente

# ----------------------------------------------------------------------
# 1. Leitura e curadoria
# ----------------------------------------------------------------------
d = pd.read_csv(ENTRADA)
d["ano"] = d["SE"] // 100

# Particao temporal do protocolo (fases 5 a 7). Nao e um dado observado:
# e o rotulo do desenho experimental, documentado no dicionario.
def periodo(a):
    if a <= 2021:
        return "treino"
    if a <= 2023:
        return "validacao"
    return "teste"

d["periodo"] = d["ano"].map(periodo)

COLS = [
    ("data_iniSE", "data_inicio_SE"),
    ("SE", "SE"),
    ("ano", "ano"),
    ("semana", "semana_epi"),
    ("periodo", "periodo"),
    ("casos", "casos"),
    ("casos_est", "casos_est"),
    ("pop", "pop"),
    ("p_inc100k", "inc_100k"),
    ("Rt", "Rt_infodengue"),
    ("tempmed", "tempmed"),
    ("tempmin", "tempmin"),
    ("tempmax", "tempmax"),
    ("umidmed", "umidmed"),
    ("umidmin", "umidmin"),
    ("umidmax", "umidmax"),
    ("clima_ausente", "clima_ausente"),
    ("chuva_semana", "chuva_semana"),
    ("dias_com_medicao", "dias_com_medicao"),
    ("chuva_4s", "chuva_4s"),
    ("chuva_8s", "chuva_8s"),
]
base = d[[c for c, _ in COLS]].copy()
base.columns = [n for _, n in COLS]
base["data_inicio_SE"] = pd.to_datetime(base["data_inicio_SE"])

wb = Workbook()

# ----------------------------------------------------------------------
# 2. Aba base_semanal
# ----------------------------------------------------------------------
ws = wb.active
ws.title = "base_semanal"

titulo = ("Dengue em Cuiaba-MT: base semanal de casos notificados e "
          "variaveis climaticas, SE 2014-01 a SE 2026-34")
ws["A1"] = titulo
ws["A1"].font = Font(name=FONTE, size=12, bold=True, color=AZUL)
ws["A2"] = ("Fontes: InfoDengue/Fiocruz (casos, temperatura, umidade, populacao) "
            "e INMET/BDMEP estacao Cuiaba A901 (chuva). "
            "Valores conforme extraidos: nada foi imputado nesta planilha.")
ws["A2"].font = Font(name=FONTE, size=9, italic=True, color="595959")

LIN_CAB = 4
for j, nome in enumerate(base.columns, start=1):
    c = ws.cell(row=LIN_CAB, column=j, value=nome)
    c.font = Font(name=FONTE, size=10, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=AZUL)
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

borda = Border(bottom=Side(style="thin", color="D9D9D9"))
col_clima = list(base.columns).index("clima_ausente") + 1

for i, (_, r) in enumerate(base.iterrows()):
    lin = LIN_CAB + 1 + i
    ausente = bool(r["clima_ausente"])
    for j, nome in enumerate(base.columns, start=1):
        v = r[nome]
        if pd.isna(v):
            v = None
        elif nome == "clima_ausente":
            v = "sim" if v else "nao"
        elif hasattr(v, "item"):
            v = v.item()
        c = ws.cell(row=lin, column=j, value=v)
        c.font = Font(name=FONTE, size=10)
        c.border = borda
        if nome == "data_inicio_SE":
            c.number_format = "dd/mm/yyyy"
        elif nome in ("casos", "casos_est", "pop", "semana_epi", "ano",
                      "SE", "dias_com_medicao"):
            c.number_format = "0"
        elif nome in ("tempmed", "tempmin", "tempmax", "umidmed", "umidmin",
                      "umidmax", "chuva_semana", "chuva_4s", "chuva_8s",
                      "inc_100k"):
            c.number_format = "0.0"
        elif nome == "Rt_infodengue":
            c.number_format = "0.00"
        if ausente and j >= 11:      # colunas climaticas em diante
            c.fill = PatternFill("solid", fgColor=AMARELO)
    if ausente:
        ws.cell(row=lin, column=col_clima).fill = PatternFill("solid", fgColor=AMARELO)

n = len(base)
ULT = LIN_CAB + n
ws.freeze_panes = ws.cell(row=LIN_CAB + 1, column=6)
ws.auto_filter.ref = f"A{LIN_CAB}:{get_column_letter(len(base.columns))}{ULT}"

larguras = {"data_inicio_SE": 14, "SE": 8, "ano": 7, "semana_epi": 8,
            "periodo": 11, "casos": 8, "casos_est": 10, "pop": 10,
            "inc_100k": 10, "Rt_infodengue": 12, "clima_ausente": 12,
            "dias_com_medicao": 11}
for j, nome in enumerate(base.columns, start=1):
    ws.column_dimensions[get_column_letter(j)].width = larguras.get(nome, 10)

# ----------------------------------------------------------------------
# 3. Aba resumo_anual (formulas sobre base_semanal)
# ----------------------------------------------------------------------
rs = wb.create_sheet("resumo_anual")
rs["A1"] = "Resumo por ano (calculado por formula sobre a aba base_semanal)"
rs["A1"].font = Font(name=FONTE, size=12, bold=True, color=AZUL)
rs["A2"] = ("2026 esta incompleto: a base termina na SE 34. "
            "A semana do pico e a primeira semana epidemiologica que atinge o maximo do ano.")
rs["A2"].font = Font(name=FONTE, size=9, italic=True, color="595959")

cabs = ["ano", "semanas", "casos_total", "pico_casos", "semana_do_pico",
        "tempmed_media", "umidmed_media", "chuva_total"]
for j, h in enumerate(cabs, start=1):
    c = rs.cell(row=4, column=j, value=h)
    c.font = Font(name=FONTE, size=10, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=AZUL)
    c.alignment = Alignment(horizontal="center", wrap_text=True)

P = f"base_semanal!$C${LIN_CAB+1}:$C${ULT}"      # ano
SEMANA = f"base_semanal!$D${LIN_CAB+1}:$D${ULT}"  # semana_epi
CASOS = f"base_semanal!$F${LIN_CAB+1}:$F${ULT}"
TEMP = f"base_semanal!$K${LIN_CAB+1}:$K${ULT}"
UMID = f"base_semanal!$N${LIN_CAB+1}:$N${ULT}"
CHUVA = f"base_semanal!$R${LIN_CAB+1}:$R${ULT}"

anos = sorted(base["ano"].unique())
for i, a in enumerate(anos):
    lin = 5 + i
    rs.cell(row=lin, column=1, value=int(a)).number_format = "0"
    rs.cell(row=lin, column=2, value=f"=COUNTIFS({P},$A{lin})")
    rs.cell(row=lin, column=3, value=f"=SUMIFS({CASOS},{P},$A{lin})")
    rs.cell(row=lin, column=4, value=f"=_xlfn.MAXIFS({CASOS},{P},$A{lin})")
    rs.cell(row=lin, column=5,
            value=f"=_xlfn.MINIFS({SEMANA},{P},$A{lin},{CASOS},$D{lin})")
    rs.cell(row=lin, column=6, value=f"=AVERAGEIFS({TEMP},{P},$A{lin})")
    rs.cell(row=lin, column=7, value=f"=AVERAGEIFS({UMID},{P},$A{lin})")
    rs.cell(row=lin, column=8, value=f"=SUMIFS({CHUVA},{P},$A{lin})")
    for j in range(1, 9):
        cel = rs.cell(row=lin, column=j)
        cel.font = Font(name=FONTE, size=10)
        cel.border = borda
        if j in (2, 3, 4, 5):
            cel.number_format = "0"
        elif j in (6, 7, 8):
            cel.number_format = "0.0"

lin_tot = 5 + len(anos)
rs.cell(row=lin_tot, column=1, value="total").font = Font(name=FONTE, size=10, bold=True)
rs.cell(row=lin_tot, column=2, value=f"=SUM(B5:B{lin_tot-1})")
rs.cell(row=lin_tot, column=3, value=f"=SUM(C5:C{lin_tot-1})")
for j in (2, 3):
    c = rs.cell(row=lin_tot, column=j)
    c.font = Font(name=FONTE, size=10, bold=True)
    c.number_format = "0"

for j, w in enumerate([8, 10, 13, 12, 15, 14, 14, 12], start=1):
    rs.column_dimensions[get_column_letter(j)].width = w

# ----------------------------------------------------------------------
# 4. Aba dicionario
# ----------------------------------------------------------------------
dic = wb.create_sheet("dicionario")
dic["A1"] = "Dicionario de colunas e procedencia"
dic["A1"].font = Font(name=FONTE, size=12, bold=True, color=AZUL)

linhas = [
    ("data_inicio_SE", "data", "InfoDengue",
     "Domingo que inicia a semana epidemiologica."),
    ("SE", "inteiro", "InfoDengue",
     "Semana epidemiologica no formato aaaass."),
    ("ano", "inteiro", "derivado",
     "Parte do ano da SE (SE div 100). Criado nesta planilha."),
    ("semana_epi", "1 a 53", "InfoDengue",
     "Numero da semana dentro do ano. 2014, 2020 e 2025 tem 53 semanas."),
    ("periodo", "texto", "protocolo",
     "Particao temporal fixada nas fases 5 a 7: treino 2014-2021, "
     "validacao 2022-2023, teste 2024 em diante. O teste foi aberto uma "
     "unica vez em 16/9/2026 e nenhum modelo pode ser reajustado."),
    ("casos", "inteiro", "InfoDengue",
     "Casos notificados na semana, como recebidos. Nas semanas mais recentes "
     "esta coluna esta incompleta por atraso de notificacao. Nao e a "
     "variavel-alvo dos modelos; fica aqui para conferencia."),
    ("casos_est", "real", "InfoDengue",
     "Estimativa de nowcasting do InfoDengue, corrigida pelo atraso de "
     "notificacao. E A VARIAVEL-ALVO de todos os modelos do trabalho "
     "(fases 4 a 7). Identica a coluna casos em 651 das 661 semanas: as duas "
     "so divergem nas 10 semanas finais da serie, que e onde o atraso ainda "
     "atua. As 4 ultimas semanas sao descartadas na avaliacao."),
    ("pop", "inteiro", "InfoDengue",
     "Populacao do municipio. Salta de 618.124 para 694.244 entre 2023 e "
     "2024 por atualizacao censitaria."),
    ("inc_100k", "real", "InfoDengue",
     "Incidencia por 100 mil habitantes. HERDA a descontinuidade "
     "populacional acima: preferir contagens absolutas."),
    ("Rt_infodengue", "real", "InfoDengue",
     "Numero reprodutivo efetivo calculado pelo proprio InfoDengue. Nao foi "
     "usado; o R_e(t) do trabalho vem do ajuste SIR da fase 4."),
    ("tempmed", "graus C", "InfoDengue",
     "Temperatura media semanal. VARIAVEL CLIMATICA DE REFERENCIA do trabalho."),
    ("tempmin", "graus C", "InfoDengue",
     "Temperatura minima. Na base original o InfoDengue preenchia esta coluna "
     "por interpolacao linear sem marcar; aqui ela ja vem com a mesma ausencia "
     "real das demais (ver clima_ausente). Nao usar sem a mascara."),
    ("tempmax", "graus C", "InfoDengue", "Temperatura maxima semanal."),
    ("umidmed", "%", "InfoDengue",
     "Umidade relativa media. VARIAVEL CLIMATICA DE REFERENCIA do trabalho."),
    ("umidmin", "%", "InfoDengue", "Umidade relativa minima semanal."),
    ("umidmax", "%", "InfoDengue",
     "Umidade relativa maxima. Mesma ressalva de tempmin."),
    ("clima_ausente", "sim/nao", "derivado na fase 1",
     "Marca as 21 semanas (3,18%) sem medicao climatica real: 5 em jul-ago/2016, "
     "12 em set-nov/2017, 4 em nov-dez/2020. Nenhuma no periodo de pico "
     "(jan-mai). Linhas destacadas em amarelo na aba base_semanal."),
    ("chuva_semana", "mm", "INMET/BDMEP A901",
     "Precipitacao acumulada na semana. Nao vem do InfoDengue: foi acrescentada "
     "na fase 3b."),
    ("dias_com_medicao", "0 a 7", "INMET/BDMEP A901",
     "Quantos dos 7 dias da semana tiveram medicao de chuva. Semanas com poucos "
     "dias subestimam o acumulado."),
    ("chuva_4s", "mm", "derivado na fase 3b",
     "Soma movel da chuva nas 4 semanas ate a semana corrente. Vazia nas 3 "
     "primeiras semanas da serie."),
    ("chuva_8s", "mm", "derivado na fase 3b",
     "Soma movel da chuva nas 8 semanas ate a semana corrente. Vazia nas 7 "
     "primeiras semanas da serie."),
]

for j, h in enumerate(["coluna", "unidade", "origem", "observacoes"], start=1):
    c = dic.cell(row=3, column=j, value=h)
    c.font = Font(name=FONTE, size=10, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=AZUL)
    c.alignment = Alignment(horizontal="center")

for i, r in enumerate(linhas):
    lin = 4 + i
    for j, v in enumerate(r, start=1):
        c = dic.cell(row=lin, column=j, value=v)
        c.font = Font(name=FONTE, size=10)
        c.alignment = Alignment(vertical="top", wrap_text=(j == 4))
        c.border = borda
    if i % 2:
        for j in range(1, 5):
            dic.cell(row=lin, column=j).fill = PatternFill("solid", fgColor=CINZA)

for j, w in enumerate([18, 12, 22, 95], start=1):
    dic.column_dimensions[get_column_letter(j)].width = w

lin = 4 + len(linhas) + 2
notas = [
    "Notas de uso",
    "1. Celula vazia significa dado ausente na fonte. Nada foi imputado aqui; "
    "a imputacao, quando houve, ocorreu dentro dos scripts de cada fase.",
    "2. As 21 semanas com clima_ausente = sim estao destacadas em amarelo.",
    "3. Preferir contagens absolutas a inc_100k por causa da quebra "
    "populacional de 2024.",
    "4. Este arquivo e uma exportacao de base_completa.csv, gerada por "
    "12_planilha_base.py. O CSV continua sendo a fonte lida pelos scripts; "
    "editar a planilha nao altera nenhum resultado do trabalho.",
]
for i, t in enumerate(notas):
    c = dic.cell(row=lin + i, column=1, value=t)
    c.font = Font(name=FONTE, size=10, bold=(i == 0), color=AZUL if i == 0 else "000000")

wb.save(SAIDA)
print("gravado:", SAIDA)
print("linhas:", n, "| anos:", anos[0], "a", anos[-1])
print("semanas com clima ausente:", int(base["clima_ausente"].sum()))
