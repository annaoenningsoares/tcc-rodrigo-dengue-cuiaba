# =====================================================================
# TCC — Dengue em Cuiabá · FASE 3b — precipitação do INMET   (versão 5)
# Discente: Rodrigo | Orientadora: Profa. Dra. Anna Lígia Oenning Soares
#
# COMO USAR: no Colab, cole TUDO em uma célula e execute. Só isso.
# NÃO é preciso subir arquivo nenhum: se a base da fase 1 não estiver no Colab,
# o script busca a grade de semanas epidemiológicas direto no InfoDengue.
#
# POR QUE A VERSÃO 5
# ------------------
# O upload pelo ícone de pasta do Colab falhava. Em vez de insistir nele, a
# dependência foi removida: das 31 colunas da base da fase 1, este script só
# precisava de duas (SE e data_iniSE), e essas vêm da própria API do InfoDengue,
# que funciona normalmente.
#
# POR QUE A VERSÃO 4
# ------------------
# A versão 3 baixou os 14 anos, mas só 2013–2018 chegaram ao resultado final:
# o INMET mudou o nome da coluna de data entre os anos, e juntar tudo antes de
# padronizar fez o script escolher um nome que só existia nos arquivos antigos,
# descartando 2019 em diante em silêncio. Agora cada ano é padronizado para
# data/hora/chuva ANTES de ser concatenado, e o script imprime quantos
# registros sobraram por ano — se algum ano se perder, aparece na tela.
# Também confere logo no início se a base de dengue foi enviada ao Colab, em vez
# de descobrir isso depois de baixar centenas de MB.
#
# POR QUE A VERSÃO 3
# ------------------
# As versões 1 e 2 usavam a API apitempo.inmet.gov.br. A execução mostrou que
# só o endereço de listagem de estações responde; nenhum dos quatro formatos de
# endereço de DADOS funciona mais. A API mudou ou saiu do ar.
#
# Esta versão abandona a API e usa os ARQUIVOS HISTÓRICOS ANUAIS do INMET,
# que são download direto de arquivo, sem API nenhuma:
#     https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip
# Cada zip traz um CSV por estação automática do país. Pegamos só o da A901
# (Cuiabá) e descartamos o resto.
#
# O formato do CSV do INMET mudou de nome de coluna ao longo dos anos, então o
# script NÃO assume nomes fixos: localiza a linha de cabeçalho procurando a
# palavra PRECIPITAÇÃO e identifica as colunas por pedaço de nome.
#
# Tempo esperado: alguns minutos. São ~14 arquivos de dezenas de MB cada, mas
# cada zip é apagado logo depois de extraída a estação.
# =====================================================================

import io
import re
import shutil
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE_DENGUE = "dengue_cuiaba_semanal_corrigido.csv"
ESTACAO = "A901"                     # Cuiabá/MT, confirmada na execução anterior
ANO_INI, ANO_FIM = 2013, date.today().year
URL = "https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip"

SAIDA = Path("inmet"); SAIDA.mkdir(exist_ok=True)
TMP = Path("inmet_tmp"); TMP.mkdir(exist_ok=True)
CABECALHO = {"User-Agent": "Mozilla/5.0 (TCC UFMT; pesquisa academica)"}

API_DENGUE = "https://info.dengue.mat.br/api/alertcity"
GEOCODE = 5103403                    # Cuiabá-MT


def grade_de_semanas():
    """Devolve as semanas epidemiológicas (SE e data de início) de Cuiabá.

    Se a base da fase 1 estiver no Colab, usa ela. Se não estiver, busca a
    grade direto no InfoDengue — são só duas colunas, e assim o script não
    depende de upload nenhum.
    """
    if Path(BASE_DENGUE).exists():
        print(f"  usando {BASE_DENGUE} (já está no Colab)")
        b = pd.read_csv(BASE_DENGUE, parse_dates=["data_iniSE"])
        return b[["SE", "data_iniSE"]].sort_values("SE").reset_index(drop=True)

    print("  base da fase 1 não encontrada; buscando a grade no InfoDengue")
    partes = []
    for ano in range(ANO_INI, ANO_FIM + 1):
        par = {"geocode": GEOCODE, "disease": "dengue", "format": "csv",
               "ew_start": 1, "ew_end": 53, "ey_start": ano, "ey_end": ano}
        try:
            r = requests.get(API_DENGUE, params=par, headers=CABECALHO, timeout=120)
            r.raise_for_status()
            partes.append(pd.read_csv(io.StringIO(r.text)))
        except Exception as e:
            print(f"    {ano}: falhou ({e})")
    if not partes:
        raise SystemExit(
            "Não consegui obter a grade de semanas nem do arquivo nem do InfoDengue.\n"
            "Suba o dengue_cuiaba_semanal_corrigido.csv e rode de novo."
        )
    b = pd.concat(partes, ignore_index=True)
    b["data_iniSE"] = pd.to_datetime(b["data_iniSE"])
    b = b.drop_duplicates(subset="SE").sort_values("SE").reset_index(drop=True)
    print(f"  grade obtida do InfoDengue: {len(b)} semanas")
    return b[["SE", "data_iniSE"]]


def baixar(url, destino, tentativas=3):
    """Baixa em streaming, para não segurar dezenas de MB na memória."""
    for i in range(1, tentativas + 1):
        try:
            with requests.get(url, headers=CABECALHO, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(destino, "wb") as f:
                    for bloco in r.iter_content(chunk_size=1 << 20):
                        f.write(bloco)
            return True
        except Exception as e:
            if i == tentativas:
                print(f"    falhou: {e}")
                return False
            print(f"    tentativa {i} falhou; repetindo…")
    return False


def ler_csv_inmet(conteudo):
    """Lê o CSV de uma estação, sem assumir nomes de coluna.

    O arquivo começa com um bloco de metadados (região, UF, estação, latitude,
    longitude, altitude, data de fundação) antes do cabeçalho real. Localizamos
    o cabeçalho procurando a linha que contém PRECIPITA.
    """
    texto = conteudo.decode("latin-1", errors="replace")
    linhas = texto.split("\n")

    idx = None
    for i, linha in enumerate(linhas[:30]):
        if "PRECIPITA" in linha.upper():
            idx = i
            break
    if idx is None:
        return None, "não achei a linha de cabeçalho (nenhuma contém PRECIPITA)"

    tabela = pd.read_csv(io.StringIO("\n".join(linhas[idx:])),
                         sep=";", decimal=",", engine="python")
    tabela.columns = [str(c).strip() for c in tabela.columns]
    return tabela, None


def achar_coluna(colunas, *pistas):
    for c in colunas:
        alvo = c.upper()
        if any(p in alvo for p in pistas):
            return c
    return None


def padronizar(tabela):
    """Reduz o arquivo de um ano a três colunas com nomes fixos: data, hora, chuva.

    Isto tem que ser feito ANTES de juntar os anos. O INMET trocou os nomes das
    colunas ao longo do tempo — em alguns anos a data é "Data", em outros
    "DATA (YYYY-MM-DD)". Se concatenássemos primeiro, o pandas criaria uma
    coluna para cada nome, preenchida só nos anos correspondentes, e escolher
    um dos nomes descartaria silenciosamente todos os outros anos.
    """
    cols = list(tabela.columns)
    c_data = achar_coluna(cols, "DATA")
    c_hora = achar_coluna(cols, "HORA")
    c_chuva = achar_coluna(cols, "PRECIPITA")
    if not c_data or not c_chuva:
        return None, f"colunas não identificadas em {cols}"

    chuva = pd.to_numeric(
        tabela[c_chuva].astype(str).str.replace(",", ".", regex=False),
        errors="coerce")
    chuva = chuva.where(chuva > -100)          # -9999 é ausência no INMET

    bruta = tabela[c_data].astype(str).str.strip().str.replace("/", "-", regex=False)
    datas = pd.to_datetime(bruta, errors="coerce", format="mixed")
    # Alguns anos vêm em DD-MM-AAAA; se a leitura padrão falhar muito, reinterpreta.
    if datas.isna().mean() > 0.5:
        datas = pd.to_datetime(bruta, errors="coerce", dayfirst=True)

    saida = pd.DataFrame({
        "data": datas.dt.normalize(),
        "hora": tabela[c_hora] if c_hora else pd.NA,
        "chuva": chuva,
    })
    return saida, (c_data, c_hora, c_chuva)


# =====================================================================
# PASSO 1 — baixar e extrair a estação, ano a ano
# =====================================================================
print(f"PASSO 1 — arquivos históricos do INMET, estação {ESTACAO}, "
      f"{ANO_INI}–{ANO_FIM}\n")

partes, diagnostico = [], []
for ano in range(ANO_INI, ANO_FIM + 1):
    print(f"  {ano}… ", end="", flush=True)
    zip_local = TMP / f"{ano}.zip"

    if not baixar(URL.format(ano=ano), zip_local):
        continue

    try:
        with zipfile.ZipFile(zip_local) as z:
            alvos = [n for n in z.namelist()
                     if ESTACAO in n.upper() and n.upper().endswith(".CSV")]
            if not alvos:
                print("estação não encontrada no zip")
                continue
            tabela, erro = ler_csv_inmet(z.read(alvos[0]))
    except zipfile.BadZipFile:
        print("arquivo corrompido")
        continue
    finally:
        zip_local.unlink(missing_ok=True)      # libera o espaço na hora

    if tabela is None:
        print(f"erro de leitura: {erro}")
        continue

    padrao, info = padronizar(tabela)
    if padrao is None:
        print(f"erro: {info}")
        continue

    validas = int(padrao["data"].notna().sum())
    print(f"{len(tabela)} linhas, {validas} com data válida", end="")
    if info not in diagnostico:
        diagnostico.append(info)
        print(f"   [colunas: {info[0]} | {info[1]} | {info[2][:28]}…]", end="")
    print()

    if validas == 0:
        print(f"      ATENÇÃO: nenhuma data de {ano} pôde ser lida — ano perdido")
    padrao["_ano"] = ano
    partes.append(padrao)

shutil.rmtree(TMP, ignore_errors=True)

if not partes:
    raise SystemExit(
        "Nenhum ano foi baixado. Verifique a conexão do Colab ou tente de novo — "
        "o portal do INMET às vezes fica instável."
    )

print(f"\n  esquemas de coluna encontrados: {len(diagnostico)}")
for d, h, c in diagnostico:
    print(f"    data={d!r}  hora={h!r}  chuva={c!r}")

# =====================================================================
# PASSO 2 — conferir a série horária consolidada
# =====================================================================
print("\nPASSO 2 — série horária consolidada\n")

horario = pd.concat(partes, ignore_index=True).dropna(subset=["data"])
print(f"  registros horários: {len(horario)}")
print(f"  período: {horario['data'].min().date()} a {horario['data'].max().date()}")
print(f"  sem medição de chuva: {int(horario['chuva'].isna().sum())} "
      f"({horario['chuva'].isna().mean() * 100:.1f}%)")
print("\n  registros por ano (confere se nenhum ano se perdeu):")
por_ano = horario.groupby("_ano").size()
for ano, n in por_ano.items():
    marca = "  <-- SUSPEITO, muito abaixo do esperado" if n < 4000 else ""
    print(f"    {ano}: {n:6d}{marca}")

# =====================================================================
# PASSO 3 — horário para diário
# =====================================================================
# A chuva do dia é a SOMA das horas medidas. Um dia com poucas horas medidas
# não é um acumulado confiável: parece seco quando só faltou medição.
diario = horario.groupby("data").agg(
    chuva=("chuva", lambda s: s.sum(min_count=1)),
    horas_medidas=("chuva", "count"),
).reset_index()
descartados = int((diario["horas_medidas"] < 20).sum())
diario.loc[diario["horas_medidas"] < 20, "chuva"] = pd.NA
diario = diario.sort_values("data")
diario.to_csv(SAIDA / f"inmet_diario_{ESTACAO}.csv", index=False, encoding="utf-8")

print(f"\nPASSO 3 — diário\n")
print(f"  {len(diario)} dias, de {diario['data'].min().date()} "
      f"a {diario['data'].max().date()}")
print(f"  dias com menos de 20 horas medidas (descartados): {descartados}")
print(f"  dias sem acumulado: {int(diario['chuva'].isna().sum())} "
      f"({diario['chuva'].isna().mean() * 100:.1f}%)")

# =====================================================================
# PASSO 4 — agregar em semanas alinhadas à base de dengue
# =====================================================================
# Ponto delicado: a semana do InfoDengue começa no dia que está em data_iniSE.
# Usar semana ISO jogaria a chuva para a semana errada e estragaria a análise
# de defasagem, que é justamente o objetivo desta fase.
print("\nPASSO 4 — semanas epidemiológicas\n")

base = grade_de_semanas()
serie = diario.set_index("data")["chuva"]

linhas = []
for _, r in base.iterrows():
    ini = r["data_iniSE"]
    janela = serie.loc[ini:ini + timedelta(days=6)]
    linhas.append({
        "SE": int(r["SE"]),
        "data_iniSE": ini,
        "chuva_semana": janela.sum(min_count=1),
        "dias_com_medicao": int(janela.notna().sum()),
    })

semanal = pd.DataFrame(linhas)
semanal.loc[semanal["dias_com_medicao"] < 4, "chuva_semana"] = pd.NA

destino = SAIDA / "chuva_semanal_cuiaba.csv"
semanal.to_csv(destino, index=False, encoding="utf-8")

print(f"  {len(semanal)} semanas alinhadas à base de dengue")
print(f"  sem acumulado confiável: {int(semanal['chuva_semana'].isna().sum())} "
      f"({semanal['chuva_semana'].isna().mean() * 100:.1f}%)")
print(f"  chuva semanal: mediana {semanal['chuva_semana'].median():.1f} mm, "
      f"máximo {semanal['chuva_semana'].max():.1f} mm")
print(f"\n  gravado: {destino}\n")
print(semanal.head(3).to_string(index=False))

# =====================================================================
# PASSO 5 — baixar
# =====================================================================
shutil.make_archive("fase3b_chuva_inmet", "zip", SAIDA)
print("\nArquivo pronto: fase3b_chuva_inmet.zip")
try:
    from google.colab import files
    files.download("fase3b_chuva_inmet.zip")
except ImportError:
    print("(fora do Colab: o zip está na pasta atual)")
