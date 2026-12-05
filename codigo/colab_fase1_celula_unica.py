# =====================================================================
# TCC — Dengue em Cuiabá · FASE 1 — base de dados semanal
# Discente: Rodrigo | Orientadora: Profa. Dra. Anna Lígia Oenning Soares
# UFMT — Departamento de Matemática
#
# COMO USAR: abra um notebook em branco no Colab (colab.research.google.com),
# cole TUDO isto em uma única célula e execute (Shift+Enter).
# Leva menos de um minuto. No fim, o navegador baixa um .zip com os arquivos.
# =====================================================================

import io, time, shutil, sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests

# ----------------------------- configuração -------------------------
GEOCODE = 5103403                                    # código IBGE de Cuiabá-MT
DOENCA = "dengue"
ANO_INICIAL, ANO_FINAL = 2014, date.today().year
URL = "https://info.dengue.mat.br/api/alertcity"
SAIDA = Path("dados")

COLUNAS_ALVO = ["casos", "casos_est", "casos_est_min", "casos_est_max"]
COLUNAS_CLIMA = ["tempmin", "tempmed", "tempmax", "umidmin", "umidmed", "umidmax"]
COLUNAS_EPIDEMIO = ["p_rt1", "Rt", "p_inc100k", "nivel", "receptivo",
                    "transmissao", "nivel_inc"]

DICIONARIO = {
    "data_iniSE": "data do primeiro dia da semana epidemiológica",
    "SE": "semana epidemiológica no formato AAAASS (ex.: 202634)",
    "casos": "casos notificados na semana (consolidado)",
    "casos_est": "casos estimados pelo nowcasting, já corrigidos pelo atraso "
                 "de notificação — VARIÁVEL-ALVO do trabalho",
    "casos_est_min": "limite inferior do intervalo de credibilidade de casos_est",
    "casos_est_max": "limite superior do intervalo de credibilidade de casos_est",
    "p_rt1": "probabilidade de o número de reprodução efetivo ser maior que 1",
    "Rt": "número de reprodução efetivo estimado",
    "p_inc100k": "incidência estimada por 100 mil habitantes",
    "nivel": "nível de alerta do InfoDengue (1 verde a 4 vermelho)",
    "receptivo": "indicador de receptividade climática do município",
    "transmissao": "indicador de evidência de transmissão sustentada",
    "nivel_inc": "nível de incidência estimada",
    "tempmin": "temperatura mínima média da semana (°C)",
    "tempmed": "temperatura média da semana (°C)",
    "tempmax": "temperatura máxima média da semana (°C)",
    "umidmin": "umidade relativa mínima média da semana (%)",
    "umidmed": "umidade relativa média da semana (%)",
    "umidmax": "umidade relativa máxima média da semana (%)",
    "pop": "população residente estimada do município",
}


# ----------------------------- download -----------------------------
def baixar_ano(ano, tentativas=4, espera=3):
    """Baixa um ano epidemiológico e devolve o texto CSV.

    Ano a ano, e não num intervalo único: respostas menores falham menos, e
    uma queda de rede não obriga a refazer o download inteiro.
    """
    parametros = {"geocode": GEOCODE, "disease": DOENCA, "format": "csv",
                  "ew_start": 1, "ew_end": 53, "ey_start": ano, "ey_end": ano}
    for tentativa in range(1, tentativas + 1):
        try:
            r = requests.get(URL, params=parametros, timeout=90)
            r.raise_for_status()
            texto = r.text.strip()
            if not texto or texto.count("\n") < 1:
                raise ValueError("resposta vazia ou sem linhas de dados")
            return texto
        except Exception as erro:
            if tentativa == tentativas:
                raise RuntimeError(f"falha no ano {ano}: {erro}") from erro
            print(f"    tentativa {tentativa} falhou ({erro}); repetindo…")
            time.sleep(espera * tentativa)


def montar_base(ano_inicial, ano_final, dir_bruto):
    dir_bruto.mkdir(parents=True, exist_ok=True)
    partes = []
    for ano in range(ano_inicial, ano_final + 1):
        print(f"  baixando {ano}…", end=" ", flush=True)
        texto = baixar_ano(ano)
        # Guarda a resposta crua: cópia de segurança da fonte.
        (dir_bruto / f"dengue_{ano}.csv").write_text(texto, encoding="utf-8")
        parte = pd.read_csv(io.StringIO(texto))
        print(f"{len(parte)} semanas")
        partes.append(parte)

    base = pd.concat(partes, ignore_index=True)
    # A API devolve da semana mais recente para a mais antiga.
    base = base.drop_duplicates(subset="SE").sort_values("SE").reset_index(drop=True)
    base["data_iniSE"] = pd.to_datetime(base["data_iniSE"])
    return base


# ----------------------------- qualidade ----------------------------
def detectar_lacunas(base):
    """Semanas ausentes, checadas sobre as DATAS e não sobre o número da SE.

    O InfoDengue numera as semanas pelo padrão MMWR, em que alguns anos têm 53
    semanas (2014 é um deles), e isso não coincide com as semanas ISO do
    Python. Contar de 7 em 7 dias não depende de convenção nenhuma.
    """
    datas = pd.to_datetime(base["data_iniSE"]).sort_values()
    esperadas = pd.date_range(start=datas.min(), end=datas.max(), freq="7D")
    return esperadas, esperadas.difference(pd.DatetimeIndex(datas))


def relatorio(base, caminho_csv):
    se_ini, se_fim = int(base["SE"].min()), int(base["SE"].max())
    esperadas, lacunas = detectar_lacunas(base)

    colunas = [c for c in COLUNAS_ALVO + COLUNAS_CLIMA + COLUNAS_EPIDEMIO
               if c in base.columns]
    faltantes = (base[colunas].isna().mean() * 100).round(2).sort_values(ascending=False)
    cauda = base.tail(8)[["SE", "casos", "casos_est", "casos_est_min", "casos_est_max"]]

    papel = {}
    papel.update({c: "alvo" for c in COLUNAS_ALVO})
    papel.update({c: "clima" for c in COLUNAS_CLIMA})
    papel.update({c: "epidemiológica" for c in COLUNAS_EPIDEMIO})

    L = [
        "# Relatório de qualidade — base de dengue de Cuiabá-MT", "",
        f"Gerado em {date.today().isoformat()} · fonte: InfoDengue, "
        f"município {GEOCODE} (Cuiabá-MT)", "",
        "## Cobertura", "",
        f"- Período: SE {se_ini} a SE {se_fim} "
        f"({base['data_iniSE'].min().date()} a {base['data_iniSE'].max().date()})",
        f"- Semanas presentes: **{len(base)}**",
        f"- Semanas esperadas na grade: {len(esperadas)}",
        f"- Semanas ausentes: **{len(lacunas)}** "
        f"({len(lacunas) / len(esperadas) * 100:.1f}% da grade)", "",
        "## Semanas com lacuna", "",
    ]
    if len(lacunas):
        L += ["Datas de início das semanas ausentes:", "", "```",
              ", ".join(d.date().isoformat() for d in lacunas), "```"]
    else:
        L.append("Nenhuma. A série é contínua em todo o período.")

    L += ["", "## Faltantes por coluna (%)", "",
          "| Coluna | % faltante | Papel no trabalho |", "|---|---:|---|"]
    for coluna, pct in faltantes.items():
        L.append(f"| `{coluna}` | {pct:.2f} | {papel.get(coluna, '—')} |")

    L += ["", "## Atraso de notificação — últimas 8 semanas", "",
          "Quanto maior a diferença entre `casos` e `casos_est`, e quanto mais",
          "largo o intervalo `[min, max]`, menos consolidada está a semana.", "",
          "| SE | casos | casos_est | min | max |", "|---|---:|---:|---:|---:|"]
    for _, r in cauda.iterrows():
        L.append(f"| {int(r['SE'])} | {r['casos']:.0f} | {r['casos_est']:.0f} | "
                 f"{r['casos_est_min']:.0f} | {r['casos_est_max']:.0f} |")

    L += ["", "## Dicionário de dados", "", "| Coluna | Significado |", "|---|---|"]
    for coluna, sentido in DICIONARIO.items():
        if coluna in base.columns:
            L.append(f"| `{coluna}` | {sentido} |")

    L += ["", "## Observações", "",
          "- O InfoDengue **não fornece precipitação**: só temperatura "
          "(mín./méd./máx.) e umidade relativa (mín./méd./máx.). Para incluir "
          "chuva nos modelos será preciso o INMET (BDMEP, estação de Cuiabá).",
          "- A variável-alvo do trabalho é `casos_est`, que já incorpora a "
          "correção do atraso de notificação.",
          "- As 4 últimas semanas devem ser descartadas nas avaliações, "
          "conforme a Seção 4.2 do projeto.", "",
          f"Base gravada em `{caminho_csv}`.", ""]
    return "\n".join(L)


# ----------------------------- execução -----------------------------
SAIDA.mkdir(parents=True, exist_ok=True)
caminho_csv = SAIDA / "dengue_cuiaba_semanal.csv"

print(f"Baixando dengue em Cuiabá ({GEOCODE}), {ANO_INICIAL}–{ANO_FINAL}")
base = montar_base(ANO_INICIAL, ANO_FINAL, SAIDA / "bruto")

base.to_csv(caminho_csv, index=False, encoding="utf-8")
texto = relatorio(base, caminho_csv)
(SAIDA / "relatorio_qualidade.md").write_text(texto, encoding="utf-8")

print(f"\nBase: {len(base)} semanas, {len(base.columns)} colunas")
print(f"De {base['data_iniSE'].min().date()} a {base['data_iniSE'].max().date()}")

# ----------------------------- conferência --------------------------
colunas_vista = ["data_iniSE", "SE", "casos", "casos_est", "casos_est_min",
                 "casos_est_max", "tempmed", "umidmed", "Rt", "nivel"]
colunas_vista = [c for c in colunas_vista if c in base.columns]
try:
    from IPython.display import display, Markdown
    display(base[colunas_vista].head(3))
    display(base[colunas_vista].tail(3))
    display(Markdown(texto))
except ImportError:
    print(base[colunas_vista].head(3))
    print(base[colunas_vista].tail(3))

# Olhada rápida na série — não é a análise exploratória (essa é a Fase 3),
# é só para conferir que a série tem a cara que deveria ter.
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 3.6))
ax.plot(base["data_iniSE"], base["casos_est"], linewidth=1.1, color="#0E6B5B")
ax.set_xlabel("semana epidemiológica")
ax.set_ylabel("casos estimados")
ax.set_title("Dengue em Cuiabá-MT — casos estimados por semana (InfoDengue)")
ax.grid(alpha=.25)
fig.tight_layout()
plt.show()

# ----------------------------- baixar -------------------------------
shutil.make_archive("fase1_base_dengue_cuiaba", "zip", SAIDA)
print("\nArquivo pronto: fase1_base_dengue_cuiaba.zip")
try:
    from google.colab import files
    files.download("fase1_base_dengue_cuiaba.zip")
except ImportError:
    print("(fora do Colab: o zip está na pasta atual)")
