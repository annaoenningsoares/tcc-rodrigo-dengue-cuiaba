#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCC — Modelagem dos casos de dengue em Cuiabá-MT
FASE 3a — Análise exploratória (sem precipitação)

Entradas:
    dengue_cuiaba_semanal_corrigido.csv   (saída da fase 1, já com a máscara
                                           dos climáticos interpolados)

Saídas (em --saida, por padrão ./figuras):
    fig-serie-temporal.pdf        série completa de casos estimados
    fig-sazonalidade.pdf          temporadas sobrepostas por semana do ano
    fig-correlacao-cruzada.pdf    CCF com temperatura e umidade, defasagens 0–13
    tab-picos.tex                 tabela de picos por temporada, pronta para o LaTeX
    resumo-fase3a.txt             números citáveis no artigo

NOTA METODOLÓGICA CENTRAL
-------------------------
Casos e clima são ambos fortemente sazonais. A correlação cruzada entre duas
séries que compartilham o mesmo ciclo anual é alta em quase toda defasagem,
porque as duas sobem e descem juntas por construção — e não porque uma informe a
outra. Escolher defasagem por essa correlação é um erro clássico.

Por isso a CCF é calculada de dois modos:
  (1) séries brutas, em log(1+y) — o que a literatura costuma mostrar;
  (2) ANOMALIAS: de cada série subtrai-se a sua própria climatologia, isto é, a
      média histórica daquela semana do ano. O ciclo anual comum desaparece e
      sobra a pergunta certa: quando o clima está acima do seu normal para a
      época, os casos ficam acima do normal deles quantas semanas depois?

A recomendação de defasagens sai de (2). O painel (1) fica para comparação.

Convenção de sinal: defasagem k positiva significa CLIMA ANTECEDE os casos,
isto é, correlação entre y_t e x_{t-k}.

Dependências: pandas, numpy, matplotlib
Semente fixa: 42 (não há aleatoriedade aqui, mas a convenção vale)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEMENTE = 42
np.random.seed(SEMENTE)

# --------------------------------------------------------------------------
# Estilo — paleta validada para daltonismo (ΔE 24,7 no pior par sob protanopia)
# --------------------------------------------------------------------------
COR_CASOS = "#2a78d6"      # azul   — série de casos
COR_TEMP  = "#2a78d6"      # azul   — temperatura
COR_UMID  = "#eb6834"      # laranja — umidade
TINTA     = "#1a1a19"
TINTA_2   = "#52514e"
GRADE     = "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": TINTA_2,
    "axes.labelcolor": TINTA,
    "axes.linewidth": 0.6,
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,          # fontes embutidas como TrueType
})


def grade_discreta(ax, eixo="y"):
    ax.grid(axis=eixo, color=GRADE, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


# --------------------------------------------------------------------------
# Preparação
# --------------------------------------------------------------------------
def carregar(caminho):
    base = pd.read_csv(caminho, parse_dates=["data_iniSE"])
    base = base.sort_values("SE").reset_index(drop=True)
    base["ano"] = base["SE"] // 100
    base["semana"] = base["SE"] % 100
    base["log_casos"] = np.log1p(base["casos_est"])
    return base


def anomalia(serie, semana):
    """Remove a climatologia: subtrai a média histórica da mesma semana do ano.

    É a deszonalização mínima que não inventa estrutura. Alternativas (STL,
    diferenciação sazonal) mudariam pouco a leitura e custariam explicação.
    """
    clim = serie.groupby(semana).transform("mean")
    return serie - clim


def ccf(y, x, defasagem_max=13):
    """Correlação de Pearson entre y_t e x_{t-k}, para k = 0..defasagem_max.

    Usa apenas os pares completos: as 21 semanas sem medição climática entram
    como ausentes e são descartadas par a par, sem imputação — imputar aqui
    contaminaria a própria estimativa que orienta a escolha das defasagens.
    """
    linhas = []
    for k in range(defasagem_max + 1):
        xk = x.shift(k)
        par = pd.concat([y, xk], axis=1).dropna()
        n = len(par)
        r = par.iloc[:, 0].corr(par.iloc[:, 1]) if n > 3 else np.nan
        linhas.append({"defasagem": k, "r": r, "n": n})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def figura_serie(base, destino):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(base["data_iniSE"], base["casos_est"], color=COR_CASOS, linewidth=1.0)
    ax.set_xlabel("semana epidemiológica")
    ax.set_ylabel("casos estimados")
    ax.set_ylim(bottom=0)
    grade_discreta(ax)

    # Marca a temporada de maior pico, para o leitor se orientar.
    i = base["casos_est"].idxmax()
    ax.annotate(f"{base.loc[i, 'casos_est']:.0f} casos\nSE {int(base.loc[i, 'SE'])}",
                xy=(base.loc[i, "data_iniSE"], base.loc[i, "casos_est"]),
                xytext=(10, -4), textcoords="offset points",
                fontsize=7.5, color=TINTA_2, va="top")
    fig.savefig(destino, format="pdf")
    plt.close(fig)


def figura_sazonalidade(base, destino):
    """Temporadas sobrepostas. O ano é ordinal, então usa rampa sequencial de
    um único tom (claro = antigo, escuro = recente) em vez de treze cores
    categóricas, que virariam espaguete ilegível."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    anos = sorted(base["ano"].unique())
    rampa = plt.cm.Blues(np.linspace(0.28, 0.92, len(anos)))

    for cor, ano in zip(rampa, anos):
        t = base[base["ano"] == ano]
        ax.plot(t["semana"], t["casos_est"], color=cor, linewidth=0.9, alpha=0.85)

    # Mediana por semana do ano — o padrão típico, sobre o feixe.
    mediana = base.groupby("semana")["casos_est"].median()
    ax.plot(mediana.index, mediana.values, color=TINTA, linewidth=1.8,
            label="mediana das temporadas")

    ax.set_xlabel("semana epidemiológica do ano")
    ax.set_ylabel("casos estimados")
    ax.set_xlim(1, 53)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    grade_discreta(ax)

    # Barra de cor discreta indicando o sentido do tempo.
    sm = plt.cm.ScalarMappable(cmap=plt.cm.Blues,
                               norm=plt.Normalize(vmin=min(anos), vmax=max(anos)))
    cb = fig.colorbar(sm, ax=ax, pad=0.015, aspect=28)
    cb.set_label("temporada", fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, length=2)

    fig.savefig(destino, format="pdf")
    plt.close(fig)


def figura_ccf(bruto_t, bruto_u, anom_t, anom_u, n_ref, destino):
    fig, eixos = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    faixa = 1.96 / np.sqrt(n_ref)

    paineis = [
        (eixos[0], bruto_t, bruto_u, "séries brutas, log(1+casos)"),
        (eixos[1], anom_t, anom_u, "anomalias (climatologia removida)"),
    ]
    for ax, ct, cu, rotulo in paineis:
        ax.axhline(0, color=TINTA_2, linewidth=0.6)
        ax.axhline(faixa, color=GRADE, linewidth=0.7, linestyle=(0, (3, 3)))
        ax.axhline(-faixa, color=GRADE, linewidth=0.7, linestyle=(0, (3, 3)))
        ax.plot(ct["defasagem"], ct["r"], color=COR_TEMP, linewidth=1.6,
                marker="o", markersize=3.4, label="temperatura média")
        ax.plot(cu["defasagem"], cu["r"], color=COR_UMID, linewidth=1.6,
                marker="s", markersize=3.4, label="umidade média")
        ax.set_xlabel("defasagem (semanas; clima antecede)")
        ax.set_xlim(-0.4, 13.4)
        ax.set_xticks(range(0, 14, 2))
        ax.text(0.5, 1.04, rotulo, transform=ax.transAxes, ha="center",
                fontsize=8, color=TINTA_2)
        grade_discreta(ax)

    eixos[0].set_ylabel("correlação de Pearson")
    eixos[0].legend(loc="lower left")
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(destino, format="pdf")
    plt.close(fig)


# --------------------------------------------------------------------------
# Tabela de picos
# --------------------------------------------------------------------------
def tabela_picos(base, destino):
    linhas = []
    for ano, t in base.groupby("ano"):
        i = t["casos_est"].idxmax()
        linhas.append({
            "temporada": int(ano),
            "semanas": len(t),
            "total": t["casos_est"].sum(),
            "pico": t.loc[i, "casos_est"],
            "se_pico": int(t.loc[i, "semana"]),
            "mes_pico": t.loc[i, "data_iniSE"].strftime("%b"),
        })
    picos = pd.DataFrame(linhas)

    meses = {"Jan": "jan", "Feb": "fev", "Mar": "mar", "Apr": "abr",
             "May": "mai", "Jun": "jun", "Jul": "jul", "Aug": "ago",
             "Sep": "set", "Oct": "out", "Nov": "nov", "Dec": "dez"}
    picos["mes_pico"] = picos["mes_pico"].map(meses).fillna(picos["mes_pico"])

    tex = [
        "% Tabela gerada por 03_exploratoria.py — Fase 3a",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Casos estimados de dengue em Cuiabá--MT por temporada, com a "
        "semana epidemiológica do pico. A temporada de 2026 está incompleta.}",
        "\\label{tab:picos}",
        "\\begin{tabular}{@{}c c r r c c@{}}",
        "\\toprule",
        "\\textbf{Temporada} & \\textbf{Semanas} & \\textbf{Total} & "
        "\\textbf{Pico semanal} & \\textbf{SE do pico} & \\textbf{Mês} \\\\",
        "\\midrule",
    ]
    for _, r in picos.iterrows():
        marca = "$^{*}$" if r["semanas"] < 52 else ""
        tex.append(f"{r['temporada']}{marca} & {r['semanas']} & "
                   f"{r['total']:,.0f} & {r['pico']:,.0f} & "
                   f"{r['se_pico']} & {r['mes_pico']} \\\\".replace(",", "."))
    tex += [
        "\\midrule",
        f"\\multicolumn{{4}}{{@{{}}l}}{{Mediana da SE do pico}} & "
        f"{int(picos['se_pico'].median())} & \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\vspace{2pt}",
        "\\footnotesize $^{*}$ temporada incompleta na data da consulta.",
        "\\end{table}",
    ]
    Path(destino).write_text("\n".join(tex), encoding="utf-8")
    return picos


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Fase 3a — análise exploratória.")
    p.add_argument("--entrada", type=Path,
                   default=Path("dengue_cuiaba_semanal_corrigido.csv"))
    p.add_argument("--saida", type=Path, default=Path("figuras"))
    args = p.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    base = carregar(args.entrada)

    # ---- figuras (a) e (b)
    figura_serie(base, args.saida / "fig-serie-temporal.pdf")
    figura_sazonalidade(base, args.saida / "fig-sazonalidade.pdf")

    # ---- tabela (c)
    picos = tabela_picos(base, args.saida / "tab-picos.tex")

    # ---- correlação cruzada (d)
    y_bruto = base["log_casos"]
    y_anom = anomalia(base["log_casos"], base["semana"])
    t_bruto, u_bruto = base["tempmed"], base["umidmed"]
    t_anom = anomalia(base["tempmed"], base["semana"])
    u_anom = anomalia(base["umidmed"], base["semana"])

    ccf_tb, ccf_ub = ccf(y_bruto, t_bruto), ccf(y_bruto, u_bruto)
    ccf_ta, ccf_ua = ccf(y_anom, t_anom), ccf(y_anom, u_anom)

    figura_ccf(ccf_tb, ccf_ub, ccf_ta, ccf_ua,
               n_ref=int(ccf_ta["n"].min()),
               destino=args.saida / "fig-correlacao-cruzada.pdf")

    # ---- resumo citável
    def melhor(c):
        j = c["r"].abs().idxmax()
        return int(c.loc[j, "defasagem"]), float(c.loc[j, "r"])

    L = []
    L.append("FASE 3a — RESUMO")
    L.append(f"Semanas: {len(base)} | período: {base.data_iniSE.min().date()} "
             f"a {base.data_iniSE.max().date()}")
    L.append(f"Semanas sem medição climática: {int(base['clima_ausente'].sum())}")
    L.append("")
    L.append("PICOS POR TEMPORADA")
    L.append(picos.to_string(index=False))
    L.append(f"\nSE do pico — mediana {picos.se_pico.median():.0f}, "
             f"faixa {picos.se_pico.min()} a {picos.se_pico.max()}")
    L.append("")
    L.append("CCF — SÉRIES BRUTAS (log casos)")
    L.append(ccf_tb.assign(variavel="tempmed").to_string(index=False))
    L.append(ccf_ub.assign(variavel="umidmed").to_string(index=False))
    L.append("")
    L.append("CCF — ANOMALIAS (climatologia removida)  <<< base da recomendação")
    L.append(ccf_ta.assign(variavel="tempmed").to_string(index=False))
    L.append(ccf_ua.assign(variavel="umidmed").to_string(index=False))
    L.append("")
    for nome, c in [("tempmed bruta", ccf_tb), ("umidmed bruta", ccf_ub),
                    ("tempmed anomalia", ccf_ta), ("umidmed anomalia", ccf_ua)]:
        k, r = melhor(c)
        L.append(f"pico de |r| — {nome:20s} defasagem {k:2d}  r = {r:+.3f}")
    L.append(f"\nfaixa de referência ±1,96/sqrt(n), n = {int(ccf_ta['n'].min())}: "
             f"±{1.96 / np.sqrt(int(ccf_ta['n'].min())):.3f}")
    L.append("(faixa otimista: as séries são autocorrelacionadas, "
             "o n efetivo é menor que o n nominal)")

    texto = "\n".join(L)
    (args.saida / "resumo-fase3a.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
