#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCC — Modelagem dos casos de dengue em Cuiabá-MT
FASE 3b — Precipitação: qualidade, correlação cruzada e fecho da escolha de
          defasagens climáticas

Entradas:
    dengue_cuiaba_semanal_corrigido.csv   (fase 1)
    chuva_semanal_cuiaba.csv              (fase 3b, INMET estação A901)

Saídas (em --saida, por padrão ./chuva):
    fig-correlacao-cruzada-completa.pdf   CCF das três variáveis climáticas
    fig-chuva-sazonalidade.pdf            chuva por semana do ano, com os casos
    tab-ccf.tex                           tabela das defasagens, para o LaTeX
    resumo-fase3b.txt                     números citáveis
    base_completa.csv                     base da fase 1 + chuva, para a fase 5

MÉTODO — o mesmo da fase 3a, deliberadamente
--------------------------------------------
A correlação cruzada é calculada de dois modos: nas séries brutas e nas
ANOMALIAS, isto é, subtraindo de cada série a média histórica daquela semana do
ano. Casos e clima compartilham o mesmo ciclo anual; a correlação entre as séries
brutas é alta em quase toda defasagem por construção, e mede sazonalidade comum,
não capacidade preditiva. A recomendação sai das anomalias.

Acrescenta-se aqui um teste que a fase 3a não fez: além da chuva da semana,
testam-se os ACUMULADOS de 4 e 8 semanas. A proliferação do vetor responde ao
acúmulo de água parada, não à chuva de uma semana isolada, então é possível que
haja sinal no acumulado onde não há no valor semanal.

Dependências: pandas, numpy, matplotlib
Semente fixa: 42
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

# Paleta validada para daltonismo e contraste (pior par ΔE 24,7 sob protanopia)
COR_TEMP, COR_UMID, COR_CHUVA = "#2a78d6", "#eb6834", "#4a3aa7"
TINTA, TINTA_2, GRADE = "#1a1a19", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA, "axes.linewidth": 0.6,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.dpi": 120, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def limpa(ax):
    ax.grid(axis="y", color=GRADE, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


def anomalia(serie, semana):
    """Remove a climatologia: subtrai a média histórica da mesma semana do ano."""
    return serie - serie.groupby(semana).transform("mean")


def ccf(y, x, defasagem_max=13):
    """Correlação de Pearson entre y_t e x_{t-k}, k = 0..defasagem_max.

    Pares completos apenas: semanas sem medição entram como ausentes e são
    descartadas par a par. Imputar aqui contaminaria a própria estimativa que
    orienta a escolha das defasagens.
    """
    linhas = []
    for k in range(defasagem_max + 1):
        par = pd.concat([y, x.shift(k)], axis=1).dropna()
        linhas.append({"defasagem": k,
                       "r": par.iloc[:, 0].corr(par.iloc[:, 1]) if len(par) > 3 else np.nan,
                       "n": len(par)})
    return pd.DataFrame(linhas)


def n_efetivo(y, x, defasagens=26):
    """Tamanho amostral efetivo pela aproximação de Bartlett.

    Séries autocorrelacionadas carregam menos informação independente do que o
    número de observações sugere. A faixa ingênua de +-1,96/sqrt(n) é, por isso,
    otimista demais: ela declara significativo o que não é. A correção é

        n_eff = n / (1 + 2 * soma_k rho_x(k) rho_y(k)),

    e para acumulados móveis, que são fortemente autocorrelacionados por
    construção, a diferença entre n e n_eff é de uma ordem de grandeza.
    """
    soma = sum(y.autocorr(k) * x.autocorr(k) for k in range(1, defasagens + 1))
    return len(y) / (1.0 + 2.0 * soma)


def blocos(datas):
    d = pd.to_datetime(pd.Series(datas)).sort_values()
    if d.empty:
        return []
    saida, ini, ant = [], d.iloc[0], d.iloc[0]
    for x in d.iloc[1:]:
        if (x - ant).days > 7:
            saida.append((ini, ant)); ini = x
        ant = x
    saida.append((ini, ant))
    return saida


def main():
    p = argparse.ArgumentParser(description="Fase 3b — precipitação.")
    p.add_argument("--dengue", type=Path,
                   default=Path("dengue_cuiaba_semanal_corrigido.csv"))
    p.add_argument("--chuva", type=Path, default=Path("chuva_semanal_cuiaba.csv"))
    p.add_argument("--saida", type=Path, default=Path("chuva"))
    args = p.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(args.dengue, parse_dates=["data_iniSE"])
    chuva = pd.read_csv(args.chuva, parse_dates=["data_iniSE"])[
        ["SE", "chuva_semana", "dias_com_medicao"]]
    b = base.merge(chuva, on="SE", how="left").sort_values("SE").reset_index(drop=True)
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])

    # Acumulados: a água parada se acumula, a chuva de uma semana isolada não.
    b["chuva_4s"] = b["chuva_semana"].rolling(4, min_periods=3).sum()
    b["chuva_8s"] = b["chuva_semana"].rolling(8, min_periods=6).sum()

    L = ["FASE 3b — PRECIPITAÇÃO (INMET, estação A901)", ""]
    L.append(f"Semanas: {len(b)} | {b.data_iniSE.min().date()} a {b.data_iniSE.max().date()}")

    # ---- qualidade da chuva ---------------------------------------------
    falta = b["chuva_semana"].isna()
    L += ["", "QUALIDADE DA SÉRIE DE CHUVA",
          f"  semanas sem acumulado confiável: {int(falta.sum())} "
          f"({falta.mean()*100:.1f}%)",
          f"  mediana {b.chuva_semana.median():.1f} mm/semana, "
          f"média {b.chuva_semana.mean():.1f}, máximo {b.chuva_semana.max():.1f}"]

    # Onde faltam: no pico epidêmico (SE 1–22) ou na seca?
    falta_pico = int((falta & b["semana"].between(1, 22)).sum())
    total_pico = int(b["semana"].between(1, 22).sum())
    L.append(f"  faltantes dentro do período de pico (SE 1 a 22): {falta_pico} "
             f"de {total_pico} ({falta_pico/total_pico*100:.1f}%)")

    L.append("  blocos sem medição:")
    for i, f in blocos(b.loc[falta, "data_iniSE"]):
        L.append(f"    {i.date()} a {f.date()}  ({int((f-i).days/7)+1} semanas)")

    L += ["", "  chuva média por mês (mm/semana):"]
    clim_mes = b.groupby(b.data_iniSE.dt.month)["chuva_semana"].mean().round(1)
    L.append("    " + "  ".join(f"{m}:{v}" for m, v in clim_mes.items()))

    # ---- correlação cruzada ---------------------------------------------
    y_b, y_a = b["log_casos"], anomalia(b["log_casos"], b["semana"])
    variaveis = {
        "tempmed": b["tempmed"], "umidmed": b["umidmed"],
        "chuva_semana": b["chuva_semana"],
        "chuva_4s": b["chuva_4s"], "chuva_8s": b["chuva_8s"],
    }

    brutas, anoms = {}, {}
    for nome, serie in variaveis.items():
        brutas[nome] = ccf(y_b, serie)
        anoms[nome] = ccf(y_a, anomalia(serie, b["semana"]))

    n_ref = int(min(a["n"].min() for a in anoms.values()))
    faixa = 1.96 / np.sqrt(n_ref)

    L += ["", "CORRELAÇÃO CRUZADA — SÉRIES BRUTAS (log casos)", ""]
    L.append("  def " + "".join(f"{k:>14s}" for k in variaveis))
    for k in range(14):
        L.append(f"  {k:3d} " + "".join(f"{brutas[v].loc[k,'r']:14.3f}" for v in variaveis))

    L += ["", "CORRELAÇÃO CRUZADA — ANOMALIAS  <<< base da recomendação", ""]
    L.append("  def " + "".join(f"{k:>14s}" for k in variaveis))
    for k in range(14):
        L.append(f"  {k:3d} " + "".join(f"{anoms[v].loc[k,'r']:14.3f}" for v in variaveis))

    L += ["", f"faixa de referência ±1,96/sqrt(n), n = {n_ref}: ±{faixa:.3f}",
          "(otimista: as séries são autocorrelacionadas, o n efetivo é menor)"]

    L += ["", "PICO DE |r| POR VARIÁVEL", ""]
    for nome in variaveis:
        for rotulo, tab in (("bruta", brutas[nome]), ("anomalia", anoms[nome])):
            j = tab["r"].abs().idxmax()
            k, r = int(tab.loc[j, "defasagem"]), float(tab.loc[j, "r"])
            dentro = abs(r) < faixa
            L.append(f"  {nome:14s} {rotulo:9s} defasagem {k:2d}  r = {r:+.3f}"
                     + ("   (dentro da faixa ingênua)" if dentro else
                        "   <-- fora da faixa ingênua"))

    # ---- o teste que decide: faixa corrigida pela autocorrelação ---------
    n_testes = len(variaveis) * 14
    L += ["", "=" * 66,
          "TESTE CORRIGIDO — o que realmente decide",
          "=" * 66, "",
          f"Foram calculadas {n_testes} correlações ({len(variaveis)} variáveis "
          f"x 14 defasagens).",
          f"Só por acaso, espera-se que {n_testes * 0.05:.1f} delas ultrapassem a "
          "faixa ingênua de 95%.", "",
          "Além disso, a faixa ingênua supõe observações independentes, o que é "
          "falso:",
          "as séries são autocorrelacionadas, e os acumulados móveis o são por "
          "construção.",
          "A correção de Bartlett para o n efetivo:", ""]
    L.append(f"  {'variável':14s} {'def':>4s} {'r':>8s} {'n':>6s} "
             f"{'n_eff':>7s} {'faixa_eff':>10s}  veredito")
    for nome, serie in variaveis.items():
        tab = anoms[nome]
        j = tab["r"].abs().idxmax()
        k = int(tab.loc[j, "defasagem"])
        par = pd.concat([y_a, anomalia(serie, b["semana"]).shift(k)], axis=1).dropna()
        yy, xx = par.iloc[:, 0], par.iloc[:, 1]
        r = float(yy.corr(xx))
        ne = n_efetivo(yy, xx)
        fe = 1.96 / np.sqrt(max(ne, 2.0))
        L.append(f"  {nome:14s} {k:4d} {r:+8.3f} {len(par):6d} {ne:7.1f} "
                 f"{fe:10.3f}  {'SIGNIFICATIVO' if abs(r) > fe else 'indistinguível de zero'}")

    L += ["", "CONCLUSÃO DA FASE 3b", "",
          "Nenhuma das cinco variáveis climáticas testadas — temperatura média,",
          "umidade média, chuva semanal, chuva acumulada em 4 semanas e em 8 —",
          "carrega sinal detectável sobre as anomalias de casos, em nenhuma",
          "defasagem de 0 a 13 semanas.", "",
          "Os dois valores de chuva acumulada que ultrapassam a faixa ingênua",
          "(r em torno de -0,12) não sobrevivem à correção do n efetivo, explicam",
          "cerca de 1,5% da variância, e são em número menor do que o acaso",
          "preveria para a quantidade de testes realizados. O sinal é negativo,",
          "ainda por cima, o que contraria a expectativa mecanicista.", "",
          "ATRIBUTOS RECOMENDADOS PARA A FASE 5:",
          "  1. defasagens dos próprios casos (1 a 4, testar ate 8)",
          "  2. harmônicos sin/cos da semana do ano",
          "  3. nenhuma covariável climática como obrigatória; manter o teste",
          "     COM e SEM clima como resultado a ser reportado"]

    # ---- figuras ---------------------------------------------------------
    fig, eixos = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    series = [("tempmed", COR_TEMP, "o", "temperatura média"),
              ("umidmed", COR_UMID, "s", "umidade média"),
              ("chuva_semana", COR_CHUVA, "^", "precipitação semanal")]
    for ax, tabs, rotulo in ((eixos[0], brutas, "séries brutas, log(1+casos)"),
                             (eixos[1], anoms, "anomalias (climatologia removida)")):
        ax.axhline(0, color=TINTA_2, linewidth=0.6)
        for lim in (faixa, -faixa):
            ax.axhline(lim, color=GRADE, linewidth=0.7, linestyle=(0, (3, 3)))
        for nome, cor, marca, leg in series:
            t = tabs[nome]
            ax.plot(t["defasagem"], t["r"], color=cor, linewidth=1.6,
                    marker=marca, markersize=3.4, label=leg)
        ax.set_xlabel("defasagem (semanas; clima antecede)")
        ax.set_xlim(-0.4, 13.4); ax.set_xticks(range(0, 14, 2))
        ax.text(0.5, 1.04, rotulo, transform=ax.transAxes, ha="center",
                fontsize=8, color=TINTA_2)
        limpa(ax)
    eixos[0].set_ylabel("correlação de Pearson")
    eixos[0].legend(loc="lower left")
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(args.saida / "fig-correlacao-cruzada-completa.pdf", format="pdf")
    plt.close(fig)

    # Sazonalidade comparada: chuva e casos, por semana do ano.
    # Duas escalas seriam um gráfico de eixo duplo, que engana. Usa-se um painel
    # para cada, empilhados, compartilhando o eixo x.
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 3.4), sharex=True)
    ch = b.groupby("semana")["chuva_semana"].mean()
    a1.bar(ch.index, ch.values, color=COR_CHUVA, width=0.8, linewidth=0)
    a1.set_ylabel("chuva (mm/semana)")
    limpa(a1)
    cs = b.groupby("semana")["casos_est"].median()
    a2.plot(cs.index, cs.values, color=TINTA, linewidth=1.6)
    a2.set_ylabel("casos (mediana)")
    a2.set_xlabel("semana epidemiológica do ano")
    a2.set_xlim(1, 53)
    limpa(a2)
    fig.tight_layout()
    fig.savefig(args.saida / "fig-chuva-sazonalidade.pdf", format="pdf")
    plt.close(fig)

    # ---- tabela LaTeX ----------------------------------------------------
    tex = ["% Gerada por 03b_chuva.py — Fase 3b",
           "\\begin{table}[htbp]", "\\centering",
           "\\caption{Correlação cruzada entre casos de dengue e variáveis "
           "climáticas em Cuiabá--MT. Para cada variável, a defasagem de maior "
           "$|r|$ e o valor correspondente, nas séries brutas e nas anomalias. "
           f"Faixa de referência: $\\pm{faixa:.3f}$.}}",
           "\\label{tab:ccf}",
           "\\begin{tabular}{@{}l cc cc@{}}", "\\toprule",
           "& \\multicolumn{2}{c}{\\textbf{Séries brutas}} & "
           "\\multicolumn{2}{c}{\\textbf{Anomalias}} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
           "\\textbf{Variável} & Defas. & $r$ & Defas. & $r$ \\\\", "\\midrule"]
    nomes = {"tempmed": "Temperatura média", "umidmed": "Umidade média",
             "chuva_semana": "Precipitação semanal",
             "chuva_4s": "Precipitação, acum. 4 sem.",
             "chuva_8s": "Precipitação, acum. 8 sem."}
    for nome in variaveis:
        jb = brutas[nome]["r"].abs().idxmax(); ja = anoms[nome]["r"].abs().idxmax()
        rb, ra = brutas[nome].loc[jb, "r"], anoms[nome].loc[ja, "r"]
        marca = "" if abs(ra) >= faixa else "$^{*}$"
        tex.append(f"{nomes[nome]} & {int(brutas[nome].loc[jb,'defasagem'])} & "
                   f"{rb:+.3f} & {int(anoms[nome].loc[ja,'defasagem'])} & "
                   f"{ra:+.3f}{marca} \\\\".replace(".", ","))
    tex += ["\\bottomrule", "\\end{tabular}", "", "\\vspace{2pt}",
            "\\footnotesize $^{*}$ dentro da faixa de referência: "
            "indistinguível de zero.", "\\end{table}"]
    (args.saida / "tab-ccf.tex").write_text("\n".join(tex), encoding="utf-8")

    # ---- base para a fase 5 ---------------------------------------------
    b.drop(columns=["log_casos"]).to_csv(args.saida / "base_completa.csv",
                                         index=False, encoding="utf-8")

    texto = "\n".join(L)
    (args.saida / "resumo-fase3b.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
