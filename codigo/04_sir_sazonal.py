#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCC — Modelagem dos casos de dengue em Cuiabá-MT
FASE 4 — Modelo compartimental SIR com transmissão sazonal

Entrada:  dengue_cuiaba_semanal_corrigido.csv  (fase 1)
Saídas (em --saida, por padrão ./sir):
    fig-sir-ajuste.pdf        curva ajustada sobre os casos observados
    fig-sir-residuos.pdf      diagnóstico dos resíduos (4 painéis)
    fig-sir-suscetiveis.pdf   trajetória de S(t) — explica o comportamento
    tab-sir-parametros.tex    estimativas, prontas para o LaTeX
    resumo-fase4.txt          números citáveis

MODELO (equações 1 a 4 do projeto)
    dS/dt = mu N - beta(t) S I / N - mu S
    dI/dt = beta(t) S I / N - (gamma + mu) I
    dR/dt = gamma I - mu R
    beta(t) = beta0 [1 + beta1 cos(2 pi (t - phi) / 52)]
    R0 = beta0 / (gamma + mu)
Acrescenta-se o acumulador C, com dC/dt = beta(t) S I / N, para extrair a
incidência semanal como diferença de C entre semanas — que é a quantidade
comparável aos casos notificados, e não o compartimento I.

PARÂMETROS FIXADOS PELA LITERATURA
    1/gamma — intervalo de geração humano-a-humano da dengue.
        Siraj et al. (2017), PLOS NTD 11(7):e0005797: o intervalo de geração
        médio cai de 30 dias a 25 °C para 15 dias a 35 °C. A temperatura média
        semanal mediana de Cuiabá na série é 26,1 °C; interpolando linearmente
        entre esses dois pontos, 1/gamma ~ 28 dias ~ 4 semanas.
        A interpolação é aproximação nossa, e por isso a Seção de sensibilidade
        refaz o ajuste com 1/gamma de 2, 3, 4 e 5 semanas.
        O intervalo de geração é a escolha correta aqui — e não o período
        virêmico humano de ~5 dias — porque o vetor está IMPLÍCITO em beta(t):
        o compartimento I representa uma geração completa de transmissão, que
        inclui incubação intrínseca, período infeccioso e incubação extrínseca
        no mosquito (Chan e Johansson, 2012, PLOS ONE 7(11):e50972).
    mu — taxa de reposição populacional, 1 / expectativa de vida.
        IBGE, Tábuas Completas de Mortalidade 2024: 76,6 anos ao nascer.
        mu = 1 / (76,6 * 52,18) ~ 2,50e-4 por semana.

PARÂMETROS ESTIMADOS
    beta0, beta1, phi — como pede o projeto.
    S0, I0 — as condições iniciais NÃO são conhecidas e influenciam o ajuste
        tanto quanto beta0. Deixá-las fixas seria esconder uma escolha
        arbitrária dentro do resultado, então são estimadas junto.
        ATENÇÃO À IDENTIFICABILIDADE: a subnotificação e o tamanho do
        reservatório suscetível não são separáveis a partir de uma série de
        casos notificados. Fixamos a fração de notificação em 1 e S0 absorve
        as duas coisas. Portanto S0 deve ser lido como "reservatório suscetível
        efetivo que produz os casos observados", e não como prevalência real de
        suscetíveis. Essa é exatamente a limitação que o projeto antecipa na
        Seção 3.1.

Dependências: pandas, numpy, scipy, matplotlib
Semente fixa: 42
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

SEMENTE = 42
rng = np.random.default_rng(SEMENTE)

# ---- parâmetros fixos ----------------------------------------------------
GAMMA_PADRAO = 1.0 / 4.0          # 1/gamma = 4 semanas (Siraj et al., 2017)
# mu — reposicao populacional. Usa-se a expectativa de vida do BRASIL (IBGE,
# Tabuas Completas de Mortalidade 2024: 76,6 anos), e nao a de Cuiaba (Atlas do
# Desenvolvimento Humano, 75,01 anos, ano de referencia 2010), por duas razoes:
#   (1) a troca move R0 de 1,36983 para 1,36980 — terceira casa decimal, porque
#       mu vale ~0,1% de (gamma + mu);
#   (2) reajustar o SIR mudaria as previsoes da fase 7 e do hibrido, o que
#       reabriria o conjunto de teste (aberto uma unica vez em 16/9/2026).
# NAO alterar este valor sem decisao explicita sobre o protocolo.
MU = 1.0 / (76.6 * 52.18)         # IBGE, Tábuas de Mortalidade 2024
ANO_FIM_TREINO = 2023

# ---- estilo (mesma paleta validada da fase 3a) ---------------------------
COR_OBS = "#52514e"
COR_MOD = "#2a78d6"
COR_ALT = "#eb6834"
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


def limpa(ax, eixo="y"):
    ax.grid(axis=eixo, color=GRADE, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


# --------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------
def beta_de_t(t, beta0, beta1, phi):
    return beta0 * (1.0 + beta1 * np.cos(2.0 * np.pi * (t - phi) / 52.0))


def campo(t, estado, beta0, beta1, phi, gamma, N):
    S, I, R, C = estado
    forca = beta_de_t(t, beta0, beta1, phi) * S * I / N
    return [
        MU * N - forca - MU * S,
        forca - (gamma + MU) * I,
        gamma * I - MU * R,
        forca,                      # acumulador de infecções
    ]


def incidencia_semanal(par, semanas, gamma, N):
    """Integra o sistema e devolve a incidência de cada semana."""
    beta0, beta1, phi, s0_frac, i0_frac = par
    S0, I0 = s0_frac * N, i0_frac * N
    R0_comp = max(N - S0 - I0, 0.0)

    sol = solve_ivp(
        campo, (semanas[0], semanas[-1] + 1.0), [S0, I0, R0_comp, 0.0],
        t_eval=np.append(semanas, semanas[-1] + 1.0),
        args=(beta0, beta1, phi, gamma, N),
        method="LSODA", rtol=1e-7, atol=1e-4, max_step=2.0,
    )
    if not sol.success:
        return None
    return np.diff(sol.y[3])          # infecções por semana


def residuos(par, semanas, y_obs, gamma, N):
    inc = incidencia_semanal(par, semanas, gamma, N)
    if inc is None or not np.all(np.isfinite(inc)):
        return np.full_like(y_obs, 1e3)
    # Escala log estabiliza a variância e impede que as duas ou três maiores
    # semanas dominem o ajuste inteiro.
    return np.log1p(np.clip(inc, 0, None)) - np.log1p(y_obs)


LIMITES = (
    #  beta0, beta1,  phi, S0_frac, I0_frac
    [0.05, 0.0, -26.0, 1e-4, 1e-9],
    [3.00, 0.99, 26.0, 0.95, 1e-2],
)


def ajustar(semanas, y_obs, gamma, N, partidas):
    """Ajusta a partir de vários pontos iniciais e devolve todas as tentativas."""
    tentativas = []
    for nome, p0 in partidas:
        try:
            r = least_squares(residuos, p0, bounds=LIMITES, method="trf",
                              args=(semanas, y_obs, gamma, N),
                              xtol=1e-12, ftol=1e-12, max_nfev=4000)
            tentativas.append({
                "partida": nome, "p0": list(p0), "x": list(r.x),
                "sqr": float(np.sum(r.fun ** 2)), "sucesso": bool(r.success),
            })
        except Exception as e:                      # noqa: BLE001
            tentativas.append({"partida": nome, "p0": list(p0), "x": None,
                               "sqr": np.inf, "sucesso": False, "erro": str(e)})
    tentativas.sort(key=lambda d: d["sqr"])
    return tentativas


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Fase 4 — SIR sazonal.")
    p.add_argument("--entrada", type=Path,
                   default=Path("dengue_cuiaba_semanal_corrigido.csv"))
    p.add_argument("--saida", type=Path, default=Path("sir"))
    args = p.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(args.entrada, parse_dates=["data_iniSE"]).sort_values("SE")
    base["ano"] = base["SE"] // 100
    treino = base[base["ano"] <= ANO_FIM_TREINO].reset_index(drop=True)

    N = float(treino["pop"].mean())
    semanas = np.arange(len(treino), dtype=float)
    y_obs = treino["casos_est"].to_numpy(dtype=float)

    L = ["FASE 4 — SIR SAZONAL", ""]
    L.append(f"Treino: {treino.data_iniSE.min().date()} a "
             f"{treino.data_iniSE.max().date()}  ({len(treino)} semanas)")
    L.append(f"N (população média do treino): {N:,.0f}".replace(",", "."))
    L.append(f"gamma fixo = {GAMMA_PADRAO:.4f}/semana  (1/gamma = "
             f"{1 / GAMMA_PADRAO:.0f} semanas)")
    L.append(f"mu fixo    = {MU:.3e}/semana  (1/mu = {1 / MU / 52.18:.1f} anos)")
    L.append("")

    # ---- multi-partida ---------------------------------------------------
    partidas = [
        ("A (phi=13, base da fase 3a)", [0.50, 0.50, 13.0, 0.30, 1e-5]),
        ("B (phi=13, beta alto)",        [1.20, 0.80, 13.0, 0.10, 1e-4]),
        ("C (phi=13, S0 grande)",        [0.35, 0.30, 13.0, 0.70, 1e-6]),
        ("D (phi=0)",                    [0.60, 0.50,  0.0, 0.30, 1e-5]),
        ("E (phi=26, oposto)",           [0.60, 0.50, 26.0, 0.30, 1e-5]),
        ("F (sazonalidade fraca)",       [0.80, 0.05, 13.0, 0.20, 1e-5]),
    ]
    tentativas = ajustar(semanas, y_obs, GAMMA_PADRAO, N, partidas)

    L.append("CONVERGÊNCIA — seis pontos de partida")
    L.append(f"{'partida':30s} {'SQR':>12s}  beta0   beta1    phi     S0      I0")
    for t in tentativas:
        if t["x"] is None:
            L.append(f"{t['partida']:30s} {'falhou':>12s}")
            continue
        b0, b1, ph, s0, i0 = t["x"]
        L.append(f"{t['partida']:30s} {t['sqr']:12.2f}  {b0:5.3f}  {b1:5.3f}  "
                 f"{ph:6.2f}  {s0:6.4f}  {i0:.2e}")

    melhor = tentativas[0]
    beta0, beta1, phi, s0f, i0f = melhor["x"]
    R0 = beta0 / (GAMMA_PADRAO + MU)

    espalhamento = np.ptp([t["sqr"] for t in tentativas if np.isfinite(t["sqr"])])
    L += ["", f"Melhor ajuste: partida {melhor['partida']}",
          f"  beta0 = {beta0:.4f}   beta1 = {beta1:.4f}   phi = {phi:.2f} semanas",
          f"  S0 = {s0f:.4f} da população   I0 = {i0f:.3e}",
          f"  R0 = beta0/(gamma+mu) = {R0:.3f}",
          f"  amplitude de SQR entre as partidas: {espalhamento:.2f}"]

    # ---- ajuste e resíduos ----------------------------------------------
    inc = incidencia_semanal(melhor["x"], semanas, GAMMA_PADRAO, N)
    res = np.log1p(inc) - np.log1p(y_obs)

    # ---- comparação por temporada: onde o modelo realmente falha ---------
    tmp = treino.assign(modelo=inc)
    por_ano = tmp.groupby("ano").agg(obs=("casos_est", "sum"),
                                     mod=("modelo", "sum")).round(0)
    por_ano["razao"] = (por_ano["mod"] / por_ano["obs"]).round(2)
    L += ["", "TOTAL POR TEMPORADA — observado x modelo",
          por_ano.to_string()]
    L.append(f"\nrazão modelo/observado: mínimo {por_ano.razao.min():.2f}, "
             f"máximo {por_ano.razao.max():.2f}")

    # ---- referência: quanto vale a climatologia simples -------------------
    # Duas versoes da climatologia semanal, porque a escolha importa:
    #  (a) media ARITMETICA dos casos por semana do ano. E' o palpite trivial
    #      natural na escala de casos, mas nao e' o melhor palpite constante
    #      quando a SQR e' medida em log: por Jensen, log(media) >= media(log),
    #      entao ela fica sistematicamente acima e paga por isso.
    #  (b) media dos log(1+y) por semana do ano — a media geometrica. E' a
    #      constante que MINIMIZA a SQR na escala em que o ajuste foi feito,
    #      ou seja, a climatologia na sua melhor versao possivel.
    # A comparacao honesta com o SIR e' contra (b). Reporta-se as duas.
    sem_ano = tmp["SE"] % 100
    clim_arit = tmp.groupby(sem_ano)["casos_est"].transform("mean")
    clim_log = np.log1p(y_obs)
    clim_geom = pd.Series(clim_log).groupby(sem_ano.to_numpy()).transform("mean")
    sqr_modelo = float(np.sum(res ** 2))
    sqr_clim = float(np.sum((np.log1p(clim_arit) - np.log1p(y_obs)) ** 2))
    sqr_clim_g = float(np.sum((clim_geom.to_numpy() - np.log1p(y_obs)) ** 2))
    L += ["", "REFERÊNCIA",
          f"  SQR do SIR ajustado           : {sqr_modelo:9.2f}",
          f"  SQR da climatologia aritmética: {sqr_clim:9.2f}",
          f"  SQR da climatologia ótima (log): {sqr_clim_g:9.2f}",
          f"  ganho do SIR sobre a ótima    : "
          f"{(1 - sqr_modelo / sqr_clim_g) * 100:8.1f}%",
          "  (a climatologia é o modelo trivial 'repita a média daquela "
          "semana do ano'; o SIR precisa ao menos empatar com ela)"]

    # ---- sensibilidade a 1/gamma ----------------------------------------
    L += ["", "SENSIBILIDADE A 1/gamma"]
    L.append(f"{'1/gamma':>8s} {'beta0':>7s} {'beta1':>7s} {'phi':>7s} "
             f"{'R0':>7s} {'SQR':>10s}")
    for semanas_ger in (2.0, 3.0, 4.0, 5.0):
        g = 1.0 / semanas_ger
        t2 = ajustar(semanas, y_obs, g, N, partidas[:3])[0]
        if t2["x"] is None:
            continue
        b0, b1, ph, _, _ = t2["x"]
        L.append(f"{semanas_ger:8.0f} {b0:7.3f} {b1:7.3f} {ph:7.2f} "
                 f"{b0 / (g + MU):7.3f} {t2['sqr']:10.2f}")

    # ---- figuras ---------------------------------------------------------
    datas = treino["data_iniSE"]

    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(datas, y_obs, color=COR_OBS, linewidth=0.9, label="observado")
    ax.plot(datas, inc, color=COR_MOD, linewidth=1.3, label="SIR ajustado")
    ax.set_xlabel("semana epidemiológica")
    ax.set_ylabel("casos por semana")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    limpa(ax)
    fig.savefig(args.saida / "fig-sir-ajuste.pdf", format="pdf")
    plt.close(fig)

    fig, eixos = plt.subplots(2, 2, figsize=(7.2, 4.4))
    a = eixos[0, 0]
    a.plot(datas, res, color=COR_MOD, linewidth=0.8)
    a.axhline(0, color=TINTA_2, linewidth=0.6)
    a.set_ylabel("resíduo (escala log)"); a.set_xlabel("tempo"); limpa(a)

    a = eixos[0, 1]
    a.scatter(np.log1p(inc), res, s=5, color=COR_MOD, alpha=0.55, linewidths=0)
    a.axhline(0, color=TINTA_2, linewidth=0.6)
    a.set_xlabel("log(1+ajustado)"); a.set_ylabel("resíduo"); limpa(a)

    a = eixos[1, 0]
    defs = np.arange(0, 27)
    serie_res = pd.Series(res)
    acf = [serie_res.autocorr(k) for k in defs]
    a.axhline(0, color=TINTA_2, linewidth=0.6)
    faixa = 1.96 / np.sqrt(len(res))
    a.axhline(faixa, color=GRADE, linewidth=0.7, linestyle=(0, (3, 3)))
    a.axhline(-faixa, color=GRADE, linewidth=0.7, linestyle=(0, (3, 3)))
    a.vlines(defs, 0, acf, color=COR_MOD, linewidth=1.4)
    a.set_xlabel("defasagem (semanas)"); a.set_ylabel("autocorrelação")
    limpa(a)

    a = eixos[1, 1]
    med_sem = pd.DataFrame({"sem": treino["SE"] % 100, "res": res}) \
        .groupby("sem")["res"].mean()
    a.axhline(0, color=TINTA_2, linewidth=0.6)
    a.plot(med_sem.index, med_sem.values, color=COR_ALT, linewidth=1.3)
    a.set_xlabel("semana do ano"); a.set_ylabel("resíduo médio")
    limpa(a)

    fig.tight_layout()
    fig.savefig(args.saida / "fig-sir-residuos.pdf", format="pdf")
    plt.close(fig)

    # trajetória de S — o diagnóstico que explica o comportamento
    sol = solve_ivp(campo, (semanas[0], semanas[-1] + 1.0),
                    [s0f * N, i0f * N, max(N - s0f * N - i0f * N, 0), 0.0],
                    t_eval=np.append(semanas, semanas[-1] + 1.0),
                    args=(beta0, beta1, phi, GAMMA_PADRAO, N),
                    method="LSODA", rtol=1e-7, atol=1e-4, max_step=2.0)
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.plot(datas, sol.y[0][:-1] / N * 100, color=COR_MOD, linewidth=1.3)
    ax.set_xlabel("semana epidemiológica")
    ax.set_ylabel("suscetíveis (% de N)")
    limpa(ax)
    fig.savefig(args.saida / "fig-sir-suscetiveis.pdf", format="pdf")
    plt.close(fig)

    frac_ini, frac_fim = sol.y[0][0] / N, sol.y[0][-1] / N
    L += ["", "TRAJETÓRIA DOS SUSCETÍVEIS",
          f"  S inicial: {frac_ini * 100:.2f}% de N",
          f"  S final  : {frac_fim * 100:.2f}% de N",
          f"  variação : {(frac_fim - frac_ini) * 100:+.2f} pontos percentuais"]

    # ---- tabela LaTeX ----------------------------------------------------
    tex = [
        "% Tabela gerada por 04_sir_sazonal.py — Fase 4",
        "\\begin{table}[htbp]", "\\centering",
        "\\caption{Parâmetros do modelo SIR sazonal ajustado aos casos semanais "
        "de dengue em Cuiabá--MT, período de treino de 2014 a 2023.}",
        "\\label{tab:sir}",
        "\\begin{tabular}{@{}l l r l@{}}", "\\toprule",
        "\\textbf{Parâmetro} & \\textbf{Significado} & \\textbf{Valor} & "
        "\\textbf{Origem} \\\\", "\\midrule",
        f"$\\gamma$ & taxa de recuperação & {GAMMA_PADRAO:.3f}\\,sem$^{{-1}}$ & "
        "fixado \\cite{siraj2017} \\\\",
        f"$\\mu$ & reposição populacional & {MU:.2e}\\,sem$^{{-1}}$ & "
        "fixado (IBGE, 2024) \\\\",
        f"$\\beta_0$ & taxa média de transmissão & {beta0:.3f}\\,sem$^{{-1}}$ & "
        "estimado \\\\",
        f"$\\beta_1$ & amplitude sazonal & {beta1:.3f} & estimado \\\\",
        f"$\\varphi$ & defasagem do pico & {phi:.2f}\\,sem & estimado \\\\",
        f"$S_0/N$ & suscetíveis efetivos iniciais & {s0f:.4f} & estimado \\\\",
        f"$I_0/N$ & infectados iniciais & {i0f:.2e} & estimado \\\\",
        "\\midrule",
        f"$\\mathcal{{R}}_0$ & $\\beta_0/(\\gamma+\\mu)$ & {R0:.3f} & derivado \\\\",
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    (args.saida / "tab-sir-parametros.tex").write_text("\n".join(tex),
                                                       encoding="utf-8")

    texto = "\n".join(L)
    (args.saida / "resumo-fase4.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
