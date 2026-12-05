#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCC — Modelagem dos casos de dengue em Cuiabá-MT
FASE 5 — Modelos de referência e floresta aleatória

Entrada:  base_completa.csv   (fase 3b: base da fase 1 + precipitação do INMET)
Saídas (em --saida, por padrão ./floresta):
    fig-importancia.pdf        importância das variáveis por permutação
    fig-previsao-validacao.pdf observado x previsto na validação, h = 1 e h = 4
    tab-fase5.tex              métricas, prontas para o LaTeX
    resumo-fase5.txt           números citáveis
    previsoes_validacao.csv    previsões, para a fase 6 usar

PROTOCOLO — o conjunto de teste NÃO é tocado aqui
-------------------------------------------------
O projeto reserva 2024 em diante para a avaliação final da fase 7, aberta uma
única vez. Esta fase, portanto, divide o período de treino em duas partes:

    ajuste    : 2014 a 2021
    validação : 2022 a 2023      <- é sobre ela que as métricas são reportadas
    teste     : 2024 em diante   <- intocado, nem lido

Escolher hiperparâmetro olhando o teste invalidaria a fase 7, e é a crítica mais
fácil que uma banca faz.

ATRIBUTOS — decididos empiricamente nas fases 3a e 3b
----------------------------------------------------
  1. defasagens dos próprios casos: 1 a 8 semanas. A autocorrelação de
     log(1+y) é 0,89 na defasagem 1 e 0,54 na 8, então é aqui que está o sinal.
  2. harmônicos sin/cos da semana do ano, que cobrem os 34% de variância
     explicados pela climatologia.
  3. clima: NENHUMA variável obrigatória. As fases 3a e 3b testaram cinco
     variáveis em catorze defasagens (70 correlações) e nenhuma sobreviveu à
     correção do tamanho amostral efetivo. O clima entra apenas na versão
     "com clima" do modelo, treinada em paralelo, para que a comparação seja
     um RESULTADO reportado e não uma suposição.

IMPUTAÇÃO
---------
A floresta não aceita valores ausentes. As semanas sem medição climática são
imputadas por interpolação linear, e o número de semanas afetadas é informado
no resumo, conforme a Seção 4.2 do projeto. Os casos não têm ausências.

Dependências: pandas, numpy, scikit-learn, matplotlib
Semente fixa: 42 (e o modelo é repetido com 5 sementes; relata-se média e dp)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

SEMENTE = 42
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
LAGS_CASOS = range(1, 9)

FIM_AJUSTE = 2021          # ajuste: 2014–2021
FIM_VALIDACAO = 2023       # validação: 2022–2023  (teste: 2024+, intocado)

# Defasagens climáticas. Procedência, conferida contra as fases 3a e 3b:
#   chuva_4s 8 e 10 -> as duas unicas ultrapassagens da faixa ingenua nas
#                      anomalias (r = -0,117 e -0,120);
#   umidmed  2      -> pico das anomalias (r = +0,065);
#   umidmed  5      -> pico da serie bruta (r = +0,422);
#   tempmed  0 e 4  -> NAO sao pico de nada. O pico das anomalias e' a
#                      defasagem 12 (r = -0,028). Entraram por razao
#                      biologica: efeito contemporaneo e um intervalo de
#                      geracao (1/gamma = 4 semanas).
# Nenhuma e' significativa; entram so para dar a versao "com clima" a melhor
# chance possivel — se nem assim ajudar, o resultado e' conclusivo.
CLIMA = [("tempmed", 0), ("tempmed", 4), ("umidmed", 2), ("umidmed", 5),
         ("chuva_4s", 8), ("chuva_4s", 10)]

COR_A, COR_B, COR_OBS = "#2a78d6", "#eb6834", "#52514e"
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


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def montar_atributos(b, h, com_clima):
    """Matriz de atributos para prever y_{t+h} com informação até t."""
    X = pd.DataFrame(index=b.index)
    for k in LAGS_CASOS:
        X[f"casos_lag{k}"] = b["log_casos"].shift(k - 1)   # lag 1 = y_t
    s = b["semana"]
    X["sin52"] = np.sin(2 * np.pi * s / 52.0)
    X["cos52"] = np.cos(2 * np.pi * s / 52.0)
    if com_clima:
        for var, k in CLIMA:
            X[f"{var}_lag{k}"] = b[var].shift(k)
    y = b["log_casos"].shift(-h)                            # alvo: y_{t+h}
    return X, y


def main():
    p = argparse.ArgumentParser(description="Fase 5 — referências e floresta.")
    p.add_argument("--entrada", type=Path, default=Path("base_completa.csv"))
    p.add_argument("--saida", type=Path, default=Path("floresta"))
    args = p.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    b = pd.read_csv(args.entrada, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])

    L = ["FASE 5 — MODELOS DE REFERÊNCIA E FLORESTA ALEATÓRIA", ""]

    # ---- imputação -------------------------------------------------------
    clima_cols = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    faltantes = {c: int(b[c].isna().sum()) for c in clima_cols}
    b[clima_cols] = b[clima_cols].interpolate(limit_direction="both")
    L += ["IMPUTAÇÃO (interpolação linear, Seção 4.2 do projeto)"]
    for c, n in faltantes.items():
        L.append(f"  {c:14s} {n:3d} semanas imputadas ({n/len(b)*100:.1f}%)")

    # ---- recortes --------------------------------------------------------
    i_aj = b["ano"] <= FIM_AJUSTE
    i_val = (b["ano"] > FIM_AJUSTE) & (b["ano"] <= FIM_VALIDACAO)
    L += ["", "RECORTES",
          f"  ajuste    : {int(i_aj.sum()):3d} semanas  (2014–{FIM_AJUSTE})",
          f"  validação : {int(i_val.sum()):3d} semanas  ({FIM_AJUSTE+1}–{FIM_VALIDACAO})",
          f"  teste     : {int((b['ano'] > FIM_VALIDACAO).sum()):3d} semanas  "
          f"({FIM_VALIDACAO+1}+)  <- NÃO usado nesta fase"]

    resultados, previsoes, importancias = [], {}, {}

    for h in HORIZONTES:
        # --- modelos de referência ---------------------------------------
        obs = b["casos_est"].shift(-h)
        persist = b["casos_est"]
        sazonal = b["casos_est"].shift(52 - h)   # y_{t+h-52}

        val = i_val & obs.notna() & sazonal.notna()
        yv = obs[val].to_numpy()

        for nome, pred in (("Persistência", persist), ("Sazonal-ingênuo", sazonal)):
            pv = pred[val].to_numpy()
            resultados.append({"h": h, "modelo": nome,
                               "MAE": mae(yv, pv), "RMSE": rmse(yv, pv)})
            previsoes[(h, nome)] = pd.Series(pv, index=b.index[val])

        rmse_ref = resultados[-1]["RMSE"]        # do sazonal-ingênuo

        # --- floresta aleatória, com e sem clima --------------------------
        for com_clima in (False, True):
            rotulo = "Floresta (com clima)" if com_clima else "Floresta (sem clima)"
            X, y = montar_atributos(b, h, com_clima)
            ok = X.notna().all(axis=1) & y.notna()
            tr, va = i_aj & ok, i_val & ok

            preds, maes, rmses, imps = [], [], [], []
            for semente in SEMENTES:
                rf = RandomForestRegressor(
                    n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                    random_state=semente, n_jobs=-1)
                rf.fit(X[tr], y[tr])
                # Previsão em log; volta para a escala original para as métricas.
                p_log = rf.predict(X[va])
                p = np.expm1(p_log)
                yva = np.expm1(y[va].to_numpy())
                preds.append(p)
                maes.append(mae(yva, p)); rmses.append(rmse(yva, p))
                if semente == SEMENTES[0]:
                    r = permutation_importance(rf, X[va], y[va], n_repeats=20,
                                               random_state=semente, n_jobs=-1)
                    imps.append(pd.Series(r.importances_mean, index=X.columns))

            media = np.mean(preds, axis=0)
            resultados.append({
                "h": h, "modelo": rotulo,
                "MAE": float(np.mean(maes)), "MAE_dp": float(np.std(maes)),
                "RMSE": float(np.mean(rmses)), "RMSE_dp": float(np.std(rmses)),
            })
            previsoes[(h, rotulo)] = pd.Series(media, index=X.index[va])
            importancias[(h, rotulo)] = imps[0].sort_values(ascending=False)

    tab = pd.DataFrame(resultados)
    ref = tab[tab.modelo == "Sazonal-ingênuo"].set_index("h")["RMSE"]
    tab["razao_RMSE"] = tab.apply(lambda r: r["RMSE"] / ref[r["h"]], axis=1)

    L += ["", "=" * 72, "MÉTRICAS NA VALIDAÇÃO (2022–2023), escala original", "=" * 72]
    for h in HORIZONTES:
        L += ["", f"  h = {h} semana(s)", "",
              f"    {'modelo':22s} {'MAE':>9s} {'RMSE':>9s} {'RMSE/sazonal':>13s}"]
        for _, r in tab[tab.h == h].iterrows():
            dp = f" ±{r['RMSE_dp']:.1f}" if pd.notna(r.get("RMSE_dp")) else ""
            L.append(f"    {r['modelo']:22s} {r['MAE']:9.2f} {r['RMSE']:9.2f}"
                     f" {r['razao_RMSE']:13.3f}{dp}")

    # ---- o teste que a fase 3 encomendou ---------------------------------
    L += ["", "=" * 72, "O CLIMA AJUDA? (teste previsto desde a fase 3)", "=" * 72, ""]
    for h in HORIZONTES:
        sem = tab[(tab.h == h) & (tab.modelo == "Floresta (sem clima)")].iloc[0]
        com = tab[(tab.h == h) & (tab.modelo == "Floresta (com clima)")].iloc[0]
        d = (com["RMSE"] - sem["RMSE"]) / sem["RMSE"] * 100
        L.append(f"  h = {h}: RMSE sem clima {sem['RMSE']:.2f} (±{sem['RMSE_dp']:.2f}), "
                 f"com clima {com['RMSE']:.2f} (±{com['RMSE_dp']:.2f})")
        L.append(f"         diferença: {d:+.1f}%  "
                 f"{'— o clima PIORA' if d > 0 else '— o clima melhora'}"
                 f"{' , mas dentro do desvio entre sementes' if abs(com['RMSE']-sem['RMSE']) < max(sem['RMSE_dp'], com['RMSE_dp']) else ''}")

    L += ["", "IMPORTÂNCIA DAS VARIÁVEIS (permutação, modelo sem clima)", ""]
    for h in HORIZONTES:
        imp = importancias[(h, "Floresta (sem clima)")]
        L.append(f"  h = {h}:")
        for nome, v in imp.head(6).items():
            L.append(f"    {nome:18s} {v:.4f}")

    # ---- figuras ---------------------------------------------------------
    fig, eixos = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, h in zip(eixos, HORIZONTES):
        imp = importancias[(h, "Floresta (com clima)")].head(10)[::-1]
        cores = [COR_B if any(v in i for v, _ in CLIMA) else COR_A for i in imp.index]
        ax.barh(range(len(imp)), imp.values, color=cores, height=0.72)
        ax.set_yticks(range(len(imp)))
        ax.set_yticklabels(imp.index, fontsize=7)
        ax.set_xlabel("queda no desempenho ao permutar")
        ax.text(0.5, 1.04, f"h = {h} semana(s)", transform=ax.transAxes,
                ha="center", fontsize=8, color=TINTA_2)
        ax.grid(axis="x", color=GRADE, linewidth=0.5)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.saida / "fig-importancia.pdf", format="pdf")
    plt.close(fig)

    fig, eixos = plt.subplots(2, 1, figsize=(7.2, 4.0), sharex=True)
    for ax, h in zip(eixos, HORIZONTES):
        idx = previsoes[(h, "Floresta (sem clima)")].index
        datas = b.loc[idx, "data_iniSE"]
        ax.plot(datas, b["casos_est"].shift(-h)[idx], color=COR_OBS,
                linewidth=1.1, label="observado")
        ax.plot(datas, previsoes[(h, "Floresta (sem clima)")].values,
                color=COR_A, linewidth=1.4, label="floresta (sem clima)")
        ax.plot(datas, previsoes[(h, "Sazonal-ingênuo")].reindex(idx).values,
                color=COR_B, linewidth=1.0, linestyle=(0, (4, 2)),
                label="sazonal-ingênuo")
        ax.set_ylabel(f"casos, h = {h}")
        ax.set_ylim(bottom=0)
        limpa(ax)
    # Legenda acima do painel: no pico de 2023 a curva sobe até onde ela ficaria.
    eixos[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    eixos[1].set_xlabel("semana epidemiológica (validação: 2022–2023)")
    fig.tight_layout()
    fig.savefig(args.saida / "fig-previsao-validacao.pdf", format="pdf")
    plt.close(fig)

    # ---- tabela LaTeX ----------------------------------------------------
    tex = ["% Gerada por 05_floresta.py — Fase 5",
           "\\begin{table}[htbp]", "\\centering",
           "\\caption{Desempenho na validação (2022--2023), em casos por semana. "
           "A razão é entre o RMSE do modelo e o do sazonal-ingênuo: valor maior "
           "ou igual a um significa que o modelo não superou a referência trivial. "
           "Para a floresta, média de cinco sementes.}",
           "\\label{tab:fase5}",
           "\\begin{tabular}{@{}l rrr rrr@{}}", "\\toprule",
           "& \\multicolumn{3}{c}{$h = 1$ semana} & \\multicolumn{3}{c}{$h = 4$ semanas} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
           "\\textbf{Modelo} & MAE & RMSE & Razão & MAE & RMSE & Razão \\\\",
           "\\midrule"]
    for nome in ("Persistência", "Sazonal-ingênuo", "Floresta (sem clima)",
                 "Floresta (com clima)"):
        linha = [nome]
        for h in HORIZONTES:
            r = tab[(tab.h == h) & (tab.modelo == nome)].iloc[0]
            linha += [f"{r['MAE']:.1f}", f"{r['RMSE']:.1f}", f"{r['razao_RMSE']:.3f}"]
        tex.append(" & ".join(linha).replace(".", ",") + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (args.saida / "tab-fase5.tex").write_text("\n".join(tex), encoding="utf-8")

    # ---- previsões para a fase 6 -----------------------------------------
    saida_prev = pd.DataFrame({"SE": b["SE"], "data_iniSE": b["data_iniSE"]})
    for (h, nome), serie in previsoes.items():
        saida_prev.loc[serie.index, f"h{h}_{nome}"] = serie.values
    saida_prev.to_csv(args.saida / "previsoes_validacao.csv", index=False,
                      encoding="utf-8")

    texto = "\n".join(L)
    (args.saida / "resumo-fase5.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
