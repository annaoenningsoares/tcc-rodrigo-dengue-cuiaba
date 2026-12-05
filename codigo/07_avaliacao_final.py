#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCC — Modelagem dos casos de dengue em Cuiabá-MT
FASE 7 — Avaliação final no conjunto de teste

Entrada:  base_completa.csv   (fase 3b)
Saídas (em --saida, por padrão ./final):
    fig-teste.pdf         previsto contra observado no teste, h = 1 e h = 4
    tab2-artigo.tex       Tabela 2 do artigo, preenchida
    resumo-fase7.txt      números citáveis

ESTA FASE RODA UMA ÚNICA VEZ
----------------------------
O conjunto de teste (2024 em diante) não foi lido nas fases 5 e 6, que usaram
uma divisão interna do treino (ajuste até 2021, validação 2022–2023) para
comparar modelos. Nenhum hiperparâmetro é escolhido aqui: a configuração da
floresta é a mesma desde a fase 5 — 500 árvores, min_samples_leaf = 2,
max_features = 'sqrt' — e nunca foi calibrada em nenhum conjunto.

Os modelos são retreinados em TODO o período de treino, 2014–2023, porque a
configuração já está congelada e dois anos a mais de dados só ajudam.

As quatro últimas semanas da série são descartadas antes de tudo: são
sistematicamente subestimadas pelo atraso de notificação (Seção 4.2 do projeto).

Dependências: pandas, numpy, scipy, scikit-learn, matplotlib
Semente fixa: 42 (floresta repetida com 5 sementes)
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
from sklearn.ensemble import RandomForestRegressor

SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
LAGS_CASOS = range(1, 9)
FIM_TREINO = 2023
SEMANAS_DESCARTADAS = 4

GAMMA = 1.0 / 4.0                 # Siraj et al. (2017)
MU = 1.0 / (76.6 * 52.18)         # IBGE (2024)

COR = {"Persistência": "#7C8783", "Sazonal-ingênuo": "#eb6834",
       "SIR sazonal": "#4a3aa7", "Floresta": "#2a78d6",
       "Híbrido H1 (SIR + resíduo)": "#1baf7a",
       "Híbrido H4 (SIR como atributo)": "#eda100"}
TINTA, TINTA_2, GRADE, COR_OBS = "#1a1a19", "#52514e", "#d9d8d4", "#1a1a19"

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


def mae(y, p): return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))


def campo(t, estado, beta0, beta1, phi, N):
    S, I, R, C = estado
    beta = beta0 * (1.0 + beta1 * np.cos(2.0 * np.pi * (t - phi) / 52.0))
    forca = beta * S * I / N
    return [MU * N - forca - MU * S, forca - (GAMMA + MU) * I,
            GAMMA * I - MU * R, forca]


def incidencia(par, n_semanas, N):
    beta0, beta1, phi, s0, i0 = par
    S0, I0 = s0 * N, i0 * N
    sol = solve_ivp(campo, (0.0, float(n_semanas)),
                    [S0, I0, max(N - S0 - I0, 0.0), 0.0],
                    t_eval=np.arange(n_semanas + 1, dtype=float),
                    args=(beta0, beta1, phi, N),
                    method="LSODA", rtol=1e-7, atol=1e-4, max_step=2.0)
    return None if not sol.success else np.diff(sol.y[3])


def residuos_ajuste(par, y_obs, N):
    inc = incidencia(par, len(y_obs), N)
    if inc is None or not np.all(np.isfinite(inc)):
        return np.full_like(y_obs, 1e3)
    return np.log1p(np.clip(inc, 0, None)) - np.log1p(y_obs)


LIMITES = ([0.05, 0.0, -26.0, 1e-4, 1e-9], [3.00, 0.99, 26.0, 0.95, 1e-2])
# Partidas genéricas MAIS as soluções já encontradas nas fases 4 e 6. A fase 6
# mostrou que sem estas duas últimas o otimizador cai num mínimo local que erra
# por um fator de 7 dentro do próprio período de ajuste.
PARTIDAS = [
    ("A (phi=13)", [0.50, 0.50, 13.0, 0.30, 1e-5]),
    ("B (beta alto)", [1.20, 0.80, 13.0, 0.10, 1e-4]),
    ("C (S0 grande)", [0.35, 0.30, 13.0, 0.70, 1e-6]),
    ("D (phi=0)", [0.60, 0.50, 0.0, 0.30, 1e-5]),
    ("E (phi=26)", [0.60, 0.50, 26.0, 0.30, 1e-5]),
    ("F (saz. fraca)", [0.80, 0.05, 13.0, 0.20, 1e-5]),
    ("G (ótimo da fase 4)", [0.3428, 0.3355, 5.44, 0.7188, 2.721e-04]),
    ("H (ótimo da fase 6)", [0.2616, 0.2829, 4.04, 0.9500, 2.84e-04]),
]


def ajustar_sir(y_obs, N):
    t = []
    for nome, p0 in PARTIDAS:
        try:
            r = least_squares(residuos_ajuste, p0, bounds=LIMITES, method="trf",
                              args=(y_obs, N), xtol=1e-12, ftol=1e-12,
                              max_nfev=4000)
            t.append({"partida": nome, "x": list(r.x),
                      "sqr": float(np.sum(r.fun ** 2))})
        except Exception:
            pass
    t.sort(key=lambda d: d["sqr"])
    return t


def montar_atributos(b):
    X = pd.DataFrame(index=b.index)
    for k in LAGS_CASOS:
        X[f"casos_lag{k}"] = np.log1p(b["casos_est"]).shift(k - 1)
    s = b["SE"] % 100
    X["sin52"] = np.sin(2 * np.pi * s / 52.0)
    X["cos52"] = np.cos(2 * np.pi * s / 52.0)
    return X


def main():
    p = argparse.ArgumentParser(description="Fase 7 — avaliação final.")
    p.add_argument("--entrada", type=Path, default=Path("base_completa.csv"))
    p.add_argument("--saida", type=Path, default=Path("final"))
    args = p.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    b = pd.read_csv(args.entrada, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b = b.iloc[:-SEMANAS_DESCARTADAS].reset_index(drop=True)   # atraso de notificação
    b["ano"] = b["SE"] // 100

    i_tr = (b["ano"] <= FIM_TREINO).to_numpy()
    i_te = (b["ano"] > FIM_TREINO).to_numpy()
    y = b["casos_est"].to_numpy(dtype=float)
    N = float(b.loc[i_tr, "pop"].mean())

    L = ["FASE 7 — AVALIAÇÃO FINAL NO CONJUNTO DE TESTE", "",
         f"Descartadas as {SEMANAS_DESCARTADAS} últimas semanas da série "
         "(atraso de notificação).",
         f"Treino: {int(i_tr.sum()):3d} semanas (2014–{FIM_TREINO})",
         f"Teste : {int(i_te.sum()):3d} semanas ({FIM_TREINO+1}–"
         f"{b['ano'].max()}), de {b.loc[i_te,'data_iniSE'].min().date()} "
         f"a {b.loc[i_te,'data_iniSE'].max().date()}",
         "",
         "Configuração da floresta: 500 árvores, min_samples_leaf=2, "
         "max_features='sqrt'.",
         "A mesma desde a fase 5. Nenhum hiperparâmetro foi calibrado em nenhum "
         "conjunto."]

    # ---- SIR reajustado em todo o treino ---------------------------------
    tent = ajustar_sir(y[i_tr], N)
    melhor = tent[0]
    beta0, beta1, phi, s0, i0 = melhor["x"]
    L += ["", "=" * 72, "SIR AJUSTADO EM 2014–2023", "=" * 72, ""]
    for t in tent:
        L.append(f"  {t['partida']:22s} SQR {t['sqr']:9.2f}   "
                 f"R0 {t['x'][0]/(GAMMA+MU):6.3f}   S0 {t['x'][3]:.4f}")
    L += ["", f"  melhor: {melhor['partida']} (SQR {melhor['sqr']:.2f})",
          f"  beta0 = {beta0:.4f}   beta1 = {beta1:.4f}   phi = {phi:.2f}",
          f"  S0/N = {s0:.4f}   I0/N = {i0:.2e}",
          f"  R0 = {beta0/(GAMMA+MU):.3f}"]
    for nome_p, v, hi in zip(["beta0", "beta1", "phi", "S0", "I0"],
                             melhor["x"], LIMITES[1]):
        if abs(v - hi) < 1e-4 * max(1.0, abs(hi)):
            L.append(f"  ATENÇÃO: {nome_p} = {v:.4f} é estimativa de fronteira.")

    b["sir"] = incidencia(melhor["x"], len(b), N)
    b["residuo"] = y - b["sir"]
    L += ["", f"  projeção no teste: pico {b.loc[i_te,'sir'].max():.1f} "
              f"contra {y[i_te].max():.1f} observado"]

    # ---- avaliação --------------------------------------------------------
    resultados, previsoes = [], {}
    X_base = montar_atributos(b)

    for h in HORIZONTES:
        obs = pd.Series(y).shift(-h)
        sir_h = b["sir"].shift(-h)

        base_val = i_te & obs.notna().to_numpy()
        for nome, pred in (("Persistência", pd.Series(y)),
                           ("Sazonal-ingênuo", pd.Series(y).shift(52 - h))):
            m = base_val & pred.notna().to_numpy()
            resultados.append({"h": h, "modelo": nome,
                               "MAE": mae(obs[m].to_numpy(), pred[m].to_numpy()),
                               "RMSE": rmse(obs[m].to_numpy(), pred[m].to_numpy())})
            previsoes[(h, nome)] = pd.Series(pred[m].to_numpy(),
                                             index=np.where(m)[0])

        m = base_val & sir_h.notna().to_numpy()
        resultados.append({"h": h, "modelo": "SIR sazonal",
                           "MAE": mae(obs[m].to_numpy(), sir_h[m].to_numpy()),
                           "RMSE": rmse(obs[m].to_numpy(), sir_h[m].to_numpy())})
        previsoes[(h, "SIR sazonal")] = pd.Series(sir_h[m].to_numpy(),
                                                  index=np.where(m)[0])

        X_sir = X_base.copy()
        X_sir["sir_prev"] = np.log1p(np.clip(sir_h, 0, None))
        alvo_casos = np.log1p(b["casos_est"]).shift(-h)
        alvo_resid = b["residuo"].shift(-h)

        for rotulo, alvo, matriz, modo in (
                ("Floresta", alvo_casos, X_base, "log"),
                ("Híbrido H1 (SIR + resíduo)", alvo_resid, X_base, "residuo"),
                ("Híbrido H4 (SIR como atributo)", alvo_casos, X_sir, "log")):
            ok = matriz.notna().all(axis=1).to_numpy() & alvo.notna().to_numpy()
            tr, te = i_tr & ok, base_val & ok
            preds = []
            for semente in SEMENTES:
                rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                           max_features="sqrt",
                                           random_state=semente, n_jobs=-1)
                rf.fit(matriz[tr], alvo[tr])
                q = rf.predict(matriz[te])
                q = (np.clip(q + sir_h[te].to_numpy(), 0, None)
                     if modo == "residuo" else np.expm1(q))
                preds.append(q)
            media = np.mean(preds, axis=0)
            yte = obs[te].to_numpy()
            resultados.append({
                "h": h, "modelo": rotulo, "MAE": mae(yte, media),
                "RMSE": rmse(yte, media),
                "RMSE_dp": float(np.std([rmse(yte, q) for q in preds]))})
            previsoes[(h, rotulo)] = pd.Series(media, index=np.where(te)[0])

    tab = pd.DataFrame(resultados)
    ref = tab[tab.modelo == "Sazonal-ingênuo"].set_index("h")["RMSE"]
    tab["razao"] = tab.apply(lambda r: r["RMSE"] / ref[r["h"]], axis=1)

    ordem = ["Persistência", "Sazonal-ingênuo", "SIR sazonal", "Floresta",
             "Híbrido H1 (SIR + resíduo)", "Híbrido H4 (SIR como atributo)"]

    L += ["", "=" * 72, "RESULTADO NO TESTE", "=" * 72]
    for h in HORIZONTES:
        L += ["", f"  h = {h} semana(s)", "",
              f"    {'modelo':32s} {'MAE':>9s} {'RMSE':>9s} {'RMSE/sazonal':>13s}"]
        for nome in ordem:
            r = tab[(tab.h == h) & (tab.modelo == nome)].iloc[0]
            dp = f"  ±{r['RMSE_dp']:.2f}" if pd.notna(r.get("RMSE_dp")) else ""
            L.append(f"    {nome:32s} {r['MAE']:9.2f} {r['RMSE']:9.2f} "
                     f"{r['razao']:13.3f}{dp}")
        vencedor = tab[tab.h == h].sort_values("RMSE").iloc[0]
        superam = tab[(tab.h == h) & (tab.razao < 1.0) &
                      (tab.modelo != "Sazonal-ingênuo")]["modelo"].tolist()
        L += ["", f"    vencedor: {vencedor['modelo']} "
                  f"(RMSE {vencedor['RMSE']:.2f}, razão {vencedor['razao']:.3f})",
              f"    superam o sazonal-ingênuo: "
              f"{', '.join(superam) if superam else 'NENHUM'}"]

    # ---- figura ----------------------------------------------------------
    fig, eixos = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
    mostrar = ["Sazonal-ingênuo", "SIR sazonal", "Floresta",
               "Híbrido H4 (SIR como atributo)"]
    for ax, h in zip(eixos, HORIZONTES):
        idx = previsoes[(h, "Floresta")].index
        datas = b.loc[idx, "data_iniSE"]
        ax.plot(datas, pd.Series(y).shift(-h)[idx], color=COR_OBS,
                linewidth=1.3, label="observado")
        for nome in mostrar:
            ax.plot(datas, previsoes[(h, nome)].reindex(idx).values,
                    color=COR[nome], linewidth=1.1,
                    linestyle="-" if nome == "Floresta" else (0, (4, 2)),
                    label=nome.replace(" (SIR como atributo)", ""))
        ax.set_ylabel(f"casos, h = {h}")
        ax.set_ylim(bottom=0)
        limpa(ax)
    eixos[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5)
    eixos[1].set_xlabel("semana epidemiológica (teste: 2024 em diante)")
    fig.tight_layout()
    fig.savefig(args.saida / "fig-teste.pdf", format="pdf")
    plt.close(fig)

    # ---- Tabela 2 do artigo ----------------------------------------------
    tex = ["% Tabela 2 do artigo — gerada por 07_avaliacao_final.py",
           "\\begin{table}[htbp]", "\\centering",
           "\\caption{Desempenho preditivo no conjunto de teste "
           f"({FIM_TREINO+1} em diante, {int(i_te.sum())} semanas), em casos por "
           "semana. A razão é entre o RMSE do modelo e o do sazonal-ingênuo: "
           "valor maior ou igual a um indica que o modelo não superou a "
           "referência trivial. Para os modelos com floresta aleatória, média de "
           "cinco sementes.}",
           "\\label{tab:resultados}",
           "\\begin{tabular}{@{}l rrr rrr@{}}", "\\toprule",
           "& \\multicolumn{3}{c}{$h = 1$ semana} & "
           "\\multicolumn{3}{c}{$h = 4$ semanas} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
           "\\textbf{Modelo} & MAE & RMSE & Razão & MAE & RMSE & Razão \\\\",
           "\\midrule"]
    for nome in ordem:
        linha = [nome]
        for h in HORIZONTES:
            r = tab[(tab.h == h) & (tab.modelo == nome)].iloc[0]
            linha += [f"{r['MAE']:.1f}", f"{r['RMSE']:.1f}", f"{r['razao']:.3f}"]
        tex.append(" & ".join(linha).replace(".", ",") + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (args.saida / "tab2-artigo.tex").write_text("\n".join(tex), encoding="utf-8")

    texto = "\n".join(L)
    (args.saida / "resumo-fase7.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
