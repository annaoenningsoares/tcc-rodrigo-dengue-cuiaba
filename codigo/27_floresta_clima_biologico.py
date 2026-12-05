# -*- coding: utf-8 -*-
"""
27_floresta_clima_biologico.py — floresta com 4 defasagens de casos e
                                 atributos climáticos de motivação biológica.

IDEIA (de Anna). Em vez de 8 defasagens de casos, usar só as 4 últimas
semanas, e trocar as 6 colunas climáticas atuais por atributos pensados a
partir do ciclo do Aedes aegypti: chuva que enche criadouros, temperatura
que acelera o desenvolvimento e a incubação do vírus, umidade que prolonga
a vida do adulto.

VARIANTES (todas com alvo log(1+y_{t+h}), 5 sementes, mesma floresta)
  V1  4 defasagens + sin52 + cos52                      ( 6 atributos)
      -> isola o efeito de cortar as defasagens 5 a 8
  V2  V1 + 10 atributos climáticos                      (16 atributos)
      -> o que o clima "biológico" acrescenta
  V3  V2 com o clima em ANOMALIA: valor menos a média daquela semana do
      ano, calculada só nos anos de treino da janela    (16 atributos)
      -> um ano mais chuvoso/quente que o normal prevê mais casos?

ATRIBUTOS CLIMÁTICOS (medidos na origem t; a distância até o alvo é k + h)
  Criadouros — chuva
    chuva_4s_lag4          chuva acumulada de t-7 a t-4
    chuva_8s               chuva acumulada de t-7 a t
    sem_chuvosas_8s        nº de semanas com chuva >= 10 mm entre t-7 e t
    sem_desde_inicio_chuvas  semanas desde o início da estação chuvosa;
                           -1 se a estação ainda não começou
  Desenvolvimento e transmissão — temperatura
    tempmed_4s             média de tempmed de t-3 a t
    tempmed_lag4           tempmed em t-4
    tempmin_4s             média de tempmin de t-3 a t
  Sobrevivência do adulto — umidade
    umidmed_4s             média de umidmed de t-3 a t
    umidmed_lag4           umidmed em t-4
    umidmin_4s             média de umidmin de t-3 a t

LIMIARES, FIXADOS ANTES DE RODAR (não foram ajustados pelo resultado)
  semana chuvosa: chuva >= 10 mm
  início da estação chuvosa: primeira semana, a partir da SE 35, em que a
  chuva acumulada em 4 semanas chega a 50 mm. A "estação S" vai da SE 35 do
  ano S à SE 34 do ano S+1.

DOIS DETALHES DE DADOS
  1. Faltantes. As semanas sem medição são interpoladas linearmente (Seção
     4.2 do projeto), usando SÓ dados até 2023, para que nenhum valor de
     2024+ entre na interpolação. As somas de 4 e 8 semanas são recalculadas
     a partir da chuva semanal interpolada.
  2. Estação de 2013. A base começa na SE 1 de 2014, então o início das
     chuvas de 2013 não é observado. Para as SE 1 a 34 de 2014 (só linhas
     de TREINO), o início é imputado pela mediana do deslocamento observado
     nas estações de 2014 a 2016, que estão no treino de todas as dobras.

COMPARAÇÃO JUSTA. Mesmas janelas e mesmas semanas do script 25; todas as
variantes treinam nas mesmas linhas da floresta atual (as que têm as 8
defasagens), de modo que V1 difere da floresta atual só nos atributos. As
colunas da floresta atual, da versão com clima atual e das referências
vêm do script 25.

USO. `python3 27_floresta_clima_biologico.py` treina e avalia tudo.
`python3 27_floresta_clima_biologico.py --so-tabelas` refaz só o relatório
e as tabelas a partir dos CSV já gerados, sem treinar de novo.

PROTOCOLO. Nenhuma variante é avaliada no teste (2024+).

Saídas: tabela_clima_biologico.csv, importancia_clima_biologico.csv,
        tabela_clima_bio_dobras.tex, tabela_clima_bio_janela.tex
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path("/home/claude")
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]

LIMIAR_SEMANA_CHUVOSA = 10.0      # mm na semana
LIMIAR_INICIO_CHUVAS = 50.0       # mm acumulados em 4 semanas
SE_INICIO_ESTACAO = 35

CASOS = [f"casos_lag{k}" for k in range(1, 5)]
SAZ = ["sin52", "cos52"]
CLIMA = ["chuva_4s_lag4", "chuva_8s", "sem_chuvosas_8s", "sem_desde_inicio_chuvas",
         "tempmed_4s", "tempmed_lag4", "tempmin_4s",
         "umidmed_4s", "umidmed_lag4", "umidmin_4s"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def semanas_desde_inicio(b, c4):
    """Semanas desde o início da estação chuvosa; -1 antes do início."""
    est = np.where(b["semana"] >= SE_INICIO_ESTACAO, b["ano"], b["ano"] - 1)
    out = pd.Series(np.nan, index=b.index)
    desloc = {}                                   # início − começo da estação
    for S in np.unique(est):
        idx = b.index[est == S]
        if S < b["ano"].min():                    # estação de 2013: não observada
            continue
        ini = idx[(c4[idx] >= LIMIAR_INICIO_CHUVAS).to_numpy()]
        if len(ini) == 0:
            out[idx] = -1
            continue
        desloc[S] = ini[0] - idx[0]
        out[idx] = np.where(idx >= ini[0], idx - ini[0], -1)
    # estação de 2013: imputada pela mediana de 2014–2016 (só linhas de treino)
    med = float(np.median([desloc[S] for S in (2014, 2015, 2016)]))
    m = est < b["ano"].min()
    out[m] = b.loc[m, "semana"] + (52 - SE_INICIO_ESTACAO) - med
    return out, desloc, med


def construir_atributos(b, ano_fim=2023):
    """Matriz de atributos de V1/V2 (clima bruto). Devolve X, faltantes,
    deslocamentos do início das chuvas e a mediana imputada para 2013.
    ano_fim: último ano cujos dados climáticos entram (e são interpolados).
    O padrão, 2023, é o das sete dobras; o script 29 (pós-teste) usa a série
    inteira."""
    # ---- clima: interpolação só com dados até ano_fim --------------------
    cols = ["tempmed", "tempmin", "umidmed", "umidmin", "chuva_semana"]
    ate = b["ano"] <= ano_fim
    falt = b.loc[ate, cols].isna()
    clima = b[cols].copy()
    clima.loc[~ate] = np.nan
    clima.loc[ate] = clima.loc[ate].interpolate(limit_direction="both")

    ch = clima["chuva_semana"]
    c4, c8 = ch.rolling(4).sum(), ch.rolling(8).sum()
    X = pd.DataFrame(index=b.index)
    for k in range(1, 5):
        X[f"casos_lag{k}"] = b["log_casos"].shift(k - 1)        # lag 1 = y_t
    X["sin52"] = np.sin(2 * np.pi * b["semana"] / 52.0)
    X["cos52"] = np.cos(2 * np.pi * b["semana"] / 52.0)
    X["chuva_4s_lag4"] = c4.shift(4)
    X["chuva_8s"] = c8
    X["sem_chuvosas_8s"] = (ch >= LIMIAR_SEMANA_CHUVOSA).astype(float).rolling(8).sum()
    X["sem_desde_inicio_chuvas"], desloc, med = semanas_desde_inicio(b, c4)
    X["tempmed_4s"] = clima["tempmed"].rolling(4).mean()
    X["tempmed_lag4"] = clima["tempmed"].shift(4)
    X["tempmin_4s"] = clima["tempmin"].rolling(4).mean()
    X["umidmed_4s"] = clima["umidmed"].rolling(4).mean()
    X["umidmed_lag4"] = clima["umidmed"].shift(4)
    X["umidmin_4s"] = clima["umidmin"].rolling(4).mean()
    X.loc[~ate, CLIMA] = np.nan
    return X, falt, desloc, med, ate, cols


def main():
    b = pd.read_csv(ENTRADA).sort_values("SE").reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])

    X, falt, desloc, med, ate, cols = construir_atributos(b)

    print("FLORESTA COM CLIMA DE MOTIVAÇÃO BIOLÓGICA — 7 dobras + validação")
    print("Teste (2024+) não avaliado.\n")
    print("Semanas imputadas até 2023:",
          ", ".join(f"{c} {int(falt[c].sum())}" for c in cols))
    jan8 = falt["chuva_semana"].astype(float).rolling(8).sum()
    print(f"Janelas de 8 semanas com alguma chuva imputada: "
          f"{(jan8[ate] > 0).mean() * 100:.1f}%")
    print("Início da estação chuvosa (semanas após a SE 35), por estação:",
          ", ".join(f"{S}:{d}" for S, d in sorted(desloc.items())))
    print(f"Mediana 2014–2016 usada para a estação de 2013: {med:.0f}\n")

    ref25 = pd.read_csv(SAIDA / "tabela_rmse_dobras.csv")
    reg, imps = [], []

    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        idx = pd.Series(b.index, index=b.index)
        # treino: as mesmas linhas da floresta atual (8 defasagens disponíveis)
        ok_tr = (idx >= 7) & y.notna() & X[CASOS + SAZ + CLIMA].notna().all(axis=1)
        # avaliação: as mesmas semanas do script 25
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()

        for rot, a0, a1 in JANELAS:
            i_tr = (b["ano"] < a0) & ok_tr
            te = (b["ano"] >= a0) & (b["ano"] <= a1) & ok_te
            r25 = ref25[(ref25.h == h) & (ref25.janela == rot)].iloc[0]
            assert int(te.sum()) == r25.n_semanas
            assert X.loc[te, CASOS + SAZ + CLIMA].notna().all().all()
            yobs = obs[te].to_numpy()

            # anomalia: média por semana do ano, só nos anos de treino
            XA = X.copy()
            for c in CLIMA:
                tab = X.loc[b["ano"] < a0].groupby(b["semana"])[c].mean()
                clim = b["semana"].map(tab)
                clim = clim.fillna(tab.loc[52])           # SE 53 sem histórico
                XA[c] = X[c] - clim

            linha = {"h": h, "janela": rot, "n_semanas": int(te.sum()),
                     "n_treino": int(i_tr.sum())}
            for nome, M, atr in (("V1", X, CASOS + SAZ),
                                 ("V2", X, CASOS + SAZ + CLIMA),
                                 ("V3", XA, CASOS + SAZ + CLIMA)):
                rs, ms = [], []
                for s in SEMENTES:
                    rf = RandomForestRegressor(
                        n_estimators=500, min_samples_leaf=2,
                        max_features="sqrt", random_state=s, n_jobs=-1)
                    rf.fit(M.loc[i_tr, atr], y[i_tr])
                    p = np.clip(np.expm1(rf.predict(M.loc[te, atr])), 0, None)
                    rs.append(rmse(yobs, p)); ms.append(mae(yobs, p))
                    if s == SEMENTES[0] and nome != "V1":
                        pi = permutation_importance(
                            rf, M.loc[te, atr], y[te], n_repeats=20,
                            random_state=s, n_jobs=-1)
                        for a, v in zip(atr, pi.importances_mean):
                            imps.append({"h": h, "janela": rot, "variante": nome,
                                         "atributo": a, "importancia": v})
                linha[nome] = float(np.mean(rs))
                linha[nome + " dp"] = float(np.std(rs))
                linha[nome + " MAE"] = float(np.mean(ms))
            for c in ("Persistência", "Sazonal-ingênuo", "Climatologia",
                      "Floresta sem clima", "Floresta com clima", "Floresta âncora"):
                linha[c] = float(r25[c])
            reg.append(linha)
            print(f"h={h} {rot:>9s}  atual {linha['Floresta sem clima']:6.2f}  "
                  f"V1 {linha['V1']:6.2f}  V2 {linha['V2']:6.2f}  "
                  f"V3 {linha['V3']:6.2f}  | persist. {linha['Persistência']:6.2f}",
                  flush=True)

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_clima_biologico.csv", index=False, float_format="%.4f")
    I = pd.DataFrame(imps)
    I.to_csv(SAIDA / "importancia_clima_biologico.csv", index=False,
             float_format="%.5f")
    relatorio(t, I)


def relatorio(t, I):
    """Contagens, importâncias e tabelas LaTeX a partir dos resultados."""

    # ---- contagens nas sete dobras ----------------------------------------
    REFS = ["Persistência", "Sazonal-ingênuo", "Climatologia"]
    print("\nCONTAGENS NAS 7 DOBRAS (ganho = 1 − RMSE_a/RMSE_b; positivo = a melhor)")
    for h in HORIZONTES:
        g = t[(t.h == h) & (t.janela != "2022–2023")]
        for a, bb in (("V1", "Floresta sem clima"), ("V2", "V1"), ("V3", "V1"),
                      ("V2", "Floresta com clima"), ("V2", "Floresta sem clima"),
                      ("V1", "Persistência")):
            gan = (1 - g[a] / g[bb]) * 100
            print(f"  h={h}  {a:3s} vence {bb:19s}: {(gan > 0).sum()} de {len(g)}"
                  f"   ganho mediano {gan.median():+5.1f}%   "
                  f"faixa {gan.min():+.1f}% a {gan.max():+.1f}%")
        mr = g[REFS].min(axis=1)
        for a in ("Floresta sem clima", "V1", "V2", "V3"):
            print(f"  h={h}  {a:19s} vence a melhor referência: "
                  f"{(g[a] < mr).sum()} de {len(g)}")

    print("\nIMPORTÂNCIA POR PERMUTAÇÃO — média das 7 dobras, V2 e V3")
    J = I[I.janela != "2022–2023"]
    for h in HORIZONTES:
        for v in ("V2", "V3"):
            m = (J[(J.h == h) & (J.variante == v)].groupby("atributo")
                 .importancia.mean().sort_values(ascending=False))
            tot_c = m[CLIMA].sum()
            print(f"  h={h} {v}: " + ", ".join(f"{a} {x:.3f}" for a, x in m.head(6).items()))
            print(f"         soma dos 10 climáticos: {tot_c:+.3f}   "
                  f"soma casos+sazonalidade: {m[CASOS + SAZ].sum():.3f}")

    # ---- LaTeX ---------------------------------------------------------------
    def f(x):
        return f"{x:.2f}".replace(".", "{,}")

    cols_t = ["Persistência", "Sazonal-ingênuo", "Climatologia",
              "Floresta sem clima", "Floresta com clima", "V1", "V2", "V3"]
    curto = ["Persist.", "Sazonal", "Climat.", "Atual", "Atual+clima",
             "V1", "V2", "V3"]
    L = [r"\begin{tabular}{c l rrr rr rrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Referências} & \multicolumn{2}{c}{Floresta atual}"
         r" & \multicolumn{3}{c}{Novas variantes} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}",
         "$h$ & Dobra & " + " & ".join(curto) + r" \\", r"\midrule"]
    for h in HORIZONTES:
        g = t[(t.h == h) & (t.janela != "2022–2023")]
        for k, (_, r) in enumerate(g.iterrows()):
            v = [r[c] for c in cols_t]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % f(x) for x in v]
            L.append((rf"\multirow{{7}}{{*}}{{{h}}}" if k == 0 else "")
                     + f" & {r['janela']} & " + " & ".join(cel) + r" \\")
        if h != HORIZONTES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (SAIDA / "tabela_clima_bio_dobras.tex").write_text("\n".join(L), encoding="utf-8")

    w = t[t.janela == "2022–2023"].set_index("h")
    nomes = {"Persistência": "Persistência", "Sazonal-ingênuo": "Sazonal-ingênuo",
             "Climatologia": "Climatologia",
             "Floresta sem clima": "Floresta atual (8 defasagens, 10 atrib.)",
             "Floresta com clima": "Floresta atual com clima (16 atrib.)",
             "Floresta âncora": "Floresta âncora",
             "V1": "V1: 4 defasagens (6 atrib.)",
             "V2": "V2: V1 + clima biológico (16 atrib.)",
             "V3": "V3: V1 + clima em anomalia (16 atrib.)"}
    L = [r"\begin{tabular}{l rr}", r"\toprule",
         r"Modelo & $h=1$ & $h=4$ \\", r"\midrule"]
    for k, m in enumerate(nomes):
        if k in (3, 6):
            L.append(r"\midrule")
        cel = [(r"\textbf{%s}" if w.loc[h, m] == w.loc[h, list(nomes)].min() else "%s")
               % f(w.loc[h, m]) for h in HORIZONTES]
        L.append(nomes[m] + " & " + " & ".join(cel) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (SAIDA / "tabela_clima_bio_janela.tex").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    import sys
    if "--so-tabelas" in sys.argv:
        relatorio(pd.read_csv(SAIDA / "tabela_clima_biologico.csv"),
                  pd.read_csv(SAIDA / "importancia_clima_biologico.csv"))
    else:
        main()
