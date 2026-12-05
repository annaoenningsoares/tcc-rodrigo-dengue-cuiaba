"""
49_figuras_tcc.py — Figuras 1 e 3 do TCC (versão corrigida, modelo do curso).

Figura 1  figura1-serie-temporal.pdf
    Casos semanais estimados (casos_est), SE 1/2014 a SE 34/2026, base InfoDengue de 2/9/2026.
    Sombreadas: as 4 semanas finais (SE 31 a 34/2026), descartadas por atraso de notificação.
    Linha tracejada: início do conjunto de teste (SE 1/2024).

Figura 3  figura3-importancia.pdf
    Importância por grupo de atributos nas 7 dobras de origem móvel (2017–2023), para as
    quatro florestas do TCC: aumento do RMSE (%) ao permutar juntas as colunas do grupo.
    Ponto = mediana nas dobras; barra = mínimo a máximo. Média das sementes 42–46 em cada dobra.
    Fontes: importancia_grupos.csv (script 37) e importancia_v1_clima.csv (script 38).

A Figura 2 (curva do SIR) é fig-sir-ajuste.pdf, gerada na fase 4, sem alteração.

Nenhum modelo é reajustado aqui: as figuras só leem resultados já registrados.
PDF vetorial, sem título dentro da figura.

Uso: python 49_figuras_tcc.py PASTA_DE_RESULTADOS PASTA_DE_SAIDA
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES, SAI = Path(sys.argv[1]), Path(sys.argv[2])
SAI.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42})
TINTA, CINZA, AZUL = "#2b2b2b", "#9a9a9a", "#2a78d6"

# ---------------------------------------------------------------- Figura 1
b = pd.read_csv(RES / "base_completa.csv", parse_dates=["data_iniSE"])
assert len(b) == 661 and b["SE"].iloc[-1] == 202634, "base inesperada"

fig, ax = plt.subplots(figsize=(6.3, 2.6))
ax.plot(b["data_iniSE"], b["casos_est"], color=TINTA, lw=0.8)

# 4 semanas finais descartadas
desc = b[b["SE"] >= 202631]
ax.axvspan(desc["data_iniSE"].iloc[0], desc["data_iniSE"].iloc[-1] + pd.Timedelta(days=6),
           color=CINZA, alpha=0.35, lw=0)
ax.annotate("semanas\ndescartadas", xy=(desc["data_iniSE"].iloc[1], 25),
            xytext=(pd.Timestamp("2026-09-20"), 240), textcoords="data", fontsize=7, color="#555555",
            ha="right", va="top",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))

# início do teste
ini_teste = b.loc[b["SE"] == 202401, "data_iniSE"].iloc[0]
ax.axvline(ini_teste, color=AZUL, ls="--", lw=0.8)
ax.text(ini_teste - pd.Timedelta(days=20), 250, "início do teste\n(SE 1/2024)", color=AZUL,
        fontsize=7, va="top", ha="right")

# pico máximo
ip = b["casos_est"].idxmax()
ax.annotate(f"{b.loc[ip, 'casos_est']:.0f} casos (SE {b.loc[ip, 'SE'] % 100}/{b.loc[ip, 'SE'] // 100})",
            xy=(b.loc[ip, "data_iniSE"], b.loc[ip, "casos_est"]), xytext=(12, -3),
            textcoords="offset points", fontsize=7,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))

ax.set_ylabel("casos por semana")
ax.set_xlabel("semana epidemiológica (data de início)")
ax.set_ylim(0, 285)
ax.set_xlim(b["data_iniSE"].iloc[0], b["data_iniSE"].iloc[-1] + pd.Timedelta(days=30))
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(SAI / "figura1-serie-temporal.pdf", format="pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figura 3
g = pd.read_csv(RES / "importancia_grupos.csv")
g = g[g["modelo"].isin(["Original", "Original com clima", "V1"])]
v = pd.read_csv(RES / "importancia_v1_clima.csv")
v = v[~v["grupo"].str.startswith("atr:")]
v = v.groupby(["h", "ano", "grupo"], as_index=False)["imp"].mean()   # média das sementes
v["modelo"] = "V1 com clima"
d = pd.concat([g[["h", "ano", "modelo", "grupo", "imp"]], v[["h", "ano", "modelo", "grupo", "imp"]]])

# conferência contra resumo-v1-clima.txt e resumo-importancia.txt
med = d.groupby(["h", "modelo", "grupo"])["imp"].median().round(1)
assert med[(1, "V1 com clima", "Casos recentes")] == 114.7
assert med[(1, "V1", "Casos recentes")] == 128.2
assert med[(1, "Original com clima", "Casos recentes")] == 88.2

MODELOS = ["Original", "Original com clima", "V1", "V1 com clima"]
ROTULOS = ["Original", "Original\ncom clima", "V1", "V1\ncom clima"]
GRUPOS = [("Casos recentes", "#2a78d6", "casos recentes (semanas $t$ a $t-3$)"),
          ("Casos antigos", "#8fb8e8", "casos antigos ($t-4$ a $t-7$)"),
          ("Sazonalidade", "#eb6834", "calendário (seno e cosseno)"),
          ("Clima", "#3a9a5b", "clima (6 defasagens)")]

fig, eixos = plt.subplots(1, 2, figsize=(6.3, 3.1), sharey=True)
for ax, h in zip(eixos, (1, 4)):
    for k, (grupo, cor, _) in enumerate(GRUPOS):
        for i, m in enumerate(MODELOS):
            s = d[(d["h"] == h) & (d["modelo"] == m) & (d["grupo"] == grupo)]["imp"]
            if s.empty:
                continue
            x = i + (k - 1.5) * 0.17
            ax.vlines(x, s.min(), s.max(), color=cor, lw=1.0)
            ax.plot(x, s.median(), "o", color=cor, ms=3.6)
    ax.axhline(0, color="#777777", lw=0.6)
    ax.set_xticks(range(len(MODELOS)))
    ax.set_xticklabels(ROTULOS, fontsize=7.5)
    ax.text(0.5, 1.02, f"$h = {h}$ semana" + ("s" if h > 1 else ""), transform=ax.transAxes,
            ha="center", fontsize=8.5)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
eixos[0].set_ylabel("aumento do RMSE ao permutar (%)")
alcas = [plt.Line2D([], [], color=c, marker="o", ms=3.6, lw=1.0) for _, c, _ in GRUPOS]
fig.legend(alcas, [r for _, _, r in GRUPOS], loc="lower center", ncol=2, frameon=False,
           fontsize=7.2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(SAI / "figura3-importancia.pdf", format="pdf")
plt.close(fig)

print("Figuras salvas em", SAI)
print(med.to_string())
