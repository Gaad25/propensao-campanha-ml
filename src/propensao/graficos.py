"""Gráficos do projeto, em um estilo só."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.calibration import calibration_curve

from .decisao import curva_lucro

AZUL, LARANJA, VERDE, TINTA, CINZA, CLARO = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#cccccc"
plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": CLARO,
    "axes.labelcolor": CINZA, "xtick.color": CINZA, "ytick.color": CINZA, "text.color": TINTA,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "font.size": 9, "legend.frameon": False})
MIL = FuncFormatter(lambda v, _: f"R$ {v / 1000:,.0f} mil")


def curva_de_lucro(y, p, custo, margem, corte, titulo):
    """Lucro conforme se liga para uma fatia maior, começando pelos mais prováveis."""
    t = curva_lucro(y, p, custo, margem)
    n, todos = len(y), float(np.sum(y) * margem - len(y) * custo)
    fig, ax = plt.subplots(figsize=(7, 3.9))
    ax.plot([0, 1], [0, todos], color=CINZA, lw=1.5, ls="--", label="ordem ao acaso")
    ax.plot(t["ligacoes"] / n, t["lucro"], color=AZUL, lw=2, label="ordem do modelo")
    liga = np.asarray(p) >= corte
    x, l = liga.mean(), float(np.asarray(y)[liga].sum() * margem - liga.sum() * custo)
    ax.scatter([x], [l], s=55, color=AZUL, edgecolor="white", lw=1.5, zorder=5, label="corte escolhido")
    ax.scatter([1], [todos], s=55, color=LARANJA, edgecolor="white", lw=1.5, zorder=4, label="ligar para todos")
    ax.axhline(0, color=CLARO, lw=1)
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(MIL)
    ax.set_xlabel("fatia de clientes chamados, dos mais prováveis aos menos"); ax.set_ylabel("lucro")
    ax.set_title(titulo); ax.legend(loc="upper left"); fig.tight_layout()
    return fig


def calibracao(y, series: dict, titulo):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    topo = 0.0
    for (nome, p), cor in zip(series.items(), [AZUL, LARANJA, VERDE]):
        real, prev = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(prev, real, color=cor, lw=2, marker="o", ms=5, label=nome)
        topo = max(topo, real.max(), prev.max())
    topo = min(1, topo * 1.1)
    ax.plot([0, topo], [0, topo], color=CINZA, lw=1, ls="--", label="calibração perfeita")
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0)); ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("probabilidade prevista"); ax.set_ylabel("conversão real")
    ax.set_title(titulo); ax.legend(); fig.tight_layout()
    return fig


def importancia(tabela, titulo):
    t = tabela.sort_values("importancia")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.barh(t["variavel"], t["importancia"], xerr=t["desvio"], color=AZUL, height=.6,
            error_kw={"ecolor": CINZA, "lw": 1})
    ax.axvline(0, color=CLARO, lw=1)
    ax.set_xlabel("queda no PR-AUC ao embaralhar a variável (validação)")
    ax.set_title(titulo); fig.tight_layout()
    return fig


def lucro_por_mes(tabela, titulo):
    """Lucro a mais (ou a menos) que ligar para todos, acumulado mês a mês."""
    fig, ax = plt.subplots(figsize=(8, 3.9))
    x = range(len(tabela))
    for col, cor, nome in [("fixo", AZUL, "modelo fixo"), ("retreinado", LARANJA, "retreinado todo mês")]:
        ax.plot(x, (tabela[col] - tabela["todos"]).cumsum(), color=cor, lw=2, marker="o", ms=4, label=nome)
    ax.axhline(0, color=CINZA, lw=1, ls="--", label="ligar para todos")
    ax.set_xticks(list(x), tabela.index, rotation=60, ha="right"); ax.yaxis.set_major_formatter(MIL)
    ax.set_ylabel("diferença acumulada"); ax.set_title(titulo); ax.legend(); fig.tight_layout()
    return fig


def duration(tabela, titulo):
    fig, eixos = plt.subplots(1, 2, figsize=(6.6, 3))
    for ax, m, nome in zip(eixos, ["pr_auc", "roc_auc"], ["PR-AUC", "ROC-AUC"]):
        b = ax.bar(["sem duration", "com duration"], tabela[m], color=[AZUL, LARANJA], width=.55)
        ax.bar_label(b, fmt="%.2f", padding=2); ax.set_ylim(0, 1); ax.set_title(nome, fontsize=9)
    fig.suptitle(titulo, x=.02, ha="left", fontweight="bold", fontsize=10); fig.tight_layout()
    return fig


def mapa_sensibilidade(tabela, titulo):
    g = tabela.pivot(index="custo", columns="margem", values="ganho_vs_melhor_referencia")
    lim = np.abs(g.values).max() or 1
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [LARANJA, "#f0f0f0", AZUL])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.imshow(g, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.values[i, j]
            ax.text(j, i, f"{v / 1000:+.1f} mil", ha="center", va="center",
                    color="white" if abs(v) > .75 * lim else TINTA)
    ax.set_xticks(range(g.shape[1]), [f"R$ {m:g}" for m in g.columns])
    ax.set_yticks(range(g.shape[0]), [f"R$ {c:g}" for c in g.index])
    ax.set_xlabel("margem por contratação"); ax.set_ylabel("custo por ligação"); ax.set_title(titulo)
    fig.tight_layout()
    return fig
