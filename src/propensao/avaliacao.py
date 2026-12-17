"""Métricas que não dependem do ponto de corte."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def lift(y, p, fracao: float) -> float:
    """Conversão entre os `fracao` com maior probabilidade, dividida pela conversão geral."""
    y, p = np.asarray(y), np.asarray(p)
    n = max(1, int(round(len(y) * fracao)))
    topo = np.argsort(-p, kind="stable")[:n]
    return float(y[topo].mean() / y.mean())


def metricas(y, p) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "lift_10": lift(y, p, 0.10),
        "lift_20": lift(y, p, 0.20),
        "conversao": float(np.mean(y)),
        "prob_media": float(np.mean(p)),
    }


def roc_auc_dentro_do_mes(y, p, mes) -> float:
    """ROC-AUC calculado mês a mês, com média ponderada pelo número de clientes.

    Tira o efeito de acertar apenas que um mês converte mais do que outro.
    """
    y, p, mes = map(np.asarray, (y, p, mes))
    pares = [((mes == k).sum(), roc_auc_score(y[mes == k], p[mes == k])) for k in np.unique(mes)]
    return float(np.average([a for _, a in pares], weights=[n for n, _ in pares]))
