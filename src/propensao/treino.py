"""Modelos candidatos, calibração e retreino mensal."""
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid

from .features import montar_pipeline

# Sem class_weight: reponderar as classes distorce as probabilidades, e o corte depende delas.


def criar_modelo(nome: str, params: dict, semente: int):
    if nome == "regressao_logistica":
        return LogisticRegression(max_iter=2000, **params)
    if nome == "random_forest":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=semente, **params)
    if nome == "hist_gradient_boosting":
        # early_stopping desligado: ele sorteia linhas do treino e ignora a ordem do tempo.
        return HistGradientBoostingClassifier(max_iter=200, early_stopping=False,
                                              random_state=semente, **params)
    raise ValueError(f"Modelo desconhecido: {nome}")


def candidatos(cfg: dict):
    for nome, grade in cfg["modelos"].items():
        for params in ParameterGrid(grade):
            yield nome, params


def ajustar(nome: str, params: dict, cols: list[str], df: pd.DataFrame, semente: int):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        return montar_pipeline(criar_modelo(nome, params, semente), cols).fit(df[cols], df["alvo"])


def prob(modelo, df: pd.DataFrame, cols: list[str]):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        # Arredonda para o último dígito não mudar a decisão entre computadores.
        return np.round(modelo.predict_proba(df[cols])[:, 1], 10)


def calibrar(pipeline, validacao: pd.DataFrame, cols: list[str]):
    """Ajuste sigmoide (2 parâmetros) na validação, com o pipeline congelado.

    A sigmoide preserva a ordem dos clientes: muda a escala da probabilidade,
    não quem está na frente da fila.
    """
    return CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid").fit(
        validacao[cols], validacao["alvo"])


def retreino_mensal(nome, params, cols, df, meses, semente) -> pd.Series:
    """Para cada mês, treina só com os meses anteriores e pontua o mês."""
    saida = []
    for mes in meses:
        m = ajustar(nome, params, cols, df[df["mes_ref"] < mes], semente)
        atual = df[df["mes_ref"] == mes]
        saida.append(pd.Series(prob(m, atual, cols), index=atual.index))
    return pd.concat(saida)
