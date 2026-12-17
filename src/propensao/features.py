"""Colunas usadas e pré-processamento, tudo dentro de um Pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SENSIVEIS = ["age", "job", "marital"]
PERFIL = ["age", "job", "marital", "education", "default", "housing", "loan",
          "contact", "day_of_week", "pdays", "previous", "poutcome"]
ECONOMIA = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

# duration (só existe depois da ligação) e campaign (total final de tentativas)
# ficam fora de todos os conjuntos.
CONJUNTOS = {
    "perfil": PERFIL,
    "perfil_economia": PERFIL + ECONOMIA,
    "perfil_economia_mes": PERFIL + ECONOMIA + ["month"],
}

NUMERICAS = {"age", "pdays", "previous", "duration", *ECONOMIA}


def colunas(conjunto: str, sem_sensiveis: bool = False) -> list[str]:
    return [c for c in CONJUNTOS[conjunto] if not (sem_sensiveis and c in SENSIVEIS)]


def tratar_pdays(X: pd.DataFrame) -> pd.DataFrame:
    """999 é código, não número de dias: vira ausente e ganha um indicador 0/1."""
    X = X.copy()
    sem_registro = X["pdays"] == 999
    X["pdays"] = X["pdays"].astype(float).mask(sem_registro, np.nan)
    X["tem_pdays"] = (~sem_registro).astype(int)
    return X


def montar_pipeline(modelo, cols: list[str]) -> Pipeline:
    """Todo número aprendido aqui (mediana, média, categorias) vem só do fit no treino."""
    numericas = [c for c in cols if c in NUMERICAS] + ["tem_pdays"]
    categoricas = [c for c in cols if c not in NUMERICAS]
    prep = ColumnTransformer([
        ("num", Pipeline([("ausentes", SimpleImputer(strategy="median")),
                          ("escala", StandardScaler())]), numericas),
        # Categoria que não existia no treino vira tudo zero, em vez de dar erro.
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricas),
    ])
    return Pipeline([("pdays", FunctionTransformer(tratar_pdays)), ("prep", prep), ("modelo", modelo)])
