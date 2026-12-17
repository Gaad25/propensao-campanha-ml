"""Tudo o que fala com o MLflow (local, em SQLite)."""
import logging
import os
import warnings

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from .config import RAIZ

logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("alembic").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")


def conectar(cfg: dict) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{(RAIZ / 'mlflow.db').as_posix()}")
    nome = cfg["mlflow"]["experimento"]
    if mlflow.get_experiment_by_name(nome) is None:
        mlflow.create_experiment(nome, artifact_location=(RAIZ / "mlartifacts").as_uri())
    mlflow.set_experiment(nome)


def contexto(cfg: dict) -> dict:
    """Vai em todas as execuções: versão dos dados, separação e premissas de custo."""
    return {"dados_arquivo": cfg["dados"]["arquivo"], "dados_sha256": cfg["dados"]["sha256"],
            **cfg["separacao"], **cfg["custos"], "semente": cfg["semente"]}


def registrar(nome, cfg, params: dict, metricas: dict, figuras: dict, modelo=None, exemplo=None, tags=None):
    """Cria uma execução. Devolve o endereço do modelo, se houver."""
    with mlflow.start_run(run_name=nome, tags=tags):
        mlflow.log_params({**contexto(cfg), **params})
        mlflow.log_metrics({k: float(v) for k, v in metricas.items() if v is not None})
        for arquivo, fig in figuras.items():
            mlflow.log_figure(fig, f"graficos/{arquivo}.png")
            plt.close(fig)
        if modelo is None:
            return None
        return mlflow.sklearn.log_model(
            modelo, name="modelo", input_example=exemplo, serialization_format="cloudpickle",
            pip_requirements=str(RAIZ / "requirements.txt")).model_uri


def promover(uri: str, corte: float, colunas: list[str], cfg: dict) -> int:
    """Registra o modelo final com o ponto de corte e aponta o apelido para ele."""
    m = cfg["mlflow"]
    versao = mlflow.register_model(uri, m["modelo_registrado"], tags={
        "ponto_de_corte": repr(float(corte)), "colunas": ",".join(colunas),
        **{k: str(v) for k, v in cfg["custos"].items()}}).version
    MlflowClient().set_registered_model_alias(m["modelo_registrado"], m["apelido"], versao)
    return int(versao)


def carregar_campeao(cfg: dict):
    """Devolve (modelo, ponto de corte, colunas, versão)."""
    conectar(cfg)
    m = cfg["mlflow"]
    v = MlflowClient().get_model_version_by_alias(m["modelo_registrado"], m["apelido"])
    modelo = mlflow.sklearn.load_model(f"models:/{m['modelo_registrado']}@{m['apelido']}")
    return modelo, float(v.tags["ponto_de_corte"]), v.tags["colunas"].split(","), int(v.version)
