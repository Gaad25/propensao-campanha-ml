"""Etapa de dados: baixar, conferir, limpar, datar e separar por tempo."""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import RAIZ, carregar_config

MESES = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


# ---------- obter o arquivo ----------

def _sha256(conteudo: bytes) -> str:
    return hashlib.sha256(conteudo).hexdigest()


def _extrair_csv(zip_bytes: bytes, nome: str) -> bytes:
    """O zip da UCI contém outro zip (bank-additional.zip) com o CSV dentro."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as externo:
        with zipfile.ZipFile(io.BytesIO(externo.read("bank-additional.zip"))) as interno:
            return interno.read(f"bank-additional/{nome}")


def obter_arquivo(cfg: dict | None = None) -> Path:
    """Devolve o caminho do CSV, baixando da UCI só se ele ainda não existir.

    Nunca usa dados alternativos: se a fonte falhar ou o arquivo mudar, para com erro.
    """
    d = (cfg or carregar_config())["dados"]
    pasta = RAIZ / d["pasta"]
    destino = pasta / d["arquivo"]
    if not destino.exists():
        pasta.mkdir(parents=True, exist_ok=True)
        zip_local = pasta / "bank+marketing.zip"
        if zip_local.exists():
            conteudo = zip_local.read_bytes()
        else:
            try:
                with urllib.request.urlopen(d["url"], timeout=60) as r:
                    conteudo = r.read()
            except OSError as erro:
                raise RuntimeError(
                    f"Não consegui baixar a base da UCI ({erro}). Baixe {d['url']} "
                    f"pelo navegador, salve como {zip_local} e rode de novo."
                ) from erro
        destino.write_bytes(_extrair_csv(conteudo, d["arquivo"]))
    if _sha256(destino.read_bytes()) != d["sha256"]:
        raise RuntimeError(
            f"{destino} é diferente do arquivo usado no projeto (sha256 não confere). "
            "Apague o arquivo e rode de novo; se persistir, a UCI mudou a base."
        )
    return destino


# ---------- ler e limpar ----------

def ler_bruto(caminho: Path) -> pd.DataFrame:
    # keep_default_na=False: "unknown" e textos parecidos com nulo ficam como estão.
    return pd.read_csv(caminho, sep=";", keep_default_na=False)


def adicionar_mes_referencia(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstrói ano e mês (AAAA-MM) a partir da ordem das linhas.

    A base não tem ano, mas a documentação diz que está em ordem de data, de
    maio/2008 a novembro/2010. Quando o número do mês diminui, o ano virou.
    Serve para separar os períodos e NÃO entra no modelo.
    """
    mes = df["month"].map(MESES)
    ano = 2008 + (mes.diff() < 0).cumsum()
    return df.assign(mes_ref=ano.astype(str) + "-" + mes.astype(str).str.zfill(2))


def limpar(bruto: pd.DataFrame) -> pd.DataFrame:
    """Data as linhas, remove repetições exatas e cria o alvo 0/1.

    A repetição é medida em TODAS as colunas originais, inclusive duration. Sem
    identificador de cliente, linhas iguais só nas outras colunas podem ser
    pessoas diferentes com o mesmo perfil, e por isso ficam.
    """
    df = adicionar_mes_referencia(bruto)  # antes de remover linhas, para usar a ordem original
    df = df[~bruto.duplicated()].reset_index(drop=True)
    df["alvo"] = (df["y"] == "yes").astype(int)
    return df.drop(columns="y")


# ---------- separar por tempo ----------

def separar_por_tempo(df: pd.DataFrame, treino_ate: str, validacao_ate: str) -> dict[str, pd.DataFrame]:
    """Treino -> validação -> teste, em ordem, sem mês dividido entre dois blocos."""
    if not treino_ate < validacao_ate:
        raise ValueError("treino_ate precisa ser anterior a validacao_ate")
    m = df["mes_ref"]
    partes = {
        "treino": df[m <= treino_ate],
        "validacao": df[(m > treino_ate) & (m <= validacao_ate)],
        "teste": df[m > validacao_ate],
    }
    vazias = [nome for nome, p in partes.items() if p.empty]
    if vazias:
        raise ValueError(f"Blocos vazios: {vazias}")
    return partes


def carregar_limpo(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or carregar_config()
    bruto = ler_bruto(obter_arquivo(cfg))
    if len(bruto) != cfg["dados"]["linhas"]:
        raise RuntimeError(f"Esperava {cfg['dados']['linhas']} linhas, vieram {len(bruto)}.")
    return limpar(bruto)


if __name__ == "__main__":
    cfg = carregar_config()
    df = carregar_limpo(cfg)
    print(f"Base: {cfg['dados']['linhas']} linhas lidas, {len(df)} após remover repetições exatas.")
    for nome, p in separar_por_tempo(df, **cfg["separacao"]).items():
        print(f"  {nome:<10}{p['mes_ref'].min()} a {p['mes_ref'].max()}  "
              f"{len(p):>6} linhas  conversão {p['alvo'].mean():.1%}")
