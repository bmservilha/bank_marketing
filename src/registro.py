"""Configuração do MLflow, linhagem dos dados e empacotamento do modelo para o Model Registry."""
import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{RAIZ / 'mlflow.db'}"
ARTEFATOS = RAIZ / 'mlruns'
EXPERIMENTO_DADOS = 'bank_marketing/preparacao_dados'
EXPERIMENTO_MODELAGEM = 'bank_marketing/modelagem'
NOME_MODELO = 'bank_marketing_propensao'
METADADOS_SPLIT = RAIZ / 'data' / 'split_metadata.json'


def configurar_mlflow(experimento):
    """Tracking local em SQLite (necessário para o Model Registry) com artefatos em ./mlruns."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experimento) is None:
        mlflow.create_experiment(experimento, artifact_location=(ARTEFATOS / experimento.replace('/', '_')).as_uri())
    mlflow.set_experiment(experimento)
    return mlflow.MlflowClient()


def md5_arquivo(caminho):
    return hashlib.md5(Path(caminho).read_bytes()).hexdigest()


def salvar_metadados_split(run_id, arquivos, extra=None):
    meta = {'data_run_id': run_id,
            'arquivos': {n: {'caminho': str(Path(c).resolve().relative_to(RAIZ)), 'md5': md5_arquivo(c)}
                         for n, c in arquivos.items()},
            **(extra or {})}
    METADADOS_SPLIT.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def verificar_metadados_split():
    """Confere se os CSVs são os mesmos registrados pelo notebook 1 e devolve os metadados."""
    meta = json.loads(METADADOS_SPLIT.read_text())
    for nome, info in meta['arquivos'].items():
        atual = md5_arquivo(RAIZ / info['caminho'])
        if atual != info['md5']:
            raise ValueError(f'{nome}: arquivo diferente do registrado no run {meta["data_run_id"]}. '
                             'Reexecute o notebook 1.')
    return meta


class PropensaoPyfunc(mlflow.pyfunc.PythonModel):
    """Empacota o ModeloPropensao: devolve probabilidade calibrada e score bruto."""

    def __init__(self, modelo):
        self.modelo = modelo

    def predict(self, context, model_input, params=None):
        return pd.DataFrame({
            'prob_calibrada': self.modelo.predict_proba(model_input),
            'score_bruto': self.modelo.score(model_input),
        })
