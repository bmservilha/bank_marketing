"""Engenharia de variáveis, pipelines e o modelo de propensão configurável (notebook 2)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
FIM_TREINO = '2009-09'
CATEGORICAS = {'poutcome', 'contact', 'pdays_faixa', 'housing', 'loan', 'age_faixa',
               'job_grupo', 'education', 'marital', 'default'}
HGB_PARAMS = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=100,
                  l2_regularization=1.0, early_stopping=False, random_state=SEED)


class PreparadorFeatures(BaseEstimator, TransformerMixin):
    """Cria as variáveis derivadas. Os cortes de pdays e age são ajustados no fit (treino)."""

    def fit(self, X, y=None):
        contatados = X.loc[X['previous'] > 0, 'pdays']
        self.cortes_pdays_ = np.unique(np.quantile(contatados, [0.25, 0.5, 0.75]))
        self.cortes_age_ = np.unique(np.quantile(X['age'], [0.2, 0.4, 0.6, 0.8]))
        return self

    def transform(self, X):
        X = X.copy()
        X['contatado_antes'] = (X['previous'] > 0).astype(int)
        X['previous_cap'] = X['previous'].clip(upper=5)
        faixa = np.digitize(X['pdays'], self.cortes_pdays_, right=True).astype(str)
        X['pdays_faixa'] = np.where(X['previous'] > 0, 'q' + pd.Series(faixa, index=X.index), 'nunca')
        X['campaign_log'] = np.log1p(X['campaign'].clip(upper=15))
        X['age_faixa'] = 'a' + pd.Series(np.digitize(X['age'], self.cortes_age_, right=True),
                                         index=X.index).astype(str)
        grupos = {'student': 'student', 'retired': 'retired',
                  'blue-collar': 'manual', 'services': 'manual', 'housemaid': 'manual'}
        X['job_grupo'] = X['job'].map(grupos).fillna('outros')
        X['balance_log'] = np.sign(X['balance']) * np.log1p(X['balance'].abs())
        if 'duration' in X:
            X['duration_log'] = np.log1p(X['duration'])  # só para o benchmark com vazamento
        return X


def montar_logistica(variaveis):
    """Regressão logística com one-hot nas categóricas e padronização nas numéricas."""
    cat = [v for v in variaveis if v in CATEGORICAS]
    num = [v for v in variaveis if v not in CATEGORICAS]
    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
        ('num', StandardScaler(), num),
    ])
    return Pipeline([('pre', pre), ('clf', LogisticRegression(max_iter=3000))])


def montar_hgb():
    """Gradient boosting conservador, com suporte nativo a categóricas."""
    return HistGradientBoostingClassifier(categorical_features='from_dtype', **HGB_PARAMS)


def _logit(p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class CalibradorPlatt:
    """Platt scaling: logística de 1 variável sobre o logit do score."""

    def fit(self, p, y):
        self.lr_ = LogisticRegression().fit(_logit(p), y)
        return self

    def predict(self, p):
        return self.lr_.predict_proba(_logit(p))[:, 1]


def meses_ate(year_month, referencia=FIM_TREINO):
    """Distância em meses de cada safra até a referência."""
    ym = pd.Series(year_month)
    a, m = ym.str[:4].astype(int), ym.str[5:].astype(int)
    return ((int(referencia[:4]) - a) * 12 + (int(referencia[5:]) - m)).to_numpy()


class ModeloPropensao:
    """
    Preparação + classificador + calibração opcional, numa configuração reproduzível.

    tipo: 'logistica' ou 'hgb'
    meia_vida: meia-vida (meses) da ponderação temporal; None = sem pesos
    inicio_janela: 'AAAA-MM' para treinar só a partir dessa safra; None = treino completo
    """

    def __init__(self, variaveis, tipo='logistica', meia_vida=None, inicio_janela=None, fim_treino=FIM_TREINO):
        self.variaveis = list(variaveis)
        self.tipo = tipo
        self.meia_vida = meia_vida
        self.inicio_janela = inicio_janela
        self.fim_treino = fim_treino

    def params(self):
        p = {'tipo': self.tipo, 'variaveis': ','.join(self.variaveis), 'n_variaveis': len(self.variaveis),
             'meia_vida_meses': self.meia_vida, 'inicio_janela': self.inicio_janela, 'fim_treino': self.fim_treino}
        if self.tipo == 'hgb':
            p.update({f'hgb_{k}': v for k, v in HGB_PARAMS.items()})
        return p

    def _matriz(self, X):
        if self.tipo == 'logistica':
            return X
        Z = X[self.variaveis].copy()
        for v in self.variaveis:
            if v in CATEGORICAS:
                Z[v] = pd.Categorical(Z[v].astype(str), categories=self.categorias_[v])
        return Z

    def fit(self, train, valid=None, target='target'):
        self.prep_ = PreparadorFeatures().fit(train)
        X = self.prep_.transform(train)
        y = train[target].to_numpy()
        mascara = np.ones(len(X), bool) if self.inicio_janela is None else \
            (train['year_month'] >= self.inicio_janela).to_numpy()
        pesos = None if self.meia_vida is None else \
            0.5 ** (meses_ate(train['year_month'], self.fim_treino) / self.meia_vida)
        if self.tipo == 'hgb':
            self.categorias_ = {v: sorted(X[v].astype(str).unique()) for v in self.variaveis if v in CATEGORICAS}
            self.modelo_ = montar_hgb().fit(self._matriz(X[mascara]), y[mascara],
                                            sample_weight=None if pesos is None else pesos[mascara])
        else:
            kw = {} if pesos is None else {'clf__sample_weight': pesos[mascara]}
            self.modelo_ = montar_logistica(self.variaveis).fit(X[mascara], y[mascara], **kw)
        self.calibrador_ = None
        if valid is not None:
            self.calibrar(valid, target)
        return self

    def calibrar(self, dados, target='target'):
        self.calibrador_ = CalibradorPlatt().fit(self.score(dados), dados[target])
        return self

    def score(self, df):
        """Probabilidade bruta do classificador (nível do treino)."""
        return self.modelo_.predict_proba(self._matriz(self.prep_.transform(df)))[:, 1]

    def predict_proba(self, df):
        """Probabilidade calibrada (ou bruta, se não houver calibrador)."""
        s = self.score(df)
        return s if self.calibrador_ is None else self.calibrador_.predict(s)
