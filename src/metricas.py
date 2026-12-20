"""Métricas de avaliação e estabilidade compartilhadas pelos notebooks."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve

EPS = 1e-6


def ks_score(y, p):
    """KS = máx |TPR − FPR| (equivale ao KS de 2 amostras entre os scores de positivos e negativos)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(np.abs(tpr - fpr)))


def psi_bins(bins_ref, bins_atual):
    """PSI entre duas séries já discretizadas (bins ou categorias)."""
    p = pd.Series(bins_ref).value_counts(normalize=True)
    q = pd.Series(bins_atual).value_counts(normalize=True)
    idx = p.index.union(q.index)
    p = p.reindex(idx, fill_value=0) + EPS
    q = q.reindex(idx, fill_value=0) + EPS
    return float(((q - p) * np.log(q / p)).sum())


def psi(ref, atual, n_bins=10, categorica=False):
    """PSI com bins por quantil da referência (numéricas) ou por categoria."""
    if categorica:
        return psi_bins(pd.Series(ref).astype(str), pd.Series(atual).astype(str))
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    return psi_bins(pd.cut(ref, cortes), pd.cut(atual, cortes))


def avaliar(y, p, nome=''):
    """Métricas de ordenação (AUC, KS, PR) e de calibração (Brier, log loss)."""
    y, p = np.asarray(y), np.asarray(p)
    prauc = average_precision_score(y, p)
    return pd.Series({
        'ROCAUC': roc_auc_score(y, p),
        'KS': ks_score(y, p),
        'PRAUC': prauc,
        'PR_lift': prauc / y.mean(),
        'taxa_real': y.mean(),
        'prob_media': p.mean(),
        'Brier': brier_score_loss(y, p),
        'LogLoss': log_loss(y, np.clip(p, EPS, 1 - EPS)),
    }, name=nome)


def bootstrap_delta_auc(y, p_base, p_novo, n=1000, seed=42):
    """Bootstrap pareado e estratificado da diferença de AUC (novo − base)."""
    y, p_base, p_novo = np.asarray(y), np.asarray(p_base), np.asarray(p_novo)
    r = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    deltas = np.empty(n)
    for i in range(n):
        a = np.concatenate([r.choice(idx_pos, len(idx_pos)), r.choice(idx_neg, len(idx_neg))])
        deltas[i] = roc_auc_score(y[a], p_novo[a]) - roc_auc_score(y[a], p_base[a])
    return pd.Series({
        'delta_AUC': roc_auc_score(y, p_novo) - roc_auc_score(y, p_base),
        'IC95_inf': np.quantile(deltas, 0.025),
        'IC95_sup': np.quantile(deltas, 0.975),
        'P(delta>0)': (deltas > 0).mean(),
    })


def tabela_ganho(y, p, n_faixas=10):
    """Ganho por decil de score: taxa, lift e captura acumulada de conversões."""
    d = pd.DataFrame({'y': np.asarray(y), 'p': np.asarray(p)})
    d['decil'] = pd.qcut(d['p'].rank(method='first', ascending=False), n_faixas, labels=range(1, n_faixas + 1))
    g = d.groupby('decil', observed=True).agg(n=('y', 'size'), conversoes=('y', 'sum'),
                                              prob_media=('p', 'mean'), taxa_real=('y', 'mean'))
    g['lift'] = g['taxa_real'] / d['y'].mean()
    g['pct_contatos_acum'] = g['n'].cumsum() / g['n'].sum()
    g['captura_acum'] = g['conversoes'].cumsum() / g['conversoes'].sum()
    g['taxa_acum'] = g['conversoes'].cumsum() / g['n'].cumsum()
    return g
