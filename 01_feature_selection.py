#!/usr/bin/env python3
"""Simulation 1: outcome-guided SNP selection before vs within CV.
All simulated SNPs are independent of case status.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def strongest_snps(X, y, k):
    # Select via absolute standardized case-control allele-count difference.
    cases, controls = X[y == 1], X[y == 0]
    variance = np.var(X, axis=0)
    score = np.abs(cases.mean(axis=0) - controls.mean(axis=0)) / np.sqrt(variance + 1e-6)
    return np.argsort(score)[-k:]


def cv_auc(X, y, folds, n_select, leak):
    preds = np.zeros(len(y))
    preselected = strongest_snps(X, y, n_select) if leak else None
    for train, test in folds.split(X, y):
        cols = preselected if leak else strongest_snps(X[train], y[train], n_select)
        model = LogisticRegression(C=0.1, max_iter=400, solver="liblinear")
        model.fit(X[train][:, cols], y[train])
        preds[test] = model.predict_proba(X[test][:, cols])[:, 1]
    return roc_auc_score(y, preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replicates', type=int, default=30)
    ap.add_argument('--patients', type=int, default=200)
    ap.add_argument('--snps', type=int, default=1500)
    ap.add_argument('--selected', type=int, default=15)
    ap.add_argument('--seed', type=int, default=20261116)
    ap.add_argument('--outdir', type=Path, default=Path('results/feature_selection'))
    args = ap.parse_args()
    assert args.patients % 2 == 0 and args.selected <= args.snps
    rng = np.random.default_rng(args.seed)
    rows = []
    for rep in range(1, args.replicates + 1):
        maf = rng.uniform(0.1, 0.5, args.snps)
        X = rng.binomial(2, maf, size=(args.patients, args.snps)).astype(float)
        y = np.r_[np.zeros(args.patients // 2, dtype=int), np.ones(args.patients // 2, dtype=int)]
        rng.shuffle(y)  # Independent of X: no genuine genetic prediction signal.
        # Same CV splits, same classifier, differing only in when SNPs are selected.
        folds_seed = args.seed + rep
        for label, leak in [('Selection BEFORE CV (leakage)', True),
                            ('Selection WITHIN folds (valid)', False)]:
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=folds_seed)
            rows.append({'replicate': rep, 'method': label,
                         'AUC': cv_auc(X, y, folds, args.selected, leak)})
    df = pd.DataFrame(rows)
    args.outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.outdir / 'replicate_auc.csv', index=False)
    summary = (df.groupby('method', sort=False)['AUC']
               .agg(['count', 'mean', 'std', 'min', 'max']).reset_index())
    summary.to_csv(args.outdir / 'summary.csv', index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == '__main__':
    main()
