#!/usr/bin/env python3
"""Simulation 3: temporal leakage from postdiagnostic RNA measurements."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replicates', type=int, default=30)
    ap.add_argument('--patients', type=int, default=800)
    ap.add_argument('--seed', type=int, default=20261118)
    ap.add_argument('--outdir', type=Path, default=Path('results/temporal_leakage'))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for rep in range(1, args.replicates + 1):
        n = args.patients
        # Baseline inherited risk: simulated polygenic score available before illness.
        polygenic_score = rng.normal(size=n)
        y = rng.binomial(1, expit(-0.1 + 0.65 * polygenic_score))
        # RNA measurement conditional on disease status.
        postdiagnostic_rna = 1.8 * y + rng.normal(size=n)
        train, test = train_test_split(np.arange(n), test_size=0.3,
                                       stratify=y, random_state=args.seed + rep)
        for label, features in [
            ('Baseline genetics only (valid)', polygenic_score[:, None]),
            ('Genetics + postdiagnostic RNA (invalid for baseline use)',
             np.column_stack([polygenic_score, postdiagnostic_rna]))
        ]:
            model = LogisticRegression(max_iter=400, solver='liblinear')
            model.fit(features[train], y[train])
            auc = roc_auc_score(y[test], model.predict_proba(features[test])[:, 1])
            rows.append({'replicate': rep, 'method': label, 'AUC': auc})
    df = pd.DataFrame(rows)
    args.outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.outdir / 'replicate_auc.csv', index=False)
    summary = (df.groupby('method', sort=False)['AUC']
               .agg(['count', 'mean', 'std', 'min', 'max']).reset_index())
    summary.to_csv(args.outdir / 'summary.csv', index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == '__main__':
    main()
