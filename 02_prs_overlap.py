#!/usr/bin/env python3
"""Simulation 2: discovery-sample re-use versus independent PRS evaluation.
Scores are GWAS marginal-weighted, with weights frozen before evaluation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replicates', type=int, default=30)
    ap.add_argument('--discovery', type=int, default=700)
    ap.add_argument('--independent', type=int, default=300)
    ap.add_argument('--snps', type=int, default=1000)
    ap.add_argument('--causal', type=int, default=35)
    ap.add_argument('--seed', type=int, default=20261117)
    ap.add_argument('--outdir', type=Path, default=Path('results/prs_overlap'))
    args = ap.parse_args()
    assert args.causal <= args.snps
    rng = np.random.default_rng(args.seed)
    rows = []
    for rep in range(1, args.replicates + 1):
        n = args.discovery + args.independent
        maf = rng.uniform(0.1, 0.5, args.snps)
        X = rng.binomial(2, maf, size=(n, args.snps)).astype(float)
        mu, sd = 2 * maf, np.sqrt(2 * maf * (1 - maf))
        Z = (X - mu) / sd
        causal = rng.choice(args.snps, size=args.causal, replace=False)
        beta = rng.normal(0, 0.22, args.causal)
        liability = Z[:, causal] @ beta
        y = rng.binomial(1, expit(liability)).astype(int)
        discover = slice(0, args.discovery)
        external = slice(args.discovery, n)
        # Estimate marginal SNP weights in the discovery cohort.
        zd = Z[discover]
        yd = y[discover]
        weights = ((zd - zd.mean(axis=0)).T @ (yd - yd.mean())) / args.discovery
        prs = Z @ weights
        for label, subset in [('Reused discovery patients (overlap)', discover),
                              ('New independent patients (valid)', external)]:
            yi = y[subset]
            assert len(np.unique(yi)) == 2
            rows.append({'replicate': rep, 'method': label,
                         'AUC': roc_auc_score(yi, prs[subset])})
    df = pd.DataFrame(rows)
    args.outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.outdir / 'replicate_auc.csv', index=False)
    summary = (df.groupby('method', sort=False)['AUC']
               .agg(['count', 'mean', 'std', 'min', 'max']).reset_index())
    summary.to_csv(args.outdir / 'summary.csv', index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == '__main__':
    main()
