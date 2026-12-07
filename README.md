# This repository contains the simulation code for our review article, "Information Leakage in Genomic Medicine: Sources, Consequences, and Prevention in Disease Prediction." All data are simulated; no real patient data were used.

## Requirements

Python 3.10 or later, NumPy, SciPy, pandas, and scikit-learn.

```bash
pip install numpy scipy pandas scikit-learn
```

## Simulations

- `01_feature_selection.py`: SNP selection before cross-validation versus selection within each training fold. None of the simulated SNPs are associated with disease.
- `02_prs_overlap.py`: PRS evaluation in the discovery participants used to estimate SNP weights and in independent participants.
- `03_temporal_leakage.py`: Baseline genetic prediction with and without an RNA measurement generated conditional on disease status.
- `04_prs_partial_overlap.py`: PRS evaluation at 0%, 10%, 25%, 50%, and 100% discovery–validation sample overlap, with 300 evaluation participants at each level.

## Running the simulations

Run the following commands from the repository directory:

```bash
python 01_feature_selection.py --replicates 30
python 02_prs_overlap.py --replicates 30
python 03_temporal_leakage.py --replicates 30
python 04_prs_partial_overlap.py --replicates 30
```

The default parameters and random seeds reproduce the original simulation design. Additional command-line options are available using `--help`.

Each script writes `replicate_auc.csv` and `summary.csv` to its own subdirectory under `results/`. The summary includes the number of replicates, mean, standard deviation, minimum, and maximum AUC for each method.
