# Evaluating IoT Intrusion Detection Under Missing Network Features

Team **Data Detectives**: Chapagain Shankar and Khadka Siddhartha
Department of Global IT Engineering, Kyungsung University. Applied Data Science, December 2026.

This repository holds the code and results for our mini-research paper.

## What the experiment does

1. Loads the Edge-IIoTset dataset (157,800 samples, 15 classes) and keeps 38 features.
2. Splits the data 80:20 and trains a Random Forest (100 trees) on complete training data.
3. Hides 10%, 30% and 50% of the test values at random (3 random seeds).
4. Fills the gaps with zero fill, median fill or KNN imputation.
5. Reports accuracy, macro precision, macro recall, macro-F1, rare-attack recall and time.

## Main results (mean of 3 runs)

| Missing | Zero fill | Median fill | KNN imputation |
| --- | --- | --- | --- |
| 0% (baseline) | 0.91 | 0.91 | 0.91 |
| 10% | 0.78 | 0.83 | 0.87 |
| 30% | 0.46 | 0.66 | 0.76 |
| 50% | 0.19 | 0.47 | 0.65 |

Values are macro-F1. Full results are in the `results` folder.

## How to run it

1. Download the ML version of Edge-IIoTset (`ML-EdgeIIoT-dataset.csv`) from the dataset authors (Ferrag et al., 2022, IEEE Access, https://doi.org/10.1109/ACCESS.2022.3165809). The dataset is not included here.
2. Install the libraries: `pip install -r requirements.txt`
3. Run: `DATA_PATH="path/to/ML-EdgeIIoT-dataset.csv" python Edge_IIoTset_missing_features_experiment.py`

It takes about 4 minutes on a MacBook Pro (Apple M5 Pro). It writes `results_raw.csv`, `results_summary.csv` and `macro_f1_vs_missing.png`.

## Files

- `Edge_IIoTset_missing_features_experiment.py`: the full experiment
- `results/results_raw.csv`: every run (baseline plus 3 seeds x 3 levels x 3 methods)
- `results/results_summary.csv`: mean and standard deviation over the 3 seeds
- `results/macro_f1_vs_missing.png`: Fig. 1 of the paper
