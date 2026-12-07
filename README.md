# Credit Delinquency Data Reduction (End-Term Project)

Modular Python pipeline for credit delinquency data preparation, baseline modeling, importance sampling, and sensitivity coreset evaluation.

## Pipeline Overview

1. **`Dsc_project.py`**
   - Prepares and merges the application and credit history records into `merged_credit_history_777k.csv`.

2. **`split.py`**
   - Filters to active credit months, drops excluded/raw columns, one-hot encodes categorical features, and splits 80/20 using `GroupShuffleSplit` (`random_state=2026`) grouped by applicant `ID` (240,674 train rows and 61,555 test rows across 47 features).
   - Fits `StandardScaler` strictly on the training set and transforms the test set.
   - Trains full `LogisticRegression` (`solver='lbfgs'`, `max_iter=2000`, `random_state=2026`) and comparison `RandomForestClassifier` (`max_depth=5`, `random_state=2026`), reporting test accuracy, macro-F1, AUC, log-loss, `T_full`, and training sum log-loss `opt`.
   - Saves splits and baseline outputs to `baseline_data.pkl` so downstream scripts do not re-run baseline training.

3. **`step2_sampling.py`**
   - Loads `baseline_data.pkl` and evaluates **Uniform Sampling** vs. **Row-Norm Importance Sampling** across `m` in `[5000, 10000, 25000, 50000, 100000]` with 5 repeats per size.
   - Normalizes sample weights to sum to `n_train` to keep L2 regularization scaling aligned with the full model.
   - Generates `plots_1_and_2.png` (Plot 1: Test Log-Loss vs. `m` with min–max error bars; Plot 2: `T_full`, Uniform `T_build + T_train`, Row-Norm `T_build + T_train`, and Row-Norm `T_train` only) and prints the speed-up table.

4. **`step3_coresets.py`**
   - Loads `baseline_data.pkl` and repeats the full coreset pipeline across `m` in `[5000, 10000, 25000, 50000, 100000]` with 5 repeats per size:
     - Trains 5 rough `LogisticRegression` models on 1% uniform samples per repeat.
     - Computes per-point and total sum log-losses, roughness `alpha_t`, sensitivity scores `s_i`, and total sensitivity `S`.
     - Samples coreset size `m` with probabilities `s_i / S`, normalizes inverse-probability weights to sum to `n_train`, and fits `LogisticRegression`.
   - Prints median `max alpha_t`, median total `S`, and median end-to-end coreset runtimes/speed-ups.
   - Generates `sensitivity_histogram.png` (log-scaled sensitivity distribution) and `plots_3_4_5.png` (Plot 3: training loss gap `F/opt - 1`; Plot 4: test gap `|F_test/opt - 1|`; Plot 5: normalized L2 parameter difference `||y* - x*||_2 / ||x*||_2`).

## Execution Order

```bash
python Dsc_project.py
python split.py
python step2_sampling.py
python step3_coresets.py