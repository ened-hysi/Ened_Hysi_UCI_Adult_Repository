# Adult Income Classification and Fairness Study

This project studies whether machine-learning models can predict whether an adult's income is above or below $50,000 using demographic and employment attributes from the UCI Adult dataset. The work is implemented in a Jupyter notebook and includes exploratory analysis, model comparisons, fairness evaluation, saved model artifacts, and a small Tkinter prediction interface.

The dataset is a historical census sample. Results describe model behavior on this dataset and split; they do not establish causal explanations for income or show that a model is suitable for consequential decisions.

## Project contents

| Path | Purpose |
| --- | --- |
| `Ened_Hysi_Adult_Income.ipynb` | Main analysis and modelling workflow. Run the cells in order. |
| `adult.csv` | Headerless Adult data used by the notebook. It should contain 15 columns: 14 input attributes followed by `income`. |
| `adult-cv-performance.xlsx` | Exported cross-validation performance results for review outside the notebook. |
| `pareto_front_pr_auc_vs_fairness.png` | Performance and equalized-odds plot for the retuned candidates. |
| `pareto_front_pr_auc_vs_fairness_revised.png` | Revised copy of the Pareto plot. |
| `saved_estimators/` | Serialized estimators, selected parameters, GUI metadata, and package-version information. |

## Analysis overview

The notebook performs the following work:

1. Examines and cleans the Adult data, including missing-value markers and duplicate records.
2. Prepares a stratified 80/20 training/test split and builds preprocessing pipelines for numerical and categorical features.
3. Compares seven classifier families: Random Forest, XGBoost, MLP, Linear SVM, Decision Tree, Logistic Regression, and KNN, with and without SMOTENC where applicable.
4. Reports predictive performance using measures including precision, recall, F1, ROC-AUC, and average precision (called PR-AUC in the project).
5. Evaluates demographic-parity and equalized-odds measures for sex and race, and examines feature importance using built-in, permutation, and SHAP methods.
6. Repeats model selection after removing `fnlwgt`, a Census sampling weight, then evaluates the selected model and its operating threshold.
7. Provides an optional Tkinter interface that loads the saved no-`fnlwgt` model and GUI threshold.

SMOTENC is used within the training pipeline so synthetic examples are generated during model fitting rather than from the held-out test set. The test split is reserved for final evaluation; model selection and threshold selection use cross-validation or out-of-fold training predictions.

## Data

The notebook refers to the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult). The local `adult.csv` file is read with `header=None`; the notebook assigns the column names itself. Keep the file in the project root and retain the expected 15-column order. If you replace the data file, check its format before running the notebook.

## Setup and run

Use Python 3.10 or later. From the project directory, create and activate a virtual environment, then install the notebook dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install jupyterlab pandas numpy matplotlib seaborn scipy scikit-learn imbalanced-learn xgboost fairlearn shap joblib openpyxl
```

Start JupyterLab from the project root so relative paths such as `adult.csv` and `saved_estimators/...` resolve correctly:

```powershell
jupyter lab
```

Open `Ened_Hysi_Adult_Income.ipynb` and run cells from top to bottom. The notebook includes model searches and SHAP analysis, so a complete run can take substantially longer than opening the saved results. Re-running cells that export spreadsheets, models, or metadata may replace those generated files.

The final Tkinter cell requires a desktop display and the saved estimator files. It is intended for a local desktop Python session; it will not open a normal desktop window in Google Colab or another headless notebook service. The modelling notebook can be used in Colab if the project files and dependencies are available in the runtime, but skip the GUI cell there.

## Saved artifacts

The `saved_estimators/` folder is organized by whether `fnlwgt` was included:

- `with_fnlwgt/` contains the original estimator set, best parameters, and package versions.
- `without_fnlwgt/quick_refit/` contains the no-`fnlwgt` comparison models.
- `without_fnlwgt/retuned/` contains the final candidate estimators, selected parameters, and `gui_metadata.json` used by the interface.

The GUI metadata currently points to the retuned XGBoost model without SMOTENC and records a GUI threshold of approximately `0.41`. This threshold is an interface operating point; it is distinct from the `0.50` evaluation threshold used for the main final-candidate results.

## Interpreting the fairness results

The fairness measures are group-level diagnostics, not explanations of why income differences occur. The final selection rule checks sex and binarized race together. Under the reported equalized-odds ceiling of `0.075`, none of the retuned candidates meets the full two-attribute rule because their sex equalized-odds differences remain above the ceiling. The selected model should therefore not be described as having passed the complete fairness constraint.

## Reproducibility notes

- Start the notebook with the project root as the working directory.
- Keep `adult.csv` and `saved_estimators/` at the paths expected by the notebook.
- The serialized estimators depend on compatible Python and library versions. `saved_estimators/with_fnlwgt/package_versions.json` records versions for the original estimator artifacts.
- A complete notebook rerun may retrain models and regenerate saved outputs; it is not necessary merely to inspect the already-exported spreadsheet or plot.

## Dataset reference

Becker, B. and Kohavi, R. (1996). *Adult Data Set*. UCI Machine Learning Repository. [https://archive.ics.uci.edu/dataset/2/adult](https://archive.ics.uci.edu/dataset/2/adult)
