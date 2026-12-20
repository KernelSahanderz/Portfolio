# Titanic: Survival Prediction

An end-to-end walkthrough of the Kaggle [Titanic](https://www.kaggle.com/competitions/titanic) competition, built to demonstrate feature engineering, preprocessing and model tuning with **Pandas**, **Scikit-Learn**, **XGBoost** and **Seaborn**.

📓 **Notebook:** [`titanic.ipynb`](https://nbviewer.org/github/KernelSahanderz/Portfolio/blob/main/Titanic/Titanic.ipynb)

# Summary

| Model | Tuning | CV accuracy (5-fold x 2 repeats) |
|---|---|---|
| Logistic regression (L1/L2 mix, polynomial terms searched) | `GridSearchCV` | ~83.0% |
| XGBoost | grid search over 8 hyperparameters | ~84.5% |

The tuned XGBoost model scored **77%** on the Kaggle test set. The best configuration was selected on the CV data which is optimistic due to noise in the test dataset.

## The Notebook

- **Feature engineering:** titles are extracted from names, family size, fare per person (using shared ticket counts) with log scaling, deck letters from cabin numbers.
- **Exploratory analysis:** age, sex, class and family-size effects on survival, with confidence intervals with small sample and confounding caveats.
- **Missing values:** median, grouped-median and k-NN imputation compared for `Age`.
- **Leak-free pipeline:** encoding, scaling and k-NN imputation all done inside a single Scikit-Learn pipeline, so they are fitted only on each training fold.
- **Model tuning:** `GridSearchCV` with `RepeatedStratifiedKFold` for logistic regression and XGBoost.

## Running it

**Python 3.14** (the version used) is recommended.

```bash
# from this folder
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Then download `train.csv` and `test.csv` from the [competition's data page](https://www.kaggle.com/competitions/titanic/data), place them in this folder, and run `titanic.ipynb` top to bottom. The data isn't included in the repo, due to Kaggle's terms.

The notebook writes two submission files (`Reg_Preds.csv` and `Tree_Preds.csv`).

For the best viewing experience, please check the notebook using *nbviewer* [here](https://nbviewer.org/github/KernelSahanderz/Portfolio/blob/main/Titanic/Titanic.ipynb).
