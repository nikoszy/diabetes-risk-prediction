# Does Machine Learning Outperform Logistic Regression for Diabetes Risk Prediction?

We predict whether a person has prediabetes or diabetes from 21 answers to the CDC's 2015 BRFSS health
survey. We compare logistic regression with a random forest, gradient boosting and a neural network, all
tuned and tested the same way, and check whether the risks they predict match what actually happens.

## What's here

- `data/` has the survey data, one CSV file with 253,680 people.
- `notebooks/final_model_comparison.ipynb` is the final analysis. It splits the data, tunes the four models,
  tests them once on the held-out test set and makes the figures and tables in our report.
- `notebooks/eda_and_baseline.ipynb` is our earlier work: data exploration and a first logistic regression
  baseline.
- `demo/` is a small web page where you enter survey answers and see the predicted risk.

## Setup

Tested with Python 3.14.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows the second line is `.venv\Scripts\activate`.

## Run the notebooks

```
jupyter notebook notebooks/final_model_comparison.ipynb
```

In the menu choose Run, then Run All Cells. It takes a few minutes. The random seed is fixed, so you should
get the same numbers we did:

- 229,712 people after removing duplicate rows, 17.26% of them with prediabetes or diabetes
- 160,797 in the training set, 22,972 in the validation set and 45,943 in the test set
- test AUC of 0.801 for logistic regression, 0.807 for the random forest, 0.810 for gradient boosting and
  0.807 for the neural network

The notebook saves its figures in `notebooks/figures/` and its tables as `notebooks/results_*.csv`.

`notebooks/eda_and_baseline.ipynb` runs the same way and takes about a minute.

## Run the demo

```
python demo/train_models.py
python demo/app.py
```

Then open http://127.0.0.1:5050. The first command trains the two models and only needs to run once.

Fill in the answers or click one of the example people. The page shows the risk from logistic regression
and from gradient boosting next to the average, and which answers move the logistic regression estimate
most. The demo's models are simpler than the tuned ones in the final notebook: the gradient boosting model
uses scikit-learn's default settings, and both are trained on the 80/20 split from the earlier notebook.

## Data

CDC Diabetes Health Indicators, from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
