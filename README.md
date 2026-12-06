# When Does Machine Learning Beat Logistic Regression?

We predict whether a person has prediabetes or diabetes from 21 answers to the CDC's 2015 BRFSS health
survey. We compare logistic regression with gradient boosting and ask two things: how much training data
each model needs, and whether the risks they predict match what actually happens.

## What's here

- `data/` has the survey data, one CSV file with 253,680 people.
- `notebooks/eda_and_baseline.ipynb` cleans the data, explores it, makes the train/test split and fits the
  logistic regression baseline.
- `demo/` is a small web page where you enter survey answers and see the predicted risk.

## Setup

Tested with Python 3.14.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows the second line is `.venv\Scripts\activate`.

## Run the notebook

```
jupyter notebook notebooks/eda_and_baseline.ipynb
```

In the menu choose Run, then Run All Cells. It takes about a minute. The random seed is fixed, so you
should get the same numbers we did:

- 229,712 people after removing duplicate rows, 17.26% of them with prediabetes or diabetes
- 183,769 in the training set and 45,943 in the test set
- an AUC of 0.802 for logistic regression with 5-fold cross-validation

The notebook saves its figures in `notebooks/figures/` and the split in `notebooks/splits/`.

## Run the demo

```
python demo/train_models.py
python demo/app.py
```

Then open http://127.0.0.1:5050. The first command trains the two models and only needs to run once.

Fill in the answers or click one of the example people. The page shows the risk from each model next to
the average, and which answers move the logistic regression estimate most. The gradient boosting model in
the demo uses scikit-learn's default settings.

## Data

CDC Diabetes Health Indicators, from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
