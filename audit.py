"""Rebuild the entire experiment locally with python audit.py."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
FEATURES = {"With referral": ["work_sample", "assessment", "referral"],
            "Without referral": ["work_sample", "assessment"]}


def simulate(n=12000, seed=SEED):
    rng = np.random.default_rng(seed)
    cohort = rng.choice(["A", "B"], n)
    referral = rng.random(n) < np.where(cohort == "A", .8, .2)
    work, assessment = rng.normal(size=(2, n))
    ability = .8 * work + .6 * assessment
    # Independent synthetic benchmark, unavailable to the model.
    qualified = ability + rng.normal(0, .45, n) > 0
    # Past decisions reward a referral even at equal skill.
    past = ability + 1.4 * (referral - .5) + rng.normal(0, .7, n) > 0
    return pd.DataFrame(dict(cohort=cohort, work_sample=work, assessment=assessment,
                             referral=referral.astype(int), qualified=qualified.astype(int),
                             past=past.astype(int)))


def predict(train, test):
    frames = []
    for variant, columns in FEATURES.items():
        models = {"Logistic regression": LogisticRegression(),
                  "Gradient boosting": HistGradientBoostingClassifier(
                      max_iter=80, max_leaf_nodes=12, random_state=SEED)}
        for name, model in models.items():
            model.fit(train[columns], train.past)
            scores = model.predict_proba(test[columns])[:, 1]
            frames.append(test[["cohort", "qualified"]].assign(
                model=name, features=variant, score=scores))
    return pd.concat(frames, ignore_index=True)


def summarize(predictions):
    sql = (ROOT / "audit.sql").read_text()
    with sqlite3.connect(":memory:") as db:
        predictions.to_sql("predictions", db, index=False)
        return pd.concat([pd.read_sql_query(sql, db, params={"cutoff": i/100})
                          for i in range(20, 81, 5)], ignore_index=True)


def main():
    train, test = train_test_split(simulate(), test_size=.25, random_state=SEED)
    results = summarize(predict(train, test))
    results.to_csv(ROOT / "metrics.csv", index=False)
    template = (ROOT / "template.html").read_text()
    (ROOT / "FairHire.html").write_text(template.replace(
        "__METRICS__", results.to_json(orient="records")))
    print(results[results.cutoff == .5].to_string(index=False))


if __name__ == "__main__":
    main()
