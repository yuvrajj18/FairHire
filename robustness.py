"""Repeat the 50% cutoff comparison on 20 fresh simulated populations."""
from audit import ROOT, simulate, train_test_split, predict, summarize, pd

records = []
for seed in range(43, 63):
    train, test = train_test_split(simulate(seed=seed), test_size=.25, random_state=seed)
    rows = summarize(predict(train, test)).query("cutoff == 0.5")
    for (model, inputs), part in rows.groupby(["model", "features"]):
        records.append(dict(seed=seed, model=model, features=inputs,
                            gap_pp=100*(part.recall.max()-part.recall.min()),
                            accuracy=part.correct.sum()/part.applicants.sum()))
results = pd.DataFrame(records)
results.to_csv(ROOT / "robustness.csv", index=False)
print(results.groupby(["model", "features"]).gap_pp.agg(["mean", "min", "max"]))
