import unittest
import pandas as pd
from audit import FEATURES, simulate, predict, summarize, train_test_split, SEED


class TestAudit(unittest.TestCase):
    def test_no_leakage(self):
        for cols in FEATURES.values():
            self.assertFalse(set(cols) & {"cohort", "qualified", "past"})

    def test_sql(self):
        # Three qualified, two correctly shortlisted. One false positive.
        data = pd.DataFrame(dict(model="test", features="demo", cohort="A",
                                 score=[.5, .7, .2, .8], qualified=[1, 1, 1, 0]))
        row = summarize(data).query("cutoff == 0.5").iloc[0]
        self.assertEqual(row.selected, 3)
        self.assertEqual(row.recall, 2/3)
        self.assertEqual(row.false_positive_rate, 1)
        self.assertEqual(row.correct, 2)

    def test_pipeline(self):
        train, test = train_test_split(simulate(), test_size=.25, random_state=SEED)
        self.assertTrue(train.index.intersection(test.index).empty)
        rows = summarize(predict(train, test))
        self.assertEqual(len(rows), 104)
        for _, part in rows.groupby(["model", "features", "cutoff"]):
            self.assertEqual(part.applicants.sum(), 3000)
        for _, part in rows.groupby(["model", "features", "cohort"]):
            self.assertTrue(part.selected.is_monotonic_decreasing)
