# FairHire | Do referrals change who gets shortlisted?

**[Open the interactive dashboard](https://yuvrajj18.github.io/FairHire/)**

A reproducible AI safety project about unequal access to opportunities. Open **FairHire.html** in a browser to explore the results offline. The dashboard contains precomputed SQL summaries only. No account or API key is needed.

## Decision brief

In this simulation, drop referral status from the next model experiment. Check both group recall and overall errors before choosing a cutoff. Removing one input cannot establish that a hiring process is fair.

At the prespecified 50% cutoff, the following results use 3,000 held-out records from seed 42. Accuracy measures agreement with simulated qualification.

| Model | Referral | Recall A | Recall B | Absolute gap (pp) | Accuracy | Qualified missed |
|---|---|---:|---:|---:|---:|---:|
| Logistic regression | Yes | 89.4% | 59.5% | 29.9 | 73.4% | 380 |
| Logistic regression | No | 86.8% | 86.8% | 0.1 | 86.5% | 200 |
| Gradient boosting | Yes | 89.8% | 59.7% | 30.1 | 73.7% | 376 |
| Gradient boosting | No | 85.4% | 86.2% | 0.8 | 85.6% | 215 |

Gaps use unrounded rates. In the logistic comparison, group A lost 20 qualified shortlists and B gained 200. The total shortlist shrank by 34. An aggregate improvement can hide a trade-off.

### Does the finding repeat?

Across 20 additional populations (seeds 43–62), the mean absolute recall gap fell from 31.7 to 1.4 percentage points for logistic regression and from 31.3 to 1.5 for gradient boosting. The logistic gap without referrals ranged from 0.15 to 4.28 points. These are simulation runs under the same assumptions, not independent evidence from employers.

## Reproduce locally

Use Python 3.12. From the extracted project directory on macOS or Linux run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py
python -m unittest -v
python robustness.py
```

On Windows use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

- **audit.py** generates the data, splits it 75/25, trains four models and rebuilds metrics.csv and FairHire.html from template.html.
- **audit.sql** calculates counts and rates in SQLite at 13 cutoffs from 20% to 80%. Each model uses a single cutoff across both groups.
- **test_audit.py** checks excluded inputs, a hand-calculated SQL example, disjoint splits, record counts and threshold behavior.
- **robustness.py** regenerates robustness.csv by repeating the experiment with new data and split seeds. The model initialization stays fixed.

## Method in plain English

1. Generate 12,000 fictional people. Group membership is random. Work sample and assessment scores are independent standard normal draws. Skill equals 0.8 × work sample + 0.6 × assessment.
2. Give group A an 80% referral probability and B a 20% probability. Historical shortlisting requires skill plus a referral adjustment (+0.7 if referred, −0.7 otherwise) plus normal noise with standard deviation 0.7 to exceed zero.
3. Define an independent evaluation rule using the same underlying skill plus separate normal noise with standard deviation 0.45. A positive result means qualified. This reference is hidden during training.
4. Train logistic regression (a weighted score converted into a probability) and gradient boosting (small trees that correct earlier errors). Both learn historical decisions. Compare each with and without referrals on identical records. Neither model sees group identity.
5. Compare recall, the fraction of qualified applicants shortlisted. For example, group B recall with logistic regression and referrals is 437 / 734. Selection rate uses everyone in the group as the denominator. False positive rate uses only unqualified people.

## Interview walkthrough

Start at 50% and point to the group B counts. Explain why a model can reproduce past preferences even without group identity. Change the chart to false positive rate and explain who enters the denominator. Raise the cutoff to 70% and check how many qualified people are missed. Switch to gradient boosting to see whether a more complex algorithm solves the problem on its own.

**Why use synthetic data?** The simulation makes the source of unequal treatment explicit and gives us a benchmark for every applicant, including rejected ones. In actual hiring, outcomes for rejected people are often missing.

**What could break the conclusion?** Referral access and the benchmark were designed into this example. Real assessment scores may also encode unequal access. The two fictional groups omit intersectional effects. Exploring cutoffs on test data is descriptive. A deployment study would require a separate validation set, an untouched final test set, stakeholder review and monitoring. This project is unsuitable for evaluating individual applicants.

**Make it your own.** In simulate(), set both referral probabilities to 0.5, rerun the scripts, and compare the results. Predict which gap will shrink before running it. Restore the original parameters to reproduce the published table.
