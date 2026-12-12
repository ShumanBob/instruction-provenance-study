# V3 — training-fold layer selection

V3 changes the layer used by the logistic probe. It retains v2’s 108 exact inputs, Gemma GGUF digest, final prompt token, standardization, classifier settings, and five outer task-family folds. In each outer training set, four inner folds select among layers 6, 12, 18, 24, 30, 36, 42 and 48 by total validation accuracy. Ties select the earliest layer. Each fit standardizes on its own training data.

| Training | Test | Correct |
|---|---|---:|
| Both orders | User first | 52/54 |
| Both orders | Document first | 53/54 |
| User first only | Document first | 27/54 |
| Document first only | User first | 27/54 |

With balanced training the selected layers were 18, 18, 24, 24 and 24 in fold order. The probe got both orders correct for 52/54 task–source pairs. V2’s final-layer probe got 40/54 pairs correct. The shared position-and-formatting baseline got 26/54 pairs correct. Single-order training uses same-order inner validation and evaluates only on the opposite order in unseen families. Both strict transfer directions scored at binary chance.

These are exploratory comparisons on 27 previously studied backgrounds and one renderer. A fresh set of task families and alternative source headings would independently test the improvement.

Run scripts/run.py with the v2 extraction environment. Per-fold candidate validation scores are in results/selection.csv and held-out predictions in results/predictions.csv.
