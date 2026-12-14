# ml-notebook-demo

A small, fully reproducible machine-learning project: predict whether a support ticket will be escalated, and prove the model beats a do-nothing baseline.

- `src/triage/` numpy-only code: seeded data generator, standardiser, logistic regression, majority baseline, metrics
- `notebooks/evaluate_and_train.ipynb` training and evaluation notebook, executed, outputs stored
- `docs/demo.html` live lightweight demo: open in any browser, no server, no network
- `docs/benchmark.json` baseline vs model numbers
- `tests/` 10 unit tests, including a regression test for a scaler data-leak bug

## Run

    pip install numpy
    python -m unittest discover -s tests -v
    PYTHONPATH=src python -m triage.run

## Result (held-out rows, seed 7)

| Metric | Baseline | Model |
|---|---|---|
| Accuracy | 0.682 | 0.755 |
| F1 | 0.000 | 0.554 |
| AUC | 0.500 | 0.791 |
| Log loss | 0.625 | 0.498 |

## Notes

All data is produced by a seeded generator, so results demonstrate the pipeline, not performance on a real support desk. The model is a ranking aid; at the 0.5 threshold it misses about half of escalated tickets. Licence: MIT.
