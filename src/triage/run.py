"""Train both models, print the benchmark, optionally write JSON."""
import json
import sys
from .data import make_tickets, train_test_split, FEATURES
from .model import Standardizer, LogisticModel, MajorityBaseline
from .metrics import accuracy, precision_recall_f1, roc_auc, log_loss, confusion


def benchmark(seed=7):
    X, y = make_tickets(seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=seed)
    sc = Standardizer().fit(Xtr)            # fit on training rows only
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    base = MajorityBaseline().fit(Ztr, ytr)
    model = LogisticModel().fit(Ztr, ytr)
    out = {"seed": seed, "n_train": int(len(ytr)), "n_test": int(len(yte)),
           "positive_rate_test": float(yte.mean()), "features": FEATURES,
           "weights": [float(w) for w in model.w_], "bias": float(model.b_),
           "mean": [float(m) for m in sc.mean_],
           "scale": [float(s) for s in sc.scale_]}
    for name, m in (("baseline", base), ("model", model)):
        pred, prob = m.predict(Zte), m.predict_proba(Zte)
        p, r, f = precision_recall_f1(yte, pred)
        out[name] = {"accuracy": accuracy(yte, pred), "precision": p,
                     "recall": r, "f1": f, "auc": roc_auc(yte, prob),
                     "log_loss": log_loss(yte, prob),
                     "confusion_tp_fp_fn_tn": list(confusion(yte, pred))}
    return out


if __name__ == "__main__":
    res = benchmark()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            json.dump(res, fh, indent=2)
    for k in ("baseline", "model"):
        print(k, {a: round(b, 4) for a, b in res[k].items()
                  if not isinstance(b, list)})
