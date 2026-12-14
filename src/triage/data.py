"""Seeded generator for the support-ticket table used throughout the repo."""
import numpy as np

FEATURES = ["wait_hours", "messages", "reopen_count", "account_age_months",
            "priority", "sentiment"]


def make_tickets(n=4000, seed=7):
    """Return (X, y). y=1 means the ticket was escalated to a senior agent.

    Every value comes from a seeded random generator, so the same seed gives
    the same table on any machine.
    """
    rng = np.random.default_rng(seed)
    wait = rng.gamma(2.0, 6.0, n)                 # hours until first reply
    msgs = rng.poisson(4, n) + 1                   # messages in the thread
    reopen = rng.poisson(0.4, n)                   # times the ticket was reopened
    age = rng.integers(1, 61, n).astype(float)     # account age in months
    prio = rng.integers(0, 3, n).astype(float)     # 0 low, 1 normal, 2 high
    sent = np.clip(rng.normal(0.0, 1.0, n), -3, 3) # -3 angry .. +3 happy
    z = (-3.1 + 0.07 * wait + 0.18 * msgs + 0.85 * reopen
         - 0.015 * age + 0.55 * prio - 0.75 * sent)
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    X = np.column_stack([wait, msgs, reopen, age, prio, sent])
    return X, y


def train_test_split(X, y, test_size=0.25, seed=7):
    """Shuffle once, then cut. Returns Xtr, Xte, ytr, yte."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    cut = int(round(len(y) * (1 - test_size)))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], X[te], y[tr], y[te]
