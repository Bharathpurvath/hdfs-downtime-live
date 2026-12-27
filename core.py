"""Everything the demo needs that is not UI: log parsing, featurisation, model loading,
scoring and evaluation.

The parser and the feature layout are copied from the project's own pipeline
(src/parse_chunks.py in the source repo) so that a pasted trace becomes exactly the same
31-number row the model was trained on.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parent / "artifacts"

# Same normaliser as the training pipeline: block ids, IPs, hex, paths and numbers become
# placeholders, so thousands of distinct lines collapse into a few dozen message types.
COMBINED = re.compile(r"blk_-?\d+|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?|0x[0-9a-fA-F]+|/[^\s,;)]*|\d+")

EARLY = 20


def _repl(m: re.Match) -> str:
    s = m.group(0)
    if s.startswith("blk"):
        return "<BLOCK>"
    if s.startswith("0x"):
        return "<HEX>"
    if s.startswith("/"):
        return "<PATH>"
    if s.count(".") == 3:
        return "<IP>"
    return "<NUM>"


def template_of(line: str) -> str:
    """One raw log line -> its message template."""
    head, sep, msg = line.partition(":")
    if not sep:
        return "unknown | " + line.strip()
    parts = head.split()
    component = parts[4] if len(parts) >= 5 else head.strip()
    msg = COMBINED.sub(_repl, msg)
    return component + " | " + " ".join(msg.split())


def lines_of(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def load_templates() -> pd.DataFrame:
    return pd.read_csv(ART / "templates.csv")


def featurise(lines: list[str], templates: list[str]) -> tuple[np.ndarray, dict[str, int], int]:
    """Counts over the 31 kept templates, plus the per-template counts and how many
    distinct templates fell outside the kept set."""
    index = {t: i for i, t in enumerate(templates)}
    vec = np.zeros(len(templates), dtype=np.float32)
    seen: dict[str, int] = {}
    unknown = 0
    for ln in lines:
        t = template_of(ln)
        i = index.get(t)
        if i is None:
            unknown += 1
            continue
        vec[i] += 1
        seen[t] = seen.get(t, 0) + 1
    return vec, seen, unknown


def load_eval(variant: str) -> dict:
    return json.loads((ART / f"eval_{variant}.json").read_text())


def load_published(variant: str) -> dict:
    return json.loads((ART / f"repo_metrics_{variant}.json").read_text())


class Predictor:
    """The shipped gradient-boosting model, with the logistic-regression model as a
    plain-numbers fallback in case the pickled estimator cannot be unpickled on the host."""

    def __init__(self, variant: str) -> None:
        self.variant = variant
        self.templates = load_templates()
        self.template_list = self.templates.template.tolist()
        self.eval = load_eval(variant)
        self.threshold = self.eval["models"]["gradient_boosting"]["at_dev_best_f1"]["threshold"]
        self.kind = "gradient boosting"
        try:
            import joblib

            self.model = joblib.load(ART / f"model_{variant}.joblib")
            self._predict = lambda X: self.model.predict_proba(X)[:, 1]
        except Exception:  # pragma: no cover - only on an incompatible host
            lr = json.loads((ART / f"lr_{variant}.json").read_text())
            coef = np.asarray(lr["coef"], dtype=np.float64)
            self.threshold = lr["threshold"]
            self.kind = "logistic regression (fallback)"

            def _lr(X: np.ndarray) -> np.ndarray:
                z = X @ coef + lr["intercept"]
                return 1.0 / (1.0 + np.exp(-z))

            self._predict = _lr

    def score(self, rows: np.ndarray) -> np.ndarray:
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        return np.asarray(self._predict(np.asarray(rows, dtype=np.float32)), dtype=np.float64)

    def alert(self, p: float) -> bool:
        return p >= self.threshold

    def arrival_curve(self, lines: list[str]) -> pd.DataFrame:
        """Failure probability after 1, 2, ... up to 20 lines of the trace."""
        n = min(EARLY, len(lines))
        rows = [featurise(lines[:k], self.template_list)[0] for k in range(1, n + 1)]
        probs = self.score(np.vstack(rows)) if rows else np.array([])
        return pd.DataFrame({"lines seen": list(range(1, n + 1)), "failure probability": probs})


def load_test_matrix(variant: str):
    """The held-out test rows (57,507 traces) as a dense feature matrix plus labels."""
    from scipy.sparse import csr_matrix

    z = np.load(ART / f"test_features_{variant}.npz")
    X = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return np.asarray(X.todense(), dtype=np.float32), z["y"]


def metrics_at(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": int(len(y)), "failures": int(y.sum()),
        "alerts_per_1000_blocks": 1000 * (tp + fp) / len(y),
    }
