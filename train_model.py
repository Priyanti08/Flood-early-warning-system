"""Train a fresh local pipeline. Never deserialize the historical model."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from reanalyse import FEATURES, make_model

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset.csv"
SHA = "7c2255ffe01a8b90cefdc3840d9ae87ec766cbdf4a71b38484914532ea72a8cd"
BUNDLE = ROOT / "build" / "pipeline.joblib"


def train_model():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise ValueError("dataset.csv differs from the study file. Restore it before training.")
    df = pd.read_csv(DATA)
    x, y = df[FEATURES], df.label
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Non-finite predictors")
    train, test = train_test_split(df.index, stratify=y, test_size=.2, random_state=42)
    model = make_model().fit(x.loc[train], y.loc[train])
    pred = model.predict(x.loc[test])
    print(f"Synthetic holdout n={len(test)}: accuracy={accuracy_score(y.loc[test],pred):.4f}, "
          f"macro-F1={f1_score(y.loc[test],pred,average='macro'):.4f}")
    BUNDLE.parent.mkdir(exist_ok=True)
    joblib.dump(model, BUNDLE)
    return model


if __name__ == "__main__":
    train_model()
