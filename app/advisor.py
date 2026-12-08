"""Phase 2: the learned 'second opinion' for memory decisions.

EnsembleAdvisor  = XGBoost + Random Forest + Logistic Regression (structured features)  +  TF-IDF Logistic (text)
Advisor          = loads the saved model, builds features from a (memories, claim) pair, returns probabilities.

SAFETY PRINCIPLE (used by the pipeline's `hybrid` mode): the model may VETO an automatic change by sending it to
human review.  It can never turn a rule-engine "ask a human" / "reject" into an automatic change.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES, featurize, to_vector

log = logging.getLogger("memorymesh.advisor")
CLASSES = ["REPLACE", "MODIFY", "COEXIST", "REJECT", "FLAG_FOR_REVIEW", "ADD_NEW", "LINK_SUPPORT"]
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def pair_text(old: list[str], claim: str, meta: str = "") -> str:
    return " ".join(old) + " [SEP] " + claim + " " + meta


class EnsembleAdvisor:
    """Average of four calibrated-by-averaging members.  Robust to classes missing from the training data."""

    def __init__(self, seed: int = 0):
        self.seed, self.present = seed, []
        self.members: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray, texts: list[str]):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.utils.class_weight import compute_sample_weight
        from xgboost import XGBClassifier

        self.present = sorted(set(y.tolist()))
        yr = np.array([self.present.index(c) for c in y])
        w = compute_sample_weight("balanced", yr)
        self.members["xgboost"] = XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8,
            objective="multi:softprob", eval_metric="mlogloss", random_state=self.seed, n_jobs=1, verbosity=0
        ).fit(X, yr, sample_weight=w)
        self.members["random_forest"] = RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, random_state=self.seed, n_jobs=1).fit(X, yr, sample_weight=w)
        sc = StandardScaler().fit(X)
        self.members["logistic"] = (sc, LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")
                                    .fit(sc.transform(X), yr))
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.members["tfidf"] = (vec, LogisticRegression(C=3.0, max_iter=3000, class_weight="balanced")
                                 .fit(vec.fit_transform(texts), yr))
        return self

    def member_probas(self, X: np.ndarray, texts: list[str]) -> dict[str, np.ndarray]:
        m = self.members
        raw = {"xgboost": m["xgboost"].predict_proba(X), "random_forest": m["random_forest"].predict_proba(X),
               "logistic": m["logistic"][1].predict_proba(m["logistic"][0].transform(X)),
               "tfidf": m["tfidf"][1].predict_proba(m["tfidf"][0].transform(texts))}
        out = {}
        for k, p in raw.items():
            full = np.zeros((p.shape[0], len(CLASSES)))
            full[:, self.present] = p
            out[k] = full
        return out

    def predict_proba(self, X: np.ndarray, texts: list[str]) -> np.ndarray:
        return np.mean(list(self.member_probas(X, texts).values()), axis=0)


@dataclass
class Advice:
    label: str
    confidence: float
    probabilities: dict[str, float]
    backend_match: bool = True
    note: str = ""


class Advisor:
    def __init__(self, bundle: dict, card: dict, embedder, nli):
        self.model: EnsembleAdvisor = bundle["model"]
        self.card, self.embedder, self.nli = card, embedder, nli
        trained = card.get("backends_used_for_features", {})
        self.backend_match = (trained.get("embeddings") == embedder.name and trained.get("nli") == nli.name)
        if not self.backend_match:
            log.warning("Advisor was trained with %s but active back-ends are %s / %s. Retrain: python -m ml.train",
                        trained, embedder.name, nli.name)

    @classmethod
    def load(cls, embedder, nli, model_dir: Path | str = MODEL_DIR) -> "Advisor | None":
        import joblib
        model_dir = Path(model_dir)
        try:
            bundle = joblib.load(model_dir / "decision_model.joblib")
            card = json.loads((model_dir / "model_card.json").read_text())
        except FileNotFoundError:
            return None
        if bundle.get("features") != FEATURE_NAMES:
            log.warning("Saved model uses a different feature set; retrain with `python -m ml.train`.")
            return None
        return cls(bundle, card, embedder, nli)

    def advise(self, old: list[str], claim: str, meta: str = "") -> Advice:
        x = to_vector(featurize(old, claim, meta, self.embedder, self.nli))[None, :]
        p = self.model.predict_proba(x, [pair_text(old, claim, meta)])[0]
        i = int(p.argmax())
        return Advice(CLASSES[i], float(p[i]), {c: round(float(v), 4) for c, v in zip(CLASSES, p)},
                      self.backend_match,
                      "" if self.backend_match else "trained with different embedding/NLI back-ends; retrain")


# ---- turn pipeline objects into the text the model was trained on --------------------------------
SOURCE_PHRASE = {"verified_admin": "Verified admin", "internal_database": "The internal database",
                 "known_user": "Known teammate", "unknown_user": "Unknown person",
                 "outdated_document": "Outdated document offered as if it describes today"}


def card_as_text(card) -> str:
    src = SOURCE_PHRASE[card.source.source_type.value]
    since = f" True from {card.valid_from} until {card.valid_to or 'now'}." if card.valid_from else ""
    return f"{card.sentence()} {src} said so.{since}"


def claim_meta(source, valid_from, evidence=None) -> str:
    who = SOURCE_PHRASE[source.source_type.value] + (f", {evidence}" if evidence else "")
    return f"{who} | Became true on {valid_from}." if valid_from else who
