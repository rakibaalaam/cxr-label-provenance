"""
Label-free performance estimators under test.

Every estimator here answers: "given a trained model and an UNLABELED target set, what will its
accuracy be?" Target labels are used only to compute ground truth for scoring the estimators —
never by the estimators themselves. `assert_no_label_leakage` enforces that at runtime.

All estimators except EBPG-lung (see localization.py) are output-space: they read confidence or
inter-model agreement. H1 predicts their error grows with shortcut severity, because the shortcut
regime produces confidently wrong models.

References (all verified to exist):
    ATC                  Garg, Balakrishnan, Lipton, Neyshabur, Sedghi. ICLR 2022. arXiv:2201.04234
    Agreement-on-the-line Baek, Jiang, Raghunathan, Kolter. NeurIPS 2022. arXiv:2206.13089
    AutoEval             Deng & Zheng. CVPR 2021. arXiv:2007.02915
    DoC                  Guillory et al. arXiv:2107.03315
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, stats

_EPS = 1e-12


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def max_confidence(probs: np.ndarray) -> np.ndarray:
    return probs.max(axis=1)


def negative_entropy(probs: np.ndarray) -> np.ndarray:
    """Garg et al.'s NE score: sum_j p_j log p_j (higher = more confident)."""
    return np.sum(probs * np.log(probs + _EPS), axis=1)


def assert_no_label_leakage(fn_name: str, target_labels: np.ndarray | None) -> None:
    if target_labels is not None:
        raise AssertionError(
            f"{fn_name} received target labels. Label-free estimators must never see them; "
            "target labels are for scoring the estimator only."
        )


@dataclass
class ATC:
    """Average Thresholded Confidence (Garg et al., ICLR 2022).

    Fit a threshold t on SOURCE data so the fraction of source samples scoring below t equals the
    source error rate. Predict target accuracy as the fraction of target samples scoring at or
    above t.
    """

    score: str = "MC"  # "MC" (max confidence) or "NE" (negative entropy)
    threshold_: float | None = None

    def _score(self, probs: np.ndarray) -> np.ndarray:
        if self.score == "MC":
            return max_confidence(probs)
        if self.score == "NE":
            return negative_entropy(probs)
        raise ValueError(f"score must be 'MC' or 'NE', got {self.score!r}")

    def fit(self, source_probs: np.ndarray, source_labels: np.ndarray) -> "ATC":
        s = self._score(source_probs)
        source_err = float(np.mean(source_probs.argmax(1) != source_labels))
        # t is the source_err-quantile: P_source(s < t) == source_err
        self.threshold_ = float(np.quantile(s, np.clip(source_err, 0.0, 1.0)))
        return self

    def predict_accuracy(self, target_probs: np.ndarray, target_labels=None) -> float:
        assert_no_label_leakage("ATC.predict_accuracy", target_labels)
        if self.threshold_ is None:
            raise RuntimeError("ATC.fit must be called on source data first")
        return float(np.mean(self._score(target_probs) >= self.threshold_))


@dataclass
class DoC:
    """Difference of Confidences: acc_target ~= acc_source - (conf_source - conf_target)."""

    source_acc_: float | None = None
    source_conf_: float | None = None

    def fit(self, source_probs: np.ndarray, source_labels: np.ndarray) -> "DoC":
        self.source_acc_ = float(np.mean(source_probs.argmax(1) == source_labels))
        self.source_conf_ = float(np.mean(max_confidence(source_probs)))
        return self

    def predict_accuracy(self, target_probs: np.ndarray, target_labels=None) -> float:
        assert_no_label_leakage("DoC.predict_accuracy", target_labels)
        drop = self.source_conf_ - float(np.mean(max_confidence(target_probs)))
        return float(np.clip(self.source_acc_ - drop, 0.0, 1.0))


@dataclass
class AverageConfidence:
    """Naive baseline: predicted accuracy = mean max-softmax on target."""

    def fit(self, source_probs=None, source_labels=None) -> "AverageConfidence":
        return self

    def predict_accuracy(self, target_probs: np.ndarray, target_labels=None) -> float:
        assert_no_label_leakage("AverageConfidence.predict_accuracy", target_labels)
        return float(np.mean(max_confidence(target_probs)))


@dataclass
class PredictionEntropy:
    """Baseline: map mean normalized entropy to accuracy as 1 - H_norm."""

    def fit(self, source_probs=None, source_labels=None) -> "PredictionEntropy":
        return self

    def predict_accuracy(self, target_probs: np.ndarray, target_labels=None) -> float:
        assert_no_label_leakage("PredictionEntropy.predict_accuracy", target_labels)
        k = target_probs.shape[1]
        h = -np.sum(target_probs * np.log(target_probs + _EPS), axis=1) / np.log(k)
        return float(np.clip(1.0 - np.mean(h), 0.0, 1.0))


def _probit(p: np.ndarray | float) -> np.ndarray:
    return stats.norm.ppf(np.clip(p, 1e-6, 1 - 1e-6))


def agreement_on_the_line(
    source_preds: list[np.ndarray],
    target_preds: list[np.ndarray],
    source_labels: np.ndarray,
    target_labels=None,
) -> list[float]:
    """Agreement-on-the-line (Baek et al., NeurIPS 2022).

    When accuracy-on-the-line holds, the ID-vs-OOD *agreement* line between model pairs shares the
    slope and bias of the ID-vs-OOD *accuracy* line. So we fit the agreement line across model
    pairs in probit space, then push each model's ID accuracy through it to predict OOD accuracy.

    Requires >= 3 models. Returns one predicted target accuracy per model.
    """
    assert_no_label_leakage("agreement_on_the_line", target_labels)
    n = len(source_preds)
    if n < 3:
        raise ValueError(f"agreement-on-the-line needs >= 3 models, got {n}")

    id_agree, ood_agree = [], []
    for i in range(n):
        for j in range(i + 1, n):
            id_agree.append(np.mean(source_preds[i] == source_preds[j]))
            ood_agree.append(np.mean(target_preds[i] == target_preds[j]))

    slope, intercept = np.polyfit(_probit(np.array(id_agree)), _probit(np.array(ood_agree)), 1)
    id_acc = np.array([np.mean(p == source_labels) for p in source_preds])
    return [float(np.clip(stats.norm.cdf(slope * _probit(a) + intercept), 0.0, 1.0)) for a in id_acc]


def frechet_distance(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    """Fréchet distance between two Gaussian-approximated feature sets (AutoEval's FD)."""
    mu_a, mu_b = feat_a.mean(0), feat_b.mean(0)
    cov_a, cov_b = np.cov(feat_a, rowvar=False), np.cov(feat_b, rowvar=False)
    covmean, _ = linalg.sqrtm(cov_a @ cov_b, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a + cov_b - 2 * covmean))


@dataclass
class AutoEvalFD:
    """AutoEval (Deng & Zheng, CVPR 2021): regress accuracy on feature-distribution distance.

    The regression is fit on *meta-sets* — here, a held-out subset of ladder environments. Fitting
    and evaluating on the same environments would leak; `fit` therefore takes explicit meta-set
    environments and `analysis.py` enforces the split.
    """

    coef_: tuple[float, float] | None = None

    def fit(self, fds: np.ndarray, accs: np.ndarray) -> "AutoEvalFD":
        if len(fds) < 3:
            raise ValueError("AutoEval needs >= 3 meta-sets to fit its regression")
        slope, intercept = np.polyfit(np.asarray(fds), np.asarray(accs), 1)
        self.coef_ = (float(slope), float(intercept))
        return self

    def predict_accuracy(self, fd: float, target_labels=None) -> float:
        assert_no_label_leakage("AutoEvalFD.predict_accuracy", target_labels)
        if self.coef_ is None:
            raise RuntimeError("AutoEvalFD.fit must be called on meta-sets first")
        slope, intercept = self.coef_
        return float(np.clip(slope * fd + intercept, 0.0, 1.0))


ESTIMATOR_NAMES = (
    "ATC-MC",
    "ATC-NE",
    "DoC",
    "AvgConfidence",
    "PredictionEntropy",
    "AgreementOnTheLine",
    "AutoEval-FD",
)


def estimation_error(predicted_acc: float, true_acc: float) -> float:
    """Primary outcome: absolute estimation error (PREREGISTRATION.md section 4)."""
    return abs(float(predicted_acc) - float(true_acc))
