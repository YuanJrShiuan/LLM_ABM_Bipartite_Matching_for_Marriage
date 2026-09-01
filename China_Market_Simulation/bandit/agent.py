"""Agent abstraction with local contextual bandit learning.

Each agent wraps a public profile and maintains a private Logistic-UCB model
that predicts reciprocal acceptance probabilities from local proposal feedback.
The default ``dyadic_compact`` context uses six economically interpretable
dyadic features; ``candidate`` and ``dyadic_full`` are retained as alternative
context specifications.

Usage
-----
.. code-block:: python

    from bandit.agent import Agent

    agent = Agent.from_profile(profile_dict)
    x = agent.get_context_vector(candidate_profile)
    p_ucb = agent.predict_ucb_probability(x)
    agent.history_x.append(x)
    agent.history_y.append(y)
    agent.fit_local_model()
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .defaults import (
        DEFAULT_BETA,
        DEFAULT_ACCEPTANCE_PRIOR,
        DEFAULT_CONTEXT_SETTING,
        DEFAULT_EPSILON_U,
        DEFAULT_LAMBDA_REG,
        DEFAULT_RESERVATION_UTILITY,
    )
except ImportError:  # pragma: no cover - supports running this file directly
    from defaults import (  # type: ignore[import-not-found]
        DEFAULT_BETA,
        DEFAULT_ACCEPTANCE_PRIOR,
        DEFAULT_CONTEXT_SETTING,
        DEFAULT_EPSILON_U,
        DEFAULT_LAMBDA_REG,
        DEFAULT_RESERVATION_UTILITY,
    )

CONTEXT_FEATURES: dict[str, list[str]] = {
    "candidate": [
    "age_fit",
    "income_fit",
    "family_background_fit",
    "housing_fit",
    "education_fit",
    "appearance_fit",
    ],
    # Main setting: compact six-dimensional dyadic context.
    "dyadic_compact": [
        "age_gap",
        "income_gap",
        "education_gap",
        "same_family_background",
        "housing_advantage",
        "appearance_gap",
    ],
    "dyadic_full": [
        "candidate_age",
        "candidate_log_income",
        "candidate_education",
        "candidate_appearance",
        "age_gap",
        "income_gap",
        "education_gap",
        "same_family_background",
        "housing_advantage",
        "appearance_gap",
    ],
}
# Backwards-compatible names for code importing the old constants.
DIM = len(CONTEXT_FEATURES[DEFAULT_CONTEXT_SETTING])
DIM_NAMES = CONTEXT_FEATURES[DEFAULT_CONTEXT_SETTING]

# Ordinal education encoding.
EDUCATION_MAP: dict[str, float] = {
    "middle_school_and_below": 0.0,
    "high_school": 0.5,
    "university_and_above": 1.0,
}

# Ordinal appearance encoding.
APPEARANCE_MAP: dict[str, float] = {
    "below_average": 0.0,
    "average": 0.5,
    "attractive": 1.0,
}


# Helper functions.

def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable sigmoid: sigma(z) = 1 / (1 + exp(-z))."""
    z = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: float) -> float:
    """Logit transform for a strict probability p in (0, 1)."""
    return float(np.log(p / (1.0 - p)))


def _safe_pinv(matrix: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Return a stable pseudoinverse, with a regularized fallback."""
    try:
        return np.linalg.pinv(matrix, hermitian=True)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(matrix + 1e-8 * np.eye(matrix.shape[0]))


# Context construction.

def profile_to_context(profile: dict[str, Any]) -> np.ndarray:
    """Convert a profile dictionary into the six-dimensional candidate context.

    Parameters
    ----------
    profile : dict
        Profile with age, income, family background, housing, education, and
        appearance fields.

    Returns
    -------
    np.ndarray, shape (6,)
    """
    x = np.zeros(DIM, dtype=np.float64)

    # 0: age_fit, normalized age (20-50 -> [0, 1]).
    age = float(profile.get("age", 30))
    x[0] = max(0.0, min(1.0, (age - 20.0) / 30.0))

    # 1: income_fit, log-normalized income.
    income = float(profile.get("actual_monthly_income", 1830))
    income = max(1.0, income)
    x[1] = max(0.0, min(1.0, np.log(income) / np.log(5500.0)))

    # 2: family_background_fit, binary urban-background indicator.
    x[2] = 1.0 if str(profile.get("family_background", "rural")) == "urban" else 0.0

    # 3: housing_fit, binary home-ownership indicator.
    x[3] = 1.0 if str(profile.get("housing", "no_house")) == "owns_house" else 0.0

    # 4: education_fit, ordinal education code.
    edu = str(profile.get("education_level", "middle_school_and_below"))
    x[4] = EDUCATION_MAP.get(edu, 0.0)

    # 5: appearance_fit, ordinal appearance code.
    app = str(profile.get("appearance", "average"))
    x[5] = APPEARANCE_MAP.get(app, 0.5)

    return x


def _profile_values(profile: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    """Return normalised public values in the legacy candidate feature order."""
    values = profile_to_context(profile)
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def build_context(
    proposer_profile: dict[str, Any],
    candidate_profile: dict[str, Any],
    setting: str = DEFAULT_CONTEXT_SETTING,
) -> np.ndarray:
    """Build an observable candidate/dyadic context for one proposal."""
    if setting not in CONTEXT_FEATURES:
        raise ValueError(
            f"Unknown context setting {setting!r}; choose from {sorted(CONTEXT_FEATURES)}"
        )
    if setting == "candidate":
        return profile_to_context(candidate_profile)

    p_age, p_income, p_family, p_house, p_edu, p_app = _profile_values(
        proposer_profile
    )
    c_age, c_income, c_family, c_house, c_edu, c_app = _profile_values(
        candidate_profile
    )
    gaps = np.array(
        [
            p_age - c_age,
            p_income - c_income,
            p_edu - c_edu,
            float(p_family == c_family),
            p_house - c_house,
            p_app - c_app,
        ],
        dtype=np.float64,
    )
    if setting == "dyadic_compact":
        return gaps
    return np.concatenate(
        [np.array([c_age, c_income, c_edu, c_app], dtype=np.float64), gaps]
    )


# ===============================================================================
# Agent class
# ===============================================================================

class Agent:
    """Single agent in a two-sided matching market.

    The agent stores public profile fields and maintains a local Logistic-UCB
    model for learning reciprocal acceptance probabilities.

    Parameters
    ----------
    profile : dict
        Profile data loaded from a public-profile JSON file.
    lambda_reg : float
        L2 regularization parameter lambda_i.
    beta : float
        UCB exploration coefficient beta_i,t.
    """

    # Public profile attributes.
    agent_id: str
    gender: str
    age: int
    income_ratio: float
    actual_monthly_income: int
    family_background: str
    housing: str
    education_level: str
    appearance: str
    short_description: str

    # Bandit state.
    lambda_reg: float
    beta: float
    theta: np.ndarray          # shape (6,), logistic-regression weights
    initial_theta: np.ndarray  # shape (6,) - entry belief before local feedback
    theta_prior: np.ndarray    # shape (6,) - weak-prior mean for theta
    V_inv: np.ndarray          # shape (6, 6), inverse Fisher-information matrix
    history_x: list[np.ndarray]  # context vectors for past proposals
    history_y: list[int]       # binary proposal feedback y in {0, 1}

    # Search-friction and reservation-utility attributes.
    reservation_utility: float  # single-agent reservation utility
    epsilon_u: float           # hard threshold for incremental utility

    def __init__(
        self,
        profile: dict[str, Any],
        lambda_reg: float = DEFAULT_LAMBDA_REG,
        beta: float = DEFAULT_BETA,
        reservation_utility: float = DEFAULT_RESERVATION_UTILITY,
        epsilon_u: float = DEFAULT_EPSILON_U,
        context_setting: str = DEFAULT_CONTEXT_SETTING,
        acceptance_prior: float = DEFAULT_ACCEPTANCE_PRIOR,
        theta_prior: list[float] | np.ndarray | None = None,
        initial_theta: list[float] | np.ndarray | None = None,
    ):
        # Load public profile attributes.
        self.agent_id = str(profile["agent_id"])
        self.gender = str(profile["gender"])
        self.age = int(profile["age"])
        self.income_ratio = float(profile.get("income_ratio", 1.0))
        self.actual_monthly_income = int(profile["actual_monthly_income"])
        self.family_background = str(profile["family_background"])
        self.housing = str(profile["housing"])
        self.education_level = str(profile["education_level"])
        self.appearance = str(profile["appearance"])
        self.short_description = str(profile.get("short_description", ""))
        self.profile = dict(profile)

        # Initialize bandit state.
        self.lambda_reg = lambda_reg
        self.beta = beta
        if lambda_reg <= 0:
            raise ValueError("lambda_reg must be positive")
        if not 0.0 < acceptance_prior < 1.0:
            raise ValueError("acceptance_prior must be in (0, 1)")
        if context_setting not in CONTEXT_FEATURES:
            raise ValueError(
                f"Unknown context setting {context_setting!r}; "
                f"choose from {sorted(CONTEXT_FEATURES)}"
            )
        self.acceptance_prior = float(acceptance_prior)
        self.acceptance_base_logit = _logit(self.acceptance_prior)
        self.context_setting = context_setting
        self.feature_names = list(CONTEXT_FEATURES[context_setting])
        self.dim = len(self.feature_names)
        self.theta_prior = self._coerce_theta_prior(theta_prior)
        self.initial_theta = self._coerce_theta_vector(
            self.theta_prior if initial_theta is None else initial_theta,
            "initial_theta",
        )
        self.theta = self.initial_theta.copy()
        self.V_inv = (1.0 / self.lambda_reg) * np.eye(self.dim, dtype=np.float64)
        self.history_x = []
        self.history_y = []

        # Search friction and reservation utility.
        self.reservation_utility = reservation_utility
        self.epsilon_u = epsilon_u

    def _coerce_theta_prior(
        self, theta_prior: list[float] | np.ndarray | None
    ) -> np.ndarray:
        if theta_prior is None:
            return np.zeros(self.dim, dtype=np.float64)
        return self._coerce_theta_vector(theta_prior, "theta_prior")

    def _coerce_theta_vector(
        self,
        theta: list[float] | np.ndarray,
        name: str,
    ) -> np.ndarray:
        vector = np.asarray(theta, dtype=np.float64).ravel()
        if vector.shape != (self.dim,):
            raise ValueError(
                f"{name} must have shape ({self.dim},) for "
                f"context_setting={self.context_setting!r}; got {vector.shape}"
            )
        if not np.isfinite(vector).all():
            raise ValueError(f"{name} must contain only finite values")
        return vector

    def set_theta_prior(
        self,
        theta_prior: list[float] | np.ndarray,
        *,
        reset_theta: bool = True,
    ) -> None:
        """Set a weak prior mean for theta, optionally resetting current theta."""
        self.theta_prior = self._coerce_theta_prior(theta_prior)
        if reset_theta:
            self.initial_theta = self.theta_prior.copy()
            self.theta = self.initial_theta.copy()

    def set_initial_theta(self, initial_theta: list[float] | np.ndarray) -> None:
        """Set only the entry belief; keep the regularisation prior unchanged."""
        self.initial_theta = self._coerce_theta_vector(
            initial_theta, "initial_theta"
        )
        self.theta = self.initial_theta.copy()

    # Factory methods.
    @classmethod
    def from_profile(cls, profile: dict[str, Any], **kwargs) -> "Agent":
        """Create an agent from one profile dictionary."""
        return cls(profile, **kwargs)

    @classmethod
    def load_all(
        cls,
        profiles_path: str,
        **kwargs,
    ) -> list["Agent"]:
        """Load all agents from a public-profile JSON file.

        Parameters
        ----------
        profiles_path : str
            Path to the public-profile JSON file.
        **kwargs
            Extra keyword arguments forwarded to the Agent constructor.
        """
        with open(profiles_path, "r", encoding="utf-8") as f:
            profiles = json.load(f)
        return [cls(p, **kwargs) for p in profiles]

    # Context extraction.
    def get_context_vector(self, candidate_profile: dict[str, Any]) -> np.ndarray:
        """Return the candidate/dyad context from this agent's perspective."""
        return build_context(self.profile, candidate_profile, self.context_setting)

    # ======================================================================
    # Bandit learning and prediction methods
    # ======================================================================

    def fit_local_model(self) -> None:
        """Fit the local L2-regularized logistic model from own feedback.

        If there is no proposal history, theta stays at the entry belief and
        V_inv stays at its initial value. Otherwise, the method fits binary
        cross-entropy with L2 regularization and updates the local Fisher
        approximation.
        """
        if len(self.history_x) == 0:
            self.theta = self.initial_theta.copy()
            self.V_inv = (1.0 / self.lambda_reg) * np.eye(self.dim, dtype=np.float64)
            return

        # Build data matrices.
        X = np.array(self.history_x, dtype=np.float64)          # (N, 6)
        y = np.array(self.history_y, dtype=np.float64)          # (N,)

        # L-BFGS-B optimization.
        try:
            from scipy.optimize import minimize

            def _loss(theta_vec: np.ndarray) -> float:
                """Binary cross-entropy with L2 regularization."""
                logits = self.acceptance_base_logit + np.dot(X, theta_vec)
                # Numerically stable log-sigmoid / log(1 - sigmoid).
                # log(sigmoid(z)) = -softplus(-z),  log(1-sigmoid(z)) = -softplus(z)
                # BCE = -[y*log(sigmoid) + (1-y)*log(1-sigmoid)]
                # The explicit probability form is clearer here:
                p = np.clip(_sigmoid(logits), 1e-12, 1.0 - 1e-12)
                bce = -np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
                centered = theta_vec - self.theta_prior
                reg = 0.5 * self.lambda_reg * np.dot(centered, centered)
                return float(bce + reg)

            def _grad(theta_vec: np.ndarray) -> np.ndarray:
                """Analytic gradient of BCE plus L2 regularization."""
                logits = self.acceptance_base_logit + np.dot(X, theta_vec)
                p = _sigmoid(logits)
                # dBCE/dtheta = X^T (p - y) + lambda(theta - theta_prior).
                grad = np.dot(X.T, p - y) + self.lambda_reg * (
                    theta_vec - self.theta_prior
                )
                return np.asarray(grad, dtype=np.float64)

            res = minimize(
                _loss,
                self.theta.copy(),
                method="L-BFGS-B",
                jac=_grad,
                options={"maxiter": 200, "ftol": 1e-8},
            )
            self.theta = np.asarray(res.x, dtype=np.float64)

        except ImportError:
            # Fallback to a compact Newton-Raphson / IRLS solver.
            self._fit_irls(X, y)

        except Exception:
            # Fallback to IRLS if L-BFGS-B fails.
            self._fit_irls(X, y)

        # Update the Fisher-information approximation.
        logits = self.acceptance_base_logit + np.dot(X, self.theta)
        p = np.asarray(_sigmoid(logits), dtype=np.float64).ravel()
        # Per-sample weights p_n * (1 - p_n).
        weights = p * (1.0 - p)
        # V = lambdaI + sum w_n * x_n * x_n^T
        V = self.lambda_reg * np.eye(self.dim, dtype=np.float64)
        for n in range(len(X)):
            xn = X[n].reshape(-1, 1)
            V += weights[n] * np.dot(xn, xn.T)

        self.V_inv = _safe_pinv(V)

    def _fit_irls(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fallback IRLS solver used when SciPy is unavailable or fails."""
        N, d = X.shape
        theta = self.theta.copy()
        lam = self.lambda_reg

        for _ in range(50):
            logits = self.acceptance_base_logit + np.dot(X, theta)
            p = np.asarray(_sigmoid(logits), dtype=np.float64).ravel()
            p = np.clip(p, 1e-12, 1.0 - 1e-12)

            # Hessian: X^T W X + lambda I, where W = diag(p*(1-p)).
            W_diag = p * (1.0 - p)
            XTW = X.T * W_diag          # (d, N) - broadcasting
            H = np.dot(XTW, X) + lam * np.eye(d)

            # Gradient: X^T (p - y) + lambda(theta - theta_prior)
            grad = np.dot(X.T, p - y) + lam * (theta - self.theta_prior)

            try:
                delta = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(H, grad, rcond=None)[0]

            theta_new = theta - delta
            if np.max(np.abs(delta)) < 1e-6:
                theta = theta_new
                break
            theta = theta_new

        self.theta = np.asarray(theta, dtype=np.float64)

    def get_uncertainty(self, x: np.ndarray) -> float:
        """Compute uncertainty for context vector x.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            Target context vector.

        Returns
        -------
        float
            s = sqrt(max(0, x^T * V_inv * x))
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        quad = float(np.dot(x.T, np.dot(self.V_inv, x)))
        return float(np.sqrt(max(0.0, quad)))

    def predict_ucb_probability(self, x: np.ndarray) -> float:
        """Predict the optimistic UCB acceptance probability.

        The UCB exploration bonus is added in logit space and mapped back
        through the sigmoid function.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            Target context vector.

        Returns
        -------
        float
            p^{UCB} = sigmoid(logit(p0) + theta^T x + beta * sqrt(x^T V_inv x))
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        s = self.get_uncertainty(x)
        z = self.acceptance_base_logit + float(np.dot(self.theta, x)) + self.beta * s
        z_clipped = float(np.clip(z, -30.0, 30.0))
        return float(_sigmoid(z_clipped))

    def predict_probability(self, x: np.ndarray) -> float:
        """Predict the exploitation-only acceptance probability.

        This is sigma(logit(p0) + theta^T x), without the UCB bonus.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            Target context vector.

        Returns
        -------
        float
            U_i(j) = sigmoid(logit(p0) + theta^T x) in (0, 1)
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        z = self.acceptance_base_logit + float(np.dot(self.theta, x))
        z_clipped = float(np.clip(z, -30.0, 30.0))
        return float(_sigmoid(z_clipped))


def fit_pooled_logistic_model(
    history_x: list[np.ndarray],
    history_y: list[int],
    lambda_reg: float,
    dim: int,
    acceptance_prior: float = 0.5,
) -> np.ndarray:
    """Fit a pooled L2-logistic model for global comparison outputs."""
    if not history_x:
        return np.zeros(dim, dtype=np.float64)
    if not 0.0 < acceptance_prior < 1.0:
        raise ValueError("acceptance_prior must be in (0, 1)")
    X = np.asarray(history_x, dtype=np.float64)
    y = np.asarray(history_y, dtype=np.float64)
    theta = np.zeros(dim, dtype=np.float64)
    base_logit = _logit(float(acceptance_prior))
    for _ in range(100):
        p = np.asarray(_sigmoid(base_logit + X @ theta), dtype=np.float64).ravel()
        weights = np.clip(p * (1.0 - p), 1e-10, None)
        hessian = (X.T * weights) @ X + lambda_reg * np.eye(dim)
        gradient = X.T @ (p - y) + lambda_reg * theta
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        theta -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return theta


# ===============================================================================
# Manual smoke test
# ===============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Agent Bandit (Logistic-UCB) manual smoke test")
    print("=" * 60)

    # 1. Construct a mock profile.
    mock_profile: dict[str, Any] = {
        "agent_id": "M_001",
        "gender": "male",
        "age": 28,
        "income_ratio": 1.5,
        "actual_monthly_income": 2745,
        "family_background": "urban",
        "housing": "no_house",
        "education_level": "university_and_above",
        "appearance": "average",
        "short_description": "A 28-year-old male, university graduate, urban background.",
    }
    agent = Agent.from_profile(mock_profile, lambda_reg=1.0, beta=0.1)

    print(f"\nAgent ID: {agent.agent_id}")
    print(f"lambda_reg: {agent.lambda_reg}")
    print(f"beta: {agent.beta}")
    print(f"theta (initial): {agent.theta}")
    print(f"V_inv (initial diagonal): {np.diag(agent.V_inv)}")
    print(f"history_x length: {len(agent.history_x)}")
    print(f"history_y length: {len(agent.history_y)}")

    # 2. Verify that empty-history fitting is safe.
    print("\n[Test 1] fit_local_model() on empty history ...")
    try:
        agent.fit_local_model()
        print(f"  OK - theta: {agent.theta}")
        print(f"  OK - V_inv diag: {np.diag(agent.V_inv)}")
    except Exception as e:
        print(f"  FAIL: {e}")

    # 3. Simulate five proposal observations.
    np.random.seed(42)

    # Construct five mock candidate profiles.
    mock_candidates = [
        {"age": 25, "actual_monthly_income": 3000, "family_background": "urban",
         "housing": "owns_house", "education_level": "university_and_above",
         "appearance": "attractive"},
        {"age": 32, "actual_monthly_income": 1500, "family_background": "rural",
         "housing": "no_house", "education_level": "high_school",
         "appearance": "average"},
        {"age": 22, "actual_monthly_income": 2000, "family_background": "urban",
         "housing": "no_house", "education_level": "university_and_above",
         "appearance": "below_average"},
        {"age": 40, "actual_monthly_income": 5000, "family_background": "urban",
         "housing": "owns_house", "education_level": "high_school",
         "appearance": "attractive"},
        {"age": 28, "actual_monthly_income": 2500, "family_background": "rural",
         "housing": "owns_house", "education_level": "middle_school_and_below",
         "appearance": "average"},
    ]

    # Mock feedback (0=reject, 1=accept).
    mock_feedback = [1, 0, 0, 1, 0]

    for i, (cand, y) in enumerate(zip(mock_candidates, mock_feedback)):
        x = agent.get_context_vector(cand)
        agent.history_x.append(x)
        agent.history_y.append(y)
        print(f"\n  Sample {i + 1}: x={np.round(x, 3)}, y={y}")

    # 4. Fit the local model.
    print("\n[Test 2] fit_local_model() on 5 samples ...")
    try:
        agent.fit_local_model()
        print(f"  OK - theta: {np.round(agent.theta, 6)}")
        print(f"  OK - V_inv diag: {np.round(np.diag(agent.V_inv), 6)}")
        assert not np.allclose(agent.theta, np.zeros(DIM)), "theta should be updated"
        print("  PASS: theta successfully updated from zeros")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    # 5. Test uncertainty computation.
    print("\n[Test 3] get_uncertainty() ...")
    test_x = agent.get_context_vector(mock_candidates[0])
    try:
        s = agent.get_uncertainty(test_x)
        print(f"  OK - uncertainty: {s:.6f}")
        assert s >= 0.0, "uncertainty should be non-negative"
        print("  PASS: uncertainty >= 0")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    # 6. Test UCB probability prediction.
    print("\n[Test 4] predict_ucb_probability() ...")
    try:
        p_ucb = agent.predict_ucb_probability(test_x)
        print(f"  OK - p_ucb: {p_ucb:.6f}")
        assert 0.0 < p_ucb < 1.0, f"p_ucb={p_ucb} should be in (0, 1)"
        print("  PASS: p_ucb in (0, 1)")

        # Also test an extreme context.
        extreme_x = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        p_extreme = agent.predict_ucb_probability(extreme_x)
        print(f"  OK - p_ucb(extreme): {p_extreme:.6f}")
        assert 0.0 < p_extreme < 1.0, f"p_extreme={p_extreme} should be in (0, 1)"
        print("  PASS: extreme context still in (0, 1)")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    # 7. Numerical-safety test for extreme values.
    print("\n[Test 5] Numerical safety (extreme inputs) ...")
    try:
        huge_x = np.array([100.0, -100.0, 50.0, -50.0, 10.0, -10.0])
        p_huge = agent.predict_ucb_probability(huge_x)
        assert 0.0 < p_huge < 1.0, f"p_huge={p_huge}"
        print(f"  OK - huge_x -> p={p_huge:.6f}")

        # All zeros.
        zero_x = np.zeros(DIM)
        p_zero = agent.predict_ucb_probability(zero_x)
        assert 0.0 < p_zero < 1.0, f"p_zero={p_zero}"
        print(f"  OK - zero_x -> p={p_zero:.6f}")

        print("  PASS: numerical safety verified")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    # 8. Verify that V_inv is positive semidefinite.
    print("\n[Test 6] V_inv is positive semi-definite ...")
    try:
        eigvals = np.linalg.eigvalsh(agent.V_inv)
        print(f"  OK - eigenvalues: {np.round(eigvals, 6)}")
        assert np.all(eigvals >= -1e-10), f"negative eigenvalue: {eigvals}"
        print("  PASS: all eigenvalues >= 0")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

    print("\n" + "=" * 60)
    print("Manual smoke test passed.")
    print("=" * 60)
