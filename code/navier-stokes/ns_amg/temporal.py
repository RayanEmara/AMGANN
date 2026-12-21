"""Learn to mix temporal initial guesses from previously converged CG solutions."""
from collections import defaultdict, deque

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


# Newest solution first. Early steps use the highest available lower order.
POLYNOMIAL = ((1,), (2, -1), (3, -3, 1), (4, -6, 4, -1))


def polynomial_weights(count, degree):
    weights = np.zeros(count)
    stencil = POLYNOMIAL[min(degree, count - 1)]
    weights[:len(stencil)] = stencil
    return weights


def candidates(past_rhs, rhs, component):
    """Three polynomial guesses plus least-squares projection of the current RHS."""
    count = past_rhs.shape[1]
    polynomials = [polynomial_weights(count, d) for d in (1, 2, 3)]
    # Start from linear extrapolation and only fit well-resolved directions.
    linear = polynomials[0]
    correction = np.linalg.lstsq(past_rhs, rhs - past_rhs @ linear, rcond=1e-9)[0]
    # Prevent nearly dependent previous solutions amplifying their residual errors.
    correction *= min(1., 8. / max(np.linalg.norm(correction), 1e-30))
    weights = np.stack([*polynomials, linear + correction])
    residuals = np.linalg.norm(rhs[:, None] - past_rhs @ weights.T, axis=0)
    rel = residuals / max(np.linalg.norm(rhs), 1e-30)
    features = np.r_[np.log10(np.clip(rel, 1e-13, 1e4)),
                     np.linalg.norm(correction), count, float(component == "p")]
    return weights, features


class TemporalModel:
    def __init__(self, mean, scale, w1, b1, w2, b2):
        self.mean, self.scale = mean, scale
        self.w1, self.b1, self.w2, self.b2 = w1, b1, w2, b2

    def blend(self, features):
        normalized = (features - self.mean) / self.scale
        return softmax(np.tanh(normalized @ self.w1 + self.b1) @ self.w2 + self.b2)

    @classmethod
    def fit(cls, examples, width=12):
        # Each row is a converged training solution. Its Gram matrix contains
        # the inner products of the four sampled candidate prediction errors.
        features = np.stack([x for x, gram in examples])
        grams = np.stack([gram for x, gram in examples])
        mean, scale = features.mean(axis=0), features.std(axis=0).clip(1e-5)
        x = (features - mean) / scale
        rng = np.random.default_rng(1894)
        initial = [rng.normal(0., 0.2, (x.shape[1], width)), np.zeros(width),
                   rng.normal(0., 0.2, (width, 4)), np.zeros(4)]
        bounds = np.cumsum([arr.size for arr in initial[:-1]])

        def unpack(params):
            return [v.reshape(arr.shape) for v, arr in zip(np.split(params, bounds), initial)]

        def loss(params):
            w1, b1, w2, b2 = unpack(params)
            hidden = np.tanh(x @ w1 + b1)
            gates = softmax(hidden @ w2 + b2, axis=1)
            product = np.einsum("nij,nj->ni", grams, gates)
            errors = (gates * product).sum(axis=1).clip(0)
            # Log loss puts the various RHS scales and startup transients on
            # comparable footing. The floor reflects finite CG accuracy.
            floor = 1e-5
            score = np.log(errors + floor).mean()
            dgate = 2 * product / ((errors + floor) * len(x))[:, None]
            dlogits = gates * (dgate - (dgate * gates).sum(axis=1, keepdims=True))
            dhidden = (dlogits @ w2.T) * (1. - hidden**2)
            grad = [x.T @ dhidden, dhidden.sum(axis=0),
                    hidden.T @ dlogits, dlogits.sum(axis=0)]
            penalty = 1e-4
            return (score + penalty * (params @ params),
                    np.concatenate([g.ravel() for g in grad]) + 2 * penalty * params)

        params = np.concatenate([a.ravel() for a in initial])
        fit = minimize(loss, params, jac=True, method="L-BFGS-B",
                       options={"maxiter": 250, "ftol": 1e-8})
        if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
            raise RuntimeError("Temporal ANN fit produced non-finite values")
        return cls(mean, scale, *unpack(fit.x))

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**dict(data))


class TemporalGuess:
    """Per-trajectory policy with independent u, v and pinned-pressure histories."""
    def __init__(self, mode, model=None, samples=256):
        if mode not in ("collect", "quadratic", "cubic", "projected", "ann"):
            raise ValueError(f"Unknown temporal guess {mode}")
        if mode == "ann" and model is None:
            raise ValueError("ANN policy requires a trained model")
        self.mode, self.model, self.samples = mode, model, samples
        self.solutions = defaultdict(lambda: deque(maxlen=4))
        self.selected_rhs = defaultdict(lambda: deque(maxlen=4))
        self.indices = {}
        self.targets = {}
        self.examples = []

    def rows(self, component, size):
        if component not in self.indices:
            # A deterministic sketch shared by the ANN and the projection control.
            rng = np.random.default_rng(329)
            self.indices[component] = np.sort(rng.choice(size, min(size, self.samples), replace=False))
        return self.indices[component]

    def predict(self, component, rhs):
        history = self.solutions[component]
        if not history:
            return None
        count = len(history)
        if self.mode in ("quadratic", "cubic"):
            weights = polynomial_weights(count, 2 if self.mode == "quadratic" else 3)
        else:
            rows = self.rows(component, rhs.size)
            matrix = np.column_stack(self.selected_rhs[component])
            guesses, features = candidates(matrix, rhs[rows], component)
            if self.mode == "collect":
                self.targets[component] = (features, guesses @ np.stack([h[rows] for h in history]))
                weights = guesses[0]
            elif self.mode == "projected":
                weights = guesses[-1]
            else:
                weights = self.model.blend(features) @ guesses
        if count == 1 and weights[0] == 1:
            return history[0]
        result = weights[0] * history[0]
        for weight, solution in zip(weights[1:], list(history)[1:]):
            if weight:
                result += weight * solution
        return result

    def observe(self, component, rhs, solution):
        if self.mode not in ("quadratic", "cubic"):
            rows = self.rows(component, rhs.size)
            self.selected_rhs[component].appendleft(rhs[rows])
            if component in self.targets:
                features, predictions = self.targets.pop(component)
                target = solution[rows]
                errors = predictions - target
                scale = max(np.linalg.norm(errors[0]), 1e-8 * np.linalg.norm(target), 1e-30)
                normalized = errors / scale
                self.examples.append((features, normalized @ normalized.T))
        self.solutions[component].appendleft(solution)
