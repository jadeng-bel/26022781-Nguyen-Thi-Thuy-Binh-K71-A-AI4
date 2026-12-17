"""Core Machine Learning, Deep Learning, and Reinforcement Learning implementations.

All algorithms are implemented cleanly with the Python standard library so that
the interactive product and automated test suite run everywhere without requiring
compiled binary dependencies.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b))


def load_csv_rows(path: Path | str) -> List[Dict[str, str]]:
    """Load CSV rows as dictionaries."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def train_test_split_seeded(
    X: List[List[float]],
    y: List[Any],
    test_size: float = 0.25,
    seed: int = 0,
    stratify: bool = False,
) -> Tuple[List[List[float]], List[List[float]], List[Any], List[Any]]:
    """Deterministic train/test split with optional class stratification."""
    rng = random.Random(seed)
    n = len(X)
    if not stratify:
        indices = list(range(n))
        rng.shuffle(indices)
        n_test = max(1, int(round(n * test_size)))
        test_idx = set(indices[:n_test])
    else:
        by_label: Dict[Any, List[int]] = {}
        for idx, label in enumerate(y):
            by_label.setdefault(label, []).append(idx)
        test_idx = set()
        for idxs in by_label.values():
            shuffled = list(idxs)
            rng.shuffle(shuffled)
            k = max(1, int(round(len(shuffled) * test_size)))
            test_idx.update(shuffled[:k])

    X_tr, X_te, y_tr, y_te = [], [], [], []
    for i in range(n):
        if i in test_idx:
            X_te.append(X[i])
            y_te.append(y[i])
        else:
            X_tr.append(X[i])
            y_tr.append(y[i])
    return X_tr, X_te, y_tr, y_te


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root Mean Squared Error."""
    if not y_true:
        return 0.0
    mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)
    return math.sqrt(mse)


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Coefficient of determination R^2."""
    if not y_true:
        return 0.0
    mean_y = sum(y_true) / len(y_true)
    ss_tot = sum((y - mean_y) ** 2 for y in y_true)
    if ss_tot == 0:
        return 1.0
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    return 1.0 - ss_res / ss_tot


def accuracy_score(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Classification accuracy in [0, 1]."""
    if not y_true:
        return 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Solve A * x = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [list(row) + [rhs] for row, rhs in zip(A, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        if abs(mat[col][col]) < 1e-12:
            mat[col][col] = 1e-12
        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for r in range(n):
            if r != col and mat[r][col] != 0.0:
                factor = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


class LinearRegressionOLS:
    """Ordinary Least Squares linear regression."""

    def __init__(self) -> None:
        self.coef_: List[float] = []
        self.intercept_: float = 0.0

    def fit(self, X: List[List[float]], y: List[float]) -> "LinearRegressionOLS":
        n = len(X)
        d = len(X[0])
        # Build normal equations (X_aug^T X_aug) theta = X_aug^T y
        dim = d + 1
        xtx = [[0.0] * dim for _ in range(dim)]
        xty = [0.0] * dim
        for row, target in zip(X, y):
            aug = [1.0] + list(row)
            for i in range(dim):
                xty[i] += aug[i] * target
                for j in range(dim):
                    xtx[i][j] += aug[i] * aug[j]
        for i in range(1, dim):
            xtx[i][i] += 1e-9  # tiny ridge stabilizer
        theta = _solve_linear_system(xtx, xty)
        self.intercept_ = theta[0]
        self.coef_ = theta[1:]
        return self

    def predict(self, X: List[List[float]]) -> List[float]:
        return [self.intercept_ + dot(self.coef_, row) for row in X]


class LinearRegressionGD:
    """Batch Gradient Descent linear regression (matching 02_gradient_descent.py)."""

    def __init__(self, lr: float = 0.01, epochs: int = 2000) -> None:
        self.lr = lr
        self.epochs = epochs
        self.coef_: List[float] = []
        self.intercept_: float = 0.0
        self.loss_history: List[Tuple[int, float]] = []

    def fit(self, X: List[List[float]], y: List[float], log_every: int = 100) -> "LinearRegressionGD":
        n = len(X)
        d = len(X[0])
        w = [0.0] * d
        b = 0.0
        self.loss_history = []
        for epoch in range(self.epochs):
            preds = [b + dot(w, row) for row in X]
            errs = [p - target for p, target in zip(preds, y)]
            mse = sum(e * e for e in errs) / n
            if epoch % log_every == 0 or epoch == self.epochs - 1:
                self.loss_history.append((epoch, mse))
            grad_b = 2.0 * sum(errs) / n
            grad_w = [2.0 * sum(errs[i] * X[i][j] for i in range(n)) / n for j in range(d)]
            b -= self.lr * grad_b
            for j in range(d):
                w[j] -= self.lr * grad_w[j]
        self.coef_ = w
        self.intercept_ = b
        return self

    def predict(self, X: List[List[float]]) -> List[float]:
        return [self.intercept_ + dot(self.coef_, row) for row in X]


class LogisticRegressionGD:
    """Binary Logistic Regression trained with Gradient Descent."""

    def __init__(self, lr: float = 0.1, epochs: int = 1500, l2: float = 0.0) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.coef_: List[float] = []
        self.intercept_: float = 0.0
        self.loss_history: List[Tuple[int, float]] = []

    def fit(self, X: List[List[float]], y: List[int], log_every: int = 100) -> "LogisticRegressionGD":
        n = len(X)
        d = len(X[0])
        w = [0.0] * d
        b = 0.0
        self.loss_history = []
        for epoch in range(self.epochs):
            probs = [sigmoid(b + dot(w, row)) for row in X]
            eps = 1e-12
            bce = -sum(
                t * math.log(max(p, eps)) + (1 - t) * math.log(max(1.0 - p, eps))
                for t, p in zip(y, probs)
            ) / n
            if epoch % log_every == 0 or epoch == self.epochs - 1:
                self.loss_history.append((epoch, bce))
            errs = [p - t for p, t in zip(probs, y)]
            grad_b = sum(errs) / n
            grad_w = [
                sum(errs[i] * X[i][j] for i in range(n)) / n + self.l2 * w[j] / n
                for j in range(d)
            ]
            b -= self.lr * grad_b
            for j in range(d):
                w[j] -= self.lr * grad_w[j]
        self.coef_ = w
        self.intercept_ = b
        return self

    def predict_proba(self, X: List[List[float]]) -> List[float]:
        return [sigmoid(self.intercept_ + dot(self.coef_, row)) for row in X]

    def predict(self, X: List[List[float]], threshold: float = 0.5) -> List[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


class KNNClassifier:
    """Euclidean k-Nearest Neighbors classifier (matching 04_knn_scratch.py)."""

    def __init__(self, k: int = 5) -> None:
        self.k = max(1, k)
        self.X_tr: List[List[float]] = []
        self.y_tr: List[Any] = []

    def fit(self, X: List[List[float]], y: List[Any]) -> "KNNClassifier":
        self.X_tr = [list(row) for row in X]
        self.y_tr = list(y)
        return self

    def predict_with_neighbors(self, x: Sequence[float]) -> Tuple[Any, List[Tuple[float, Any, List[float]]]]:
        dists: List[Tuple[float, Any, List[float]]] = []
        for row, label in zip(self.X_tr, self.y_tr):
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(row, x)))
            dists.append((dist, label, row))
        dists.sort(key=lambda item: item[0])
        top_k = dists[: self.k]
        counts: Dict[Any, int] = {}
        for _, label, _ in top_k:
            counts[label] = counts.get(label, 0) + 1
        best_label = max(counts.items(), key=lambda item: item[1])[0]
        return best_label, top_k

    def predict(self, X: List[List[float]]) -> List[Any]:
        return [self.predict_with_neighbors(row)[0] for row in X]


class _TreeNode:
    def __init__(
        self,
        *,
        feature_idx: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["_TreeNode"] = None,
        right: Optional["_TreeNode"] = None,
        prediction: Optional[Any] = None,
        gini: float = 0.0,
        samples: int = 0,
    ) -> None:
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.prediction = prediction
        self.gini = gini
        self.samples = samples


class DecisionTreeClassifierScratch:
    """CART Decision Tree classifier using Gini impurity (matching 05_tree.py)."""

    def __init__(self, max_depth: int = 3, min_samples_split: int = 2) -> None:
        self.max_depth = max(1, max_depth)
        self.min_samples_split = min_samples_split
        self.root: Optional[_TreeNode] = None

    @staticmethod
    def _gini(labels: List[Any]) -> float:
        n = len(labels)
        if n == 0:
            return 0.0
        counts: Dict[Any, int] = {}
        for lbl in labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        return 1.0 - sum((c / n) ** 2 for c in counts.values())

    @staticmethod
    def _majority(labels: List[Any]) -> Any:
        counts: Dict[Any, int] = {}
        for lbl in labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]

    def _build(self, X: List[List[float]], y: List[Any], depth: int) -> _TreeNode:
        n = len(y)
        gini = self._gini(y)
        majority = self._majority(y)
        if depth >= self.max_depth or n < self.min_samples_split or gini == 0.0:
            return _TreeNode(prediction=majority, gini=gini, samples=n)

        best_gain = 0.0
        best_feat = None
        best_thresh = None
        best_split = None
        n_features = len(X[0])

        for feat in range(n_features):
            values = sorted({row[feat] for row in X})
            if len(values) < 2:
                continue
            thresholds = [(values[i] + values[i + 1]) / 2.0 for i in range(len(values) - 1)]
            for thresh in thresholds:
                left_X, left_y, right_X, right_y = [], [], [], []
                for row, lbl in zip(X, y):
                    if row[feat] <= thresh:
                        left_X.append(row)
                        left_y.append(lbl)
                    else:
                        right_X.append(row)
                        right_y.append(lbl)
                if not left_y or not right_y:
                    continue
                weighted = (len(left_y) / n) * self._gini(left_y) + (len(right_y) / n) * self._gini(right_y)
                gain = gini - weighted
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
                    best_split = (left_X, left_y, right_X, right_y)

        if best_split is None or best_gain <= 1e-9:
            return _TreeNode(prediction=majority, gini=gini, samples=n)

        left_X, left_y, right_X, right_y = best_split
        return _TreeNode(
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build(left_X, left_y, depth + 1),
            right=self._build(right_X, right_y, depth + 1),
            prediction=majority,
            gini=gini,
            samples=n,
        )

    def fit(self, X: List[List[float]], y: List[Any]) -> "DecisionTreeClassifierScratch":
        self.root = self._build(X, y, 0)
        return self

    def _predict_one(self, row: Sequence[float]) -> Any:
        node = self.root
        while node is not None and node.feature_idx is not None and node.threshold is not None:
            if row[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prediction if node is not None else None

    def predict(self, X: List[List[float]]) -> List[Any]:
        return [self._predict_one(row) for row in X]

    def export_rules(
        self,
        feature_names: Sequence[str],
        class_names: Optional[Dict[Any, str]] = None,
    ) -> str:
        """Render human-readable IF-THEN rules in Vietnamese."""
        lines: List[str] = []

        def walk(node: Optional[_TreeNode], indent: int) -> None:
            if node is None:
                return
            prefix = "|   " * indent
            if node.feature_idx is None:
                label = class_names.get(node.prediction, str(node.prediction)) if class_names else str(node.prediction)
                lines.append(f"{prefix}|--- Kết luận: {label} (mẫu={node.samples}, gini={node.gini:.3f})")
                return
            fname = feature_names[node.feature_idx]
            lines.append(f"{prefix}|--- NẾU {fname} <= {node.threshold:.2f}:")
            walk(node.left, indent + 1)
            lines.append(f"{prefix}|--- NẾU {fname} >  {node.threshold:.2f}:")
            walk(node.right, indent + 1)

        walk(self.root, 0)
        return "\n".join(lines)


class KMeansClusterer:
    """K-Means clustering (matching 06_kmeans_scratch.py)."""

    def __init__(self, k: int = 3, max_iter: int = 50, seed: int = 0) -> None:
        self.k = max(1, k)
        self.max_iter = max_iter
        self.seed = seed
        self.centroids_: List[List[float]] = []
        self.labels_: List[int] = []
        self.n_iter_: int = 0
        self.inertia_: float = 0.0

    def fit(self, X: List[List[float]]) -> "KMeansClusterer":
        rng = random.Random(self.seed)
        n = len(X)
        d = len(X[0])
        chosen = rng.sample(range(n), min(self.k, n))
        centroids = [list(X[idx]) for idx in chosen]
        labels = [0] * n
        it = 0

        for it in range(1, self.max_iter + 1):
            new_labels: List[int] = []
            for row in X:
                best_j = min(
                    range(len(centroids)),
                    key=lambda j: sum((row[c] - centroids[j][c]) ** 2 for c in range(d)),
                )
                new_labels.append(best_j)

            new_centroids: List[List[float]] = []
            for j in range(len(centroids)):
                members = [X[i] for i, lbl in enumerate(new_labels) if lbl == j]
                if not members:
                    new_centroids.append(list(centroids[j]))
                else:
                    new_centroids.append(
                        [sum(m[c] for m in members) / len(members) for c in range(d)]
                    )
            labels = new_labels
            if all(
                abs(new_centroids[j][c] - centroids[j][c]) < 1e-6
                for j in range(len(centroids))
                for c in range(d)
            ):
                centroids = new_centroids
                break
            centroids = new_centroids

        self.centroids_ = centroids
        self.labels_ = labels
        self.n_iter_ = it
        self.inertia_ = sum(
            sum((X[i][c] - centroids[labels[i]][c]) ** 2 for c in range(d))
            for i in range(n)
        )
        return self

    def predict(self, X: List[List[float]]) -> List[int]:
        d = len(self.centroids_[0])
        return [
            min(
                range(len(self.centroids_)),
                key=lambda j: sum((row[c] - self.centroids_[j][c]) ** 2 for c in range(d)),
            )
            for row in X
        ]


class QLearningGrid:
    """4x4 GridWorld Q-Learning agent (matching 07_qlearning.py)."""

    MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    ARROWS = ["^", "v", "<", ">"]

    def __init__(
        self,
        n: int = 4,
        goal: Tuple[int, int] = (3, 3),
        trap: Tuple[int, int] = (1, 2),
        alpha: float = 0.5,
        gamma: float = 0.9,
        eps: float = 0.2,
        seed: int = 0,
    ) -> None:
        self.n = n
        self.goal = goal
        self.trap = trap
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.seed = seed
        self.Q: List[List[List[float]]] = [[[0.0] * 4 for _ in range(n)] for _ in range(n)]

    def step(self, s: Tuple[int, int], a: int) -> Tuple[Tuple[int, int], float, bool]:
        dr, dc = self.MOVES[a]
        r, c = s[0] + dr, s[1] + dc
        if not (0 <= r < self.n and 0 <= c < self.n):
            r, c = s
        if (r, c) == self.goal:
            return (r, c), 10.0, True
        if (r, c) == self.trap:
            return (r, c), -10.0, True
        return (r, c), -1.0, False

    def train(self, episodes: int = 2000) -> "QLearningGrid":
        rng = random.Random(self.seed)
        self.Q = [[[0.0] * 4 for _ in range(self.n)] for _ in range(self.n)]
        for _ in range(episodes):
            s = (0, 0)
            done = False
            steps = 0
            while not done and steps < 100:
                if rng.random() < self.eps:
                    a = rng.randrange(4)
                else:
                    q_s = self.Q[s[0]][s[1]]
                    a = max(range(4), key=lambda idx: q_s[idx])
                s2, reward, done = self.step(s, a)
                max_next = 0.0 if done else max(self.Q[s2[0]][s2[1]])
                target = reward + self.gamma * max_next
                self.Q[s[0]][s[1]][a] += self.alpha * (target - self.Q[s[0]][s[1]][a])
                s = s2
                steps += 1
        return self

    def policy_grid(self) -> List[List[str]]:
        grid: List[List[str]] = []
        for r in range(self.n):
            row: List[str] = []
            for c in range(self.n):
                if (r, c) == self.goal:
                    row.append("G")
                elif (r, c) == self.trap:
                    row.append("X")
                else:
                    best_a = max(range(4), key=lambda idx: self.Q[r][c][idx])
                    row.append(self.ARROWS[best_a])
            grid.append(row)
        return grid

    def simulate_path(self, start: Tuple[int, int] = (0, 0), max_steps: int = 20) -> List[Tuple[int, int]]:
        path = [start]
        s = start
        visited = {start}
        for _ in range(max_steps):
            if s == self.goal or s == self.trap:
                break
            best_a = max(range(4), key=lambda idx: self.Q[s[0]][s[1]][idx])
            s2, _, done = self.step(s, best_a)
            path.append(s2)
            if done or s2 in visited:
                break
            visited.add(s2)
            s = s2
        return path


class PerceptronGate:
    """Single-layer Perceptron (matching 08_perceptron.py)."""

    def __init__(self, lr: float = 0.1, epochs: int = 50) -> None:
        self.lr = lr
        self.epochs = epochs
        self.w: List[float] = [0.0, 0.0]
        self.b: float = 0.0

    def fit(self, X: List[List[float]], y: List[int]) -> "PerceptronGate":
        self.w = [0.0] * len(X[0])
        self.b = 0.0
        for _ in range(self.epochs):
            for xi, t in zip(X, y):
                pred = 1 if dot(self.w, xi) + self.b > 0 else 0
                err = t - pred
                for j in range(len(self.w)):
                    self.w[j] += self.lr * err * xi[j]
                self.b += self.lr * err
        return self

    def predict(self, X: List[List[float]]) -> List[int]:
        return [1 if dot(self.w, xi) + self.b > 0 else 0 for xi in X]


class MLPScratch:
    """2-layer MLP with sigmoid activations & L2 regularization (matching 10_mlp_scratch.py & 14_regularization.py)."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 4,
        lr: float = 1.0,
        epochs: int = 5000,
        l2_alpha: float = 0.0,
        seed: int = 1,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.l2_alpha = l2_alpha
        self.seed = seed

        rng = random.Random(seed)
        self.W1 = [[rng.gauss(0.0, 1.0) for _ in range(hidden_dim)] for _ in range(input_dim)]
        self.b1 = [0.0] * hidden_dim
        self.W2 = [rng.gauss(0.0, 1.0) for _ in range(hidden_dim)]
        self.b2 = 0.0
        self.loss_history: List[Tuple[int, float]] = []

    def _forward_one(self, x: Sequence[float]) -> Tuple[List[float], float]:
        h = [
            sigmoid(sum(x[i] * self.W1[i][j] for i in range(self.input_dim)) + self.b1[j])
            for j in range(self.hidden_dim)
        ]
        p = sigmoid(sum(h[j] * self.W2[j] for j in range(self.hidden_dim)) + self.b2)
        return h, p

    def fit(self, X: List[List[float]], y: List[float], log_every: int = 500) -> "MLPScratch":
        n = len(X)
        self.loss_history = []
        for ep in range(self.epochs + 1):
            dW1 = [[0.0] * self.hidden_dim for _ in range(self.input_dim)]
            db1 = [0.0] * self.hidden_dim
            dW2 = [0.0] * self.hidden_dim
            db2 = 0.0
            total_loss = 0.0

            for xi, target in zip(X, y):
                h, p = self._forward_one(xi)
                total_loss += (p - target) ** 2
                dp = 2.0 * (p - target) / n * p * (1.0 - p)
                db2 += dp
                for j in range(self.hidden_dim):
                    dW2[j] += dp * h[j]
                    dh_j = dp * self.W2[j] * h[j] * (1.0 - h[j])
                    db1[j] += dh_j
                    for i in range(self.input_dim):
                        dW1[i][j] += dh_j * xi[i]

            mse = total_loss / n
            if ep % log_every == 0 or ep == self.epochs:
                self.loss_history.append((ep, mse))

            for j in range(self.hidden_dim):
                self.W2[j] -= self.lr * (dW2[j] + self.l2_alpha * self.W2[j] / n)
                self.b1[j] -= self.lr * db1[j]
                for i in range(self.input_dim):
                    self.W1[i][j] -= self.lr * (dW1[i][j] + self.l2_alpha * self.W1[i][j] / n)
            self.b2 -= self.lr * db2
        return self

    def predict_proba(self, X: List[List[float]]) -> List[float]:
        return [self._forward_one(xi)[1] for xi in X]

    def predict(self, X: List[List[float]], threshold: float = 0.5) -> List[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


def generate_moons(n_samples: int = 200, noise: float = 0.25, seed: int = 0) -> Tuple[List[List[float]], List[int]]:
    """Pure-Python equivalent of sklearn.datasets.make_moons."""
    rng = random.Random(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0
    X: List[List[float]] = []
    y: List[int] = []
    for i in range(n0):
        ang = math.pi * i / max(1, n0 - 1)
        X.append([math.cos(ang) + rng.gauss(0.0, noise), math.sin(ang) + rng.gauss(0.0, noise)])
        y.append(0)
    for i in range(n1):
        ang = math.pi * i / max(1, n1 - 1)
        X.append([1.0 - math.cos(ang) + rng.gauss(0.0, noise), 1.0 - math.sin(ang) - 0.5 + rng.gauss(0.0, noise)])
        y.append(1)
    return X, y


SOBEL_VERTICAL = [[1, 0, -1], [2, 0, -2], [1, 0, -1]]
SOBEL_HORIZONTAL = [[1, 2, 1], [0, 0, 0], [-1, -2, -1]]


def conv2d_valid(image: List[List[float]], kernel: List[List[float]]) -> List[List[float]]:
    """Valid 2D convolution matching 13_conv.py."""
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])
    out_h, out_w = h - kh + 1, w - kw + 1
    out: List[List[float]] = []
    for i in range(out_h):
        row: List[float] = []
        for j in range(out_w):
            val = sum(
                image[i + di][j + dj] * kernel[di][dj]
                for di in range(kh)
                for dj in range(kw)
            )
            row.append(val)
        out.append(row)
    return out


# Built-in 8x8 digit templates (0-9) for interactive Convolution & Digit Recognition demo
DIGIT_TEMPLATES: Dict[int, List[List[int]]] = {
    0: [
        [0, 0, 12, 15, 15, 12, 0, 0],
        [0, 12, 15, 2, 2, 15, 12, 0],
        [0, 14, 4, 0, 0, 4, 14, 0],
        [0, 15, 2, 0, 0, 2, 15, 0],
        [0, 15, 2, 0, 0, 2, 15, 0],
        [0, 14, 4, 0, 0, 4, 14, 0],
        [0, 12, 15, 2, 2, 15, 12, 0],
        [0, 0, 12, 15, 15, 12, 0, 0],
    ],
    1: [
        [0, 0, 0, 12, 15, 0, 0, 0],
        [0, 0, 10, 15, 15, 0, 0, 0],
        [0, 0, 0, 14, 15, 0, 0, 0],
        [0, 0, 0, 14, 15, 0, 0, 0],
        [0, 0, 0, 14, 15, 0, 0, 0],
        [0, 0, 0, 14, 15, 0, 0, 0],
        [0, 0, 0, 14, 15, 0, 0, 0],
        [0, 0, 12, 15, 15, 12, 0, 0],
    ],
    2: [
        [0, 10, 15, 15, 15, 10, 0, 0],
        [0, 14, 4, 0, 4, 15, 4, 0],
        [0, 0, 0, 0, 8, 15, 2, 0],
        [0, 0, 0, 8, 15, 4, 0, 0],
        [0, 0, 8, 15, 4, 0, 0, 0],
        [0, 8, 15, 4, 0, 0, 0, 0],
        [0, 15, 6, 0, 0, 0, 0, 0],
        [0, 15, 15, 15, 15, 15, 10, 0],
    ],
    3: [
        [0, 10, 15, 15, 15, 10, 0, 0],
        [0, 4, 0, 0, 4, 15, 4, 0],
        [0, 0, 0, 0, 6, 15, 0, 0],
        [0, 0, 8, 15, 15, 6, 0, 0],
        [0, 0, 0, 0, 8, 15, 2, 0],
        [0, 0, 0, 0, 2, 15, 4, 0],
        [0, 4, 0, 0, 4, 15, 4, 0],
        [0, 10, 15, 15, 15, 10, 0, 0],
    ],
    4: [
        [0, 0, 0, 0, 12, 15, 0, 0],
        [0, 0, 0, 10, 15, 15, 0, 0],
        [0, 0, 10, 14, 4, 15, 0, 0],
        [0, 10, 14, 0, 4, 15, 0, 0],
        [0, 15, 15, 15, 15, 15, 12, 0],
        [0, 0, 0, 0, 4, 15, 0, 0],
        [0, 0, 0, 0, 4, 15, 0, 0],
        [0, 0, 0, 0, 4, 15, 0, 0],
    ],
    5: [
        [0, 14, 15, 15, 15, 14, 0, 0],
        [0, 15, 4, 0, 0, 0, 0, 0],
        [0, 15, 4, 0, 0, 0, 0, 0],
        [0, 15, 15, 15, 14, 4, 0, 0],
        [0, 0, 0, 0, 6, 15, 2, 0],
        [0, 0, 0, 0, 2, 15, 4, 0],
        [0, 4, 0, 0, 4, 15, 2, 0],
        [0, 10, 15, 15, 14, 8, 0, 0],
    ],
    6: [
        [0, 0, 10, 15, 15, 10, 0, 0],
        [0, 10, 15, 2, 0, 0, 0, 0],
        [0, 15, 4, 0, 0, 0, 0, 0],
        [0, 15, 14, 15, 14, 4, 0, 0],
        [0, 15, 4, 0, 4, 15, 2, 0],
        [0, 15, 2, 0, 2, 15, 4, 0],
        [0, 10, 15, 2, 4, 15, 2, 0],
        [0, 0, 10, 15, 15, 10, 0, 0],
    ],
    7: [
        [0, 12, 15, 15, 15, 15, 12, 0],
        [0, 0, 0, 0, 4, 15, 6, 0],
        [0, 0, 0, 0, 10, 14, 0, 0],
        [0, 0, 0, 8, 15, 4, 0, 0],
        [0, 0, 0, 12, 12, 0, 0, 0],
        [0, 0, 6, 15, 4, 0, 0, 0],
        [0, 0, 10, 14, 0, 0, 0, 0],
        [0, 0, 12, 12, 0, 0, 0, 0],
    ],
    8: [
        [0, 10, 15, 15, 15, 10, 0, 0],
        [0, 14, 4, 0, 4, 14, 0, 0],
        [0, 14, 6, 0, 6, 14, 0, 0],
        [0, 8, 15, 15, 15, 8, 0, 0],
        [0, 14, 6, 0, 6, 14, 0, 0],
        [0, 15, 2, 0, 2, 15, 0, 0],
        [0, 14, 4, 0, 4, 14, 0, 0],
        [0, 10, 15, 15, 15, 10, 0, 0],
    ],
    9: [
        [0, 10, 15, 15, 15, 10, 0, 0],
        [0, 14, 4, 0, 4, 15, 0, 0],
        [0, 14, 2, 0, 2, 15, 0, 0],
        [0, 10, 15, 15, 15, 15, 0, 0],
        [0, 0, 0, 0, 4, 15, 0, 0],
        [0, 0, 0, 0, 4, 15, 0, 0],
        [0, 4, 0, 0, 6, 14, 0, 0],
        [0, 10, 15, 15, 12, 4, 0, 0],
    ],
}


def predict_digit_8x8(grid: List[List[float]]) -> Dict[str, Any]:
    """Recognize an 8x8 digit grid via cosine similarity against Sobel + pixel prototypes."""
    flat = [v / 15.0 for row in grid for v in row]
    norm_in = math.sqrt(sum(v * v for v in flat)) or 1.0
    scores: List[Tuple[int, float]] = []
    for digit, tmpl in DIGIT_TEMPLATES.items():
        t_flat = [v / 15.0 for row in tmpl for v in row]
        norm_t = math.sqrt(sum(v * v for v in t_flat)) or 1.0
        sim = sum(a * b for a, b in zip(flat, t_flat)) / (norm_in * norm_t)
        scores.append((digit, sim))
    scores.sort(key=lambda item: item[1], reverse=True)
    # Softmax-like confidence over similarities
    exps = [math.exp(5.0 * s) for _, s in scores]
    total = sum(exps)
    probs = {d: round(e / total, 4) for (d, _), e in zip(scores, exps)}
    return {
        "predicted_digit": scores[0][0],
        "confidence": probs[scores[0][0]],
        "top3": [{"digit": d, "probability": probs[d]} for d, _ in scores[:3]],
        "sobel_vertical": conv2d_valid(grid, SOBEL_VERTICAL),
        "sobel_horizontal": conv2d_valid(grid, SOBEL_HORIZONTAL),
    }
