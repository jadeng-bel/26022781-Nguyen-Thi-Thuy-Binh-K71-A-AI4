from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = make_moons(n_samples=300, noise=0.35, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=1)
cfg = {"Khong dieu chuan": dict(alpha=0.0),
       "Weight decay (alpha=1)": dict(alpha=1.0),
       "Early stopping": dict(alpha=0.0, early_stopping=True)}
for name, kw in cfg.items():
    m = MLPClassifier((100, 100), max_iter=3000, random_state=0, **kw).fit(X_tr, y_tr)
    print(f"{name:24s} train={m.score(X_tr, y_tr):.3f}  test={m.score(X_te, y_te):.3f}")
