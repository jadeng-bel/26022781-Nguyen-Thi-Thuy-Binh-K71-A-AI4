import numpy as np
rng = np.random.default_rng(1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y = np.array([[0], [1], [1], [0]], float)             # bài toán XOR
W1, b1 = rng.normal(0, 1, (2, 4)), np.zeros(4)        # 2 -> 4 -> 1
W2, b2 = rng.normal(0, 1, (4, 1)), np.zeros(1)
sig = lambda z: 1 / (1 + np.exp(-z)); lr = 1.0

for ep in range(5001):
    h = sig(X @ W1 + b1); p = sig(h @ W2 + b2)        # lan truyền tới
    dp = 2 * (p - y) / len(X) * p * (1 - p)           # lan truyền ngược
    dh = dp @ W2.T * h * (1 - h)
    W2 -= lr * h.T @ dp; b2 -= lr * dp.sum(0)         # hạ gradient
    W1 -= lr * X.T @ dh; b1 -= lr * dh.sum(0)
    if ep % 1000 == 0: print(ep, "loss =", round(float(np.mean((p - y) ** 2)), 4))
print("Du doan:", p.round(2).ravel())
