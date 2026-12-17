import numpy as np

def train(X, y, lr=0.1, epochs=50):
    w, b = np.zeros(2), 0.0
    for _ in range(epochs):
        for xi, t in zip(X, y):
            pred = int(w @ xi + b > 0)             # hàm bậc thang
            w += lr * (t - pred) * xi              # luật cập nhật perceptron
            b += lr * (t - pred)
    return w, b

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for name, y in {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}.items():
    w, b = train(X, np.array(y))
    acc = ((X @ w + b > 0).astype(int) == y).mean()
    print(f"{name}: w={w.round(1)}, b={b:.1f}, accuracy={acc:.2f}")
