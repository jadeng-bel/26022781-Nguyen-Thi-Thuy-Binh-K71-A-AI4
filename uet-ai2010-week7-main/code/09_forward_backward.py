import numpy as np
sig = lambda z: 1 / (1 + np.exp(-z))
x = np.array([1.0, 0.0]); y = 1.0                      # một mẫu, nhãn 1
W1 = np.array([[0.5, 0.9], [-0.3, 0.4]]); b1 = np.array([0.1, -0.2])
W2 = np.array([0.7, -0.5]);               b2 = 0.05

h = sig(x @ W1 + b1);  p = sig(h @ W2 + b2)           # lan truyền tới
L = (p - y) ** 2
dz2 = 2 * (p - y) * p * (1 - p)                       # lan truyền ngược
dW2 = dz2 * h;  dh = dz2 * W2
dz1 = dh * h * (1 - h);  dW1 = np.outer(x, dz1)
print("h =", h.round(3), " p =", round(p, 3), " L =", round(L, 3))
print("dL/dW2 =", dW2.round(3))
print("dL/dW1 =\n", dW1.round(3))
