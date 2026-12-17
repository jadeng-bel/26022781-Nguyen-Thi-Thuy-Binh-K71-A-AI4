import numpy as np
n, goal, trap = 4, (3, 3), (1, 2)                  # lưới 4x4
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]         # lên, xuống, trái, phải
Q = np.zeros((n, n, 4)); rng = np.random.default_rng(0)
alpha, gamma, eps = 0.5, 0.9, 0.2

def step(s, a):
    r, c = s[0] + moves[a][0], s[1] + moves[a][1]
    if not (0 <= r < n and 0 <= c < n): r, c = s   # chạm tường: đứng yên
    if (r, c) == goal: return (r, c), 10, True
    if (r, c) == trap: return (r, c), -10, True
    return (r, c), -1, False

for ep in range(2000):
    s, done = (0, 0), False
    while not done:
        a = rng.integers(4) if rng.random() < eps else Q[s].argmax()
        s2, r, done = step(s, a)
        Q[s][a] += alpha * (r + gamma * Q[s2].max() * (not done) - Q[s][a])
        s = s2
for r in range(n):
    print(" ".join("G" if (r, c) == goal else "X" if (r, c) == trap
                   else "^v<>"[Q[r, c].argmax()] for c in range(n)))
