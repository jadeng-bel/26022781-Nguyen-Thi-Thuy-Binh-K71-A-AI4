import numpy as np, pandas as pd

X = pd.read_csv("data/khach_hang.csv")[["thu_nhap", "diem_chi_tieu"]].to_numpy()
rng = np.random.default_rng(0)
C = X[rng.choice(len(X), 3, replace=False)]        # chọn ngẫu nhiên 3 tâm

for it in range(50):
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)   # khoảng cách tới tâm
    lab = d.argmin(axis=1)                                   # gán vào cụm gần nhất
    newC = np.array([X[lab == j].mean(axis=0) for j in range(3)])
    if np.allclose(newC, C): break                           # hội tụ
    C = newC
print("So vong lap:", it + 1)
print("Tam cum (thu nhap, diem chi tieu):\n", C.round(1))
print("Kich thuoc cum:", np.bincount(lab))
