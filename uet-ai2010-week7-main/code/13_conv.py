import numpy as np
from sklearn.datasets import load_digits

img = load_digits().images[3]                    # ảnh chữ số 8x8
k = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])   # bộ lọc Sobel: nét dọc
out = np.zeros((6, 6))
for i in range(6):
    for j in range(6):
        out[i, j] = (img[i:i + 3, j:j + 3] * k).sum()   # tích chập
print("Kich thuoc anh:", img.shape, "-> ban do dac trung:", out.shape)
print(out.astype(int))
