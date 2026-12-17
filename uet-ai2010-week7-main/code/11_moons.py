from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

X, y = make_moons(n_samples=400, noise=0.25, random_state=0)   # hai nửa vầng trăng
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
models = {"Logistic": LogisticRegression(),
          "k-NN (k=5)": KNeighborsClassifier(5),
          "Cay (depth=4)": DecisionTreeClassifier(max_depth=4, random_state=0),
          "MLP (16,16)": MLPClassifier((16, 16), max_iter=2000, random_state=0)}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(f"{name:14s} train={m.score(X_tr, y_tr):.3f}  test={m.score(X_te, y_te):.3f}")
