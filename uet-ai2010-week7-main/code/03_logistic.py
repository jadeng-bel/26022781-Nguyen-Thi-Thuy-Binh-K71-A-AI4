import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/diem_thi.csv")
X, y = df[["gio_hoc"]].to_numpy(), df["dau"]          # nhãn: 1 = đậu
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)

clf = LogisticRegression().fit(X_tr, y_tr)
print("Accuracy:", round(clf.score(X_te, y_te), 3))
for h in (1, 2, 3, 4, 6):
    print(f"{h} gio hoc -> P(dau) = {clf.predict_proba([[h]])[0, 1]:.3f}")
