import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

df = pd.read_csv("data/iris.csv")
X, y = df.iloc[:, :4], df["nhan"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_tr, y_tr)
print("Accuracy:", round(tree.score(X_te, y_te), 3))
print(export_text(tree, feature_names=list(X.columns)))     # in luật dạng NẾU–THÌ
