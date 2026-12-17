import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("data/diem_thi.csv")
X, y = df[["gio_hoc", "so_buoi_vang"]], df["diem"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

model = LinearRegression().fit(X_tr, y_tr)
print("He so:", model.coef_.round(2), "Chan:", round(model.intercept_, 2))
pred = model.predict(X_te)
print("RMSE:", round(mean_squared_error(y_te, pred) ** 0.5, 2),
      "| R2:", round(r2_score(y_te, pred), 3))
moi = pd.DataFrame([[6, 1]], columns=X.columns)      # 6 giờ học, vắng 1 buổi
print("Du doan diem:", model.predict(moi).round(2))
