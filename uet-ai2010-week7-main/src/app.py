"""FastAPI Web Application: UET.AI2010 Interactive ML & Deep Learning Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.ml_core import (
    DIGIT_TEMPLATES,
    DecisionTreeClassifierScratch,
    KMeansClusterer,
    KNNClassifier,
    LinearRegressionGD,
    LinearRegressionOLS,
    LogisticRegressionGD,
    MLPScratch,
    PerceptronGate,
    QLearningGrid,
    accuracy_score,
    load_csv_rows,
    predict_digit_8x8,
    r2_score,
    rmse,
    train_test_split_seeded,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="UET.AI2010 Interactive ML/DL Studio",
    description="Web app hoàn thiện sản phẩm thực hành Buổi 8 (Hồi quy, Phân loại, Phân cụm, Q-Learning, MLP & Tích chập).",
    version="1.0.0",
)


class ScorePredictRequest(BaseModel):
    gio_hoc: float = Field(6.0, ge=0.0, le=24.0)
    so_buoi_vang: int = Field(1, ge=0, le=30)
    gd_lr: float = Field(0.01, gt=0.0, le=0.05)
    gd_epochs: int = Field(1500, ge=100, le=5000)


class IrisPredictRequest(BaseModel):
    dai_dai: float = Field(5.1, ge=0.1, le=12.0)
    rong_dai: float = Field(3.5, ge=0.1, le=12.0)
    dai_canh: float = Field(1.4, ge=0.1, le=12.0)
    rong_canh: float = Field(0.2, ge=0.1, le=12.0)
    k: int = Field(5, ge=1, le=15)
    max_depth: int = Field(3, ge=1, le=8)


class CustomerClusterRequest(BaseModel):
    k: int = Field(3, ge=2, le=6)
    thu_nhap: Optional[float] = Field(65.0, ge=0.0, le=300.0)
    diem_chi_tieu: Optional[float] = Field(55.0, ge=0.0, le=100.0)


class QLearningRequest(BaseModel):
    alpha: float = Field(0.5, gt=0.0, le=1.0)
    gamma: float = Field(0.9, ge=0.0, le=0.99)
    eps: float = Field(0.2, ge=0.0, le=1.0)
    episodes: int = Field(1500, ge=50, le=5000)


class XORTrainRequest(BaseModel):
    hidden_dim: int = Field(4, ge=2, le=16)
    lr: float = Field(1.0, gt=0.01, le=5.0)
    epochs: int = Field(3000, ge=200, le=8000)


class SobelRequest(BaseModel):
    digit_template: Optional[int] = Field(None, ge=0, le=9)
    grid: Optional[List[List[float]]] = None


@app.get("/", response_class=HTMLResponse)
def serve_home() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    diem_rows = load_csv_rows(DATA_DIR / "diem_thi.csv")
    kh_rows = load_csv_rows(DATA_DIR / "khach_hang.csv")
    iris_rows = load_csv_rows(DATA_DIR / "iris.csv")
    return {
        "course": "UET.AI2010 - Buổi 8",
        "datasets": {
            "diem_thi": {"rows": len(diem_rows), "columns": list(diem_rows[0].keys())},
            "khach_hang": {"rows": len(kh_rows), "columns": list(kh_rows[0].keys())},
            "iris": {"rows": len(iris_rows), "columns": list(iris_rows[0].keys())},
        },
        "digit_templates": {str(k): v for k, v in DIGIT_TEMPLATES.items()},
    }


@app.post("/api/predict/score")
def predict_score(req: ScorePredictRequest) -> Dict[str, Any]:
    rows = load_csv_rows(DATA_DIR / "diem_thi.csv")
    X = [[float(r["gio_hoc"]), float(r["so_buoi_vang"])] for r in rows]
    y_score = [float(r["diem"]) for r in rows]
    y_pass = [int(r["dau"]) for r in rows]

    X_tr, X_te, y_tr, y_te = train_test_split_seeded(X, y_score, test_size=0.25, seed=0)
    ols = LinearRegressionOLS().fit(X_tr, y_tr)
    pred_te = ols.predict(X_te)
    predicted_score = max(0.0, min(10.0, ols.predict([[req.gio_hoc, float(req.so_buoi_vang)]])[0]))

    # 1D Gradient Descent on gio_hoc -> diem for learning-curve visualization
    X_1d = [[float(r["gio_hoc"])] for r in rows]
    gd = LinearRegressionGD(lr=req.gd_lr, epochs=req.gd_epochs).fit(
        X_1d, y_score, log_every=max(1, req.gd_epochs // 25)
    )

    # Logistic Regression for Pass/Fail probability
    X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split_seeded(X, y_pass, test_size=0.25, seed=0, stratify=True)
    log_clf = LogisticRegressionGD(lr=0.1, epochs=1500).fit(X_tr_l, y_tr_l)
    pass_prob = log_clf.predict_proba([[req.gio_hoc, float(req.so_buoi_vang)]])[0]
    log_acc = accuracy_score(y_te_l, log_clf.predict(X_te_l))

    return {
        "input": {"gio_hoc": req.gio_hoc, "so_buoi_vang": req.so_buoi_vang},
        "predicted_score": round(predicted_score, 2),
        "pass_probability": round(pass_prob, 3),
        "predicted_pass": pass_prob >= 0.5,
        "ols_metrics": {
            "coef_gio_hoc": round(ols.coef_[0], 3),
            "coef_vang": round(ols.coef_[1], 3),
            "intercept": round(ols.intercept_, 3),
            "rmse": round(rmse(y_te, pred_te), 3),
            "r2": round(r2_score(y_te, pred_te), 3),
        },
        "logistic_accuracy": round(log_acc, 3),
        "gd_1d": {
            "w": round(gd.coef_[0], 3),
            "b": round(gd.intercept_, 3),
            "loss_history": [{"epoch": ep, "mse": round(loss, 4)} for ep, loss in gd.loss_history],
        },
        "scatter": [
            {
                "gio_hoc": float(r["gio_hoc"]),
                "so_buoi_vang": int(r["so_buoi_vang"]),
                "diem": float(r["diem"]),
                "dau": int(r["dau"]),
            }
            for r in rows
        ],
    }


@app.post("/api/predict/iris")
def predict_iris(req: IrisPredictRequest) -> Dict[str, Any]:
    rows = load_csv_rows(DATA_DIR / "iris.csv")
    features = ["dai_dai", "rong_dai", "dai_canh", "rong_canh"]
    X = [[float(r[c]) for c in features] for r in rows]
    y = [int(r["nhan"]) for r in rows]
    names = {int(r["nhan"]): r["ten_loai"] for r in rows}

    X_tr, X_te, y_tr, y_te = train_test_split_seeded(X, y, test_size=0.3, seed=42, stratify=True)

    knn = KNNClassifier(k=req.k).fit(X_tr, y_tr)
    knn_acc = accuracy_score(y_te, knn.predict(X_te))
    sample = [req.dai_dai, req.rong_dai, req.dai_canh, req.rong_canh]
    knn_pred, neighbors = knn.predict_with_neighbors(sample)

    tree = DecisionTreeClassifierScratch(max_depth=req.max_depth).fit(X_tr, y_tr)
    tree_acc = accuracy_score(y_te, tree.predict(X_te))
    tree_pred = tree.predict([sample])[0]

    return {
        "knn": {
            "k": req.k,
            "predicted_label": knn_pred,
            "predicted_species": names[knn_pred],
            "test_accuracy": round(knn_acc, 3),
            "neighbors": [
                {"distance": round(dist, 3), "species": names[lbl], "features": vals}
                for dist, lbl, vals in neighbors
            ],
        },
        "decision_tree": {
            "max_depth": req.max_depth,
            "predicted_label": tree_pred,
            "predicted_species": names[tree_pred],
            "test_accuracy": round(tree_acc, 3),
            "rules": tree.export_rules(features, names),
        },
    }


@app.post("/api/cluster/customers")
def cluster_customers(req: CustomerClusterRequest) -> Dict[str, Any]:
    rows = load_csv_rows(DATA_DIR / "khach_hang.csv")
    X = [[float(r["thu_nhap"]), float(r["diem_chi_tieu"])] for r in rows]

    km = KMeansClusterer(k=req.k, max_iter=50, seed=0).fit(X)
    sizes = [km.labels_.count(j) for j in range(req.k)]

    elbow = []
    for k_val in range(2, 6):
        k_tmp = KMeansClusterer(k=k_val, max_iter=50, seed=0).fit(X)
        elbow.append({"k": k_val, "inertia": round(k_tmp.inertia_, 1)})

    assigned_cluster = None
    if req.thu_nhap is not None and req.diem_chi_tieu is not None:
        assigned_cluster = km.predict([[req.thu_nhap, req.diem_chi_tieu]])[0]

    return {
        "k": req.k,
        "iterations": km.n_iter_,
        "inertia": round(km.inertia_, 1),
        "centroids": [
            {
                "cluster": idx,
                "thu_nhap": round(c[0], 1),
                "diem_chi_tieu": round(c[1], 1),
                "size": sizes[idx],
            }
            for idx, c in enumerate(km.centroids_)
        ],
        "points": [
            {"thu_nhap": row[0], "diem_chi_tieu": row[1], "cluster": lbl}
            for row, lbl in zip(X, km.labels_)
        ],
        "elbow": elbow,
        "new_customer": (
            {
                "thu_nhap": req.thu_nhap,
                "diem_chi_tieu": req.diem_chi_tieu,
                "cluster": assigned_cluster,
            }
            if assigned_cluster is not None
            else None
        ),
    }


@app.post("/api/rl/qlearning")
def run_qlearning(req: QLearningRequest) -> Dict[str, Any]:
    ql = QLearningGrid(
        n=4,
        goal=(3, 3),
        trap=(1, 2),
        alpha=req.alpha,
        gamma=req.gamma,
        eps=req.eps,
        seed=0,
    ).train(req.episodes)

    policy = ql.policy_grid()
    path = ql.simulate_path((0, 0))
    return {
        "params": req.model_dump(),
        "goal": [3, 3],
        "trap": [1, 2],
        "policy_grid": policy,
        "optimal_path": [[r, c] for r, c in path],
        "reached_goal": bool(path and path[-1] == (3, 3)),
        "q_values": [
            [
                [round(v, 2) for v in ql.Q[r][c]]
                for c in range(ql.n)
            ]
            for r in range(ql.n)
        ],
    }


@app.post("/api/nn/xor")
def train_xor(req: XORTrainRequest) -> Dict[str, Any]:
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    gates = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}

    perceptron_res: Dict[str, Any] = {}
    for name, y in gates.items():
        p = PerceptronGate(lr=0.1, epochs=50).fit(X, y)
        preds = p.predict(X)
        perceptron_res[name] = {
            "accuracy": round(accuracy_score(y, preds), 3),
            "predictions": preds,
            "w": [round(v, 2) for v in p.w],
            "b": round(p.b, 2),
        }

    mlp = MLPScratch(
        input_dim=2,
        hidden_dim=req.hidden_dim,
        lr=req.lr,
        epochs=req.epochs,
        seed=1,
    ).fit(X, [0.0, 1.0, 1.0, 0.0], log_every=max(1, req.epochs // 25))
    mlp_probs = mlp.predict_proba(X)
    mlp_preds = [1 if pr >= 0.5 else 0 for pr in mlp_probs]

    return {
        "perceptron": perceptron_res,
        "mlp_xor": {
            "hidden_dim": req.hidden_dim,
            "accuracy": round(accuracy_score([0, 1, 1, 0], mlp_preds), 3),
            "inputs": X,
            "targets": [0, 1, 1, 0],
            "probabilities": [round(pr, 4) for pr in mlp_probs],
            "predictions": mlp_preds,
            "loss_history": [{"epoch": ep, "loss": round(loss, 5)} for ep, loss in mlp.loss_history],
        },
    }


@app.post("/api/nn/sobel")
def run_sobel(req: SobelRequest) -> Dict[str, Any]:
    if req.digit_template is not None:
        grid = [[float(v) for v in row] for row in DIGIT_TEMPLATES[req.digit_template]]
    elif req.grid is not None:
        if len(req.grid) != 8 or any(len(row) != 8 for row in req.grid):
            raise HTTPException(status_code=400, detail="Ma trận ảnh phải có kích thước đúng 8x8.")
        grid = [[float(v) for v in row] for row in req.grid]
    else:
        grid = [[float(v) for v in row] for row in DIGIT_TEMPLATES[3]]

    result = predict_digit_8x8(grid)
    result["input_grid"] = grid
    return result
