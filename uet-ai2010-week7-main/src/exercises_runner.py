"""Unified runner executing all 14 UET.AI2010 Week 8 exercises and exporting metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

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
    SOBEL_VERTICAL,
    accuracy_score,
    conv2d_valid,
    generate_moons,
    load_csv_rows,
    r2_score,
    rmse,
    sigmoid,
    train_test_split_seeded,
)


def run_all_experiments(base_dir: Path | str | None = None) -> Dict[str, Any]:
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets
    diem_rows = load_csv_rows(data_dir / "diem_thi.csv")
    X_diem = [[float(r["gio_hoc"]), float(r["so_buoi_vang"])] for r in diem_rows]
    y_diem = [float(r["diem"]) for r in diem_rows]
    y_dau = [int(r["dau"]) for r in diem_rows]

    iris_rows = load_csv_rows(data_dir / "iris.csv")
    iris_features = ["dai_dai", "rong_dai", "dai_canh", "rong_canh"]
    X_iris = [[float(r[c]) for c in iris_features] for r in iris_rows]
    y_iris = [int(r["nhan"]) for r in iris_rows]
    iris_names = {int(r["nhan"]): r["ten_loai"] for r in iris_rows}

    kh_rows = load_csv_rows(data_dir / "khach_hang.csv")
    X_kh = [[float(r["thu_nhap"]), float(r["diem_chi_tieu"])] for r in kh_rows]

    results: Dict[str, Any] = {}

    # 01: Linear Regression
    X_tr, X_te, y_tr, y_te = train_test_split_seeded(X_diem, y_diem, test_size=0.25, seed=0)
    ols = LinearRegressionOLS().fit(X_tr, y_tr)
    pred_ols = ols.predict(X_te)
    sample_pred = ols.predict([[6.0, 1.0]])[0]
    results["01_linreg"] = {
        "coef": [round(c, 3) for c in ols.coef_],
        "intercept": round(ols.intercept_, 3),
        "rmse": round(rmse(y_te, pred_ols), 3),
        "r2": round(r2_score(y_te, pred_ols), 3),
        "sample_6h_1vang": round(sample_pred, 2),
    }

    # 02: Gradient Descent (1D gio_hoc -> diem)
    X_gio = [[float(r["gio_hoc"])] for r in diem_rows]
    gd = LinearRegressionGD(lr=0.01, epochs=2000).fit(X_gio, y_diem, log_every=500)
    results["02_gradient_descent"] = {
        "w": round(gd.coef_[0], 3),
        "b": round(gd.intercept_, 3),
        "loss_milestones": [(ep, round(loss, 3)) for ep, loss in gd.loss_history],
    }

    # 03: Logistic Regression (gio_hoc -> dau)
    X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split_seeded(
        X_gio, y_dau, test_size=0.25, seed=0, stratify=True
    )
    log_clf = LogisticRegressionGD(lr=0.1, epochs=1500).fit(X_tr_l, y_tr_l, log_every=500)
    log_acc = accuracy_score(y_te_l, log_clf.predict(X_te_l))
    probs_by_hour = {
        str(h): round(log_clf.predict_proba([[float(h)]])[0], 3) for h in (1, 2, 3, 4, 6)
    }
    results["03_logistic"] = {
        "accuracy": round(log_acc, 3),
        "w": round(log_clf.coef_[0], 3),
        "b": round(log_clf.intercept_, 3),
        "probs_by_hour": probs_by_hour,
    }

    # 04: k-NN Scratch (Iris)
    X_tr_i, X_te_i, y_tr_i, y_te_i = train_test_split_seeded(
        X_iris, y_iris, test_size=0.3, seed=42, stratify=True
    )
    knn_scores: Dict[str, float] = {}
    for k in (1, 3, 5, 7):
        knn = KNNClassifier(k=k).fit(X_tr_i, y_tr_i)
        knn_scores[f"k={k}"] = round(accuracy_score(y_te_i, knn.predict(X_te_i)), 3)
    results["04_knn"] = {
        "accuracy_k5": knn_scores["k=5"],
        "k_comparison": knn_scores,
    }

    # 05: Decision Tree (Iris)
    tree = DecisionTreeClassifierScratch(max_depth=3).fit(X_tr_i, y_tr_i)
    tree_acc = accuracy_score(y_te_i, tree.predict(X_te_i))
    results["05_decision_tree"] = {
        "accuracy": round(tree_acc, 3),
        "rules": tree.export_rules(iris_features, iris_names),
    }

    # 06: K-Means (khach_hang.csv) + Elbow for K=2..5
    elbow: Dict[str, float] = {}
    km3 = None
    for k in (2, 3, 4, 5):
        km = KMeansClusterer(k=k, max_iter=50, seed=0).fit(X_kh)
        elbow[f"K={k}"] = round(km.inertia_, 1)
        if k == 3:
            km3 = km
    assert km3 is not None
    sizes = [km3.labels_.count(j) for j in range(3)]
    results["06_kmeans"] = {
        "iterations": km3.n_iter_,
        "centroids": [[round(v, 1) for v in c] for c in km3.centroids_],
        "cluster_sizes": sizes,
        "elbow_inertia": elbow,
    }

    # 07: Q-Learning 4x4 grid
    ql = QLearningGrid(n=4, goal=(3, 3), trap=(1, 2), alpha=0.5, gamma=0.9, eps=0.2, seed=0).train(2000)
    results["07_qlearning"] = {
        "policy_grid": ql.policy_grid(),
        "optimal_path": ql.simulate_path((0, 0)),
    }

    # 08: Perceptron (AND, OR, XOR)
    X_gate = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    gates = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}
    gate_res: Dict[str, Any] = {}
    for gname, yg in gates.items():
        p = PerceptronGate(lr=0.1, epochs=50).fit(X_gate, yg)
        gate_res[gname] = {
            "w": [round(v, 2) for v in p.w],
            "b": round(p.b, 2),
            "accuracy": round(accuracy_score(yg, p.predict(X_gate)), 3),
        }
    results["08_perceptron"] = gate_res

    # 09: Forward-Backward manual verification (2->2->1)
    x0 = [1.0, 0.0]
    y0 = 1.0
    W1 = [[0.5, 0.9], [-0.3, 0.4]]
    b1 = [0.1, -0.2]
    W2 = [0.7, -0.5]
    b2 = 0.05
    h = [sigmoid(x0[0] * W1[0][j] + x0[1] * W1[1][j] + b1[j]) for j in range(2)]
    p_out = sigmoid(h[0] * W2[0] + h[1] * W2[1] + b2)
    loss_09 = (p_out - y0) ** 2
    dz2 = 2.0 * (p_out - y0) * p_out * (1.0 - p_out)
    dW2 = [dz2 * h[0], dz2 * h[1]]
    results["09_forward_backward"] = {
        "h": [round(v, 3) for v in h],
        "p": round(p_out, 3),
        "loss": round(loss_09, 3),
        "dL_dW2": [round(v, 3) for v in dW2],
    }

    # 10: MLP Scratch solving XOR
    mlp_xor = MLPScratch(input_dim=2, hidden_dim=4, lr=1.0, epochs=5000, seed=1).fit(
        X_gate, [0.0, 1.0, 1.0, 0.0], log_every=1000
    )
    xor_preds = mlp_xor.predict(X_gate)
    results["10_mlp_xor"] = {
        "accuracy": round(accuracy_score([0, 1, 1, 0], xor_preds), 3),
        "predictions": [round(v, 3) for v in mlp_xor.predict_proba(X_gate)],
        "final_loss": round(mlp_xor.loss_history[-1][1], 4),
    }

    # 11: Non-linear Moons comparison (Logistic vs k-NN vs Tree vs MLP)
    X_m, y_m = generate_moons(n_samples=300, noise=0.25, seed=0)
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split_seeded(X_m, y_m, test_size=0.3, seed=0, stratify=True)
    moons_res: Dict[str, Dict[str, float]] = {}

    m_log = LogisticRegressionGD(lr=0.5, epochs=800).fit(Xm_tr, ym_tr)
    moons_res["Logistic"] = {
        "train": round(accuracy_score(ym_tr, m_log.predict(Xm_tr)), 3),
        "test": round(accuracy_score(ym_te, m_log.predict(Xm_te)), 3),
    }
    m_knn = KNNClassifier(k=5).fit(Xm_tr, ym_tr)
    moons_res["k-NN (k=5)"] = {
        "train": round(accuracy_score(ym_tr, m_knn.predict(Xm_tr)), 3),
        "test": round(accuracy_score(ym_te, m_knn.predict(Xm_te)), 3),
    }
    m_tree = DecisionTreeClassifierScratch(max_depth=4).fit(Xm_tr, ym_tr)
    moons_res["Decision Tree (d=4)"] = {
        "train": round(accuracy_score(ym_tr, m_tree.predict(Xm_tr)), 3),
        "test": round(accuracy_score(ym_te, m_tree.predict(Xm_te)), 3),
    }
    m_mlp = MLPScratch(input_dim=2, hidden_dim=8, lr=0.8, epochs=1500, seed=0).fit(Xm_tr, [float(v) for v in ym_tr])
    moons_res["MLP (hidden=8)"] = {
        "train": round(accuracy_score(ym_tr, m_mlp.predict(Xm_tr)), 3),
        "test": round(accuracy_score(ym_te, m_mlp.predict(Xm_te)), 3),
    }
    results["11_moons_comparison"] = moons_res

    # 13: Sobel Convolution on 8x8 digit 3
    img3 = [[float(v) for v in row] for row in DIGIT_TEMPLATES[3]]
    fmap = conv2d_valid(img3, SOBEL_VERTICAL)
    results["13_sobel_conv"] = {
        "input_shape": [len(img3), len(img3[0])],
        "output_shape": [len(fmap), len(fmap[0])],
        "feature_map": [[int(v) for v in row] for row in fmap],
    }

    # 14: Regularization (No Reg vs Weight Decay L2) on noisy moons
    X_mn, y_mn = generate_moons(n_samples=240, noise=0.35, seed=1)
    Xmn_tr, Xmn_te, ymn_tr, ymn_te = train_test_split_seeded(X_mn, y_mn, test_size=0.4, seed=1, stratify=True)
    reg_res: Dict[str, Dict[str, float]] = {}
    for label, alpha in (("No Regularization (alpha=0)", 0.0), ("L2 Weight Decay (alpha=2.0)", 2.0)):
        model = MLPScratch(input_dim=2, hidden_dim=16, lr=0.8, epochs=1800, l2_alpha=alpha, seed=0).fit(
            Xmn_tr, [float(v) for v in ymn_tr]
        )
        reg_res[label] = {
            "train": round(accuracy_score(ymn_tr, model.predict(Xmn_tr)), 3),
            "test": round(accuracy_score(ymn_te, model.predict(Xmn_te)), 3),
        }
    results["14_regularization"] = reg_res

    summary_path = out_dir / "results_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


if __name__ == "__main__":
    res = run_all_experiments()
    print("=== TONG HOP KET QUA THUC NGHIEM UET.AI2010 ===")
    print("01. Linear Regression:", res["01_linreg"])
    print("02. Gradient Descent:", res["02_gradient_descent"])
    print("03. Logistic Regression:", res["03_logistic"])
    print("04. k-NN Iris:", res["04_knn"])
    print("05. Decision Tree Acc:", res["05_decision_tree"]["accuracy"])
    print("06. K-Means (K=3):", res["06_kmeans"])
    print("07. Q-Learning path:", res["07_qlearning"]["optimal_path"])
    print("08. Perceptron:", res["08_perceptron"])
    print("09. Forward/Backward:", res["09_forward_backward"])
    print("10. MLP XOR:", res["10_mlp_xor"])
    print("11. Moons comparison:", res["11_moons_comparison"])
    print("13. Sobel output shape:", res["13_sobel_conv"]["output_shape"])
    print("14. Regularization:", res["14_regularization"])
