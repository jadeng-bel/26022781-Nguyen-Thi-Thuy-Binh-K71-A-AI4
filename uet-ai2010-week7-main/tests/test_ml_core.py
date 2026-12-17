"""Automated unit and API tests for UET.AI2010 Week 8 product."""

import unittest
from pathlib import Path

from src.app import (
    CustomerClusterRequest,
    IrisPredictRequest,
    QLearningRequest,
    ScorePredictRequest,
    SobelRequest,
    XORTrainRequest,
    cluster_customers,
    get_overview,
    predict_iris,
    predict_score,
    run_qlearning,
    run_sobel,
    serve_home,
    train_xor,
)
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
    load_csv_rows,
    predict_digit_8x8,
)

ROOT = Path(__file__).resolve().parent.parent


class TestMLCore(unittest.TestCase):
    def test_linear_regression_and_gd(self) -> None:
        rows = load_csv_rows(ROOT / "data" / "diem_thi.csv")
        X = [[float(r["gio_hoc"]), float(r["so_buoi_vang"])] for r in rows]
        y = [float(r["diem"]) for r in rows]
        ols = LinearRegressionOLS().fit(X, y)
        self.assertGreater(ols.coef_[0], 0.5)
        self.assertLess(ols.coef_[1], 0.0)

        X_1d = [[float(r["gio_hoc"])] for r in rows]
        gd = LinearRegressionGD(lr=0.01, epochs=1500).fit(X_1d, y)
        self.assertLess(gd.loss_history[-1][1], gd.loss_history[0][1])

    def test_logistic_knn_and_tree(self) -> None:
        iris = load_csv_rows(ROOT / "data" / "iris.csv")
        X = [[float(r[c]) for c in ("dai_dai", "rong_dai", "dai_canh", "rong_canh")] for r in iris]
        y = [int(r["nhan"]) for r in iris]

        knn = KNNClassifier(k=5).fit(X[:120], y[:120])
        self.assertGreaterEqual(accuracy_score(y, knn.predict(X)), 0.85)

        tree = DecisionTreeClassifierScratch(max_depth=3).fit(X, y)
        self.assertGreaterEqual(accuracy_score(y, tree.predict(X)), 0.9)
        rules = tree.export_rules(["dai_dai", "rong_dai", "dai_canh", "rong_canh"])
        self.assertIn("NẾU", rules)

        log = LogisticRegressionGD(lr=0.2, epochs=500).fit([[0.0], [1.0], [5.0], [6.0]], [0, 0, 1, 1])
        self.assertEqual(log.predict([[0.5], [5.5]]), [0, 1])

    def test_kmeans_qlearning_and_nn(self) -> None:
        kh = load_csv_rows(ROOT / "data" / "khach_hang.csv")
        X_kh = [[float(r["thu_nhap"]), float(r["diem_chi_tieu"])] for r in kh]
        km = KMeansClusterer(k=3, max_iter=50, seed=0).fit(X_kh)
        self.assertEqual(len(km.centroids_), 3)
        self.assertEqual(sum(km.labels_.count(j) for j in range(3)), len(X_kh))

        ql = QLearningGrid(n=4, goal=(3, 3), trap=(1, 2), seed=0).train(2000)
        path = ql.simulate_path((0, 0))
        self.assertEqual(path[-1], (3, 3))
        self.assertNotIn((1, 2), path)

        X_gate = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        p_and = PerceptronGate().fit(X_gate, [0, 0, 0, 1])
        self.assertEqual(p_and.predict(X_gate), [0, 0, 0, 1])

        mlp_xor = MLPScratch(input_dim=2, hidden_dim=4, lr=1.0, epochs=4000, seed=1).fit(
            X_gate, [0.0, 1.0, 1.0, 0.0]
        )
        self.assertEqual(mlp_xor.predict(X_gate), [0, 1, 1, 0])

    def test_sobel_and_digit_recognition(self) -> None:
        img = [[float(v) for v in row] for row in DIGIT_TEMPLATES[3]]
        out = conv2d_valid(img, SOBEL_VERTICAL)
        self.assertEqual((len(out), len(out[0])), (6, 6))
        pred = predict_digit_8x8(img)
        self.assertEqual(pred["predicted_digit"], 3)


class TestFastAPIEndpoints(unittest.TestCase):
    def test_all_endpoints(self) -> None:
        home = serve_home()
        self.assertIn(b"UET.AI2010", home.body)

        ov = get_overview()
        self.assertEqual(ov["datasets"]["diem_thi"]["rows"], 60)

        sc = predict_score(ScorePredictRequest(gio_hoc=6.0, so_buoi_vang=1))
        self.assertGreater(sc["predicted_score"], 5.0)

        ir = predict_iris(IrisPredictRequest())
        self.assertEqual(ir["knn"]["predicted_species"], "setosa")

        km = cluster_customers(CustomerClusterRequest(k=3))
        self.assertEqual(len(km["centroids"]), 3)

        rl = run_qlearning(QLearningRequest())
        self.assertTrue(rl["reached_goal"])

        xr = train_xor(XORTrainRequest())
        self.assertEqual(xr["mlp_xor"]["accuracy"], 1.0)

        sb = run_sobel(SobelRequest(digit_template=7))
        self.assertEqual(sb["predicted_digit"], 7)

    def test_asgi_http_routes(self) -> None:
        import asyncio
        import json
        from src.app import app

        async def call_asgi(method: str, path: str, body: bytes = b""):
            messages = []
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode(),
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 50000),
                "server": ("127.0.0.1", 8000),
            }
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(msg):
                messages.append(msg)

            await app(scope, receive, send)
            status = next(m["status"] for m in messages if m["type"] == "http.response.start")
            payload = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
            return status, payload

        st_home, body_home = asyncio.run(call_asgi("GET", "/"))
        self.assertEqual(st_home, 200)
        self.assertIn(b"UET.AI2010", body_home)

        st_ov, body_ov = asyncio.run(call_asgi("GET", "/api/overview"))
        self.assertEqual(st_ov, 200)
        self.assertEqual(json.loads(body_ov)["datasets"]["iris"]["rows"], 150)

        st_sc, body_sc = asyncio.run(
            call_asgi("POST", "/api/predict/score", b'{"gio_hoc": 7.0, "so_buoi_vang": 0}')
        )
        self.assertEqual(st_sc, 200)
        self.assertGreater(json.loads(body_sc)["predicted_score"], 6.0)


if __name__ == "__main__":
    unittest.main()
