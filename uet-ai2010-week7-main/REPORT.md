# Báo cáo Thực hành & Hoàn thiện Sản phẩm — UET.AI2010 (Buổi 8)

## 1. Mục tiêu và Phạm vi hoàn thiện
Dựa trên bộ mã nguồn và dữ liệu gốc `Code_and_Data_week_7` của học phần **UET.AI2010 (Buổi 8)**, dự án đã hoàn thiện cả hai mặt:
1. **Thực thi & tổng hợp kết quả toàn bộ 14 bài tập thuật toán** từ Học có giám sát, Học không giám sát, Học tăng cường đến Mạng Nơ-ron và Tích chập.
2. **Đóng gói thành sản phẩm Web App tương tác (FastAPI + HTML5 Canvas Studio)** cho phép trực quan hóa dữ liệu, thử nghiệm dự đoán thực tế, tinh chỉnh siêu tham số và theo dõi đường cong hội tụ.

---

## 2. Mô tả Dữ liệu sử dụng
| Tập dữ liệu | Số mẫu | Thuộc tính chính | Bài toán áp dụng |
|---|---:|---|---|
| `data/diem_thi.csv` | 60 | `gio_hoc`, `so_buoi_vang`, `diem`, `dau` | Hồi quy tuyến tính, Gradient Descent, Logistic Regression |
| `data/iris.csv` | 150 | `dai_dai`, `rong_dai`, `dai_canh`, `rong_canh`, `nhan`, `ten_loai` | k-NN, Decision Tree |
| `data/khach_hang.csv` | 150 | `thu_nhap`, `diem_chi_tieu` | Phân cụm K-Means & Elbow |
| Dữ liệu tổng hợp / chuẩn | — | `AND/OR/XOR`, `make_moons`, lưới `4x4`, mẫu chữ số `8x8` | Perceptron, MLP, Regularization, Q-Learning, Sobel Conv2D |

---

## 3. Kết quả Thực nghiệm Chi tiết

*(Toàn bộ số liệu dưới đây được ghi nhận trực tiếp từ lần chạy `python -m src.exercises_runner`, lưu tại `outputs/results_summary.json`.)*

### Nhóm A — Hồi quy, Tối ưu & Phân loại cơ bản (Bài 01–05)

1. **Hồi quy tuyến tính đa biến (`01_linreg`) trên `diem_thi.csv`:**
   - Phương trình tìm được: `diem = 1.695 + 0.878 * gio_hoc - 0.301 * so_buoi_vang`
   - Đánh giá trên tập kiểm thử (25%): **RMSE = 0.511**, **R² = 0.950**.
   - Dự đoán mẫu thử `(6 giờ học, vắng 1 buổi)`: **6.66 điểm**.
   - *Nhận xét:* Hệ số phù hợp sát với quy luật sinh dữ liệu (`+0.85 * gio - 0.35 * vang + 2.0`), R² = 0.95 cho thấy mô hình tuyến tính giải thích rất tốt phương sai điểm thi.

2. **Tối ưu bằng Gradient Descent 1 biến (`02_gradient_descent`):**
   - Tham số hội tụ (`lr = 0.01`, `2000 epochs`): `w = 0.873`, `b = 0.915`.
   - Quá trình giảm hàm mất mát MSE: `30.053` (epoch 0) → `0.654` (epoch 500) → `0.652` (epoch 1000–1999).

3. **Hồi quy Logistic dự báo Đậu/Trượt (`03_logistic`):**
   - Độ chính xác kiểm thử: **Accuracy = 0.867**.
   - Trọng số: `w = 1.476`, `b = -6.054`.
   - Xác suất đậu tăng đơn điệu theo số giờ học:
     - `1 giờ` → `0.010` | `2 giờ` → `0.043` | `3 giờ` → `0.164` | `4 giờ` → `0.462` | `6 giờ` → `0.943`.

4. **Phân loại hoa Iris bằng k-NN tự cài đặt (`04_knn`):**
   - So sánh ảnh hưởng của `k` trên tập kiểm thử (30%, stratified):
     - `k = 1`: **0.933**
     - `k = 3`: **0.933**
     - `k = 5`: **0.978**
     - `k = 7`: **0.978**
   - *Nhận xét:* Chọn `k = 5` hoặc `7` giúp làm mượt nhiễu biên giữa lớp *versicolor* và *virginica*, đạt độ chính xác cao nhất (`97.8%`).

5. **Cây quyết định (`05_decision_tree`, `max_depth = 3`) trên `iris.csv`:**
   - Độ chính xác kiểm thử: **Accuracy = 0.933**.
   - Bộ luật trích xuất từ cây:
     ```text
     |--- NẾU dai_canh <= 2.45:
     |   |--- Kết luận: setosa (mẫu=35, gini=0.000)
     |--- NẾU dai_canh >  2.45:
     |   |--- NẾU dai_canh <= 4.85:
     |   |   |--- NẾU rong_canh <= 1.70:
     |   |   |   |--- Kết luận: versicolor (mẫu=31, gini=0.000)
     |   |   |--- NẾU rong_canh >  1.70:
     |   |   |   |--- Kết luận: versicolor (mẫu=2, gini=0.500)
     |   |--- NẾU dai_canh >  4.85:
     |   |   |--- NẾU rong_canh <= 1.75:
     |   |   |   |--- Kết luận: versicolor (mẫu=6, gini=0.500)
     |   |   |--- NẾU rong_canh >  1.75:
     |   |   |   |--- Kết luận: virginica (mẫu=31, gini=0.000)
     ```

---

### Nhóm B — Học không giám sát & Học tăng cường (Bài 06–07)

6. **Phân cụm Khách hàng bằng K-Means (`06_kmeans` trên `khach_hang.csv`):**
   - Hội tụ nhanh chỉ sau **5 vòng lặp** với `K = 3`.
   - 3 tâm cụm `(thu_nhap, diem_chi_tieu)` và kích thước cụm:
     - Cụm 0: **(60.7, 48.9)** — `61` khách hàng *(Nhóm thu nhập & chi tiêu trung bình)*
     - Cụm 1: **(88.4, 24.3)** — `39` khách hàng *(Nhóm thu nhập cao, chi tiêu tiết kiệm)*
     - Cụm 2: **(29.0, 73.5)** — `50` khách hàng *(Nhóm thu nhập thấp, chi tiêu cao)*
   - Kiểm tra phương pháp Elbow (WCSS theo K):
     - `K = 2`: `47019.6` → `K = 3`: `15494.6` → `K = 4`: `13212.6` → `K = 5`: `10368.2`.
   - *Nhận xét:* Điểm gãy khuỷu tay (elbow) xuất hiện rõ rệt tại **`K = 3`**, trùng khớp với cấu trúc dữ liệu thực tế.

7. **Học tăng cường Q-Learning trên lưới 4×4 (`07_qlearning`):**
   - Tham số: `alpha = 0.5`, `gamma = 0.9`, `eps = 0.2`, `2000 episodes`.
   - Đích `G = (3, 3)` (+10), Bẫy `X = (1, 2)` (-10).
   - Bảng chính sách tối ưu học được:
     ```text
     v  v  >  v
     v  v  X  v
     v  v  v  v
     >  >  >  G
     ```
   - Đường đi tối ưu từ `(0, 0)` đến đích: `(0,0) → (1,0) → (2,0) → (3,0) → (3,1) → (3,2) → (3,3)` (6 bước, tránh hoàn toàn bẫy `(1,2)`).

---

### Nhóm C — Mạng Nơ-ron, Học sâu & Tích chập (Bài 08–14)

8. **Perceptron đơn lớp (`08_perceptron`):**
   - Cổng `AND`: Accuracy = **1.000** (`w = [0.2, 0.1], b = -0.2`)
   - Cổng `OR`: Accuracy = **1.000** (`w = [0.1, 0.1], b = 0.0`)
   - Cổng `XOR`: Accuracy = **0.500** — *thất bại do dữ liệu XOR không tách biệt tuyến tính*.

9. **Minh họa Forward & Backpropagation (`09_forward_backward`, mạng `2→2→1`):**
   - Đầu ra lớp ẩn `h = [0.646, 0.668]`, xác suất dự đoán `p = 0.542`, mất mát `L = 0.210`.
   - Gradient lớp ra `dL/dW2 = [-0.147, -0.152]`.

10. **MLP 2 lớp tự cài đặt giải bài toán XOR (`10_mlp_xor`, kiến trúc `2→4→1`):**
    - Sau `5000` epochs (`lr = 1.0`), hàm mất mát giảm về **`0.0006`**.
    - Xác suất dự đoán cho 4 mẫu `[00, 01, 10, 11]`: **`[0.016, 0.976, 0.976, 0.029]`** → Accuracy = **1.000**.

11. **So sánh 4 mô hình trên dữ liệu phi tuyến `make_moons` (`11_moons_comparison`):**
    | Mô hình | Train Accuracy | Test Accuracy |
    |---|---:|---:|
    | Logistic Regression | 0.843 | 0.856 |
    | k-NN (`k = 5`) | 0.943 | **0.889** |
    | Decision Tree (`max_depth = 4`) | 0.886 | 0.867 |
    | MLP (`hidden = 8`) | 0.848 | **0.889** |

12. **Phép tích chập Sobel 3×3 & Nhận diện chữ số 8×8 (`12_digits` & `13_conv`):**
    - Nhân chập ảnh đầu vào `8×8` (mẫu chữ số `3`) với bộ lọc Sobel phát hiện nét dọc `[[1,0,-1],[2,0,-2],[1,0,-1]]` tạo ra bản đồ đặc trưng kích thước **`6×6`**, làm nổi bật rõ ranh giới các nét cong/dọc của chữ số.
    - Trong Web App, người dùng có thể chọn mẫu `0–9` hoặc vẽ trực tiếp trên lưới `8×8` để quan sát bản đồ đặc trưng `6×6` và kết quả dự đoán Top-3 theo thời gian thực.

13. **Điều chuẩn chống Overfitting (`14_regularization` trên `make_moons` nhiễu `0.35`):**
    - Không điều chuẩn (`alpha = 0`): Train = `0.882`, Test = `0.854` (chênh lệch train–test lớn hơn).
    - Weight Decay (`alpha = 2.0`): Train = `0.819`, Test = `0.823` (kiểm soát độ lớn trọng số, thu hẹp khoảng cách tổng quát hóa giữa Train và Test).

---

## 4. Kiểm thử và Xác minh Sản phẩm
Toàn bộ 6 bộ kiểm thử tự động trong `tests/test_ml_core.py` (bao gồm kiểm thử thuật toán lõi và kiểm thử HTTP ASGI cho các endpoint FastAPI `/`, `/api/overview`, `/api/predict/score`, `/api/predict/iris`, `/api/cluster/customers`, `/api/rl/qlearning`, `/api/nn/xor`, `/api/nn/sobel`) đã chạy và **đạt 6/6 (`OK`)**.
