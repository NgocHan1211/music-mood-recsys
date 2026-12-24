# Music Mood RecSys — DS300 Nhóm 2

Hệ gợi ý âm nhạc kết hợp **gu dài hạn** và **tâm trạng mục tiêu**. Hai nhánh chạy độc lập rồi
ghép điểm qua một tham số điều khiển `α`:

```
score(u, s) = α · taste(u, s) + (1 − α) · mood(s; v*, e*)
```

- **Nhánh gu** — ALS phản hồi ngầm (Hu–Koren–Volinsky), học từ lịch sử nghe.
- **Nhánh tâm trạng** — hồ sơ xác suất trên 5 nhóm cảm xúc + tọa độ liên tục `valence–energy`.

`α` do người dùng kéo, nên hệ thống chuyển mượt giữa "đúng gu" và "đúng tâm trạng" thay vì
chốt cứng một bên.

## 1. Dữ liệu

Million Song Dataset ghép với Spotify (đặc trưng âm thanh) và Last.fm (tag). Sau lọc 10-core:

| | Ban đầu | 10-core |
|---|---|---|
| Người dùng | 962.037 | 289.572 |
| Bài hát có tương tác | 30.459 | 22.557 |
| Tương tác | 9.711.301 | 7.027.515 |

Chia train/test 80:20 theo từng người dùng, `seed=42`. Dữ liệu gốc **không commit** — đặt vào
`data/raw/`. Schema file dùng chung: [CONTRACTS.md](CONTRACTS.md).

## 2. Kết quả chính

| Câu hỏi | Trả lời bằng số |
|---|---|
| ALS có hơn gợi ý theo độ phổ biến? | **Có** — vượt Popularity 4,77× (Recall@10) đến 6,38× (MAP@10) trên đánh giá toàn kho (G1) |
| Tâm trạng có thêm gì ngoài gu? | **Có** — ghép `α = 0,5` nâng NDCG@3 của nhóm "đúng gu + đúng tâm trạng" **+24,3%** (A2, 18.001 cặp) |
| Đặc trưng âm thanh có đủ để đoán tâm trạng? | Macro-F1 **0,571** với LightGBM trên 12 đặc trưng Spotify, hơn baseline tọa độ tự đặt +57,4% |
| Thêm AST và tín hiệu đồng-nghe thì sao? | Macro-F1 lên **0,727** trên nhãn yếu — nhưng khi chấm bằng nhãn người thì chênh lệch **không còn đo được** (mọi CI 95% đều chứa 0), nên **giữ cấu hình LightGBM 12 đặc trưng** |
| Suy cảm xúc từ lời bài hát? | **Không** — nhánh duy nhất bị kết luận kém hơn ở mức ý nghĩa 95% (trục energy) |

Bộ nhãn tham chiếu 180 bài do người nghe gán (`κ_w = 0,618` energy, `0,509` valence) là cơ sở
kiểm chứng độc lập cho mọi hệ nhãn máy. Chi tiết đầy đủ:
[`mood-model/reports/RESULTS.md`](mood-model/reports/RESULTS.md).

## 3. Cấu trúc thư mục

```
music-mood-recsys/
├── src/                     # Nhánh gu: ALS, baseline, chia dữ liệu, metric
│   ├── data.py              #   đọc/ghép dữ liệu
│   ├── split.py             #   chia train/test theo giao thức
│   ├── model.py, models.py  #   ALS + fold_in
│   ├── baselines.py         #   Popularity, Random
│   ├── evaluate.py          #   Recall@K, NDCG@K, MAP@K
│   └── ablate_engagement.py #   ablation trọng số tin cậy
├── mood-model/              # Nhánh tâm trạng (module riêng, có README riêng)
├── demo/                    # Ứng dụng web Moodwave (có README riêng)
├── docs/                    # Giao thức đánh giá, tóm tắt ALS, ablation
├── notebooks/               # Notebook trình bày (không chứa logic chính)
├── reports/                 # Báo cáo HTML + kết quả nhánh gu
├── runs/                    # Dump của các lần chạy ablation
├── tests/                   # pytest cho nhánh gu và demo
├── data/                    # KHÔNG commit (raw, processed, SQLite demo)
├── taste-model              # symlink ra ../taste-model
├── CONTRACTS.md             # Hợp đồng schema và chữ ký hàm giữa 3 thành viên
├── PIPELINE_TONG.md         # Rà soát toàn pipeline: đầu vào, lệnh, sản phẩm, trạng thái
└── requirements.txt
```

Ba README trong repo, theo mức độ chi tiết tăng dần:

| File | Dành cho |
|---|---|
| `README.md` (file này) | Tổng quan dự án, kết quả, cách chạy |
| [`mood-model/README.md`](mood-model/README.md) | Module tâm trạng: pipeline, API cho nhánh gu, số liệu từng cải tiến |
| [`demo/README.md`](demo/README.md) | Ứng dụng web Moodwave: cách chạy, tài khoản mẫu, cách xếp hạng |

## 4. Cài đặt

```bash
git clone <repo-url>
cd music-mood-recsys
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 5. Chạy

Nhánh tâm trạng (chi tiết trong `mood-model/README.md`):

```bash
cd mood-model
python -m src.mood.labeling           # nhãn yếu từ tag
python -m src.mood.train_classifier   # bộ phân loại
python -m src.mood.predict            # track_mood.parquet
python -m src.mood.mood_space         # mood_centroids.json
```

Đánh giá tích hợp:

```bash
python -m src.mood.taste --split official
python -m src.mood.evaluate_four_sets --split official --n-per-set 3
```

Demo web:

```bash
python -m demo.backend.seed_users     # tài khoản mẫu
python -m demo.backend.server         # http://127.0.0.1:8000
```

Kiểm thử — **473 test, tất cả xanh**:

```bash
pytest mood-model/tests -q            # 439 test module tâm trạng
pytest tests/test_demo_*.py -q        #  34 test demo
```

## 6. Phân công

| Thành viên | Phần việc |
|---|---|
| **TV1 — Bùi Trần Thy Thy** | Dữ liệu: tải, ghép, EDA, lọc 10-core, bộ chia chính thức, `engagement_score` |
| **TV2 — Trần Ngọc Hân** | Nhánh gu: ALS, `fold_in`, ablation trọng số tin cậy, nhãn cảm xúc từ lời bài hát |
| **TV3 — Lê Diễm Quỳnh Như** | Nhánh tâm trạng: nhãn yếu, bộ phân loại, không gian valence–energy, bộ nhãn người gán, demo |

Giảng viên hướng dẫn: ThS. Huỳnh Văn Tín.

## 7. Quy ước làm việc với Git

- Nhánh chính `main`, chỉ merge qua Pull Request.
- Nhánh cá nhân: `thy/<tên-việc>`, `han/<tên-việc>`, `nhu/<tên-việc>`.
- **Không commit dữ liệu lớn.** `data/` nằm trong `.gitignore`; chỉ commit bảng tổng hợp nhỏ
  làm bằng chứng số liệu (xem `mood-model/.gitignore` để biết ngoại lệ nào được giữ và vì sao).
- **Không commit lời bài hát** (bản quyền) và **không commit khóa API** (`.env.local`).
- Đổi schema trong `CONTRACTS.md` phải báo cả nhóm trước khi merge.

## 8. Tài liệu tham khảo

- Hu, Koren, Volinsky (2008). *Collaborative Filtering for Implicit Feedback Datasets*. ICDM.
- Gong, Chung, Glass (2021). *AST: Audio Spectrogram Transformer*. Interspeech.
- Russell (1980). *A Circumplex Model of Affect*. JPSP.
- Thư viện `implicit`: https://benfred.github.io/implicit/
