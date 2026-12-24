# TASKS — Module tâm trạng

Làm lần lượt. Sau mỗi task: ghi kết quả vào `reports/RESULTS.md`, đánh dấu [x], dừng và báo người dùng.

## T0. Khởi tạo
- [x] Tạo môi trường, cài `requirements.txt`, kiểm tra có dữ liệu trong `data/raw/` hoặc `data/processed/`.
- [x] `src/mood/io.py`: hàm `load_tracks(sample: bool)` (đọc parquet nếu có, không thì CSV + làm sạch tối thiểu theo `docs/eda_summary.md`), `parse_tags()`.
- [x] Test: `tests/test_io.py` (tags được tách và chuẩn hóa đúng; không trùng `track_id`).

**Xong khi:** `python -m src.mood.io --sample` in ra số bài, số cột, 5 dòng đầu.

## T1. Kiểm kê tag và rà dữ liệu (M1)
- [x] `src/mood/tag_audit.py`: đếm tần suất 100 tag, gán category (tự động theo danh sách trong config, phần còn lại để `other`), xuất `tag_audit.csv`.
- [x] Liệt kê tag cảm xúc **thật có**, so với `candidate_tags`; in ra tag ứng viên không tồn tại.
- [x] Rà 50 bài phổ biến, xuất `suspect_tracks.csv` (cột `track_id, name, artist, reason`).
- [x] Hình: top 30 tag theo tần suất, tô màu theo category.

**Xong khi:** có bảng "tag cảm xúc → số bài". **DỪNG, hỏi người dùng** xác nhận ánh xạ tag → nhóm trước khi sang T2.

## T2. Nhãn yếu từ tag (M2)
- [x] `src/mood/labeling.py`: nhãn mềm, xử lý mâu thuẫn, nhãn cứng → `track_mood_labels.parquet`.
- [x] Thống kê: số bài mỗi nhóm, số bài `conflict`, `no_emotion_tag`.
- [x] Nếu nhóm < `min_tracks_per_group`: **DỪNG, hỏi** gộp nhóm hay dùng nhãn luật.
- [x] Hình: boxplot valence, energy theo nhóm; kiểm định Kruskal–Wallis.
- [x] Test: tổng nhãn mềm = 1; bài không có tag cảm xúc có NaN.

**Xong khi:** mỗi nhóm cuối cùng có ≥ `min_tracks_per_group` bài có nhãn.

## T3. Bộ phân loại (M3)
- [x] `src/mood/features.py`: dựng ma trận đặc trưng âm thanh (không có tags/genre/artist).
- [x] `src/mood/train_classifier.py`: 4 mô hình `baseline_ve`, `logreg_ve`, `logreg_full`, `gbm_full`; GroupKFold 5 fold theo artist.
- [x] Bảng so sánh: macro-F1, accuracy, log-loss, F1 từng nhóm; ma trận nhầm lẫn mô hình tốt nhất.
- [x] Hiệu chỉnh xác suất; reliability diagram, ECE trước/sau.
- [x] Permutation importance.
- [x] Huấn luyện mô hình cuối, lưu `models/mood_classifier.joblib`.

**Xong khi:** có bảng so sánh 4 mô hình. Nếu macro-F1 tốt nhất < 0.3: **DỪNG, báo người dùng**.

## T4. Hồ sơ tâm trạng mọi bài + không gian tâm trạng (M3, M4)
- [x] `src/mood/predict.py`: dự đoán cho mọi bài → `track_mood.parquet` (bài có nhãn tag: trộn nhãn tag và dự đoán, `mood_source = tag`).
- [x] `src/mood/mood_space.py`: tâm + hiệp phương sai mỗi nhóm → `mood_centroids.json`.
- [x] Hình: scatter valence–energy + ellipse mỗi nhóm + điểm tự đặt cũ.
- [x] Kiểm tra: mọi bài có đúng 1 dòng; tổng xác suất = 1.

**Xong khi:** hai file đầu ra đúng hợp đồng.

## T5. API cho TV2 (M5)
- [x] `src/mood/api.py`: đủ các hàm trong `docs/data_contracts.md` (trừ `user_mood_target`, `mood_journey` làm ở T6, T7 — tạm `raise NotImplementedError`).
- [x] `tests/test_api.py`: kiểu trả về, khoảng giá trị [0,1], tốc độ 20.000 bài < 1s, quick_mood trả về đúng tâm.
- [x] Ví dụ sử dụng trong `notebooks/demo_api.ipynb` hoặc `README.md`.

**Xong khi:** `pytest` qua hết.

## T6. Cá nhân hóa + đánh giá trên lịch sử nghe thật (M6)
- [x] Cài `user_mood_target` với shrinkage.
- [x] `src/mood/evaluate_mood.py`: dùng chia user của TV1 (nếu có) hoặc tự chia 20% user test (seed 42, user ≥ 10 bài, che 30%).
- [x] Với mỗi (user test, nhóm m có ≥ 3 bài bị che thuộc m): xếp hạng các ứng viên theo `mood_score`, đo Recall@20, NDCG@20 trên bài bị che thuộc m. So sánh 3 cách đặt mục tiêu: tọa độ tự đặt, tâm học được (M4), tâm cá nhân (M6).
- [x] Ứng viên: toàn bộ bài user chưa nghe trong phần thấy được (hoặc 1.000 bài ngẫu nhiên + bài bị che nếu quá chậm — ghi rõ).

**Xong khi:** có bảng so sánh 3 cách đặt mục tiêu.

## T7 (tùy chọn). Hành trình cảm xúc (M7)
- [x] Cài `mood_journey`, ví dụ minh họa buồn → vui với 8 bước, hình đường đi trên mặt phẳng valence–energy.

## T8. Tổng hợp báo cáo (M8)
- [x] `reports/RESULTS.md`: phần "Tổng kết" trả lời 4 câu hỏi của M8, kèm bảng và hình.
- [x] Liệt kê hạn chế: nhãn yếu, ít tag cảm xúc, nghi bản cover, nhóm nào là nhãn luật.

---

## Phần II — Ba cải tiến từ tài liệu tham khảo (chốt trong họp 2026-10-30)

Nguồn: HDBN (ACM TOIS 2025) và Read Between the Tracks (NLP4MusA 2026).

> **⚠️ Số liệu đã cập nhật 22/11/2026.** Phần II chạy trên bộ chia tự làm (che 30%) và kho
> 50.683 bài. Toàn bộ đã chạy lại ở Phần III trên **bộ chia chính thức của TV1** (catalogue
> 22.557 bài). Các dòng "Xong khi" dưới đây đã đổi sang **số chính thức**; số của Phần II để
> trong ngoặc chỉ để truy vết. **Báo cáo và slide chỉ dùng số chính thức.**

## A2. Khung đánh giá bốn tập — mô hình tâm trạng thêm gì so với mô hình gu
- [x] Nối sang `taste-model` của TV2 (`src/mood/taste.py`), huấn luyện ALS trên cohort 50.000 user, loại 145.227 tương tác bị che.
- [x] Bộ chia tái lập được theo `user_id` (`hidden_for_user`) để ALS và A2 dùng chung một bộ chia.
- [x] `src/mood/evaluate_four_sets.py`: bốn tập ứng viên, 7 bộ xếp hạng, NDCG@N từng tập.
- [x] Chạy ở N = 3 / 5 / 10, kiểm tra `random` ≈ 0,25 ở cả bốn tập.

**Xong khi:** có bảng NDCG@N bốn tập → **ghép 0,5 đạt 0,6106 ở set1 (N=3, 18.001 cặp), hơn chỉ-gu
+24,0%; mức phân biệt tâm trạng tăng từ +0,0217 lên +0,3594.** Bền theo cỡ tập: +24,0% (N=3) /
+23,4% (N=5) / +24,9% (N=10).
*(Phần II, bộ chia cũ: 0,6146 / +23,9% ở N=5; +23,0% / +23,9% / +25,7% cho N=3/5/10; phân biệt
+0,027 → +0,376. Kết luận không đổi.)*

## A1. Gán nhãn tag bằng embedding + chuẩn hóa z-score
- [x] `src/mood/labeling_embed.py`: nhúng tên tag và tên nhóm, z-score theo nhóm, giữ tag có max z ≥ 1.
- [x] So 4 cách gán nhãn, chấm bằng vị trí valence/energy thật của tag và bằng macro-F1 của bộ phân loại T3.
- [x] Thử 4 mô hình nhúng (mô hình của bài gốc bị khóa trên HuggingFace).

**Xong khi:** có bảng so sánh → **bảng tay thắng (84,9% khớp vị trí âm thanh / macro-F1 0,5656, so
với 52,3% / 0,5176 của embedding argmax và 73,8% / 0,5541 của bản ghép). Giữ bảng tay.**
*(Phần II, kho 50.683 bài: 83,0% / 0,5711 so với 50,0% / 0,5327 và 72,3% / 0,5562. Thứ hạng và
khoảng cách y nguyên.)*

## A3. "Nói ngầm" so với "nói tỏ"
- [x] Thêm mục tiêu `seed3` vào `evaluate_mood.py`, giữ nguyên luồng ngẫu nhiên để T6 tái lập đúng.
- [x] Quét 3 / 5 / 10 bài ví dụ, báo tỷ lệ phải lui về tâm chung.

**Xong khi:** có dòng thứ tư trong bảng T6 → **`seed3` (3 bài ví dụ) kém rõ: −9,0% Recall@20, đã
loại hẳn, không đưa vào `api.py`. `personal` vẫn tốt nhất nhưng chỉ +2,7%, không phải +12,6%.
Phát hiện "nói ngầm thắng nói tỏ" của bài gốc không chuyển sang hệ này.**
*(Phần II, bộ chia cũ và kho 50.683 bài: 3 bài +0,1%; 5 bài +10,4%; `personal` +12,6%. Phân rã
nguyên nhân thay đổi ở mục Phần III.)*

## Phần III — Chạy lại trên bộ dữ liệu chính thức của nhóm (2026-11-02)

Nguồn: bộ chia train/test của TV1 (`project/data/`, xem `data_preprocessing_report.md`).

- [x] `src/mood/splits.py`: đọc `train.csv` / `test.csv`, cache parquet, `user_views`, `als_frame`; kiểm tra bộ chia (0 cặp trùng, 0 cold-item).
- [x] Huấn luyện lại ALS trên toàn bộ tập train chính thức (289.572 user × 22.557 bài, 5.627.321 tương tác, rò rỉ 0).
- [x] Chạy lại **A2** ở N = 3 / 5 / 10 trên bộ chia chính thức.
- [x] Thử **`engagement_score`** (cột mới của TV1) làm trọng số tin cậy cho ALS.
- [x] Chạy lại **A1** trên catalogue chính thức 22.557 bài.
- [x] Chạy lại **A3** trên bộ chia chính thức, cộng hai phép đối chứng tách nguyên nhân (cỡ mẫu, kho nhạc).
- [x] 95 test qua ở thời điểm Phần III (thêm 6 test cho tầng đọc bộ chia). **Hiện tại: 119/119 test qua (`python -m pytest`, chạy lại 22/11/2026) sau khi thêm test cho L1. Báo cáo cuối dùng số 119.**

**Xong khi:** biết rõ kết luận nào đổi →
**A2 không đổi** (+24,0% / +23,4% / +24,9%); **`engagement_score` tốt hơn `playcount` (+30,4%)**;
**A1 không đổi** (bảng tay 84,9% / macro-F1 0,5656 vẫn thắng);
**A3 đổi**: `seed3` nay kém rõ (−9,0%, loại hẳn) và `personal` chỉ còn **+2,7%** thay vì +12,6%,
nguyên nhân chính là catalogue 10-core bỏ mất phần đuôi dài (−5,4 trên 9,9 điểm).

### Việc cần nhóm chốt
- **TV2**: đưa `engagement_score` vào grid-search mô hình gu; xác nhận cấu hình ALS cuối cùng.
- **TV1 / cả nhóm**: mọi số cá nhân hóa trong báo cáo cuối phải dùng **+2,7%**, không dùng +12,6%.

---

## Phần IV — Bảng G1: đánh giá trên toàn catalogue (2026-11-22)

Nguồn: mô hình gu thật của TV2 (`music-mood-recsys` commit `357b4c2` + `9ddd4b5`, push 22/11).

- [x] Clone repo nhóm, đối chiếu `taste-model/` đang có với bản TV2 vừa push.
- [x] Xác minh dữ liệu: `train.csv`/`test.csv` khớp **SHA256 từng bit** với manifest của TV2.
- [x] `src/mood/evaluate_catalogue.py`: nạp code TV2 từ hai nguồn, lớp `TasteMoodHybrid`, quét α trên validation.
- [x] Tái lập baseline của TV2 trên máy này — `popularity` sai số 0, `als_binary` sai số 1e-6.
- [x] Dựng dòng `ALS + mood`: α=0,9 chọn trên validation, test chạy đúng một lần.
- [x] Báo cáo thêm α=0,5 (điểm vận hành của A2), gắn cờ `reported_only`.
- [x] Ghi `reports/RESULTS.md` mục 21–26 và `docs/decisions.md` (6 dòng ngày 2026-11-22).

**Xong khi:** bảng G1 có đủ ba dòng →
**ALS thắng Popularity 4,77× Recall@10 / 5,36× NDCG@10 / 6,38× MAP@10**;
**ALS+mood ở α=0,9 ngang ALS thuần** (−0,92% NDCG@10, chênh < 1,3% ở cả 6 chỉ số);
**ở α=0,5 mất −54,5% NDCG@10 nhưng vẫn hơn Popularity 2,44×**.
Đường cong α dốc → **không có một α tốt nhất**, đây là bằng chứng số cho thiết kế thanh kéo α.

### Việc cần nhóm chốt sau Phần IV
- ~~**TV2**: push thêm `data.py` + `evaluate.py`; merge nhánh `han/taste-als-report`~~ →
  **✅ xong 22/11** (commit `26516b5` + PR #2, `main` nay ở `d359738`). Cần `git pull` về máy.
- ~~**TV3**: chạy lại **A2** bằng cấu hình gu chính thức~~ → **✅ xong 22/11, kết luận KHÔNG ĐỔI**:
  +24,3% (cohort đầy đủ, 18.001 cặp) và +25,2% (cohort 10k của G1). Báo cáo dùng **+24,3%**;
  giữ +24,0% (`log`/15) làm phép kiểm tra độ bền. Chi tiết: `reports/RESULTS.md` mục 27.
- **Cả nhóm**: bổ sung bootstrap CI theo user; chênh −0,92% chưa đủ để kết luận chắc "ngang nhau".

---

## Phần V — Bộ nhãn tâm trạng do người nghe gán

- [x] `src/mood/build_label_set.py`: mẫu phân tầng 180 bài (12 × 3 trạng thái × 5 nhóm), che hết nhãn máy.
- [x] Xác minh `spotify_preview_url` còn phục vụ audio thật (HTTP 206, `audio/mpeg`, phủ 100%).
- [x] `docs/huong_dan_gan_nhan_mood.md`: hướng dẫn 7 mục, 3 quy tắc cấm, 6 hạn chế.
- [x] `src/mood/make_label_tool.py` → `annotation/gan_nhan.html`: trang nghe-và-bấm, nút đặt theo centroid đã học.
- [x] `src/mood/score_agreement.py`: Fleiss/Cohen kappa, nhãn chốt đa số phiếu, so theo từng tầng.
- [x] `labeling_llm.py --stage gold`: chạy L1 trên đúng 180 bài → 99,4% / 96,1% độ phủ, hai biến thể trùng 65,0%.
- [ ] **Ba người gán hết 180 bài** → `annotation/nhan_{nhu,han,thy}.csv`.
- [ ] Chạy `python -m src.mood.score_agreement`, ghi κ và các bảng khớp vào `RESULTS.md` mục 28.
- [ ] Họp rà các bài `tranh_chap` — chỉ chỉnh **hướng dẫn**, không chỉnh bảng trọng số tag.

**Xong khi:** có `annotation/mood_gold.csv` (nhãn chốt) + `agreement_report.csv`, và mục 28 của
`RESULTS.md` có Fleiss' kappa thật cùng tỷ lệ khớp của T2 / T4 / LLM tách theo ba tầng.

### Phần V-b — Thay tạm nhãn người bằng đối chiếu hệ nhãn (28/11)
Nhóm không kịp gán nhãn trước buổi báo cáo. Đã làm phần đo được mà không cần nhãn người:

- [x] Bù nhánh hiệu chuẩn L1 cho đủ **1.500 bài** mẫu `rng(seed=42)` (cache trước chỉ trùng 1.006/1.500).
- [x] Chạy `--stage eval`: hiệu chuẩn, mở rộng, và tách theo độ phổ biến.
- [x] `src/mood/compare_label_systems.py`: đối chiếu 4 hệ nhãn trên 180 bài, tách theo tầng.
- [x] **Sửa lỗi báo cáo**: `mood_pred` là bản sao `mood_label` ở bài `mood_source='tag'` (99,88% toàn
      dữ liệu) → dòng T4 từng hiện khớp 100% với T2 như hai hệ độc lập. Đã lọc trong cả
      `compare_label_systems.py` và `score_agreement.py`, kèm 8 test chặn lỗi quay lại.
- [x] Ghi `RESULTS.md` mục 28.8 và mục **29** (L1 — kết quả âm).

**Kết luận:** L1 **không dùng được** — thêm nhãn LLM làm bộ phân loại tụt macro-F1 **0,5656 → 0,5236**,
và nhãn LLM khớp vị trí âm thanh kém hơn bảng tay (38,3% / 44,8% so với 50,7%). `llm_ten` chỉ hơn mức
đoán bừa **+8,7 điểm**. **Không thay được nhãn người**: trên tầng `no_emotion_tag`, T4 ↔ L1 chỉ
κ = 0,104, và T2 với T4-mô-hình loại trừ nhau nên tam giác hoá là bất khả thi.

- [ ] **Vẫn phải gán nhãn người** (Phần V ở trên) — mục 28.8 không thay thế, nó chỉ chứng minh thêm là cần.

## Phần VI — Hai đề xuất của thầy (28/11)

### VI-a. Suy nhãn từ lịch sử nghe (P1) — ✅ đã làm, kết quả tốt nhất từ trước tới nay
- [x] `src/mood/propagate_mood.py`: lan truyền nhãn qua nhân tố ALS, phiếu out-of-fold, fold theo nghệ sĩ.
- [x] Quét k ∈ {5,10,25,50} → chọn **k = 25** (macro-F1 0,5861, trùng nhãn tag 71,1%, hơn mốc +30,2 điểm).
- [x] Ghép với đặc trưng âm thanh: macro-F1 **0,5656 → 0,6518 (+15,2%)**.
- [x] Đo hai hạn chế: yếu đi ở bài ít nghe (77,6% → 62,0%); khuếch đại lệch nhãn (`thu_gian` 45,0%).
- [x] 7 test, gồm test chặn rò rỉ tự-bỏ-phiếu. `RESULTS.md` mục 30.
- [ ] **Nhóm quyết**: có đưa `conghe_*` vào T3/T4 sản xuất không? Nếu có thì **phải chạy lại A2** (mục 30.4).
- [ ] Nếu dùng: đo lại A2 và báo cáo cả +24,3% cũ lẫn số mới.

### VI-b. LLM phân tích lời bài hát — chưa làm, có phương án
- [ ] Lấy lời cho một mẫu ~1.000–2.000 bài (bản quyền: **không** lưu lời vào repo, chỉ lưu đặc trưng).
- [ ] Trích cảm xúc lời bằng LLM → **đặc trưng bổ sung** cho T3, không phải nguồn nhãn.
- [ ] So với mốc chỉ-âm-thanh 0,5656 và với ghép-đồng-nghe 0,6518. Trần độ phủ ~76% (23,6% bài không lời).

### VI-c. Voice sentiment của người dùng — chưa làm, phạm vi khác
- [ ] Không có người dùng thật trong dữ liệu → chỉ làm được dạng **đầu vào demo** (gap G3), không đánh giá được.
- [ ] Bản chữ trước (gõ tâm trạng → LLM → valence/energy → đặt mục tiêu), voice là mở rộng sau.

### VI-b2. Tín hiệu âm thanh làm phương thức thứ ba (29/11) — ✅ đã làm
Đính chính: đề xuất "voice sentiment" của thầy là lấy **âm thanh bài hát**, không phải giọng người dùng.

- [x] `src/mood/audio_features.py`: tải preview 30 giây (**2.000/2.000 thành công, 0 hỏng**), trích 133 đặc trưng librosa.
- [x] `src/mood/multimodal.py`: so 5 nhánh trên cùng 2.000 bài, cùng giao thức T3, 5 fold theo nghệ sĩ.
- [x] 8 test, gồm test chặn rò rỉ qua nghệ sĩ trong pool láng giềng.
- [x] `RESULTS.md` mục 31, `decisions.md` 5 dòng 29/11.

**Kết quả:** chỉ Spotify 0,5106 · chỉ tín hiệu **0,5582** · + tín hiệu 0,5810 · + đồng-nghe 0,6199 ·
**cả ba 0,6696** (+31,1%). Tín hiệu thô một mình đã hơn 12 mô tả của Spotify.

- [x] Tải audio cho cả catalogue (22.556 bài, 7,7 GB) → mục 34. **librosa vẫn chưa trích** cho
      tập này (~2 giờ CPU): nhánh 1, 3, 4, 5, 9 của mục 32 không có số trên 12.244 bài.
- [ ] Tách stem giọng hát bằng Demucs rồi trích đặc trưng giọng (3–6 giờ CPU; trần độ phủ ~76%).
- [ ] Thử mô hình nhúng âm thanh sẵn có (Wav2Vec2 / MERT) thay đặc trưng thủ công.

### VI-b3. Embedding âm thanh pre-trained (29/11) — ✅ đã làm

Nhóm quyết 29/11: làm mô hình pre-trained trước, phần lời bài hát để người khác xử lý sau.

- [x] `src/mood/audio_embed.py` — CLAP, AST, Wav2Vec2 qua `transformers`, chạy trên MPS
- [x] Bỏ MERT-v1-95M: repo đòi `trust_remote_code=True` (thực thi code lạ từ Hub)
- [x] 2.000 bài × 3 mô hình, 0 file hỏng — clap 167s, ast 607s, wav2vec2 456s
- [x] So 15 nhánh trên cùng mẫu, cùng `GroupKFold` theo nghệ sĩ → `RESULTS.md` mục 32
- [x] 10 test (`tests/test_audio_embed.py`)

Kết quả chính: **`ast` 0,6403 so với librosa 0,5582 (+14,7% tương đối)**. Đối chứng `wav2vec2`
(tiếng nói) **kém hơn** librosa — loại được lời giải thích "nhiều chiều nên tốt hơn".
Cấu hình sản xuất khuyến nghị: **`ast` + `conghe_*`, 773 cột, macro-F1 0,7065**.

### Việc cần nhóm làm tiếp

- [ ] **Chạy lại A2** với `mood_pred` sinh từ cấu hình sản xuất mới (`ast` + `conghe_*`).
      Bắt buộc, không phải tuỳ chọn: xem khung cảnh báo ở `RESULTS.md` mục 32.5.
- [ ] Dựng `mood_pred` sản xuất bằng cấu hình mới và xuất lại `track_mood.parquet`
      theo đúng hợp đồng `docs/data_contracts.md`.
- [x] Mở rộng embedding ra cả catalogue để có số **so trực tiếp được** với mục 29–30
      → mục 34: 22.556 bài, khoảng cách giữ được (0,0866 → 0,0805).
- [ ] Nếu cần khoảng tin cậy: lặp CV nhiều cách chia hoặc bootstrap theo bài (mục 32.4, 34.6).
- [ ] VI-b (lời bài hát): người khác xử lý.

### Gán nhãn — đổi sang 2 người gán + 1 người phán quyết (29/11)

- [x] `score_agreement.py` đỡ cả hai cách; thêm `--xuat-tranh-chap`
- [x] `annotation/phan_quyet.csv` không chứa nhãn máy, tên đặt ngoài mẫu `nhan_*.csv`
- [x] Kappa tính trên nhãn gốc trước phán quyết; gọi đúng tên `scott_pi` khi có 2 người
- [x] 13 test (`tests/test_adjudication.py`)
- [x] Hai người gán xong 180 bài (Hân + Thy, 180/180) → `--xuat-tranh-chap` → **125 bài tranh chấp**
- [x] Chấm đồng thuận: Cohen's κ = **0,1819** KTC [0,110; 0,257], trùng khớp 30,6% → RESULTS.md mục 36
- [x] Đổi luật phán quyết: **chọn giữa hai nhãn** đã bỏ (giấu tên, đảo thứ tự) + trộn **25 bài
      chứng** từ 55 bài đồng thuận để đo chính người phán quyết → RESULTS.md mục 36.7
- [ ] Như phán quyết **150 bài** trong `annotation/phan_quyet.csv`: điền `mood_chinh` = một trong
      `lua_chon_1`/`lua_chon_2`. **Không mở `annotation/PHAN_QUYET_KEY_KHONG_MO.csv`**
- [ ] Chạy `score_agreement` (không cờ) → độ tin người phán quyết + `mood_gold.csv` → mục 37
- [ ] **Chấm 2 trục thay vì chọn 1 trong 5?** κ trục 0,414/0,354 so với 0,182 tên nhóm, và lệch
      hiệu chuẩn trừ được khỏi điểm số chứ không trừ được khỏi tên nhóm (mục 36.8). Giá: Hân +
      Thy nghe lại 180 bài. Quyết sau khi có số bài chứng
- [x] Buổi **hiệu chuẩn 20 bài** ba người nghe cùng, ghi mốc bằng chữ cho trục năng lượng
      → `annotation/v2/hieu_chuan_ban_v2.csv`, 20/20 bài. Đối chiếu Spotify: ρ = +0,644 (valence,
      p = 0,0022) và +0,720 (energy, p = 0,0003)

### Neo ẩn trong phiếu v2 (16/12) — ✅ đã làm

- [x] `chon_neo()` — 12 bài neo, **ghim hai đầu mỗi trục** rồi mới trải đều các ô
- [x] `tron_neo()` + `_rai_deu()` — trộn vào 180 bài, đánh lại mã `B001`–`B192`, rải mỗi khối 16 dòng 1 bài
- [x] Ba phiếu cùng tập mã, khác thứ tự dòng; `gan_nhan_v2_<tên>.html` riêng từng người
- [x] `annotation/v2/NEO_KEY_KHONG_MO.csv` — đáp án đồng thuận, người gán không mở
- [x] 19 test mới (`tests/test_neo_v2.py`), tổng 199/199 xanh
- [x] `RESULTS.md` mục 37, `decisions.md` 6 dòng, cập nhật `huong_dan_gan_nhan_v2.md`

Còn lại của vòng 2:

- [x] **Bước chấm neo** — `src/mood/score_neo_v2.py`: độ lệch có dấu theo người × trục (kèm KTC),
      trôi hiệu chuẩn, Krippendorff's α interval + ICC trước/sau chuẩn hoá z, hiệu chỉnh Holm.
      α và ICC tự cài bằng numpy, khớp số tính tay đến 6 chữ số. Kiểm bằng dữ liệu giả cài sẵn
      lệch +0,80 và trôi +1,50 bậc — bắt được cả hai, không nhầm lệch thành trôi. 28 test mới,
      tổng 227/227 xanh. Mục 38
- [x] **Nhúng lời bài hát vào phiếu** — `src/mood/fetch_lyrics.py` tải từ lrclib.net
      (187/200 khớp chính xác, 167 có lời, 21 instrumental, 12 không thấy), `tach_chorus()`
      rút sẵn điệp khúc 132/167 bài. Bỏ nút tra Google (576 lượt chuyển tab, lại còn hiện
      genre + mood). Lời bị che tới khi nghe đủ 20 giây. Mở phiếu thật ra xem thì tìm được
      2 lỗi của bộ rút chorus, đã sửa và khoá bằng test. 21 test mới, tổng 248/248 xanh. Mục 39
- [x] Chốt: **không commit** 4 file `annotation/v2/*.html` (nhúng lời, bản quyền) — gỡ khỏi
      git, chặn bằng `.gitignore`, gửi tay qua Drive/Zalo. Mục 39.6
- [x] **Gửi `gan_nhan_v2_han.html` cho Hân và `gan_nhan_v2_thy.html` cho Thy** qua Drive/Zalo
      (git không còn mang theo file này). Kèm nhắc: mỗi người chỉ mở đúng phiếu tên mình
- [x] **Bước xuất phiếu phán quyết** — `src/mood/xuat_phan_quyet_v2.py`: xếp loại từng ô
      (bài × trục) theo luật ±1, xuất phiếu mù `P001`… trộn `seed = 42` + 22 bài chứng ẩn
      + key không mở + trang HTML có lời. Hai mở rộng so với hướng dẫn: ca 3 người không cặp
      nào trong ±1, và giữ `NA` khác ô trống. 32 test mới, tổng 280/280 xanh. Mục 40
- [ ] Tìm lại **phiếu hiệu chuẩn riêng từng người trước khi thảo luận** (Downloads, hoặc
      localStorage của `hieu_chuan_20_bai.html`) — có thì mới đo được buổi hiệu chuẩn giúp bao nhiêu
- [x] **Hân và Thy chấm xong 192 bài**, cả hai 192/192 trên ba trục, 0 ô sai thang,
      0 dòng sửa metadata. Như không chấm — đóng vai người phán quyết. Mục 41.1
- [x] **Bổ sung κ trọng số bậc hai** vào `score_neo_v2.py` (hướng dẫn gọi là chỉ số chính
      cho 2 người chấm, repo chưa có). 7 test mới, tổng 287/287 xanh. Mục 41.2
- [x] Chạy `xuat_phan_quyet_v2` → **77 bài** (55 tranh chấp + 22 chứng), **65 ô tranh chấp**.
      Kiểm rò rỉ sạch: 0 mã gốc trong CSV lẫn HTML. Mục 41.4
- [x] **Bước gộp nhãn gold** — `src/mood/gop_nhan_gold_v2.py`: chốt từng ô theo luật +-1 +
      trung vị 3 người, đo người phán quyết trên 22 bài chứng, gỡ mù ba chặng ra `track_id`
      (180/180 đủ), quy đổi `v_gold`/`e_gold` về [0,1]. 19 test mới, tổng 306/306 xanh. Mục 42
- [x] **Như phán quyết mù 77 bài** (21/12) — 77/77 dòng, đủ ba trục, 0 ô trống,
      0 ô sai thang. Điền thẳng vào `phan_quyet_v2.csv` nên chạy bước gộp với
      `--phan-quyet annotation/v2/phan_quyet_v2.csv`
- [x] Chạy bước gộp → `annotation/mood_gold_v2.csv`, **180/180 bài có `track_id`**. Mục 43
- [x] **Bù lệch hiệu chuẩn khi gộp nhãn gold** → **quyết: KHÔNG trừ, chỉ báo cáo**
      (21/12). Chỉ Hân đạt mức đáng kể còn Thy −0,42 thì không; trừ một người mà
      không trừ người kia tạo lệch mới; KTC rộng; nền chỉ 12 bài neo. Mục 43.8
- [x] **Module gộp ngược** — chính là `gop_nhan_gold_v2.py` (mục 42), dòng này sót chưa tick
- [x] **Quyết tay 4 ô `chua_chot`** ở trục lời: B032, B102, B127, B170. Mục 43.7
      → chốt 23/12 bằng cách **sửa quy tắc** thay vì quyết tay (mục 56): lệch đúng
      2 bậc chốt bằng trung bình. Gold 4 / 3 / 2 / 2, `chua_chot` còn 0 ô

### A2 chạy lại với bộ phân loại sản xuất (30/11) — ✅ đã làm

- [x] `src/mood/train_production.py` — Spotify + `conghe_*`, phiếu OOF khi học / leave-self-out khi dự đoán
- [x] Sinh `track_mood_conghe.parquet` + `mood_centroids_conghe.json` (không ghi đè bản chính thức)
- [x] A2 hai lần: cấu hình mới **và** đối chứng cùng môi trường
- [x] So cặp trên 12.799 cặp chung, bootstrap ghép cặp 4.000 lần
- [x] Sửa lỗi lẫn cấu hình: `api.use_profiles()` + 4 test (`tests/test_use_profiles.py`)
- [x] `RESULTS.md` mục 33, `decisions.md` 5 dòng

Kết quả: mức tăng nhờ ghép **+24,3% → +21,5%**; `taste_weight = 0,5` **không đổi**; lo ngại vòng
lặp **không chứng minh được** (CI chứa 0). Đối chứng tái lập đúng từng chữ số mục 27.2.

### Việc còn mở sau A2

- [ ] **Tách hai vai của `mood_pred` trong `evaluate_four_sets`** — hiện nó vừa bị đánh giá vừa
      định nghĩa bài kiểm tra, nên A2 không so chéo được hai cấu hình tâm trạng (mục 33.5).
      Cần cố định đáp án bằng 180 bài người gán, rồi chỉ thay điểm xếp hạng.
- [ ] Nhóm quyết: có mở rộng AST ra cả 22.557 bài catalogue không (~7,1 GB + ~1,9 giờ GPU)
      để đưa cấu hình `ast` + `conghe_*` vào sản xuất.
- [ ] Nếu chốt dùng cấu hình mới làm chính thức: ghi đè `track_mood.parquet` và
      `mood_centroids.json`, thông báo TV2, và cập nhật số A2 trong slide.

### M3 mở rộng ra cả catalogue (6/12) — ✅ đã làm

- [x] `catalogue_tracks()` + cờ `--catalogue`, `--chi-tai`: tải **22.556/22.557** preview, 7,7 GB, 0 hỏng
- [x] Cờ `--shard`: embed AST **22.556 × 768**, 98 MB, ~58 phút MPS, 12 lô có điểm lưu
- [x] Đối chiếu 2.000 bài trùng lần chạy 29/11 → sai lệch **0,00e+00**
- [x] Cờ `--bo-librosa`: so 6 nhánh trên **12.244 bài** → `RESULTS.md` mục 34
- [x] Sửa 2 lỗi `out.relative_to(MOOD_ROOT)` vỡ khi `--out` là đường dẫn tương đối
- [x] Sửa tên cột `chenh_so_librosa` → `chenh_so_moc` khi mốc là Spotify

**Kết quả:** `ast` + đồng-nghe **0,7273** so với cấu hình chính thức 0,6468 (**+12,4%** tương đối).
Khoảng cách giữ được khi tập đánh giá to lên 6,1 lần → **không phải hiệu ứng mẫu nhỏ**.
Thêm Spotify vào làm **giảm** 0,0018 → đề xuất bỏ hẳn Spotify khỏi cấu hình sản xuất.

### Việc cần nhóm quyết

- [x] Dựng `track_mood_ast.parquet` + chạy A2 để có số thật trước khi nhóm quyết → mục 35
- [ ] **Đổi cấu hình chính thức sang `ast` + `conghe_*`?** Macro-F1 hơn 11,5% tương đối nhưng
      A2 xấu hơn (`hybrid50` set1 −0,0115, CI không chứa 0), và A2 không phân xử được vì
      `mood_pred` định nghĩa chính bài kiểm tra của nó (mục 35.6). Đổi bây giờ buộc TV2 chạy
      lại phần gu + A2 lần thứ ba + sửa slide.
      **Khuyến nghị cũ "đợi 180 bài người gán" đã rút lại (8/12, mục 36.6):** κ giữa hai người
      chỉ 0,18 và 125/180 bài bất đồng, nên gold không đủ phân giải để tách 0,6490 vs 0,7237.
      Câu hỏi này cần căn cứ khác — ứng viên: tách vai kép của `mood_pred` (gạch dưới).
- [ ] Xoá `data/audio_previews/` (7,7 GB) sau khi chốt? Giữ nếu còn làm librosa hoặc Demucs.
- [x] Xoá 12 lô trung gian `audio_embed_ast_22556.lo*.parquet` (94 MB), sau khi đối chiếu từng lô
      với bản ghép ra lệch 0,00e+00.
- [ ] Tách vai kép của `mood_pred` trong `evaluate_four_sets` để A2 so được hai cấu hình (xem
      `decisions.md` 30/11 và mục 34.6).
- [x] ~~Báo nhóm: `demo/catalogue.js` của Hân **lộ nhãn máy** cho 180 bài gán mù~~ → **đã bịt
      ngày 22/12** khi đổi demo sang nhãn gold (mục 45.4). Vẫn phải hỏi Hân và Thy **đã từng mở
      demo chưa** — nếu rồi thì vòng 3 hỏng và phải biết trước khi Thy trả phiếu.

### Cấu hình `ast` sản xuất + A2 lần ba (6/12) — ✅ đã làm

- [x] `train_production.py --embed`: thay 12 mô tả Spotify bằng embedding AST (mục 34.5)
- [x] `track_mood_ast.parquet` 22.557 bài + `mood_centroids_ast.json`, **không ghi đè bản chính thức**
- [x] A2 với `--mood-tag ast`; ghép cặp 3 cấu hình trên 10.641 cặp chung, bootstrap 4.000 lần
- [x] `RESULTS.md` mục 35, `decisions.md` 5 dòng 6/12

**Kết quả:** bộ phân loại **0,6490 → 0,7237**, nhưng A2 mức tăng nhờ ghép **+21,5% → +19,6%** và
`hybrid50` set1 **−0,0115** CI [−0,0164, −0,0067]. Hai thước đo ngược chiều vì `mood_pred` định
nghĩa chính bài kiểm tra của A2 (số cặp 18.001 → 15.800). **Chưa đổi cấu hình chính thức.**

- [ ] `mood_space.py` ghi hình ra đường dẫn cố định `reports/figures/mood_space.png`, không theo
      `--out` → chạy cấu hình khác là ghi đè hình bản chính thức. Nên cho `--out` quyết cả hình.

### ⚠️ Vòng 2: trục sắc thái không đạt (20/12) — ✅ đã chốt 21/12

κw vòng 1 → vòng 2 theo từng trục: **energy 0,414 → 0,618** (cứu được, đúng mục tiêu
vòng 2), **valence 0,354 → 0,348** (đứng yên), lyrics_chorus 0,617 (mới).

Nguyên nhân đo được: **Thy chấm 150/192 bài ở mức 3 trên trục valence** (78%). Hệ quả:
nhãn gold valence có SD chỉ 0,63, **84% số bài nằm trong [2,5; 3,5]** → quy đổi ra
0,47 ± 0,16 trên [0, 1], không phân biệt nổi `vui` với `buon`. Mục 41.5.

- [x] ~~Chọn (b)~~ → **nhóm đảo sang (a) ngày 22/12**: Thy chấm lại riêng trục
      valence. Vẫn giữ phần báo cáo của (b) làm số vòng 2
- [x] Ghi vào hạn chế báo cáo: **cả hai người cùng chấm valence thấp hơn** bản hiệu
      chuẩn (−0,58 và −0,42 bậc). Chuẩn hoá z không trừ được lệch chung cả nhóm. Mục 43.8

### Vòng 3 — chấm lại riêng trục valence (22/12)

- [x] **Xuất phiếu vòng 3** — `src/mood/xuat_phieu_valence_v3.py` + chế độ
      `valence_only` trong template: mã `V001`–`V192` seed 43 (0/192 trùng vị trí
      với vòng 2), thang mốc nghe được đủ 5 mức lấy từ buổi hiệu chuẩn, giấu lời,
      bỏ hai trục kia. 15/15 phép kiểm rò rỉ đạt; chạy thử trang bằng DOM giả
      trong Node, không ném lỗi; phiếu v2 dựng lại không hồi quy.
      11 test mới, tổng 322/322 xanh. Mục 44
- [x] Sửa lỗi có sẵn `make_label_tool_v2.py`: `relative_to` ném `ValueError`
      khi `--v2-dir` nằm ngoài repo
- [ ] **Gửi `gan_nhan_v3_valence_thy.html` cho Thy** qua Drive/Zalo (git không
      mang theo file HTML). Dặn gõ `thy` vào ô "tên bạn", **không mở**
      `VALENCE_V3_KEY_KHONG_MO_THY.csv`
- [x] Thy chấm xong (192/192 ô) → **bước gộp vòng 3**: thay cột valence của Thy, giữ
      nguyên Hân, tính lại κw / α / ICC — `src/mood/gop_valence_v3.py`, mục 48.
      κw 0,348 → 0,509; dồn mức 3 78,1% → 35,4%; 163/180 ô chốt được.
      **Chưa** dựng lại `mood_gold_v2.csv`: còn 17 ô lệch ≥ 2 bậc chờ phán quyết
- [ ] **Báo cáo phải nói rõ đã chấm lại.** Vòng 3 là lần chấm thứ hai trên cùng
      bài sau khi đã biết vòng 2 không đạt — một can thiệp, không phải phép đo
      độc lập. Phải đưa cả hai bộ số, không được chỉ đưa bộ đẹp hơn

### Việc tiếp theo sau khi có nhãn gold (21/12)

- [x] **Đối chiếu gold v2 với 4 hệ nhãn máy** — xong ở mục 47 (vòng 2) và 51.4 (vòng 3) (T2 tag, T4 mô hình, L1 LLM, cấu hình
      `ast`) — chính là mục 28 định làm từ đầu đồ án mà chưa bao giờ có nhãn người.
      `compare_label_systems.py` đã có sẵn, chỉ cần nối đầu vào mới. **Ưu tiên cao nhất**
- [ ] **Xem lại câu hỏi đổi cấu hình sang `ast` + `conghe_*`** bằng gold mới. Khuyến nghị
      "đợi nhãn người" từng bị rút lại 8/12 vì κ vòng 1 chỉ 0,18; nay **trục energy đạt
      κw 0,618**, có thể đã đủ phân giải để tách 0,6490 với 0,7237
- [ ] Cập nhật slide: A2 dùng **+24,3%**, cá nhân hoá **+2,7%**, tổng test **384/384 mood-model
      + 34/34 demo** (số 311 đã cũ)

### Nhãn lời của Hân (23/12)

- [x] Soi bản `lyrics_sentiment_presentation.csv` → 91,5% là nhánh đoán theo tên bài (mục 49)
- [x] Soi bản `lyrics_sentiment_title_filled.csv` → chỉ thêm cột `method`, **1/27.756 dòng
      đổi điểm**; phép suy ngược dấu vân tay ở mục 49 khớp 99,9964% (mục 54)
- [x] Chấm bản `gold_lyrics_sentiment_full_rerun.csv` bằng nhãn gold → `cham_nhan_loi_gold.py`,
      149/180 bài chấm được, **kém T4 trên trục energy CI [−0,587; −0,257]** — cặp đầu tiên
      loại được 0; thứ tự nhóm valence ρ = +1,000 (mục 55). 21 test mới, tổng **423**
- [x] ~~Hỏi Hân 29 bài gold vắng mặt có phải đều là nhạc không lời không~~ → **không cần hỏi**:
      29 ô người chấm đánh `NA` trùng 28/29 với 29 bài pipeline không trả về (mục 56.5).
      Hai nguồn độc lập xác nhận lẫn nhau. Bài lệch duy nhất: *what's happenin'* — Young Money
- [x] Chốt 4 ô `lyrics_chorus` còn treo (B032, B102, B127, B170) → thu hẹp điều kiện
      `chua_chot` xuống lệch ≥ 3 bậc, lệch đúng 2 bậc chốt bằng trung bình
      (`da_so_co_loi_lech`). Gold: 4 / 3 / 2 / 2. **`chua_chot` còn 0 ô.** Valence/energy
      kiểm lại 0 dòng khác (mục 56). Tổng test **428**

### Demo web chạy bằng nhãn gold v2 (22/12)

- [x] `export_catalogue.py` đổi nguồn sang `mood_gold_v2.csv`, nối 180/180 bài (mục 45.2)
- [x] Bỏ `mood_pred`, `mood_confidence`, `tags` khỏi `catalogue.js` (mục 45.4)
- [x] Vector xác suất 5 nhóm tính từ tọa độ gold, khớp `group_probabilities` tới 1,3e-15
- [x] `--mood-profiles` giữ làm chế độ đối chiếu người/máy; giao diện in rõ nguồn đang chạy
- [x] 21 test mới, 21/21 qua; chạy thật máy chủ và `seed_users`
- [x] Sửa README demo: lệnh cũ trỏ `reports/results/taste_repro/als_model.npz` — không tồn tại
- [x] **Chạy `git rm --cached demo/catalogue.js`** — đã gỡ khỏi theo dõi ở commit c878b41
- [ ] Khóa sổ vòng 3 → bỏ dòng ignore `demo/catalogue.js`, commit lại danh mục
- [x] Sửa `PIPELINE_TONG.md`: S14 nay là `[x]` 22/12, mục G3 đổi thành "Đã có giao diện demo"
- [x] Thêm hành trình cảm xúc T7 vào demo — cả bản máy chủ (`/api/journey`) và bản tĩnh (mục 46)
- [x] Chốt cách phá hòa: gold chỉ có 44 tọa độ cho 180 bài nên mỗi bước hành trình là một thế
      hòa; hai bản cài từng ra hai playlist khác nhau (mục 46.2, 46.3)
- [x] **So gold với 4 hệ nhãn máy** — `compare_gold_systems.py`, mục 47. Tránh được vấn đề phá
      hòa bằng cách giữ gold liên tục thay vì quy về nhóm bằng argmax
- [x] Bootstrap CI cho các ρ ở mục 47 — mục 52.6. T2 trên trục valence cho khoảng rộng
      **0,50 đơn vị** [+0,114; +0,614]; mọi phát biểu xếp hạng có T2 đều không dùng được
- [x] Ước lượng lại lệch +0,1 của trục energy **có trọng số theo phân bố nhóm thật** —
      mục 52. Lệch sống sót (+0,1266, CI [+0,099; +0,156]) nhưng là **dịch đều** nên
      **KHÔNG hiệu chỉnh tâm nhóm**: dịch đều triệt tiêu trong xếp hạng
- [x] Chạy lại mục 47 sau khi có valence vòng 3; nếu L1-đọc-tên vẫn vượt T4 trên valence thì
      phải báo cáo chứ không được giấu (mục 47.4) → **vẫn vượt**, đã báo ở mục 48.5 kèm
      mức thu hẹp: khoảng cách 0,264 → 0,178, mô hình âm thanh là hệ duy nhất tốt lên
- [ ] Bước gộp vòng 3 cũng phải tính tới chuyện trùng tọa độ này
- [ ] Nói rõ khi trình bày: playlist "Buồn" **16 bài**, nhỏ nhất là "Năng động" 12 bài —
      vì `nang_dong` chỉ khác `vui` ở valence (mục 51.6), không phải demo hỏng

### Vòng 3 — việc còn lại (23/12)

- [x] **Xuất phiếu phán quyết 17 ô valence** — `src/mood/xuat_phan_quyet_v3.py`, mục 50.
      39 bài = 17 tranh chấp + 12 neo + 10 chứng đồng thuận, mã `Q###` seed 44,
      chỉ trục valence, có thang mốc 5 bậc. Đã chạy thử cả hai nhánh bằng phiếu giả
- [x] **Chấm 39 bài phán quyết** và gộp — mục 51. 180/180 bài có nhãn valence
- [x] Cờ `dat_nguong`: neo 83,3% ✓ · chứng đồng thuận 100% ✓. Nhưng lệch TB trên neo
      là **−0,833**, lớn nhất nhóm → đã ghi vào hạn chế (mục 51.1)
- [x] Ghi đè `annotation/mood_gold_v2.csv`; bản vòng 2 giữ ở `mood_gold_v2_truoc_vong3.csv`
- [ ] Bỏ dòng ignore `annotation/v2/PHAN_QUYET_V3_KEY_KHONG_MO.csv` — chỉ làm sau khi
      chốt Hân KHÔNG chấm lại valence
- [x] Chạy lại trên đủ 180 bài — mục 51.4. Khoảng cách LLM với mô hình âm thanh thu
      0,261 → 0,140; trục energy đứng yên tuyệt đối (phép kiểm chéo bước gộp)
- [x] Dựng lại danh mục demo: playlist nay **vui 64 · thu_gian 58 · cang_thang 30 ·
      buon 16 · nang_dong 12**; 33/180 bài đổi nhóm. Bài dồn quanh tâm 57 → 36
- [x] Sửa mục 45.3 và dòng "playlist Buồn chỉ còn 9 bài" → nay **16 bài**, và nhóm nhỏ
      nhất đổi thành `nang_dong` (12 bài), lý do cũng đổi (mục 51.6)
      → chèn khối ⚠️ vào 45.3 (giữ số vòng 2 vì đúng tại thời điểm đo, trỏ sang 51.5);
      sửa `demo/README.md` 44 → 47 tọa độ, ô đông nhất 19 → 13 bài
- [x] Đổi nhãn trục energy ở giao diện demo (chỉ phần hiển thị, KHÔNG đụng tâm nhóm)
      → thêm `#energy-help` vào cả hai bản `index.html` + style ở `styles.css`:
      "thang này đo theo Spotify, cao hơn cảm nhận của tai khoảng 13 nấc — kéo tới 80
      thì nghe như 67". 34/34 test demo xanh, hai bản vẫn khớp
- [x] Gộp phần hạn chế rải ở 11 mục thành một mục để đưa vào báo cáo → **mục 53**,
      8 tiểu mục, kèm số và cách phát biểu
- [ ] Báo lại slide: valence κw **0,509** (mức "vừa"), energy 0,618 (mức "tốt") — đừng gộp
      hai trục làm một con số
- [ ] Hỏi Hân có chấm lại valence không. Hiện một nửa mỗi cặp điểm vẫn là phiếu vòng 2 nên
      không tách được phần cải thiện do thang mốc với phần do Thy quen việc (mục 48.7)
- [ ] Trục energy còn chênh +0,106 giữa α và α-sau-chuẩn-z (valence vòng 3 chỉ còn +0,001):
      tức energy vẫn còn lệch thang chưa gỡ. Cân nhắc thang mốc cho energy ở vòng sau

### Bảng cảm xúc từ lời của TV2 (23/12, mục 49)

- [x] Chuyển `lyrics_sentiment_presentation.csv` vào `data/external/`, xác nhận `.gitignore` phủ
- [x] Soi bằng `src/mood/danh_gia_nhan_loi.py` → bản đã nối `track_id` ở
      `data/processed/nhan_loi_da_noi.csv`
- [ ] **Báo TV2**: 25.386/27.756 dòng (91,5%) là nhánh dự phòng chấm theo tên bài, không đọc lời.
      Cần cột `method`, đổi tên cột `track_id` → `title_artist`, và chạy lại phần dự phòng
- [ ] **Xin TV2 ưu tiên 180 bài gold**: hiện chỉ 6/180 bài có lời đọc thật nên nhãn lời chưa vào
      được bảng mục 47/48.5. Có đủ 180 bài là có hệ nhãn thứ năm chấm được bằng trọng tài người
- [ ] Không dùng `top_mood` của file hiện tại ở bất kỳ bước nào — 81,1% catalogue sẽ thành `thu_gian`

### Sau mục 52 (23/12)

- [ ] **Sửa phát biểu trong slide và báo cáo**: không nói LLM "vượt" mô hình âm thanh ở
      trục valence. CI 95% của hiệu số là [−0,019; +0,349] — còn chứa 0 (mục 52.5)
- [ ] Nhãn thanh trượt energy trong demo: 0,8 trên thanh ứng với cái người nghe gọi là
      ≈ 0,67. Sửa ở phần hiển thị, **không** đụng tâm nhóm (mục 52.7)
- [ ] Trục valence phụ thuộc mức (dốc +0,269, SD rộng hơn gold 22%) — ghi vào hạn chế;
      một phép dịch không chữa được, và đây cũng là trục yếu hơn nên chưa đụng tới
- [ ] Muốn kết luận được "LLM hơn hay mô hình âm thanh hơn" thì cần thêm bài có cả hai
      nhãn (hiện 114) — hoặc chấp nhận báo cáo là chưa kết luận

- [x] **57. Phân xử ba cấu hình bộ phân loại bằng nhãn gold v3** — `src/mood/cham_cau_hinh_gold.py`
  (11 test). Chấm `chinh_thuc` / `conghe` / `ast` bằng 180 bài nhãn người, đề bài cố định.
  Kết quả: 0/6 cặp loại được 0, |Δρ| ≤ 0,030. **Giữ cấu hình chính thức.** RESULTS mục 57,
  decisions.md 24/12. Đã cập nhật báo cáo LaTeX + slide + script thuyết trình.
