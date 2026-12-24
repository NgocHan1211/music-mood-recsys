# Kết quả module tâm trạng

Mỗi task ghi dưới tiêu đề tương ứng. Mọi số liệu phải đến từ code đã chạy.

## T0. Khởi tạo

Chạy ngày 2026-10-20. Lệnh: `python -m src.mood.io [--sample]`, `python -m pytest tests -q`.

### Môi trường

- Python 3.13.13 (miniconda base). Đã cài đủ `requirements.txt`.
- `lightgbm` 4.7.0 ban đầu import lỗi (thiếu `libomp.dylib`); đã cài `libomp` bằng Homebrew → import được.
  Vậy T3 dùng được LightGBM thật, không cần fallback `HistGradientBoostingClassifier`.

### Dữ liệu

- Chưa có `data/processed/tracks.parquet` của TV1 → đọc `data/raw/Music_Info.csv`
  (copy từ `../Music Info.csv`), tự làm sạch tối thiểu theo `docs/eda_summary.md`.
- CSV có BOM ở đầu → đọc với `encoding="utf-8-sig"`.

### Kết quả `load_tracks()` trên toàn bộ dữ liệu

| Chỉ số | Giá trị | Khớp EDA |
|---|---|---|
| Số bài | 50.683 | có |
| Số cột sau khi đọc | 25 (21 cột gốc + `spotify_id_dup`, `duration_outlier`, `tags_list`, `n_tags`) | — |
| `track_id` trùng | 0 | — |
| Bài thiếu tag | 1.127 (2,22%) | có |
| Số tag khác nhau sau chuẩn hóa | 100 | có |
| Trung bình tag/bài | 3,74 (tính trên bài có tag) — 3,66 nếu tính cả bài thiếu tag | có |
| Bài có tag trùng trong cùng một bài | 0 | — |

Làm sạch tối thiểu đã áp dụng (số lượng đều khớp `docs/eda_summary.md`):

| Lỗi | Số lượng | Xử lý trong code |
|---|---|---|
| `tempo = 0` | 10 bài | gán NaN rồi điền trung vị |
| `time_signature = 0` | 10 bài | gán NaN |
| `year < 1950` | 13 bài | gán NaN |
| `spotify_id` trùng | 18 dòng (9 giá trị) | cờ `spotify_id_dup = True` |
| Thời lượng bất thường | 118 bài | cờ `duration_outlier = True`, loại khỏi tập huấn luyện ở T3 |

Ngưỡng thời lượng bất thường được chọn là **< 30 giây hoặc > 900 giây (15 phút)**, vì đây là
ngưỡng cho ra đúng 118 bài như báo cáo EDA (các ngưỡng khác: 30–600s → 577 bài, 60–600s → 966 bài).

### Bản mẫu (`--sample`)

5.000 bài, `random_state = 42`, lặp lại cho cùng kết quả (có test). Trong bản mẫu: 122 bài thiếu tag,
6 dòng `spotify_id_dup`, 15 bài `duration_outlier`.

### Code đã viết

- `src/mood/config.py`: `load_config()` (đọc `configs/mood_config.yaml`, kiểm tra `groups` khớp `GROUPS`),
  các đường dẫn chuẩn, `GROUPS`, `SEED = 42`.
- `src/mood/io.py`: `parse_tags()` (chữ thường, bỏ khoảng trắng thừa, bỏ tag rỗng và tag trùng, giữ thứ tự),
  `load_tracks(sample)` (ưu tiên parquet của TV1, nếu không thì CSV + làm sạch), CLI `--sample`.
- `tests/test_io.py`: 14 test, **tất cả qua** — chuẩn hóa tag (8 ca), đủ cột hợp đồng,
  `track_id` không trùng, `tags` khớp `tags_list`, các luật làm sạch, bản mẫu lặp lại được.

### Lưu ý cho task sau

- Thời gian đọc toàn bộ CSV ~0,3 giây → không cần cache parquet riêng.
- Tag trong dữ liệu dùng dấu gạch dưới (`alternative_rock`, `hard_rock`), nên tag ứng viên trong
  config có khoảng trắng (`"feel good"`) có thể không tồn tại — T1 phải đối chiếu.

## T1. Kiểm kê tag và rà dữ liệu

Chạy ngày 2026-10-21. Lệnh: `python -m src.mood.tag_audit [--sample]` (chạy bản mẫu trước, rồi toàn bộ 50.683 bài).
Đầu ra: `data/processed/tag_audit.csv`, `data/processed/tag_candidate_check.csv`,
`data/processed/suspect_tracks.csv`, `reports/figures/top30_tags.png`.

### 1.1 Phân loại 100 tag

Thứ tự ưu tiên khi gán category: decade → country → genre → descriptor → emotion → other.
Danh sách `genre` (74 tag) và `descriptor` (7 tag) được bổ sung vào `configs/mood_config.yaml`
từ chính 100 tag có thật; `decade` thêm `oldies`, `country` thêm `polish`, `russian`.

| Loại | Số tag | Số lượt gán | Ví dụ |
|---|---|---|---|
| genre | 74 | 142.304 | rock (10.684), indie (7.287), electronic (6.594) |
| other (mô tả giọng/nhạc cụ/phiên bản) | 7 | 14.072 | female_vocalists (4.517), instrumental (2.354), acoustic (2.043), cover (953) |
| decade | 6 | 11.025 | 80s (2.307), 90s (2.165), oldies (1.422) |
| emotion | 5 | 9.697 | xem bảng dưới |
| country | 8 | 8.215 | british (2.410), american (1.423) |

Hình: `reports/figures/top30_tags.png` (top 30 tag, tô màu theo loại) — trong top 30 chỉ có
**2 tag cảm xúc** (`chillout`, `mellow`).

### 1.2 Tag cảm xúc THẬT CÓ — kết quả quan trọng nhất của T1

Chỉ **5/100 tag** là tag cảm xúc, và cả 5 đều nằm cùng một vùng trên mặt phẳng valence–energy
(valence thấp–trung bình, energy thấp hơn trung bình chung là 0,433 / 0,686):

| Tag | Số bài | valence TB | energy TB | acousticness TB | Nhóm gợi ý |
|---|---|---|---|---|---|
| chillout | 2.655 | 0,383 | 0,523 | 0,358 | thu_gian |
| mellow | 1.901 | 0,357 | 0,437 | 0,477 | thu_gian (+buon) |
| beautiful | 1.825 | 0,293 | 0,463 | 0,451 | mơ hồ (buon / thu_gian) |
| love | 1.680 | 0,408 | 0,564 | 0,326 | mơ hồ (chủ đề lời hát, không phải tâm trạng) |
| chill | 1.636 | 0,419 | 0,528 | 0,364 | thu_gian |

Số bài có ít nhất 1 tag cảm xúc: **6.464 / 50.683 (12,75%)**.

**25 tag ứng viên trong config KHÔNG tồn tại trong dữ liệu:**
aggressive, angry, atmospheric, calm, cheerful, dark, depressing, emotional, energetic, epic,
feel good, fun, happy, heartbreak, heavy, intense, melancholic, melancholy, party, relaxing,
romantic, sad, sexy, upbeat, workout.

Tag ứng viên có tồn tại: `chill`, `chillout`, `mellow` (cảm xúc) và `acoustic`, `ambient`,
`dance` (thực chất là tag mô tả / thể loại). Trong danh sách `ambiguous` chỉ có
`beautiful`, `love`, `psychedelic` tồn tại.

**Hệ quả:** nếu chỉ dùng tag cảm xúc trực tiếp thì phủ theo nhóm là:

| Nhóm | Số bài (chỉ tag cảm xúc) | Đạt `min_tracks_per_group` = 300? |
|---|---|---|
| thu_gian | 4.618 | đạt |
| buon | 1.825 (chỉ nhờ `beautiful`, vốn mơ hồ) | đạt nhưng yếu |
| vui | **0** | KHÔNG |
| nang_dong | **0** | KHÔNG |
| cang_thang | **0** | KHÔNG |

Đây đúng là rủi ro mà `docs/eda_summary.md` đã cảnh báo, và nặng hơn dự kiến: 3/5 nhóm
không có một tag cảm xúc nào. Đây là lý do phải DỪNG và hỏi người dùng trước khi sang T2.

### 1.3 Hồ sơ âm thanh của tag (căn cứ để mở rộng ánh xạ)

Tuy không có tag cảm xúc cho 3 nhóm, nhiều tag **thể loại** lại tách rất rõ trên valence/energy
(trung bình toàn bộ: valence 0,433; energy 0,686):

| Vùng | Tag tiêu biểu (valence / energy) |
|---|---|
| Vui (valence cao) | reggae 0,72/0,64 · ska 0,71/0,79 · funk 0,66/0,68 · dance 0,60/0,78 · hip_hop 0,59/0,70 |
| Căng thẳng (valence thấp, energy rất cao) | metalcore 0,27/0,92 · grindcore 0,21/0,90 · death_metal 0,23/0,91 · hardcore 0,33/0,91 · black_metal 0,20/0,83 |
| Buồn (valence thấp, energy thấp–trung) | dark_ambient 0,16/0,44 · classical 0,20/0,28 · post_rock 0,23/0,56 · piano 0,30/0,39 |
| Thư giãn (energy thấp, acousticness cao) | acoustic 0,40/0,42 · folk 0,42/0,44 · jazz 0,47/0,43 · new_age 0,27/0,40 · ambient 0,25/0,45 |
| Năng động (energy cao, danceability cao) | house 0,51/0,73 · techno 0,43/0,74 · electro 0,51/0,72 · trance 0,39/0,78 |

Nếu cho phép dùng tag thể loại làm **bằng chứng cảm xúc phụ**, phủ theo nhóm (bản phác thảo,
chưa tính mâu thuẫn): vui 7.555 · buon 8.041 · thu_gian 11.044 · nang_dong 7.939 · cang_thang 10.299;
tổng 35.045/50.683 bài (69,1%) có ít nhất một tag dùng được.

### 1.4 Rà bài nghi ghép nhầm phiên bản

Không có `User_Listening_History.csv` trong `data/raw/` nên "50 bài phổ biến nhất" dùng proxy
**số tag/bài** theo `docs/mood_spec.md`. Lưu ý: proxy này yếu — top theo số tag là các nghệ sĩ ít
tên tuổi nhưng được tag kỹ (Chelsea Wolfe, NORA&LEO), không phải bài nhiều người nghe. Khi TV1
đưa dữ liệu lịch sử nghe, nên rà lại theo số người nghe.

Kiểm chứng 2 bài mà EDA nghi ngờ: cả hai **đều có tag `cover`** →
- `Bring Me To Life` — Katherine Jenkins (2012): tags = classical, cover, new_age; valence 0,298 energy 0,563,
  trong khi bản gốc Evanescence (2003) có energy 0,930.
- `Party In The U.S.A.` — The Barden Bellas (2012): tags = soundtrack, cover.

Vậy tag `cover` là tín hiệu chính. Các dấu hiệu đã cài trong `find_suspect_tracks()`:

| Dấu hiệu | Số bài | Mức |
|---|---|---|
| `cover_tag` (có tag `cover`) | 953 | mạnh |
| `name_version` (tên có live/remix/version/remaster/karaoke/tribute) | 285 | mạnh |
| `spotify_id_dup` | 18 | mạnh |
| `duration_outlier` | 118 | mạnh |
| `era_mismatch` (tag thập niên cách năm phát hành > 20 năm) | 2.752 | yếu |
| `title_shared` (trùng tên bài với nghệ sĩ khác) | 1.614 | yếu |
| **Hợp các lý do mạnh** | **1.367 (2,70%)** | loại khỏi huấn luyện ở T3 |
| Tổng số bài bị gắn cờ | 5.263 (10,38%) | ghi vào `suspect_tracks.csv` |

`era_mismatch` bị xếp **yếu** vì nhiễu nhiều: nhạc phát hành 2017 gắn tag `90s`/`80s` thường là
do phong cách (Chelsea Wolfe, That Poppy), không phải bản cover.

Trong 50 bài "phổ biến" theo proxy: 19 bài bị gắn cờ, 8 bài có lý do mạnh (đều là `cover_tag`:
Dorfdisko – Hilferuf, Kool Savas – Keep it Gangsta, NORA&LEO × 4, Krach – Der Brief,
Callaghan – El camino).

### 1.5 Quyết định đã được người dùng xác nhận (2026-10-21)

1. **Nguồn nhãn cho T2:** tag cảm xúc trực tiếp (trọng số 1.0) **+** tag thể loại mang cảm xúc rõ
   (trọng số thấp hơn, ~0.5). Giữ đủ 5 nhóm. Không dùng nhãn luật từ valence/energy vì sẽ tạo
   vòng lặp logic với bộ phân loại (T3) vốn dùng chính các đặc trưng đó.
2. **Tag mơ hồ:** `beautiful` → {buon: 0.5, thu_gian: 0.5}; `love` và `psychedelic` không dùng làm nhãn.

Chi tiết lý do và số liệu: `docs/decisions.md`.

## T2. Nhãn yếu từ tag

Chạy ngày 2026-10-21. Lệnh: `python -m src.mood.labeling [--sample]`.
Đầu ra: `data/processed/track_mood_labels.parquet`, `reports/figures/mood_valence_energy_box.png`.

### 2.1 Bảng trọng số tag → nhóm

Chốt trong `configs/mood_config.yaml`, khối `labeling_tags`: **53 tag** (đều có thật trong dữ liệu,
có test kiểm tra), gồm 4 tag cảm xúc trực tiếp (trọng số 1.0) và 49 tag thể loại/mô tả mang cảm xúc
(trọng số nhân `support_weight = 0.5`). Nhóm gợi ý của mỗi tag dựa trên hồ sơ valence/energy ở mục 1.3.

```
nhãn mềm(bài) = chuẩn hóa( Σ_tag trọng_số(tag → nhóm) )
```

Ví dụ bài có tag `chill` + `metal`: y_thu_gian = 1,0/1,5 = 0,667; y_cang_thang = 0,7×0,5/1,5 = 0,233;
y_nang_dong = 0,3×0,5/1,5 = 0,100.

### 2.2 Xử lý mâu thuẫn và nhãn cứng

- `conflict` = **không nhóm nào trội**: hai nhóm dẫn đầu chênh nhau < `conflict_margin` = 0,2,
  **hoặc** nhóm dẫn đầu dưới `min_label_confidence` = 0,5.
- `mood_label` = nhóm cao nhất, chỉ khi không phải conflict.
- (Bản cài đầu tiên để 102 bài có `label_status = labeled` nhưng `mood_label` rỗng — nhóm đầu
  cách nhóm hai đủ xa nhưng vẫn dưới 0,5. Đã gộp hai điều kiện lại, nay mọi bài `labeled` đều có
  nhãn cứng, có test kiểm tra.)
- Thứ tự ưu tiên `label_status`: `no_emotion_tag` → `suspect` → `conflict` → `labeled`.

### 2.3 Kết quả trên toàn bộ 50.683 bài

| label_status | Số bài | Tỷ lệ |
|---|---|---|
| labeled | 26.752 | 52,78% |
| conflict | 10.089 | 19,91% |
| suspect (lý do mạnh ở T1) | 960 | 1,89% |
| no_emotion_tag | 12.882 | 25,42% |

Tổng số bài có nhãn mềm: 37.801 (74,58%). Các bài `conflict`/`suspect` vẫn có nhãn mềm nhưng
bị loại khỏi tập huấn luyện ở T3.

**Số bài mỗi nhóm (chỉ `labeled`) — mọi nhóm đều đạt `min_tracks_per_group` = 300:**

| Nhóm | Số bài | valence (trung vị) | energy (trung vị) | acousticness (trung vị) | Tag dẫn dắt |
|---|---|---|---|---|---|
| vui | 2.446 | 0,706 | 0,643 | 0,137 | soul (1.138), reggae (990), funk (792), ska (285) |
| buon | 1.413 | 0,228 | 0,624 | 0,082 | post_rock (537), beautiful (423), emo (306), dark_ambient (206) |
| thu_gian | 8.562 | 0,369 | 0,474 | 0,444 | chillout (2.480), folk (2.126), acoustic (1.658), ambient (1.658) |
| nang_dong | 4.012 | 0,530 | 0,829 | 0,011 | dance (1.628), electro (1.156), techno (933), house (738) |
| cang_thang | 10.319 | 0,271 | 0,933 | 0,000 | metal (2.839), death_metal (1.882), heavy_metal (1.724), metalcore (1.660) |

Nhãn mềm trung bình (trên các bài có nhãn): y_vui 0,114 · y_buon 0,145 · y_thu_gian 0,253 ·
y_nang_dong 0,205 · y_cang_thang 0,283.

### 2.4 Nhóm `buon` lúc đầu chỉ có 60 bài — đã xử lý

Với bảng trọng số ban đầu, `buon` chỉ được **60 bài** (< 300) vì không tag nào cho `buon` trọng số
trội: `beautiful`, `dark_ambient`, `doom_metal`, `gothic` đều chia 50/50 với `thu_gian` hoặc
`cang_thang` nên `buon` luôn thua argmax, dù khối lượng nhãn mềm của nó không nhỏ (0,122).

Đã thử 5 phương án trên toàn bộ dữ liệu:

| Phương án | vui | buon | thu_gian | nang_dong | cang_thang | conflict |
|---|---|---|---|---|---|---|
| Trọng số ban đầu | 2.446 | **60** | 9.308 | 4.021 | 10.689 | 10.250 |
| Chỉnh trọng số theo valence (đã chọn) | 2.446 | **1.413** | 8.562 | 4.012 | 10.319 | 10.089 |
| + `min_conf` 0,45 | 2.447 | 1.448 | 8.589 | 4.015 | 10.338 | 9.987 |
| + `conflict_margin` 0,1 | 3.727 | 2.408 | 9.778 | 5.229 | 10.826 | 4.259 |
| Chỉ nới ngưỡng, giữ trọng số cũ | 3.736 | 755 | 11.152 | 5.249 | 11.482 | 4.046 |

**Đã chọn: chỉnh trọng số, giữ nguyên ngưỡng** (người dùng duyệt 2026-10-21). Các tag được chỉnh,
tất cả đều theo hướng "valence càng thấp thì càng nghiêng về buon":
`dark_ambient` 0,5→0,7 (valence 0,16 — thấp nhất toàn bộ, energy chỉ 0,44 nên u ám hơn là gắt) ·
`post_rock` 0,6→0,8 (valence 0,23) · `beautiful` 0,5→0,7 (valence 0,29 — thấp nhất trong 5 tag cảm xúc) ·
`emo` 0,6→0,7 · `doom_metal`, `gothic` 0,5→0,6 · `classical`, `piano` 0,4→0,5 ·
`gothic_metal`, `symphonic_metal` 0,4→0,5 · `mellow`, `new_age` 0,2→0,3.

### 2.5 Kiểm định Kruskal–Wallis (M8 câu hỏi 1)

Trên 26.752 bài `labeled`, so sánh phân phối đặc trưng giữa 5 nhóm:

| Đặc trưng | H | p-value |
|---|---|---|
| acousticness | 13.660 | < 1e-300 |
| energy | 12.369 | < 1e-300 |
| danceability | 8.868 | < 1e-300 |
| loudness | 8.050 | < 1e-300 |
| valence | 4.819 | < 1e-300 |

Cả 5 đặc trưng đều khác nhau có ý nghĩa giữa các nhóm. Đáng chú ý: **energy và acousticness tách
nhóm mạnh hơn valence** (H gấp 2,5–2,8 lần), tức thanh kéo chỉ dùng (valence, energy) như bản
baseline đã bỏ sót thông tin — đây là bằng chứng đầu tiên ủng hộ cải tiến M3.

Hình `reports/figures/mood_valence_energy_box.png` (boxplot valence và energy theo nhóm).

### 2.6 Hạn chế của nhãn T2 (ghi vào báo cáo cuối)

1. **`buon` và `cang_thang` gần như trùng nhau về valence** (trung vị 0,228 vs 0,271), chỉ tách rõ
   ở energy (0,624 vs 0,933). Lý do: nguồn nhãn của `buon` là post_rock/emo/doom/gothic — nhạc
   trầm buồn nhưng **mạnh**, không phải ballad nhẹ. Bộ tag này không có tag nào cho nhạc buồn nhẹ.
2. **Mất cân bằng nhóm:** `cang_thang` (10.319) gấp 7,3 lần `buon` (1.413) → T3 phải dùng
   `class_weight` cân bằng và báo cáo F1 từng nhóm, không chỉ accuracy.
3. **19,91% bài bị `conflict`**, chủ yếu do tag thể loại kéo về hai nhóm ngang nhau.
4. **25,42% bài không có tag nào dùng được** → đây chính là phần mà bộ phân loại T3 phải suy ra.
5. Nhãn của `vui` phụ thuộc nhiều vào `soul` (1.138/2.446 bài) — nếu tag `soul` bị hiểu sai thì
   nhóm `vui` bị lệch theo.

### 2.7 Test

`tests/test_labeling.py` — 7 test, tất cả qua (tổng cả module: **21 test**):
tag trong bảng trọng số đều có thật và tổng trọng số = 1; nhãn mềm tổng = 1 và không NaN một phần;
bài `no_emotion_tag` có nhãn NaN; ví dụ tính tay `chill` + `metal`; luật conflict và ngưỡng tự tin;
giá trị `label_status` hợp lệ; mọi nhóm đạt `min_tracks_per_group` trên toàn bộ dữ liệu.

## T3. Bộ phân loại

Chạy ngày 2026-10-23. Lệnh: `python -m src.mood.train_classifier [--sample]`.
Tập huấn luyện: **26.752 bài** `labeled` (loại `conflict`, `suspect`, `no_emotion_tag`),
5.314 nghệ sĩ, 12 đặc trưng. Chia fold: **GroupKFold 5 fold theo `artist`**.

### 3.1 Đặc trưng (M3)

`valence, energy, danceability, acousticness, instrumentalness, speechiness, liveness,
loudness, tempo, mode` + `key` mã hóa **sin/cos** (key là biến vòng: key 11 và key 0 phải gần
nhau — có test kiểm tra). **Không** dùng `tags` (nguồn sinh nhãn → rò rỉ), `genre` hay `artist`;
có test chặn.

### 3.2 So sánh 4 mô hình (out-of-fold, 26.752 bài)

| Mô hình | Số đặc trưng | macro-F1 | accuracy | log-loss | F1 vui | F1 buon | F1 thu_gian | F1 nang_dong | F1 cang_thang |
|---|---|---|---|---|---|---|---|---|---|
| baseline_ve (tọa độ tự đặt) | 2 | 0,363 | 0,440 | 2,374 | 0,374 | 0,170 | 0,309 | 0,273 | 0,689 |
| logreg_ve | 2 | 0,441 | 0,524 | 1,201 | 0,409 | 0,195 | 0,544 | 0,324 | 0,736 |
| logreg_full | 12 | 0,516 | 0,595 | 1,042 | 0,463 | 0,241 | 0,577 | 0,505 | 0,793 |
| **gbm_full** (LightGBM) | 12 | **0,571** | 0,677 | **0,859** | 0,505 | 0,239 | 0,702 | 0,588 | 0,822 |

Mọi mô hình dùng `class_weight="balanced"` vì nhãn lệch 7,3:1 (xem T2).
`baseline_ve` là bản gốc cần cải tiến: gán nhóm theo khoảng cách Euclid tới tọa độ tự đặt tay,
xác suất = softmax của −d²/2σ² để so được log-loss.

**Trả lời M8:**
- **Câu 3 (bộ phân loại so với baseline tọa độ tự đặt):** macro-F1 **0,363 → 0,571**, tăng **57%**
  tương đối. Accuracy 0,440 → 0,677.
- **Câu 2 (thêm đặc trưng ngoài valence/energy):** macro-F1 **0,441 → 0,516** với cùng Logistic
  Regression (+17% tương đối), và lên 0,571 với LightGBM. Riêng nhóm `nang_dong` tăng mạnh nhất:
  F1 0,324 → 0,505 → 0,588.

### 3.3 Ma trận nhầm lẫn (gbm_full)

`reports/figures/confusion_gbm_full.png` (chuẩn hóa theo hàng). Chéo chính:
vui 0,58 · buon **0,29** · thu_gian 0,67 · nang_dong 0,62 · cang_thang 0,78.

Nhóm `buon` bị nhầm sang `thu_gian` (0,37) và `cang_thang` (0,22) — đúng như hạn chế đã nêu ở
mục 2.6: nguồn nhãn của `buon` là post_rock/emo/doom/gothic, tức nhạc buồn nhưng **mạnh**, nên nó
nằm chen giữa hai nhóm kia trên mặt phẳng valence–energy.

### 3.4 Hiệu chỉnh xác suất — đã chọn KHÔNG hiệu chỉnh

| Cách | macro-F1 | accuracy | log-loss | ECE | F1 vui | **F1 buon** | F1 thu_gian | F1 nang_dong | F1 cang_thang |
|---|---|---|---|---|---|---|---|---|---|
| **none (đã chọn)** | **0,571** | 0,677 | 0,859 | **0,041** | 0,505 | **0,239** | 0,702 | 0,588 | 0,822 |
| isotonic | 0,523 | 0,715 | 0,805 | 0,047 | 0,446 | **0,007** | 0,748 | 0,579 | 0,833 |
| sigmoid | 0,523 | 0,716 | 0,803 | 0,055 | 0,450 | **0,006** | 0,749 | 0,579 | 0,832 |

Cả hai cách hiệu chỉnh đều **xóa sổ nhóm `buon`** (F1 0,007 và 0,006 — gần như không bao giờ được
dự đoán), vì chúng hiệu chỉnh theo tần suất thực tế nên triệt tiêu tác dụng của
`class_weight="balanced"` với nhóm nhỏ nhất. Đổi lại chỉ được log-loss nhỉnh hơn (0,859 → 0,803)
còn **ECE lại xấu đi** (0,041 → 0,047 / 0,055). Vì ECE của mô hình gốc đã tốt sẵn, chọn **không
hiệu chỉnh**. Đây là thay đổi so với `mood_spec.md` M3 — ghi trong `docs/decisions.md`.

`reports/figures/reliability.png`: mô hình gốc hơi quá tự tin một cách đều đặn, isotonic chỉnh
quá tay thành thiếu tự tin ở vùng xác suất cao.

### 3.5 Permutation importance — trả lời "ngoài valence/energy, đặc trưng nào mang cảm xúc"

Đo bằng mức giảm macro-F1 khi xáo trộn từng đặc trưng (fold đầu, 5 lần lặp):

| Đặc trưng | Mức giảm macro-F1 |
|---|---|
| **acousticness** | 0,1011 |
| **danceability** | 0,0994 |
| energy | 0,0608 |
| valence | 0,0399 |
| instrumentalness | 0,0377 |
| tempo | 0,0352 |
| speechiness | 0,0185 |
| loudness | 0,0145 |
| liveness | 0,0035 |
| key_sin / mode / key_cos | ≈ 0 |

**acousticness và danceability quan trọng hơn cả energy, và gấp 2,5 lần valence** — tức hai trục
của thanh kéo cũ (valence, energy) không phải là hai đặc trưng mang cảm xúc mạnh nhất. Kết quả này
khớp với kiểm định Kruskal–Wallis ở mục 2.5 (acousticness H lớn nhất, valence nhỏ nhất).
`key` và `mode` gần như vô dụng — trưởng/thứ không giúp đoán tâm trạng trong bộ dữ liệu này.

### 3.6 Mô hình cuối

LightGBM (`n_estimators=400`, `learning_rate=0.05`, `num_leaves=31`, `class_weight="balanced"`,
`random_state=42`), huấn luyện trên toàn bộ 26.752 bài có nhãn, lưu ở `models/mood_classifier.joblib`
kèm danh sách cột đặc trưng. Không có cảnh báo macro-F1 < 0,3.

### 3.7 Lỗi đã sửa trong lúc làm

`log_loss` của scikit-learn sắp nhãn theo thứ tự chữ cái, trong khi ma trận xác suất của ta xếp
theo `GROUPS`. Bản đầu truyền thẳng `labels=GROUPS` nên log-loss bị tính sai hoàn toàn
(gbm_full ra 8,220 dù accuracy 0,683). Đã xếp lại cột trước khi tính và thêm test
`test_log_loss_column_order`.

## T4. Hồ sơ tâm trạng và không gian tâm trạng

Chạy ngày 2026-10-23. Lệnh: `python -m src.mood.predict`, `python -m src.mood.mood_space`.
Đầu ra: `data/processed/track_mood.parquet`, `data/processed/mood_centroids.json`,
`reports/figures/mood_space.png`.

### 4.1 Hồ sơ tâm trạng cho mọi bài (`track_mood.parquet`)

Bài có nhãn tag sạch (`label_status = labeled`): trộn nhãn tag với dự đoán mô hình theo
`predict.tag_weight = 0.7` (70% nhãn người nghe, 30% mô hình), `mood_source = tag`.
Bài còn lại (kể cả `conflict`, `suspect`, `no_emotion_tag`): hoàn toàn từ mô hình,
`mood_source = model`.

| | Số bài |
|---|---|
| Tổng | 50.683 (mỗi bài đúng 1 dòng, tổng xác suất = 1 — có test) |
| `mood_source = tag` | 26.752 (52,8%) |
| `mood_source = model` | 23.931 (47,2%) |

Phân bố `mood_pred`: thu_gian 15.806 (31,2%) · cang_thang 15.884 (31,3%) · nang_dong 7.823 (15,4%) ·
vui 6.552 (12,9%) · buon 4.618 (9,1%).
Độ tự tin trung bình 0,696 — bài có nhãn tag 0,768, bài mô hình suy ra 0,616 (hợp lý: mô hình
thận trọng hơn ở phần dữ liệu không có bằng chứng từ người nghe).

**Nhóm `buon` được "cứu" ở bước này:** từ 1.413 bài có nhãn tag lên 4.618 bài có hồ sơ tâm trạng,
nhờ mô hình suy ra từ âm thanh cho các bài không có tag — đây chính là tác dụng của cải tiến M3.

### 4.2 Không gian tâm trạng học từ dữ liệu (`mood_centroids.json`)

Tâm và hiệp phương sai của (valence, energy), trọng số theo xác suất nhãn, tính **trên 26.752 bài
có nhãn từ tag** (đúng M4). So với tọa độ tự đặt tay của bản baseline:

| Nhóm | Tâm học được | Tọa độ tự đặt | Khoảng cách lệch | n |
|---|---|---|---|---|
| vui | (0,653; 0,643) | (0,80; 0,75) | 0,182 | 2.465 |
| buon | (0,310; **0,589**) | (0,20; **0,30**) | **0,309** | 1.415 |
| thu_gian | (0,402; 0,478) | (0,60; 0,30) | **0,266** | 8.551 |
| nang_dong | (0,490; 0,795) | (0,60; 0,90) | 0,152 | 4.008 |
| cang_thang | (0,295; 0,876) | (0,25; 0,85) | 0,052 | 10.313 |

**Hai điểm tự đặt sai nhiều nhất:**
- `buon`: tự đặt energy 0,30 nhưng thực tế **0,589** — nhạc mà người nghe gắn tag buồn trong bộ này
  không hề yên tĩnh (post_rock, emo, doom metal).
- `thu_gian`: tự đặt valence 0,60 nhưng thực tế **0,402** — nhạc thư giãn ở đây trầm hơn là tươi.

Chỉ `cang_thang` là đặt gần đúng (lệch 0,052).

Độ lệch chuẩn và tương quan mỗi nhóm (dùng cho ellipse và khoảng cách Mahalanobis ở M5):

| Nhóm | sd valence | sd energy | tương quan |
|---|---|---|---|
| vui | 0,229 | 0,195 | +0,233 |
| buon | 0,222 | 0,265 | +0,322 |
| thu_gian | 0,249 | 0,237 | +0,430 |
| nang_dong | 0,257 | 0,169 | +0,041 |
| cang_thang | 0,195 | 0,163 | −0,004 |

Hình `reports/figures/mood_space.png`: scatter 5 nhóm + ellipse 1σ + mũi tên từ điểm tự đặt cũ
tới tâm học được.

**Lưu ý phương pháp:** nếu tính tâm trên **mọi** bài (kể cả bài mô hình suy ra) thì các tâm bị kéo
về trung bình chung, ví dụ `cang_thang` (0,295; 0,876) → (0,332; 0,861), `nang_dong` valence
0,490 → 0,532. Vì vậy chỉ dùng bài có nhãn từ tag, đúng như `mood_spec.md` M4 yêu cầu.

### 4.3 Thử thanh kéo

`group_probabilities(valence, energy)` trả về phân phối trên 5 nhóm (Gaussian, chuẩn hóa):

| Điểm thanh kéo | Hai nhóm cao nhất |
|---|---|
| (0,8; 0,8) | vui 46%, nang_dong 34% |
| (0,2; 0,3) | thu_gian 52%, buon 41% |
| (0,5; 0,4) | thu_gian 44%, vui 29% |
| (0,3; 0,9) | cang_thang 55%, nang_dong 25% |

Có test kiểm tra: đặt thanh kéo đúng tại tâm của nhóm nào thì nhóm đó phải có xác suất cao nhất.

### 4.4 Test

`tests/test_predict.py` — 8 test: đúng cột hợp đồng, mỗi bài 1 dòng, tổng xác suất = 1,
`mood_pred` khớp argmax, giá trị `mood_source` hợp lệ, trọng số trộn tag/mô hình,
hiệp phương sai có trọng số khớp công thức thường, hiệp phương sai xác định dương,
thanh kéo trả về phân phối hợp lệ. Tổng toàn module: **41 test, tất cả qua**.

## T5. API cho TV2

Chạy ngày 2026-10-23. Code: `src/mood/api.py`. Test: `tests/test_api.py`.

### 5.1 Các hàm đã cài (đúng chữ ký trong `docs/data_contracts.md`)

| Hàm | Trạng thái | Ghi chú |
|---|---|---|
| `load_mood_profiles()` | xong | đọc `track_mood.parquet`, index = `track_id`, có cache |
| `quick_mood(code)` | xong | trả **tâm học được** của nhóm (M4), không phải tọa độ tự đặt |
| `slider_to_mood(valence, energy)` | xong | Gaussian trên 5 nhóm, tổng = 1 |
| `mood_scores(track_ids, valence, energy, lam)` | xong | công thức M5 |
| `user_mood_target(...)` | `NotImplementedError` | làm ở T6 |
| `mood_journey(...)` | `NotImplementedError` | làm ở T7 (tùy chọn) |

### 5.2 Công thức điểm hợp tâm trạng (M5)

```
p_target(s) = Σ_m w_m · P(m | s)        w_m = slider_to_mood(v, e), P(m|s) từ track_mood.parquet
prox(s)     = exp(−d² / 2σ²)            d = khoảng cách Euclid từ (valence, energy) của bài tới (v, e)
mood_score  = λ · p_target + (1 − λ) · prox        λ = 0,6; σ = 0,15 (config)
```

Nhờ vậy thanh kéo vẫn tinh chỉnh liên tục được (phần `prox`), nhưng điểm không chỉ phụ thuộc
2 con số valence/energy (phần `p_target` dùng cả 12 đặc trưng thông qua bộ phân loại).

### 5.3 Tốc độ và kiểm tra

- `mood_scores` cho **20.000 bài: 23 ms** (yêu cầu hợp đồng < 1 giây). Lần gọi sau chỉ 1 ms nhờ
  cache bảng tra `track_id → dòng`.
- `quick_mood` trả đúng tâm trong `mood_centroids.json` (có test so khớp).
- Đặt thanh kéo tại tâm nhóm nào thì nhóm đó có xác suất cao nhất (test cho cả 5 nhóm).
- Bài `cang_thang` có điểm trung bình cao hơn bài `thu_gian` khi thanh kéo ở `cang_thang` (test).
- `lam = 1` chỉ dùng xác suất nhóm, `lam = 0` chỉ dùng độ gần; mặc định là tổ hợp đúng theo λ (test).
- Bài không có trong hồ sơ: trả 0 kèm `UserWarning` (test).

`tests/test_api.py` — 12 test. Tổng toàn module: **53 test, tất cả qua**.

### 5.4 Lưu ý gửi TV2

Thang điểm thực tế của `mood_scores` nằm trong khoảng ~0,02–0,65 chứ không trải hết [0, 1], vì
xác suất nhóm của điểm thanh kéo luôn bị chia cho 5 nhóm. Khi trộn
`score = α × hợp_gu + (1 − α) × hợp_tâm_trạng`, nên chuẩn hóa hai vế (ví dụ min-max trên tập ứng
viên) để α đúng nghĩa là tỷ trọng. Ví dụ dùng đầy đủ đã ghi trong `README.md`.

## T6. Cá nhân hóa và đánh giá trên lịch sử nghe thật

Chạy ngày 2026-10-23. Lệnh: `python -m src.mood.evaluate_mood --n-users 2000`.
Đầu ra: `data/processed/mood_eval.csv`, `mood_eval_summary.csv`, `reports/figures/mood_eval.png`.

### 6.1 Cá nhân hóa mục tiêu tâm trạng (`user_mood_target`)

Lấy các bài user đã nghe có P(nhóm | bài) ≥ `min_prob` = 0,5, tính tâm (valence, energy) có
trọng số theo playcount, rồi co về tâm chung:

```
mu' = (n · mu_user + k · mu_chung) / (n + k),   k = shrinkage_k = 10
```

User không có bài nào thuộc nhóm → trả về đúng tâm chung (có test). Càng ít bài thì tâm cá nhân
càng gần tâm chung (có test).

### 6.2 Giao thức đánh giá

Không có file chia user của TV1 nên tự chia theo workflow chung:

| Tham số | Giá trị |
|---|---|
| Lọc 10/10 | user ≥ 10 bài, bài ≥ 10 người nghe → 7.051.696 dòng, 290.898 user, 24.286 bài |
| playcount | cắt ở 60 |
| User test | 20% (seed 42), lấy mẫu **2.000 user** để chạy cho kịp; 1.269 user đủ điều kiện |
| Che | 30% số bài mỗi user test |
| Trường hợp đánh giá | mỗi (user, nhóm m) có ≥ 3 bài bị che thuộc m → **1.890 trường hợp** |
| Ứng viên | bài bị che + 1.000 bài user chưa nghe lấy ngẫu nhiên (~1.012 bài/lượt) |
| Xếp hạng | theo `api.mood_scores` với điểm mục tiêu của từng cách |

### 6.3 Kết quả — so sánh 3 cách đặt mục tiêu

| Cách đặt mục tiêu | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---|---|---|---|
| Tọa độ tự đặt (baseline) | 0,0365 | 0,0280 | 0,0622 | 0,0382 |
| Tâm học được (M4) | 0,0315 | 0,0239 | 0,0635 | 0,0368 |
| **Tâm cá nhân (M6)** | **0,0390** | **0,0292** | **0,0701** | **0,0417** |

**Trả lời M8 câu 4:** cá nhân hóa **có** cải thiện: Recall@20 +12,6% và NDCG@20 +9,2% so với tọa độ
tự đặt, và là cách duy nhất tốt hơn baseline ở **cả 4 chỉ số**.

**Kết quả không thuận chiều, phải nói rõ:** tâm học được (M4) **không** tốt hơn tọa độ tự đặt một
cách chắc chắn — chỉ hơn ở Recall@20 (+2,0%), còn **thua** ở Recall@10 (−13,7%) và NDCG@20 (−3,7%).

Nhìn theo từng nhóm mới thấy lý do (Recall@20):

| Nhóm | Tọa độ tự đặt | Tâm học được | Tâm cá nhân |
|---|---|---|---|
| vui | **0,1932** | 0,1380 | 0,1575 |
| buon | 0,0011 | **0,0603** | 0,0514 |
| thu_gian | 0,0431 | 0,0613 | **0,0626** |
| nang_dong | **0,1055** | 0,0558 | 0,0768 |
| cang_thang | 0,0446 | 0,0495 | **0,0567** |

- Với `buon`, tọa độ tự đặt gần như **vô dụng** (Recall@20 = 0,0011) vì nó đặt ở (0,20; 0,30) trong
  khi nhạc buồn thật nằm ở (0,310; **0,589**) — tâm học được tăng Recall lên **55 lần**.
- Ngược lại, với `vui` và `nang_dong`, tọa độ tự đặt lại **tốt hơn**. Lý do: điểm tự đặt nằm ở góc
  cực đoan (0,80; 0,75) và (0,60; 0,90), mà thành phần `prox` trong `mood_score` ưu tiên bài gần
  điểm mục tiêu, nên nó kéo lên các bài cực đoan — vốn đúng là các bài được gán nhãn `vui`/
  `nang_dong`. Tâm học được bị co về giữa (0,653; 0,643) nên xếp hạng các bài trung tính lên cao.
- Cá nhân hóa **sửa được một phần** chỗ hụt này: ở `vui` nó kéo Recall từ 0,1380 lên 0,1575,
  ở `nang_dong` từ 0,0558 lên 0,0768, đồng thời vẫn giữ lợi thế ở `buon`, `thu_gian`, `cang_thang`.

Hình: `reports/figures/mood_eval.png`.

### 6.4 Hạn chế của đánh giá này (phải ghi trong báo cáo cuối)

1. **Có yếu tố vòng lặp:** "bài bị che thuộc nhóm m" được xác định bằng chính `mood_pred` của
   module này. Vậy phép đo trả lời câu "xếp hạng có khớp nhãn của chính mình không" trên tập ứng
   viên thật của user, chứ không phải "người dùng có thấy đúng tâm trạng không". Muốn đo đúng nghĩa
   thì cần nhãn tâm trạng do người gán, bộ dữ liệu này không có.
2. Chỉ dùng **2.000/58.179 user test** (1.269 user đủ điều kiện) để chạy kịp; ứng viên là 1.000 bài
   ngẫu nhiên chưa nghe chứ không phải toàn bộ bài chưa nghe — cả hai đều đã ghi rõ ở mục 6.2.
3. Chỉ đánh giá **riêng phần tâm trạng**, không có ALS. Điểm tuyệt đối vì vậy thấp (Recall@20 ≈ 0,07)
   và không so sánh được với số của TV1; chỉ dùng để so 3 cách đặt mục tiêu với nhau.
4. Giá trị tuyệt đối thấp còn vì mỗi lượt có ~1.012 ứng viên mà chỉ 3–10 bài là đúng.

### 6.5 Test

`tests/test_evaluate.py` — 10 test: công thức Recall@k và NDCG@k, chia user lặp lại được, che bài
đúng tỷ lệ và không chồng lấn, shrinkage (ít bài → gần tâm chung), rơi về tâm chung khi user không
có bài thuộc nhóm, trọng số playcount đổi được tâm, bài dưới `min_prob` bị bỏ qua, ba cách đặt mục
tiêu cho ba điểm khác nhau. Tổng toàn module: **64 test, tất cả qua**.

## T7. Hành trình cảm xúc (tùy chọn)

Chạy ngày 2026-10-23. Lệnh: `python -m src.mood.journey [--start buon --end vui --steps 8]`.
Code: `api.mood_journey()` + `src/mood/journey.py`.
Đầu ra: `data/processed/mood_journey_example.csv`, `reports/figures/mood_journey.png`.

### 7.1 Cách làm

`mood_journey(start, end, n_steps)` nội suy tuyến tính `n_steps` điểm trên mặt phẳng
(valence, energy), gồm cả hai đầu mút. Mỗi điểm gọi `api.mood_scores` trên toàn bộ 50.683 bài và
lấy bài điểm cao nhất **chưa được chọn**, nên playlist không lặp bài.

### 7.2 Ví dụ: buồn → vui, 8 bước

Từ tâm học được của `buon` (0,310; 0,589) tới tâm của `vui` (0,653; 0,643):

| Bước | Điểm mục tiêu | Bài được chọn | valence | energy | mood_pred |
|---|---|---|---|---|---|
| 1 | (0,310; 0,589) | Earwig Town — Chairlift | 0,321 | 0,578 | buon |
| 2 | (0,359; 0,597) | Batcat — Mogwai | 0,355 | 0,607 | buon |
| 3 | (0,408; 0,605) | Just Another — Pete Yorn | 0,413 | 0,598 | thu_gian |
| 4 | (0,457; 0,612) | Sweet Lullaby — Deep Forest | 0,461 | 0,615 | thu_gian |
| 5 | (0,506; 0,620) | Light My Fire (Live) — Massive Attack | 0,502 | 0,613 | vui |
| 6 | (0,555; 0,628) | Ring The Alarm — Tenor Saw | 0,554 | 0,645 | vui |
| 7 | (0,604; 0,635) | Pro Lover — Usher | 0,610 | 0,620 | vui |
| 8 | (0,653; 0,643) | Love Me Down — Britney Spears | 0,658 | 0,645 | vui |

valence đi từ 0,321 lên 0,658, energy giữ gần như không đổi (0,578 → 0,645). Nhóm dự đoán chuyển
dần **buon → thu_gian → vui**, không nhảy cóc. Mỗi bài chọn được đều cách điểm mục tiêu dưới 0,02
trên cả hai trục.

Hình `reports/figures/mood_journey.png`: đường mục tiêu (nét đứt) và các bài được chọn (chấm đỏ)
trên nền scatter 5 nhóm.

### 7.3 Vì sao tính năng này đáng kể cho đồ án

Đây là việc mà cách làm cũ (lọc bài theo nhãn tâm trạng có sẵn) không làm được: nó cần một **không
gian tâm trạng liên tục** (M4) và một **hàm chấm điểm liên tục** (M5). Chính là hướng mà giảng viên
góp ý — xử lý đầu vào tâm trạng phải phức tạp hơn, không chỉ chọn bài theo nhãn.

### 7.4 Hạn chế

- Đường đi là **đoạn thẳng** trên (valence, energy). Vùng giữa hai nhóm có thể thưa bài; ở ví dụ
  trên thì không, nhưng với cặp xa nhau như `thu_gian` → `cang_thang` thì các bước giữa có thể rơi
  vào vùng ít bài.
- Chỉ xét độ hợp tâm trạng, **chưa tính độ hợp gu**. Khi ghép với ALS của TV2, nên chấm
  `α × hợp_gu + (1 − α) × mood_score` tại từng điểm thay vì chỉ dùng `mood_score`.

### 7.5 Test

`tests/test_journey.py` — 5 test: đúng hai đầu mút và số điểm, các bước cách đều nhau, valence đơn
điệu và nằm trong khoảng hai đầu, `n_steps < 2` báo lỗi, playlist không trùng bài và mỗi bài cách
điểm mục tiêu dưới 0,15. Tổng toàn module: **69 test, tất cả qua**.

## T8. Tổng kết

Viết ngày 2026-10-23. Mọi số liệu dưới đây lấy từ các file do code sinh ra:
`model_comparison.csv`, `calibration_comparison.csv`, `mood_eval_summary.csv`,
`permutation_importance.csv`, `track_mood_labels.parquet`, `track_mood.parquet`,
`mood_centroids.json`.

### 8.1 Bốn câu hỏi của M8

#### Câu 1. Valence/energy có tách được các nhóm không?

**Có, nhưng valence là đặc trưng tách nhóm YẾU NHẤT trong năm đặc trưng được kiểm định.**

Kruskal–Wallis trên 26.752 bài có nhãn (tất cả p < 1e-300):

| Đặc trưng | H |
|---|---|
| acousticness | 13.660 |
| energy | 12.369 |
| danceability | 8.868 |
| loudness | 8.050 |
| **valence** | **4.819** |

Boxplot (`mood_valence_energy_box.png`) cho thấy `buon` và `cang_thang` gần như trùng nhau về
valence (trung vị 0,228 vs 0,271) và chỉ tách được nhờ energy (0,624 vs 0,933). Nói cách khác,
hai trục của thanh kéo ban đầu **không đủ** để phân biệt 5 nhóm.

#### Câu 2. Thêm đặc trưng khác cải thiện bao nhiêu so với chỉ valence/energy?

**Cải thiện rõ: macro-F1 +17% với cùng một thuật toán, +29% nếu đổi sang LightGBM.**

| Mô hình | Đặc trưng | macro-F1 | So với `logreg_ve` |
|---|---|---|---|
| logreg_ve | 2 | 0,4414 | — |
| logreg_full | 12 | 0,5159 | **+16,9%** |
| gbm_full | 12 | 0,5711 | **+29,4%** |

Nhóm hưởng lợi nhiều nhất là `nang_dong` (F1 0,324 → 0,505 → 0,588) và `thu_gian`
(0,544 → 0,577 → 0,702).

Permutation importance giải thích vì sao: **acousticness (0,1011) và danceability (0,0994) quan
trọng hơn energy (0,0608) và gấp 2,5 lần valence (0,0399)**. `key` và `mode` gần như vô dụng.
Khớp đúng với kết quả Kruskal–Wallis ở câu 1.

#### Câu 3. Bộ phân loại so với baseline tọa độ tự đặt?

**Hơn 57% về macro-F1.**

| Mô hình | macro-F1 | accuracy | log-loss |
|---|---|---|---|
| baseline_ve (tọa độ tự đặt) | 0,3628 | 0,4399 | 2,3744 |
| **gbm_full** | **0,5711** | **0,6771** | **0,8585** |
| Chênh lệch | **+57,4%** | +53,9% | −63,8% |

Đánh giá bằng GroupKFold 5 fold theo `artist` nên cùng một nghệ sĩ không nằm ở cả train và test.

#### Câu 4. Cá nhân hóa có cải thiện đánh giá trên lịch sử nghe thật không?

**Có. Đây là cách duy nhất tốt hơn baseline ở cả 4 chỉ số.** 1.890 cặp (user, nhóm) từ 1.269 user test:

| Cách đặt mục tiêu | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---|---|---|---|
| Tọa độ tự đặt | 0,0365 | 0,0280 | 0,0622 | 0,0382 |
| Tâm học được (M4) | 0,0315 | 0,0239 | 0,0635 | 0,0368 |
| **Tâm cá nhân (M6)** | **0,0390** | **0,0292** | **0,0701** | **0,0417** |
| Cá nhân vs tự đặt | +6,8% | +4,3% | **+12,6%** | **+9,2%** |

**Nói thẳng phần không thuận chiều:** riêng tâm học được (M4) **chưa chắc** tốt hơn tọa độ tự đặt —
hơn ở Recall@20 (+2,0%) nhưng thua ở Recall@10 (−13,7%) và NDCG@20 (−3,7%). Nguyên nhân đã phân
tích ở mục 6.3: với `vui` và `nang_dong`, điểm tự đặt nằm ở góc cực đoan nên thành phần `prox` của
`mood_score` kéo đúng các bài cực đoan lên; còn tâm học được bị co về giữa. Bù lại, với `buon` thì
tọa độ tự đặt gần như vô dụng (Recall@20 = 0,0011 so với 0,0603 — **gấp 55 lần**).

### 8.2 Năm cải tiến so với bản gốc — đã làm được gì

| # | Cải tiến | Trạng thái | Bằng chứng |
|---|---|---|---|
| 1 | Nhãn mềm từ tag người nghe, có xử lý mâu thuẫn | xong | 37.801 bài có nhãn mềm, 26.752 nhãn cứng, 10.089 `conflict` được loại |
| 2 | Bộ phân loại suy ra tâm trạng cho bài không có tag | xong | macro-F1 0,5711 vs 0,3628 của baseline; 23.931 bài được mô hình gán hồ sơ |
| 3 | Vị trí nhóm trên thanh kéo học từ dữ liệu | xong | `mood_centroids.json`; `buon` lệch 0,309 và `thu_gian` lệch 0,266 so với điểm tự đặt |
| 4 | Điểm hợp tâm trạng kết hợp xác suất nhóm và độ gần | xong | `api.mood_scores`, 20.000 bài trong 23 ms |
| 5 | Cá nhân hóa mục tiêu theo từng người, đánh giá dữ liệu thật | xong | Recall@20 +12,6% trên 1.890 cặp (user, nhóm) |
| (+) | Hành trình cảm xúc (tùy chọn M7) | xong | playlist buồn → vui 8 bước, nhóm chuyển buon → thu_gian → vui |

### 8.3 Hạn chế — phải nói rõ khi bảo vệ

1. **Nhãn là nhãn yếu, không phải nhãn người gán.** Không ai trong bộ dữ liệu nói "bài này vui";
   nhãn được suy ra từ tag Last.fm theo bảng trọng số do nhóm tự đặt.
2. **Chỉ có 5/100 tag là tag cảm xúc thật** (chillout, mellow, beautiful, love, chill) và cả 5 nằm
   cùng một vùng valence–energy. 25 tag ứng viên như happy, sad, angry, energetic **không tồn tại**
   trong dữ liệu.
3. **Ba trong năm nhóm (`vui`, `nang_dong`, `cang_thang`) không có một tag cảm xúc nào** — nhãn của
   chúng hoàn toàn dựa trên **tag thể loại** (reggae/ska/funk → vui; house/techno/dance → nang_dong;
   metalcore/death_metal/hardcore → cang_thang) với trọng số 0,5. Đây là giả định mạnh nhất của
   toàn module: *thể loại nói lên cảm xúc*. Nhóm `buon` cũng chỉ còn `beautiful` là tag cảm xúc
   trực tiếp, phần lớn dựa vào post_rock/emo/doom/gothic.
4. **Không nhóm nào dùng "nhãn luật" từ valence/energy.** Phương án này đã bị loại ở T1 vì sẽ tạo
   vòng lặp logic với bộ phân loại (nhãn sinh từ valence rồi lại học từ valence).
5. **Nhóm `buon` yếu nhất:** F1 chỉ 0,2385, bị nhầm sang `thu_gian` (0,37) và `cang_thang` (0,22).
   Vì nguồn nhãn của nó là nhạc buồn nhưng **mạnh** (post_rock, emo, doom metal) nên nó không nằm
   ở góc "trầm và yên" như trực giác. Bộ tag này không có tag nào cho nhạc buồn nhẹ.
6. **Mất cân bằng nhóm 7,3:1** (cang_thang 10.319 vs buon 1.413) → phải dùng `class_weight` cân bằng
   và đọc macro-F1 thay vì accuracy.
7. **1.367 bài (2,70%) nghi ghép nhầm phiên bản** (có tag `cover`, tên chứa live/remix/remaster,
   `spotify_id` trùng, thời lượng bất thường) đã bị loại khỏi tập huấn luyện. Hai bài EDA nghi ngờ
   đều được xác nhận: Katherine Jenkins "Bring Me To Life" (energy 0,563) vs bản gốc Evanescence
   (0,930). Ngoài ra 2.752 bài lệch tag thập niên và 1.614 bài trùng tên với nghệ sĩ khác chỉ được
   ghi nhận, không loại, vì tín hiệu yếu.
8. **"50 bài phổ biến" dùng proxy số tag/bài** ở T1 vì lúc đó chưa có lịch sử nghe. Nay đã có
   `User Listening History.csv`, nên rà lại theo số người nghe thật sẽ chính xác hơn.
9. **Đánh giá T6 có yếu tố vòng lặp:** "bài bị che thuộc nhóm m" được xác định bằng chính
   `mood_pred` của module. Phép đo trả lời "xếp hạng có khớp nhãn của chính mình không", không phải
   "người dùng có thấy đúng tâm trạng không". Ngoài ra chỉ dùng 2.000/58.179 user test và 1.000 bài
   ứng viên ngẫu nhiên mỗi lượt.
10. **Không hiệu chỉnh xác suất**, khác đặc tả M3: cả isotonic và sigmoid đều làm F1 nhóm `buon` rơi
    từ 0,2385 xuống 0,007/0,006 trong khi ECE gốc đã tốt (0,0407) và còn bị hiệu chỉnh làm xấu đi.
11. **Thang điểm `mood_scores` chỉ chạy trong ~0,02–0,65**, không trải hết [0, 1]. TV2 nên chuẩn hóa
    hai vế trước khi trộn `α × hợp_gu + (1 − α) × hợp_tâm_trạng`.
12. **Chưa ghép với ALS.** Mọi con số ở T6 chỉ đo riêng phần tâm trạng nên giá trị tuyệt đối thấp
    (Recall@20 ≈ 0,07 trên ~1.012 ứng viên) và không so sánh trực tiếp được với số của TV1.

### 8.4 File bàn giao

| File | Cho ai | Nội dung |
|---|---|---|
| `data/processed/track_mood.parquet` | **TV2** | hồ sơ tâm trạng 50.683 bài: `p_*`, `mood_pred`, `mood_confidence`, `mood_source`, `valence`, `energy` |
| `data/processed/mood_centroids.json` | **TV2** | tâm + hiệp phương sai 5 nhóm (vị trí nút chọn nhanh và thanh kéo) |
| `src/mood/api.py` | **TV2** | `quick_mood`, `slider_to_mood`, `mood_scores`, `user_mood_target`, `mood_journey` |
| `data/processed/track_mood_labels.parquet` | **TV1** | nhãn từ tag + `label_status`, để đánh giá có điều kiện tâm trạng |
| `data/processed/tag_audit.csv`, `suspect_tracks.csv` | TV1 | kiểm kê tag, danh sách bài nghi ghép nhầm phiên bản |
| `models/mood_classifier.joblib` | nội bộ | LightGBM + danh sách cột đặc trưng |
| `reports/figures/*.png` | báo cáo | 8 hình: top tag, boxplot valence/energy, ma trận nhầm lẫn, reliability, permutation importance, không gian tâm trạng, so sánh 3 cách đặt mục tiêu, hành trình cảm xúc |

### 8.5 Chạy lại toàn bộ

```bash
python -m src.mood.io                       # kiểm tra dữ liệu
python -m src.mood.tag_audit                # T1
python -m src.mood.labeling                 # T2
python -m src.mood.train_classifier         # T3 (vài phút)
python -m src.mood.predict                  # T4
python -m src.mood.mood_space               # T4
python -m src.mood.evaluate_mood --n-users 2000   # T6 (vài phút)
python -m src.mood.journey                  # T7
python -m pytest tests -q                   # 69 test (Phần I)
```

Mọi bước dùng `random_state = 42`. Thêm `--sample` để chạy nhanh trên 5.000 bài.

---

# Phần II — Ghép với mô hình gu và ba cải tiến từ tài liệu (A2, A1, A3)

Ba việc này đến từ hai bài tham khảo đã chốt trong họp:

- **HDBN** — Jing và cộng sự, *Emotion-aware Personalized Music Recommendation with a
  Heterogeneity-aware Deep Bayesian Network*, ACM TOIS 2025 (arXiv:2406.14090).
- **Read Between the Tracks** — Hausberger, Jósár & Schedl, *Exploring LLM-driven
  Intent-based Music Recommendations*, NLP4MusA 2026, tr. 44–50.

## 9. Tầng nối sang mô hình gu của TV2

`src/mood/taste.py` nạp nguyên code trong `taste-model/src/` bằng `importlib` dưới tên
gói `taste_src` (không trùng gói `src` của mood-model), nên **không cài lại ALS** và
không sửa một dòng nào của TV2. Dùng lại: `ALS`, `Popularity`, `combine_scores`.

| | |
|---|---|
| Cấu hình ALS | mặc định của TV2: `factors=32`, `regularization=0.1`, `als_alpha=10`, `iterations=15`, `weighting="log"`, backend `implicit` (chưa grid-search — việc đó thuộc TV2) |
| Cohort | **50.000 user** = 20.000 user test + 30.000 user khác (seed 42) |
| Dữ liệu huấn luyện | **1.065.240** tương tác, 23.348 bài |
| Chống rò rỉ | **145.227** tương tác bị che đã bị loại khỏi dữ liệu huấn luyện ALS |

Bộ chia thấy được/bị che được chuyển sang hàm mới `evaluate_mood.hidden_for_user()`:
gieo hạt từ `user_id` thay vì dùng một bộ sinh ngẫu nhiên chung, nên bất kỳ module nào
cũng tái lập đúng một bộ chia. Đây là điều kiện bắt buộc để phần bị che thật sự nằm
ngoài dữ liệu huấn luyện gu. Luồng ngẫu nhiên của `evaluate_mood.main()` **không đổi**,
nên mọi số của T6 ở Phần I tái lập đúng nguyên văn.

Tuân theo `taste-model/docs/EVALUATION_PROTOCOL.md`: mục 3 (loại bài heldout ngoài
catalogue mô hình, báo số lượng) và mục 5 (chỉ dùng phần thấy được để cá nhân hóa mục
tiêu tâm trạng; nhãn do chính module mood sinh nên đây là **kiểm tra nhất quán với nhãn
yếu**, không phải xác nhận cảm nhận người dùng thật).

## 10. A2 — Đánh giá bốn tập: mô hình tâm trạng thêm được gì so với mô hình gu?

### 10.1 Vấn đề

Recall@20 ở T6 trộn hai thứ vào một số: không biết điểm cao là nhờ gu hay nhờ tâm trạng.
Khung bốn tập của bài NLP4MusA tách được hai thứ đó.

### 10.2 Thiết kế

Với mỗi cặp (user u, nhóm m), kho nhạc chia thành bốn tập không giao nhau; lấy N bài mỗi
tập, trộn lẫn thành 4N ứng viên, rồi đo **NDCG@N riêng cho từng tập**:

| Tập | Nghĩa | Nguồn |
|---|---|---|
| `set1` | đúng gu **và** đúng tâm trạng | bài bị che, `mood_pred == m` |
| `set2` | đúng gu, sai tâm trạng | bài bị che, `mood_pred != m` |
| `set3` | đúng tâm trạng, chưa từng nghe | kho nhạc, `mood_pred == m` |
| `set4` | sai cả hai | kho nhạc, `mood_pred != m` |

Khác bài gốc ở một chỗ quan trọng: "đúng gu" ở đây là **phần bị che**, không phải lịch sử
đã biết. Nếu dùng lịch sử đã biết thì ALS đã học chính các bài đó nên set1/set2 bị rò rỉ.

Bảy bộ xếp hạng trên cùng tập ứng viên: `random`, `pop` (Popularity của TV2), `taste`
(ALS), `mood` (`mood_scores` với mục tiêu cá nhân hóa), và `hybrid30/50/70`
(`combine_scores` của TV2 với `taste_weight` = 0,3 / 0,5 / 0,7).

### 10.3 Kết quả — N = 5 bài mỗi tập (20 ứng viên, 4.096 cặp user-nhóm)

| Bộ xếp hạng | set1 gu+tâm trạng | set2 chỉ gu | set3 chỉ tâm trạng | set4 không gì |
|---|---|---|---|---|
| ngẫu nhiên | 0,2465 | 0,2503 | 0,2553 | 0,2480 |
| phổ biến (Pop) | 0,4263 | 0,4563 | 0,0600 | 0,0574 |
| chỉ gu (ALS) | 0,4961 | 0,4691 | 0,0202 | 0,0146 |
| chỉ tâm trạng | 0,4377 | 0,0863 | 0,4047 | 0,0713 |
| ghép 0,3 gu | 0,5550 | 0,1297 | 0,2710 | 0,0443 |
| **ghép 0,5 gu** | **0,6146** | 0,2387 | 0,1274 | 0,0193 |
| ghép 0,7 gu | 0,5784 | 0,3635 | 0,0476 | 0,0105 |

### 10.4 Bốn điều đọc được

1. **Phép đo không lệch.** `random` cho ≈ 0,25 ở cả bốn tập, đúng kỳ vọng với 5/20 ứng
   viên là bài liên quan.
2. **Mô hình gu không phân biệt được tâm trạng.** Chênh lệch set1 − set2 của `taste` chỉ
   **+0,0270**; của `pop` còn âm (−0,0300). Cả hai nâng bài người dùng thích, bất kể bài
   đó thuộc tâm trạng nào. Đây là bằng chứng số cho thấy mô-đun tâm trạng **không trùng
   lặp** với mô-đun gu.
3. **Mô hình tâm trạng không phân biệt được người dùng.** `mood` đạt 0,4377 ở set1 và
   0,4047 ở set3 — gần như bằng nhau, tức là nó không biết bài nào thuộc gu ai.
4. **Ghép lại thắng cả hai, và 0,5 là điểm tốt nhất.** `hybrid50` đạt **0,6146** ở set1,
   hơn `taste` **+23,9%** và hơn `mood` +40,4%. Mức phân biệt tâm trạng tăng từ
   **+0,0270** (chỉ gu) lên **+0,3759**.

### 10.5 Kiểm tra độ bền theo cỡ tập

| N bài/tập | số cặp | set1 chỉ gu | set1 ghép 0,5 | mức tăng | phân biệt tâm trạng (ghép 0,5) |
|---|---|---|---|---|---|
| 3 | 12.697 | 0,4907 | 0,6035 | +23,0% | +0,3518 |
| 5 | 4.096 | 0,4961 | 0,6146 | +23,9% | +0,3759 |
| **10** (đúng cỡ bài gốc) | 584 | 0,5040 | 0,6337 | **+25,7%** | +0,4198 |

Kết luận không phụ thuộc cỡ tập; ở N = 10 — đúng thiết kế của bài gốc — hiệu ứng mạnh
nhất. Số bài bị che bị loại vì ngoài catalogue ALS (cold-item): 222.

Hạn chế phải nói rõ: nhãn `mood_pred` dùng để định nghĩa set1/set3 do **chính module này**
sinh ra, nên A2 đo mức **nhất quán nội bộ** giữa hồ sơ tâm trạng và hành vi nghe thật,
chứ không chứng minh người dùng cảm nhận đúng nhóm đó. Muốn kết luận mạnh hơn thì cần
nhãn độc lập hoặc khảo sát mù (mục 6 trong giao thức của TV2).

## 11. A1 — Gán nhãn tag bằng embedding thay cho bảng trọng số chỉnh tay

### 11.1 Thiết kế

Làm theo bài NLP4MusA: nhúng **tên tag** và **tên nhóm tâm trạng**, tính cosine, rồi
**chuẩn hóa z-score theo từng nhóm trên toàn bộ tag** trước khi chọn giá trị cao nhất.
Bước z-score là chỗ đáng giá nhất: nó xóa độ lệch thang đo giữa các nhóm — đúng chỗ mà
bảng trọng số tay đã phải chỉnh bù cho nhóm `buon` ở T2.

Giữ tag có `max z >= 1.0`; `argmax` đưa tag về một nhóm (như bài gốc), `soft` chia
`relu(z)` chuẩn hóa cho nhiều nhóm.

### 11.2 Chọn mô hình nhúng — và một thước đo khách quan

Mô hình đúng của bài gốc, `google/embeddinggemma-300m`, **bị khóa trên HuggingFace**
(`GatedRepoError` 401). Ba mô hình mở được chấm bằng một thước không phụ thuộc bảng tay:
mỗi tag có một vị trí (valence, energy) trung bình thật trong dữ liệu, nhóm "đúng" là tâm
học được gần nhất theo khoảng cách Mahalanobis.

| Mô hình nhúng | khớp vị trí âm thanh (tag giữ lại) |
|---|---|
| all-MiniLM-L6-v2 (22M) | 32,4% |
| all-mpnet-base-v2 (110M) | 35,1% |
| **BAAI/bge-base-en-v1.5** (109M) | **50,0%** |
| google/embeddinggemma-300m | không tải được (repo bị khóa) |
| **bảng trọng số tay (T2)** | **83,0%** |

### 11.3 Kết quả (bge-base-en-v1.5, z ≥ 1.0, toàn bộ 50.683 bài)

| Cách gán nhãn | số tag | bài có nhãn | khớp vị trí âm thanh | trùng nhãn với bảng tay | macro-F1 (T3) |
|---|---|---|---|---|---|
| **bảng tay (T2)** | 53 | 26.752 | **83,0%** | — | **0,5711** |
| embedding argmax | 44 | **28.999** | 50,0% | 74,8% | 0,5327 |
| embedding soft | 44 | 11.555 | 50,0% | 86,2% | không huấn luyện được |
| bảng tay + embedding cho tag chưa phủ | **65** | **30.362** | 72,3% | 98,9% | 0,5562 |

### 11.4 Kết luận: **giữ bảng trọng số tay**

Embedding **tăng độ phủ** (+2.247 bài với argmax, +3.610 bài với bản ghép) nhưng **giảm
chất lượng nhãn** (83,0% → 50,0% / 72,3%) và **giảm macro-F1** (0,5711 → 0,5327 / 0,5562).
Không biến thể nào thắng.

Lý do thất bại đọc được ngay từ bảng z-score: bài gốc nhúng **tên playlist** — nhiều từ,
mang nghĩa mô tả ("chill vibes") — còn ta chỉ có **tên thể loại trần**. Mô hình văn bản
đọc theo mặt chữ, nên:

- `buon` (buồn) khớp nhất với **`melodic_death_metal`** (chữ "death" ≈ bi thương, "melodic"
  ≈ dễ nghe), trong khi âm thanh thật của tag này là valence 0,27 / energy 0,90;
- `vui` khớp nhất với **`mellow`** (val 0,36 / ene 0,44) — tức là nhầm sang nhóm thư giãn;
- phần làm đúng lại là chỗ tên gọi trùng nghĩa âm nhạc: `thu_gian` ← mellow, chill,
  downtempo, ambient; `cang_thang` ← grindcore, hardcore, dark_ambient.

Biến thể `soft` sụp hẳn: trải trọng số ra nhiều nhóm làm 25.822 bài thành `conflict` và
nhóm `thu_gian` còn **0 bài**, không huấn luyện nổi bộ phân loại.

**Giá trị còn lại của A1:** nó biến "bảng trọng số do nhóm tự đặt" từ một điểm yếu bị
chất vấn thành một **lựa chọn đã kiểm chứng** — nhóm đã thử cách tự động, đo bằng hai
thước độc lập, và có số để nói vì sao cách tay tốt hơn trên dữ liệu này.

## 12. A3 — "Nói ngầm" (bài ví dụ) so với "nói tỏ" (thanh kéo)

### 12.1 Thiết kế

Bài NLP4MusA phát hiện: đưa 3 bài người dùng từng nghe cho ý định đó **tốt hơn** gọi tên
ý định (Mistral-7B: NDCG 0,37 so với 0,29). Ba kiểu prompt của họ khớp một-đối-một với
các cách đặt mục tiêu ở T6:

| Bài gốc | Mục tiêu tương ứng |
|---|---|
| tỏ (chỉ tên ý định) | `manual`, `learned` — chỉ dùng tọa độ nhóm |
| cả hai (tên + ví dụ) | `personal` — tọa độ nhóm **+** lịch sử người dùng |
| **ngầm (chỉ bài ví dụ)** | **`seed3`** — tâm của đúng N bài ví dụ, **không** co về tâm chung |

`seed3` khác `personal` ở hai điểm: chỉ dùng N bài thay vì toàn bộ lịch sử, và không dùng
tới tọa độ nhóm. Chọn bài tái lập được theo hash `user_id|mood` nên không ăn vào bộ sinh
ngẫu nhiên chung — ba mục tiêu cũ giữ nguyên số đã công bố.

### 12.2 Kết quả (1.269 user test, 1.890 cặp user-nhóm)

| Mục tiêu | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | so với tọa độ tự đặt |
|---|---|---|---|---|---|
| `manual` tọa độ tự đặt | 0,0365 | 0,0280 | 0,0622 | 0,0382 | — |
| `learned` tâm học được | 0,0315 | 0,0239 | 0,0635 | 0,0368 | +2,0% |
| **`personal` tâm cá nhân** | **0,0390** | **0,0292** | **0,0701** | **0,0417** | **+12,6%** |
| `seed3` 3 bài ví dụ | 0,0348 | 0,0255 | 0,0623 | 0,0367 | +0,1% |
| `seed3` 5 bài ví dụ | 0,0387 | 0,0285 | 0,0687 | 0,0407 | +10,4% |
| `seed3` 10 bài ví dụ | 0,0340 | 0,0258 | 0,0659 | 0,0386 | +5,9% |

### 12.3 Kết luận: **phát hiện của bài gốc không chuyển sang hệ này**

Với đúng 3 bài như bài gốc, `seed3` **ngang bằng** tọa độ tự đặt (+0,1%) và thua rõ
`personal` (0,0623 so với 0,0701). Tăng lên 5 bài thì tốt hơn (+10,4%) nhưng vẫn không
vượt `personal`; lên 10 bài lại tụt vì tỷ lệ phải lui về tâm chung tăng vọt:

| Số bài ví dụ | tỷ lệ cặp không đủ bài, phải lui về tâm chung |
|---|---|
| 3 | 14,4% (273/1.890) |
| 5 | 32,1% (607/1.890) |
| 10 | 69,2% (1.308/1.890) |

Trung vị số bài thuộc một nhóm trong phần thấy được chỉ là **7 bài**, nên 10 bài ví dụ là
quá nhiều so với dữ liệu.

**Giải thích:** LLM đọc được **ngữ nghĩa** từ tên nghệ sĩ và tên bài (thể loại, thời kỳ,
ngôn ngữ, phong cách sản xuất), nên 3 bài ví dụ mang rất nhiều thông tin. Một điểm
(valence, energy) lấy trung bình 3 bài thì chỉ còn hai con số và nhiễu rất lớn. Bước co về
tâm chung của `personal` chính là phần chống nhiễu đó — bỏ nó đi là mất.

**Hệ quả thiết kế:** giữ thanh kéo, và cách tốt nhất vẫn là `personal` (tọa độ nhóm + lịch
sử nghe, tức kiểu "cả hai" của bài gốc). Nếu làm giao diện chọn bài hạt giống thì nên lấy
**5 bài trở lên và vẫn co về tâm chung**, chứ không thay thế thanh kéo.

## 13. File mới và cách chạy lại Phần II

| File | Nội dung |
|---|---|
| `src/mood/taste.py` | tầng nối sang taste-model, huấn luyện ALS trên cohort đánh giá |
| `src/mood/evaluate_four_sets.py` | A2 — khung bốn tập |
| `src/mood/labeling_embed.py` | A1 — nhãn tag bằng embedding + z-score |
| `src/mood/evaluate_mood.py` | A3 — thêm mục tiêu `seed3` và hàm `hidden_for_user` |
| `data/processed/taste_als.npz`, `taste_cohort.csv` | mô hình gu đã huấn luyện + cohort |
| `data/processed/four_sets_summary_n{3,5,10}.csv`, `four_sets_eval_n*.csv` | kết quả A2 |
| `data/processed/labeling_compare.csv`, `tag_weights_embed.csv`, `tag_group_similarity.csv`, `tag_audio_position.csv` | kết quả A1 |
| `data/processed/mood_eval_summary.csv`, `mood_eval_summary_seeds{5,10}.csv` | kết quả A3 |
| `reports/figures/four_sets_n{3,5,10}.png`, `mood_eval.png` | hình Phần II |
| `tests/test_integration.py` | 26 test cho A1/A2/A3, tầng nối, bộ chia chính thức và kiểm tra rò rỉ đầu-cuối |

```bash
python -m src.mood.taste                            # huấn luyện gu trên cohort (~2 phút)
python -m src.mood.evaluate_four_sets --n-per-set 5  # A2
python -m src.mood.labeling_embed --refresh-embed    # A1 (lần đầu: tải mô hình nhúng)
python -m src.mood.labeling_embed                    # A1 (đọc cache, không nạp torch)
python -m src.mood.evaluate_mood --n-seeds 3         # A3
python -m pytest tests -q                            # 95 test
```

Lưu ý kỹ thuật: `torch` (do sentence-transformers nạp) và LightGBM mang hai bản OpenMP
khác nhau, nạp cả hai trong một tiến trình gây segfault trên macOS (đã gặp: exit 139).
Vì vậy `labeling_embed.py` cache bảng cosine ra `tag_group_similarity.csv` và các lần
chạy sau không nạp lại mô hình nhúng.

---

# Phần III — Chạy lại trên bộ dữ liệu chính thức của nhóm (2026-11-02)

## 14. Vì sao phải chạy lại

TV1 bàn giao bộ chia train/test chung ở `project/data/` (xem `data_preprocessing_report.md`).
So với dữ liệu Phần II, ba thứ đổi:

| | Phần II (bộ chia tự làm) | Phần III (bộ chia chính thức) |
|---|---|---|
| Lọc | 10/10 một lượt | **10-core lặp** đến khi ổn định |
| Kho nhạc | 24.286 bài | **22.557 bài** (bỏ 1.729 bài dưới 10 người nghe) |
| Phần bị che | tự gieo hạt theo `user_id`, **30%** mỗi user | tập test chính thức, **~20%** mỗi user (trung vị 4 bài) |
| Tương tác | 7.051.696 | 5.627.321 train + 1.400.194 test |
| Cột mới | — | `engagement_score`, `engagement_level` |

Hai task phụ thuộc lịch sử nghe (**A2**, **A3**) phải chạy lại. **A1** chỉ dùng `tags` và
đặc trưng âm thanh của `Music_Info.csv` — file này không đổi (20/10) — nên về nguyên tắc
không bị ảnh hưởng; vẫn chạy lại trên catalogue hẹp hơn để xác nhận bằng số chứ không
bằng lập luận.

### 14.1 Tầng đọc bộ chia mới — `src/mood/splits.py`

Đọc `project/data/{train,test}.csv` (930 MB + 222 MB), cache ra parquet, và cung cấp:

| Hàm | Việc |
|---|---|
| `official_split(track_filter)` | trả `(train, test)` đã lọc theo kho bài |
| `user_views(train, test, users, weight_col)` | mỗi user: (bài thấy được, trọng số, bài bị che) |
| `hidden_map(test, users)` | phần bị che của từng user |
| `als_frame(frame, weight_col)` | khung dữ liệu cho ALS của TV2, đổi được cột trọng số |

Kiểm tra bộ chia của TV1: **0 cặp (user, bài) trùng giữa train và test**, **0 bài test nằm
ngoài train**. Nhờ vậy chống rò rỉ trở thành hiển nhiên — không cần `hidden_for_user` nữa,
tuy hàm đó vẫn giữ để tái lập các số Phần II (`--split local`).

### 14.2 Mô hình gu mới

| | Phần II | Phần III |
|---|---|---|
| Dữ liệu huấn luyện | 1.065.240 tương tác, cohort 50.000 user | **5.627.321 tương tác, toàn bộ 289.572 user** |
| Kích thước ALS | 50.000 × 23.348 | **289.572 × 22.557** |
| Rò rỉ | 0 (sau khi loại 145.227 tương tác bị che) | **0 (theo thiết kế bộ chia)** |
| Bài heldout ngoài catalogue (cold-item) | 222 | **0** |

## 15. A2 trên bộ chia chính thức — kết luận **không đổi**

| N | bộ chia | số cặp | set1 chỉ gu | set1 ghép 0,5 | mức tăng | phân biệt tâm trạng (ghép 0,5) |
|---|---|---|---|---|---|---|
| 3 | cũ | 12.697 | 0,4907 | 0,6035 | +23,0% | +0,3518 |
| 3 | **chính thức** | **18.001** | 0,4923 | 0,6106 | **+24,0%** | +0,3594 |
| 5 | cũ | 4.096 | 0,4961 | 0,6146 | +23,9% | +0,3759 |
| 5 | **chính thức** | **4.515** | 0,5048 | 0,6228 | **+23,4%** | +0,3906 |
| 10 | cũ | 584 | 0,5040 | 0,6337 | +25,7% | +0,4198 |
| 10 | **chính thức** | **449** | 0,5103 | 0,6372 | **+24,9%** | +0,4307 |

Bảng đầy đủ ở N = 3 (18.001 cặp user-nhóm, 10.974 user):

| Bộ xếp hạng | set1 gu+tâm trạng | set2 chỉ gu | set3 chỉ tâm trạng | set4 không gì |
|---|---|---|---|---|
| ngẫu nhiên | 0,2508 | 0,2475 | 0,2490 | 0,2527 |
| phổ biến (Pop) | 0,4320 | 0,4487 | 0,0603 | 0,0589 |
| chỉ gu (ALS) | 0,4923 | 0,4706 | 0,0217 | 0,0154 |
| chỉ tâm trạng | 0,4342 | 0,0901 | 0,4037 | 0,0720 |
| ghép 0,3 gu | 0,5527 | 0,1326 | 0,2688 | 0,0459 |
| **ghép 0,5 gu** | **0,6106** | 0,2512 | 0,1175 | 0,0207 |
| ghép 0,7 gu | 0,5669 | 0,3753 | 0,0447 | 0,0130 |

Cả bốn phát hiện của Phần II giữ nguyên: `random` ≈ 0,25 ở cả bốn tập; mô hình gu gần như
mù tâm trạng (+0,0217); mô hình tâm trạng mù người dùng (0,4342 so với 0,4037); ghép 0,5
thắng cả 0,3 và 0,7. **Kết luận A2 bền vững trước thay đổi dữ liệu.**

## 16. A2 với `engagement_score` — cột mới của TV1 **cải thiện kết quả**

`engagement_score` ∈ [0, 1] gộp bốn tín hiệu (playcount log, percentile trong lịch sử user,
playcount tương đối so với trung bình bài, bằng chứng nghệ sĩ). Đưa vào ALS bằng cách nhân
thang 60 (bằng `playcount_cap`) rồi dùng đúng `_confidence` của TV2 (`1 + alpha·log1p(count)`),
không sửa code TV2.

| N=3, 18.001 cặp | set1 chỉ gu | set1 ghép 0,5 | mức tăng | phân biệt tâm trạng |
|---|---|---|---|---|
| trọng số `playcount` | 0,4923 | 0,6106 | +24,0% | +0,3594 |
| **trọng số `engagement_score`** | 0,4987 | **0,6505** | **+30,4%** | **+0,4133** |

Tương quan giữa `engagement_score` và `log1p(playcount)` là 0,872 — tức ba tín hiệu còn lại
chỉ đóng góp phần nhỏ, nhưng phần nhỏ đó đủ nâng set1 thêm **+0,0399** và nâng mức phân biệt
tâm trạng thêm **+0,0539**.

**Đề xuất gửi TV2:** thử `engagement_score` làm trọng số tin cậy trong grid-search của mô
hình gu. Đây mới là một quan sát ở một cấu hình, chưa phải kết luận đã tối ưu.

## 17. A1 trên catalogue chính thức — kết luận **không đổi**

Chạy lại toàn bộ so sánh trên 22.557 bài của catalogue 10-core (thay vì 50.683 bài):

| Cách gán nhãn | số tag | bài có nhãn | khớp vị trí âm thanh | trùng nhãn với bảng tay | macro-F1 (T3) |
|---|---|---|---|---|---|
| **bảng tay (T2)** | 53 | 12.245 | **84,9%** | — | **0,5656** |
| embedding argmax | 44 | 13.113 | 52,3% | 75,9% | 0,5176 |
| embedding soft | 44 | 5.166 | 52,3% | 85,6% | không huấn luyện được |
| bảng tay + embedding cho tag chưa phủ | 65 | **13.694** | 73,8% | 98,8% | 0,5541 |

So với Phần II (83,0% / 0,5711 cho bảng tay; 50,0% / 0,5327 cho embedding argmax): thứ hạng
y nguyên, khoảng cách y nguyên. Biến thể `soft` vẫn sụp vì nhóm `thu_gian` còn 0 bài.
**Giữ bảng trọng số tay.**

## 18. A3 trên bộ chia chính thức — con số **đổi**, kết luận mạnh hơn

### 18.1 Kết quả

| Mục tiêu | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | so với tọa độ tự đặt |
|---|---|---|---|---|---|
| `manual` tọa độ tự đặt | 0,0397 | 0,0284 | 0,0692 | 0,0399 | — |
| `learned` tâm học được | 0,0357 | 0,0257 | 0,0659 | 0,0376 | **−4,7%** |
| **`personal` tâm cá nhân** | 0,0396 | 0,0290 | **0,0711** | **0,0413** | **+2,7%** |
| `seed3` 3 bài ví dụ | 0,0330 | 0,0229 | 0,0630 | 0,0347 | **−9,0%** |

10.094 cặp (user, nhóm) từ 7.735 user — gấp 5,3 lần số cặp của Phần II (1.890).

### 18.2 Vì sao `personal` tụt từ +12,6% xuống +2,7% — phân rã bằng hai phép đối chứng

Ba thứ đổi cùng lúc, nên chạy thêm hai cấu hình trung gian để tách:

| # | bộ chia | kho nhạc | số cặp | `personal` so với tọa độ tự đặt | `seed3` |
|---|---|---|---|---|---|
| 1 | cũ (che 30%) | 50.683 | 1.890 | **+12,6%** | +0,1% |
| 2 | cũ (che 30%) | 50.683 | **18.029** | +10,1% | −0,0% |
| 3 | **chính thức** | 50.683 | 10.094 | +8,1% | −5,0% |
| 4 | **chính thức** | **22.557** | 10.094 | **+2,7%** | −9,0% |

| Yếu tố | Thay đổi | Phần giải thích |
|---|---|---|
| Cỡ mẫu (1.890 → 18.029 cặp) | +12,6% → +10,1% | −2,5 điểm |
| Bộ chia (che 30% → tập test chính thức) | +10,1% → +8,1% | −2,0 điểm |
| **Kho nhạc (50.683 → 22.557 bài)** | +8,1% → +2,7% | **−5,4 điểm — lớn nhất** |

**Đọc ra:** lọc 10-core bỏ đi 28.126 bài ít người nghe nhất. Đó chính là chỗ mục tiêu cá
nhân hóa phát huy tác dụng — trong một kho chỉ còn bài tương đối phổ biến, bốn cách đặt
mục tiêu lấy ra những bài khá giống nhau nên cá nhân hóa thêm được ít. Con số **+12,6%
trong Phần I không phải sai, nhưng nó đo trên một kho nhạc rộng hơn kho nhóm thực sự phục
vụ**; trên dữ liệu chính thức mức lợi là **+2,7%**.

### 18.3 `seed3` — bị loại dứt khoát

Ở Phần II, 3 bài ví dụ ngang bằng tọa độ tự đặt (+0,1%). Trên dữ liệu chính thức với số cặp
gấp 5 lần, nó **kém hơn rõ rệt (−9,0%)**, và kém ở cả ba cấu hình đối chứng (−0,0%, −5,0%,
−9,0%). Phát hiện "implicit thắng explicit" của Hausberger, Jósár & Schedl (NLP4MusA 2026)
**không chuyển sang hệ này** — kết luận này nay chắc chắn hơn Phần II.

### 18.4 Hệ quả thiết kế

- Giữ thanh kéo, giữ `personal` — vẫn là cách tốt nhất, nhưng **phải báo cáo +2,7% chứ không
  phải +12,6%** khi nói về dữ liệu chính thức.
- `learned` nay kém hơn `manual` (−4,7%). Tọa độ tự đặt trong config vẫn là lựa chọn đúng.
- Không đưa `seed3` vào `api.py`.

## 19. File mới và cách chạy lại Phần III

| File | Nội dung |
|---|---|
| `src/mood/splits.py` | tầng đọc bộ chia train/test chính thức của TV1 |
| `data/processed/split_{train,test}.parquet` | cache cột cần dùng |
| `data/processed/taste_als_official.npz`, `taste_als_official_engage.npz` | hai mô hình gu mới |
| `data/processed/four_sets_summary_n{3,5,10}_official.csv` | A2 trên bộ chia chính thức |
| `data/processed/four_sets_summary_n3_official_engage.csv` | A2 với trọng số gắn bó |
| `data/processed/labeling_compare_official.csv`, `tag_audio_position_official.csv` | A1 trên catalogue chính thức |
| `data/processed/mood_eval_summary_official.csv` | A3 trên bộ chia chính thức |
| `data/processed/mood_eval_summary_n20k.csv`, `mood_eval_summary_official_uniall.csv` | hai phép đối chứng của mục 18.2 |
| `reports/figures/four_sets_n{3,5,10}_official.png`, `four_sets_n3_official_engage.png`, `mood_eval_official.png` | hình Phần III |

```bash
python -m src.mood.splits                                              # kiểm tra bộ chia
python -m src.mood.taste --split official                              # ALS trên train chính thức (~3 phút)
python -m src.mood.taste --split official --weight engagement_score    # biến thể trọng số gắn bó
python -m src.mood.evaluate_four_sets --split official --n-per-set 3 --n-users 60000
python -m src.mood.evaluate_four_sets --split official --weight engagement_score --n-per-set 3 --n-users 60000
python -m src.mood.labeling_embed --catalogue official
python -m src.mood.evaluate_mood --split official --n-users 20000
python -m src.mood.evaluate_mood --split local --n-users 20000 --out-tag _n20k          # đối chứng cỡ mẫu
python -m src.mood.evaluate_mood --split official --n-users 20000 --universe all --out-tag _uniall  # đối chứng kho nhạc
python -m pytest tests -q                                              # 95 test
```

Mọi lệnh cũ của Phần II vẫn chạy được bằng `--split local`; các số đã công bố ở Phần I và
Phần II không bị ghi đè.

## 20. Tổng kết Phần III

| Task | Kết luận Phần II | Trên dữ liệu chính thức | Đổi? |
|---|---|---|---|
| **A2** | ghép 0,5 hơn chỉ-gu +23,9%, `taste_weight = 0,5` | +24,0% / +23,4% / +24,9% (N=3/5/10) | **không** |
| **A2 + engagement** | — | **+30,4%** — tốt hơn `playcount` | **mới** |
| **A1** | giữ bảng tay (83,0% / 0,5711) | giữ bảng tay (84,9% / 0,5656) | **không** |
| **A3 `seed3`** | ngang tọa độ tự đặt (+0,1%), loại | **kém hơn rõ (−9,0%)**, loại | **mạnh hơn** |
| **A3 `personal`** | +12,6% so với tọa độ tự đặt | **+2,7%** | **có — phải sửa số** |

---

# Phần IV — Bảng G1: đánh giá trên toàn catalogue (2026-11-22)

## 21. Vì sao cần bảng này

Phần I–III trả lời "tâm trạng thêm được gì cho gu" (A2) và "cách đặt mục tiêu nào tốt hơn"
(T6/A3). Không phần nào trả lời câu cơ bản nhất của một hệ gợi ý: **đưa một người dùng vào, hệ
có xếp đúng bài họ thật sự đã nghe lên đầu không?**

A2 chỉ xếp **12 bài dựng sẵn** (4 tập × N=3), nên không nói được chất lượng trên kho thật. Bảng
này lấy **toàn bộ catalogue đã fit** làm ứng viên và đo trên phần test bị giữ lại.

Bảng nằm sẵn trong `taste-model/docs/HANDOFF_CHECKLIST.md` của TV2 ("Bảng báo cáo để điền sau"),
trước đây để trống với dòng *"Chưa chạy thật"*.

## 22. Cách bảo đảm hai dòng so được với nhau

`src/mood/evaluate_catalogue.py` **không viết lại pipeline của TV2**. Nó nạp và gọi đúng các hàm
của TV2 — `load_processed`, `inner_train_validation`, `make_truth`, `measure`, `evaluate` — nên
cohort, catalogue, tập ứng viên, cách dựng ground truth và công thức metric đều y nguyên.

Khi dựng bảng này, bộ code của TV2 còn bị tách làm hai chỗ: `models.py` và
`run_real_taste.py` ở `music-mood-recsys/src/`, còn bản `data.py`/`evaluate.py` mà
`run_real_taste.py` cần thì chỉ có ở `taste-model/src/` (repo nhóm giữ bản scaffold cũ có cùng
tên nhưng khác API). **TV2 đã sửa cùng ngày** (commit `26516b5`, PR #2): hai file đẩy lên repo
nhóm **giống hệt từng byte** bản đã dùng cho G1, nên **số liệu không bị ảnh hưởng**.

`evaluate_catalogue.py` vì thế chọn nguồn **theo từng file** chứ không theo cả thư mục, và nhận
ra bản scaffold cũ qua hàm đặc trưng (`clean_interactions`, `ranking_metrics`) để bỏ qua. Cách
này chạy đúng ở cả hai tình huống: repo nhóm đã cập nhật (lấy hết từ đó) hay chưa (ghép hai nguồn).

**Kiểm chứng:** chạy lại baseline của TV2 trên máy này ra **đúng số của TV2** —
`popularity` khớp tuyệt đối (sai số 0), `als_binary` khớp tới `1e-6` (nhiễu float do numpy 2.5 /
pandas 3.0 so với numpy 1.26 / pandas 2.2 của TV2). Đối chiếu với
`music-mood-recsys` commit `9ddd4b5:reports/results/taste_10k_01/metrics.csv`.
Hai file dữ liệu cũng khớp **SHA256 từng bit** với manifest của TV2.

### Cấu hình và giao thức

| | Giá trị |
|---|---|
| Mô hình gu | ALS **binary**, factors 32, iterations 8, reg 0,1, alpha 10, seed 42 |
| Chọn cấu hình gu | TV2 chọn trên validation NDCG@10 (binary 0,0862 > engagement 0,0847 > log 0,0835) |
| Chọn α | quét 8 giá trị trên **validation**, lấy max NDCG@10 → **α = 0,9** |
| Test | chạy **đúng một lần** ở α đã chọn |
| Cohort | 10.000 user train · 2.000 user test · catalogue **17.691 bài** |
| Mục tiêu tâm trạng | nhóm nghe trội nhất trong **lịch sử thấy được**, rồi `user_mood_target` co về tâm chung |
| Phủ hồ sơ tâm trạng | **100%** bài trong train sample |

Mục tiêu tâm trạng **không bao giờ** dùng phần bị giữ lại: ở validation suy từ inner-train, ở test
suy từ train.

## 23. Kết quả

### 23.1 Bảng G1 (test, 2.000 user)

| Mô hình | Recall@10 | NDCG@10 | MAP@10 | Recall@50 | NDCG@50 | MAP@50 |
|---|---|---|---|---|---|---|
| Popularity | 0,0307 | 0,0243 | 0,0124 | 0,0846 | 0,0418 | 0,0155 |
| **ALS binary** (TV2 chọn) | **0,1464** | **0,1302** | **0,0788** | **0,3007** | **0,1812** | **0,0908** |
| ALS + mood, α = 0,9 *(chọn trên validation)* | 0,1453 | 0,1290 | 0,0778 | 0,2992 | 0,1802 | 0,0898 |
| ALS + mood, α = 0,5 *(điểm vận hành của A2, chỉ báo cáo)* | 0,0662 | 0,0593 | 0,0319 | 0,1222 | 0,0779 | 0,0351 |

Dòng α = 0,5 **không được dùng để chọn gì**; nó là điểm vận hành định trước lấy từ A2, báo cáo để
thấy mức đánh đổi. Cột `selection_use` trong `metrics.csv` ghi rõ phân biệt này.

### 23.2 Đọc ra ba điều

**1. Module gu có giá trị rõ ràng.** ALS hơn Popularity **4,77× Recall@10 · 5,36× NDCG@10 ·
6,38× MAP@10**. Đây là câu trả lời cho "cá nhân hóa có hơn việc đưa bài phổ biến không".

**2. Ở α = 0,9 ghép tâm trạng gần như không mất gì.** Chênh dưới 1,3% ở cả 6 chỉ số
(NDCG@10 −0,92%). Trên validation α = 0,9 còn *hơn* ALS thuần (0,0887 vs 0,0862, +2,96%) nhưng
mức tăng đó **không sang được test** → kết luận đúng là **ngang nhau**, mức tăng trên validation
là nhiễu. Không được báo cáo +2,96% như một cải thiện.

**3. Đường cong α rất dốc.** NDCG@10 trên validation:

| α | 0 | 0,25 | 0,4 | 0,5 | 0,6 | 0,75 | **0,9** | 1,0 |
|---|---|---|---|---|---|---|---|---|
| NDCG@10 | 0,0004 | 0,0166 | 0,0338 | 0,0455 | 0,0605 | 0,0803 | **0,0887** | 0,0862 |
| so với α=1 | −99,5% | −80,8% | −60,8% | −47,3% | −29,8% | −6,8% | **+3,0%** | — |

Trên test, α = 0,5 mất **−54,5% NDCG@10** so với ALS thuần. Nhưng vẫn **hơn Popularity 2,44×
NDCG@10 · 2,16× Recall@10** — tức có điều khiển tâm trạng thì hệ vẫn cá nhân hóa tốt hơn baseline
rõ rệt, không trở thành vô dụng.

## 24. Hai bảng căng nhau — và đó là lập luận cho thiết kế thanh kéo

| | A2 (bốn tập) | G1 (toàn catalogue) |
|---|---|---|
| Ground truth | bài bị che **thuộc nhóm tâm trạng m** | bài user **thật sự đã nghe**, không điều kiện tâm trạng |
| α tốt nhất | **0,5** | **0,9–1,0** |
| Ở α = 0,5 | set1 **+24,0%** so với chỉ-gu | **−54,5%** NDCG@10 so với chỉ-gu |

Cả hai đều đúng vì **tối ưu hai mục tiêu khác nhau**. Khi người dùng có yêu cầu tâm trạng, α = 0,5
đáng giá; khi mục tiêu chỉ là đoán tiếp thói quen nghe, α cao hơn tốt hơn.

**Hệ quả thiết kế:** không tồn tại một α tốt nhất, nên **để người dùng kéo α là lựa chọn đúng**,
không phải cách lảng tránh việc tối ưu. Trước Phần IV nhóm chỉ biện luận điều này bằng cảm tính;
giờ có hai bảng số cho hai đầu của sự đánh đổi.

Khi bị hỏi *"sao thêm tâm trạng lại kém đi?"*: **vì tập test không chứa yêu cầu tâm trạng — người
dùng trong dữ liệu không nói họ muốn nghe gì, họ chỉ nghe. Dựng đúng tình huống có yêu cầu tâm
trạng (A2) thì ghép 0,5 thắng chỉ-gu 24,0%.**

## 25. File mới và cách chạy lại Phần IV

```bash
cd mood-model
python -m src.mood.evaluate_catalogue \
    --train ../data/train.csv --test ../data/test.csv \
    --out reports/results/g1_taste_mood_10k \
    --max-train-users 10000 --eval-users 2000 \
    --backend implicit --report-alphas 0.5
```

| File | Nội dung |
|---|---|
| `src/mood/evaluate_catalogue.py` | dựng bảng G1; nạp code TV2 từ hai nguồn, lớp `TasteMoodHybrid` |
| `reports/results/g1_taste_mood_10k/metrics.csv` | 14 dòng: validation (quét α) + test |
| `reports/results/g1_taste_mood_10k/selected_alpha.json` | α đã chọn + quy tắc chọn |
| `reports/results/g1_taste_mood_10k/manifest.json` | SHA256 dữ liệu, cấu hình, đường dẫn 2 file code TV2 |

## 26. Hạn chế của Phần IV

1. **Cohort 10.000 user**, không phải toàn bộ 289.572 — giữ nguyên cỡ của TV2 để hai dòng so được.
   Catalogue vì thế là **17.691 bài**, không phải 22.557.
2. **895 positive ở test bị loại** vì bài không nằm trong catalogue đã fit (số của TV2, giữ nguyên).
3. **Chưa có khoảng tin cậy.** Chênh −0,92% ở α = 0,9 nằm trong khoảng không phân biệt được bằng
   mắt; cần bootstrap theo user mới kết luận chắc là "ngang nhau".
4. **Mục tiêu tâm trạng là suy đoán, không phải yêu cầu thật.** Hệ đoán nhóm trội từ lịch sử nghe.
   Đây là cách duy nhất làm được khi dữ liệu không có yêu cầu tâm trạng theo lượt nghe.
5. **A2 và G1 dùng hai cấu hình ALS khác nhau** cho tới khi A2 được chạy lại bằng `binary`/8 vòng
   (xem `docs/decisions.md` 2026-11-22). Đây là việc P0 còn lại của Phần IV.

---

## 27. A2 chạy lại bằng cấu hình gu chính thức — kết luận **không đổi**

### 27.1 Vì sao phải chạy lại

A2 ở Phần II/III dùng ALS `weighting="log"` (tức `log1p(playcount)`) với **15 vòng** — cấu hình
mặc định, `docs/decisions.md` 2026-10-30 ghi rõ *"không grid-search, cần TV2 xác nhận"*. Ngày
22/11 TV2 chọn cấu hình bằng validation NDCG@10: **`binary`, 8 vòng**. Nếu để nguyên thì G1 và A2
dùng **hai mô hình gu khác nhau** trong cùng báo cáo.

Lưu ý thuật ngữ: `--weight playcount` nói **cột nào** nuôi confidence (`playcount` hay
`engagement_score`); `weighting` mới là **hàm tin cậy** (`log` / `binary` / `engagement`). Hai
thứ khác nhau, trước đây dễ bị gọi lẫn.

### 27.2 Kết quả — NDCG@3, set1 (đúng gu **và** đúng tâm trạng)

| Cấu hình ALS | cohort | n_cases | chỉ gu | ghép 0,5 | mức tăng | phân biệt tâm trạng (ghép 0,5) |
|---|---|---|---|---|---|---|
| `log` / 15 vòng *(đã công bố)* | 289.572 user · 22.557 bài | 18.001 | 0,4923 | 0,6106 | **+24,0%** | +0,3594 |
| **`binary` / 8 vòng** *(chính thức)* | 289.572 user · 22.557 bài | 18.001 | 0,4922 | **0,6120** | **+24,3%** | +0,3605 |
| **`binary` / 8 vòng** | **10.000 user · 17.691 bài** (cohort của G1) | 2.872 | 0,4796 | 0,6003 | **+25,2%** | +0,3604 |

Thứ hạng trọng số ghép **không đổi** ở cả ba: 0,5 luôn tốt hơn 0,3 và 0,7.

| | ghép 0,3 | **ghép 0,5** | ghép 0,7 |
|---|---|---|---|
| `log`/15, đầy đủ | 0,5527 | **0,6106** | 0,5669 |
| `binary`/8, đầy đủ | 0,5542 | **0,6120** | 0,5674 |
| `binary`/8, 10k | 0,5439 | **0,6003** | 0,5583 |

### 27.3 Đọc ra

**1. Kết luận A2 bền với cấu hình gu.** Đổi hàm tin cậy và số vòng chỉ làm mức tăng nhúc nhích
+24,0% → +24,3%. Mức phân biệt tâm trạng gần như không đổi (+0,3594 → +0,3605). Nghĩa là
"tâm trạng bổ sung thật cho gu" **không phải hệ quả của một cấu hình ALS may mắn**.

**2. Thu nhỏ cohort cũng không đổi kết luận** (+25,2% trên 10.000 user). Nhưng cỡ mẫu nhỏ hơn
6,3 lần (2.872 so với 18.001 cặp) và có **830 bài bị che bị loại vì ngoài catalogue** (cohort đầy
đủ: 0), nên con số này nhiễu hơn — dùng để đối chứng, không dùng làm số chính.

**3. Mô hình gu càng mù tâm trạng hơn ở cohort nhỏ**: mức phân biệt của `taste` giảm từ +0,0208
xuống **+0,0100**. Củng cố luận điểm gốc của A2.

### 27.4 Số nào dùng cho báo cáo

**Dùng `binary`/8 trên cohort đầy đủ: ghép 0,5 đạt 0,6120 ở set1, hơn chỉ-gu +24,3%.** Lý do: đó
là mô hình gu chính thức của nhóm, cùng cấu hình với bảng G1, nên cả hai bảng nói về **một hệ
thống**. Giữ dòng `log`/15 (+24,0%) trong báo cáo như **phép kiểm tra độ bền**, không phải số chính.

Kết luận thiết kế của A2 (`taste_weight = 0,5`) **không thay đổi**.

### 27.5 File

| File | Nội dung |
|---|---|
| `data/processed/taste_als_official_binary8.npz` | ALS chính thức, cohort đầy đủ (rò rỉ 0) |
| `data/processed/taste_als_official_binary8_g1_10k.npz` | ALS chính thức, cohort 10k của G1 (rò rỉ 0) |
| `data/processed/cohort_g1_10k.csv` | đúng 10.000 user của G1 (kiểm: 2.000/2.000 user G1 nằm trong) |
| `data/processed/four_sets_summary_n3_official_binary8*.csv` | bảng bốn tập |
| `reports/figures/four_sets_n3_official_binary8*.png` | hình |

```bash
# ALS chinh thuc, cohort day du
python -m src.mood.taste --split official --als-weighting binary --als-iterations 8
python -m src.mood.evaluate_four_sets --split official --n-per-set 3 --n-users 60000 \
    --als-weighting binary --als-iterations 8

# ALS chinh thuc, cohort 10k cua G1
python -m src.mood.taste --split official --als-weighting binary --als-iterations 8 \
    --users-file data/processed/cohort_g1_10k.csv --cohort-tag g1_10k
python -m src.mood.evaluate_four_sets --split official --n-per-set 3 --n-users 60000 \
    --als-weighting binary --als-iterations 8 \
    --cohort-tag g1_10k --users-file data/processed/cohort_g1_10k.csv
```

Mặc định của `taste.py` và `evaluate_four_sets.py` **không đổi** (`log`/15 vòng, hậu tố rỗng), nên
mọi số Phần I–III vẫn tái lập đúng và không file nào bị ghi đè.

---

## 28. Phần V — Bộ nhãn tâm trạng do người nghe gán (đang chạy)

Đây là ưu tiên phương pháp số 1 mà nhóm tự ghi trong báo cáo 09/11: *"Ưu tiên đầu là tạo một tập
nhãn độc lập."* Lý do: **mọi** nhãn tâm trạng hiện có là nhãn yếu suy từ tag Last.fm theo bảng
trọng số nhóm tự đặt, nên T2, A1 và L1 đều đang được chấm bằng chính hệ nhãn sinh ra chúng.

### 28.1 Thiết kế mẫu — 180 bài, phân tầng

`src/mood/build_label_set.py`. Phân tầng `label_status` × `mood_pred` = 3 × 5 = **15 ô, mỗi ô 12
bài**, lấy trong kho 22.133 bài của catalogue chính thức có link nghe. Thứ tự hàng đã trộn.

| | buon | cang_thang | nang_dong | thu_gian | vui |
|---|---|---|---|---|---|
| `labeled` | 12 | 12 | 12 | 12 | 12 |
| `conflict` | 12 | 12 | 12 | 12 | 12 |
| `no_emotion_tag` | 12 | 12 | 12 | 12 | 12 |

Ba tầng trả lời ba câu khác nhau: nhãn tag có khớp người nghe không · bỏ `conflict` là đúng hay oan
· chỗ chỉ có mô hình đoán thì sai cỡ nào. Khối lượng: ~90 phút audio, ~2–2,5 giờ/người.

**Nghe bằng gì:** cột `spotify_preview_url` của `Music Info.csv` còn phục vụ audio thật — kiểm bằng
range request: HTTP 206, `audio/mpeg`, magic `ID3`, phủ **100%** cả 50.683 bài (thử lại 10/180 ngày
28/11: 10/10 còn sống). Nên bộ nhãn này là **nhãn dựa trên nghe**, không phải suy từ metadata.

### 28.2 Công cụ gán nhãn

`src/mood/make_label_tool.py` → `annotation/gan_nhan.html`, một file HTML tĩnh (69 KB), mở bằng
trình duyệt, không cần cài đặt hay tài khoản. Nhúng trình phát 30 giây; 5 nút nhóm đặt **đúng toạ
độ centroid đã học** trên mặt phẳng valence × energy:

| nhóm | valence | energy | vị trí nút (top) |
|---|---|---|---|
| cang_thang | 0,295 | 0,876 | 17,9% |
| nang_dong | 0,490 | 0,795 | 30,7% |
| vui | 0,653 | 0,643 | 55,2% |
| **buon** | 0,310 | **0,589** | **63,7%** |
| **thu_gian** | 0,402 | **0,478** | **81,6%** |

Hai dòng cuối là lý do bố cục này đáng làm: **nhóm buồn có energy cao hơn nhóm thư giãn**, nên bẫy
"buồn = nhạc nhẹ" được hình học của chính trang phủ định. Trang không chứa `mood_label`,
`mood_pred`, `label_status` hay `tags` (kiểm: 0 lần xuất hiện) — giữ nguyên tính mù.

### 28.3 Chấm đồng thuận

`src/mood/score_agreement.py`: Fleiss' kappa, Cohen's kappa từng cặp, nhãn chốt đa số phiếu (≥2
phiếu, hoà → `tranh_chap`), và tỷ lệ khớp với nhãn tag T2 / dự đoán T4 / nhãn LLM, **tách theo từng
tầng**. Kiểm đầu-cuối bằng 3 bộ nhãn giả: κ = 0,5805, chốt 167/180, 13 tranh chấp; CSV do
`gan_nhan.html` xuất ra được script đọc đúng (round-trip 10 cột, chịu được tên bài có dấu phẩy và
dấu ngoặc kép).

### 28.4 Chạy L1 trên đúng 180 bài này (`--stage gold`)

Dòng "so với LLM" lẽ ra chỉ có **n ≈ 4**, vì L1 cũ chạy trên 1.000 + 1.597 bài khác. Thêm nhánh
`--stage gold --tracks-file` vào `labeling_llm.py` để chạy trên đúng danh sách bài:

| biến thể | bài | LLM dám chọn nhóm | `khong_ro` |
|---|---|---|---|
| `llm_ten` (tên + nghệ sĩ) | 180 | 179 (**99,4%**) | 1 |
| `llm_ten_tag` (thêm tag) | 180 | 173 (**96,1%**) | 7 |

**Hai biến thể chỉ trùng nhau 117/180 bài (65,0%)** — cho LLM xem tag làm nó đổi ý ở **63 bài
(35,0%)**. Con số này tính cả `khong_ro` là một dạng lệch; nếu chỉ xét 172 bài mà cả hai biến thể
đều chọn một nhóm thật thì khớp 68,0%, lật **32,0%** (mục 29.4 so với mẫu 1.500 bài).

Con số này độc lập với nhãn người và đo được ngay: tag không phải thông tin phụ trợ nhẹ mà là thứ
lật khoảng một phần ba quyết định. Bộ nhãn người sẽ cho biết **lật theo chiều đúng hay sai**.

Backend `openai_compat` / `openai/gpt-oss-120b` (Groq), 10 lượt gọi, ~18 nghìn token, trong hạn mức
miễn phí. Nhãn **không in ra terminal** và chỉ đối chiếu sau khi cả ba người gán xong.

### 28.5 File

```
annotation/mood_gold_blind.csv                 180 bài, chỉ link + tên (bản mù)
annotation/nhan_{nhu,han,thy}.csv              bản trống cho từng người
annotation/gan_nhan.html                       công cụ gán nhãn
annotation/KEY_KHONG_MO_TRUOC_KHI_GAN.csv      đáp án máy — mở sau khi gán xong
docs/huong_dan_gan_nhan_mood.md                hướng dẫn 7 mục
data/processed/llm_labels_openai_compat_gpt-oss-120b_llm_ten{,_tag}_gold.csv
```

```bash
python -m src.mood.build_label_set --n-per-cell 12 --labellers nhu,han,thy
python -m src.mood.make_label_tool
python -m src.mood.labeling_llm --backend openai_compat --stage gold
python -m src.mood.score_agreement          # sau khi đủ ba file nhãn
```

### 28.6 Chưa có gì để kết luận

Mục này **chưa có kết quả**: chưa ai gán nhãn. Ba điều đã biết trước và nên ghi vào báo cáo:

1. **Dòng nhãn tag T2 sẽ có n ≈ 40–60**, không phải 180 — hai tầng kia chính là chỗ tag bó tay.
   Đúng thiết kế, không phải lỗi.
2. **`do_tu_tin` mặc định là `2`** trong công cụ, nên cột đó lệch về 2 ở bài nào người gán không
   chủ động sửa. Chỉ dùng để lọc các bài đánh dấu `1` (đoán), **không dùng như thang đo định lượng**.
3. **Kappa thấp không phải thất bại.** Nếu ba người chỉ đồng thuận κ ≈ 0,45 thì đó là **giới hạn
   trên** của bài toán và không mô hình nào nên được kỳ vọng vượt mức đó — một phát hiện đáng viết.

### 28.7 Đặc trưng nào thật sự tách `vui` khỏi `nang_dong` trong nhãn T2

Đo trên 6.434 bài tầng `labeled` (2.434 `vui` + 4.000 `nang_dong`), **đã loại 180 bài của tập nhãn
người**. Cột cuối là hiệu trung bình chia độ lệch chuẩn gộp (Cohen's d).

| đặc trưng | vui | nang_dong | d |
|---|---|---|---|
| **instrumentalness** | 0,055 | 0,337 | **+0,96** |
| energy | 0,633 | 0,789 | +0,89 |
| acousticness | 0,224 | 0,067 | −0,82 |
| valence | 0,669 | 0,522 | −0,60 |
| tempo | 118,0 | 131,4 | +0,50 |
| loudness | −8,34 | −7,09 | +0,38 |
| **danceability** | **0,662** | **0,625** | **−0,24** |
| mode | 0,608 | 0,565 | −0,09 |

Ba điều, theo mức quan trọng tăng dần:

1. **`danceability` không tách được gì**, và còn lệch *ngược* chiều trực giác: `vui` nhảy được hơn
   `nang_dong`. Tiêu chí "muốn nhảy / thúc giục cơ thể" trong guideline bản đầu vì vậy là **sai** —
   đã sửa 28/11 thành thủ tục hai câu hỏi dựa trên *tích cực* rồi *cường độ*.
2. **`nang_dong` không phải nhóm tích cực.** 46% bài `nang_dong` có valence < 0,5 (so với 23% của
   `vui`), và trong khoảng valence 0,7–1,0 tag chia gần đúng 50–50 giữa hai nhóm. Sơ đồ bốn góc ở
   bản đầu đặt `nang_dong` vào góc "tích cực, sôi" là **mô tả sai** chính dữ liệu của nhóm.
3. **Đặc trưng tách mạnh nhất lại là `instrumentalness` (d = +0,96), không phải valence hay
   energy.** `nang_dong` của T2 có instrumentalness 0,337 so với 0,055 của `vui` — gấp 6 lần — và
   acousticness thấp hơn nhiều. Nghĩa là nhãn `nang_dong` suy từ tag **có thể đang bắt thể loại
   (electronic/instrumental) chứ không bắt tâm trạng**. Nếu đúng thì đây là một lỗi hệ thống của
   bảng trọng số tag, không phải nhiễu.

**Điểm 3 là giả thuyết, chưa phải kết luận**, vì nó đo trên chính nhãn T2 nên không tự kiểm được.
Bộ nhãn người là phép kiểm: nếu người nghe xếp nhạc electronic có giọng hát vui vào `vui` trong khi
T2 xếp vào `nang_dong`, thì giả thuyết đứng. **Phải kiểm bằng cách tách theo `instrumentalness` khi
chấm `score_agreement`** — chưa làm được trước khi có nhãn người.

> ⚠️ **Rủi ro nhiễm chéo đã biết.** Ba số liệu trên được đo *trước khi* TV3 gán nhãn, và TV3 đã đọc
> chúng. Guideline **không** chứa thông tin về `instrumentalness` nên TV2 và TV3-khác (Thy) vẫn
> gán nhãn mù với trục này. Khi phân tích phải đối chiếu: nếu riêng nhãn của `nhu` khớp T2 trên các
> bài instrumental cao nhiều hơn hẳn nhãn của `han`/`thy`, thì đó là dấu hiệu nhiễm và phải ghi vào
> hạn chế.

### 28.8 Thay tạm nhãn người bằng đối chiếu hệ nhãn — và tại sao nó *không* thay được

Nhóm không kịp gán nhãn trước buổi báo cáo, nên mục này dùng nhãn LLM thay chỗ. Phải nói trước:
**nó không thay được, và dưới đây là số chứng minh điều đó.** Những gì chạy được vẫn là kết quả
thật và báo cáo được, chỉ là trả lời câu hỏi yếu hơn.

`src/mood/compare_label_systems.py`, chạy trên 180 bài của tập nhãn. Bốn hệ, kèm nguồn thông tin:

| hệ | nguồn thông tin | phủ được |
|---|---|---|
| T2 bảng tag | tag | 60/180 (33,3%) |
| T4 mô hình thật đoán | âm thanh | 120/180 (66,7%) |
| L1 LLM tên bài | tên bài + nghệ sĩ | 179/180 (99,4%) |
| L1 LLM tên + tag | tên + tag | 173/180 (96,1%) |

#### Bẫy phải tránh: `mood_pred` **không** phải dự đoán mô hình ở mọi bài

`mood_source` trong `track_mood.parquet` ghi `tag` ở **26.752** bài và `model` ở phần còn lại. Ở bài
`mood_source == "tag"`, cột `mood_pred` **là bản sao của `mood_label`**: so hai cột trên toàn dữ
liệu ra **99,88%**. Lần chạy đầu của bảng trên vì vậy hiện "T2 ↔ T4 khớp 100,0%, kappa 1,000" như
thể hai hệ độc lập cùng kết luận. Đã sửa: dòng T4 chỉ tính ở bài `mood_source == "model"`.
`score_agreement.py` mắc đúng lỗi này và cũng đã sửa — **nếu không, bảng nhãn người sau này sẽ
nhân đôi dòng T2 và không ai nhận ra.**

#### Khớp nhau từng cặp (180 bài)

| hệ A | hệ B | đầu vào | n | khớp | Cohen's κ |
|---|---|---|---|---|---|
| L1 tên bài | L1 tên + tag | tên ↔ tên + tag | 172 | 68,0% | 0,594 |
| T2 bảng tag | L1 tên + tag | tag ↔ tên + tag | 59 | 62,7% | 0,534 |
| T2 bảng tag | L1 tên bài | tag ↔ tên | 59 | **59,3%** | **0,492** |
| T4 mô hình | L1 tên bài | âm thanh ↔ tên | 120 | **32,5%** | **0,156** |
| T4 mô hình | L1 tên + tag | âm thanh ↔ tên + tag | 114 | 31,6% | 0,146 |

Tách theo tầng, chỗ quan trọng nhất là tầng `no_emotion_tag` — đúng chỗ tag bó tay và cần nhãn nhất:

| tầng | T4 ↔ L1 tên | κ |
|---|---|---|
| `labeled` | 59,3% | 0,492 |
| `conflict` | 36,7% | 0,208 |
| **`no_emotion_tag`** | **28,3%** | **0,104** |

#### Không thể tam giác hoá — đây là phát hiện, không phải thiếu dữ liệu

Số bài có **cả** T2 và T4-mô-hình: **0**. Hai cột loại trừ nhau theo thiết kế (T2 chỉ tồn tại ở bài
có tag cảm xúc; T4-mô-hình chỉ tồn tại ở bài không có). Nên ý tưởng "ba nguồn thông tin rời nhau
cùng xác nhận một nhãn" là **bất khả thi về mặt cấu trúc**. Chỉ còn hai phép so, trên hai tập bài
rời nhau:

- bài **có** tag cảm xúc: T2 ↔ L1 = 59,3%, κ = 0,492 (n = 59)
- bài **tag bó tay**: T4 ↔ L1 = 32,5%, κ = 0,156 (n = 120)

Kết luận: **không có cách nào xác nhận nhãn bằng chính các hệ tự động này**, và chỗ cần nhãn nhất
lại là chỗ hai hệ còn lại gần như không đồng ý gì (κ = 0,10). Đó chính là lập luận mạnh nhất cho
việc phải có nhãn người — mục 28 giữ nguyên là việc còn phải làm, không bị mục này thay thế.

---

## 29. L1 — gán nhãn bằng LLM: **kết quả âm**, không dùng cho hệ thống

Backend `openai_compat` / `openai/gpt-oss-120b` (Groq), `temperature = 0`. Hai biến thể khác nhau
đúng một điều: có cho LLM xem cột `tags` hay không.

### 29.1 Nhánh hiệu chuẩn — 1.500 bài **đã có** nhãn tag (mẫu `rng(seed=42)`)

Mốc so sánh trước đã: nhãn T2 trên mẫu này lệch nặng — `cang_thang` 42,7%, `thu_gian` 30,5%,
`nang_dong` 13,7%, `vui` 6,9%, `buon` 6,3%. Nên **cứ đoán `cang_thang` cho mọi bài là đúng 42,7%**.

| cách gán | trùng nhãn tay T2 | hơn mức đoán bừa | khớp vị trí âm thanh | `khong_ro` |
|---|---|---|---|---|
| bảng tay T2 | 100% (định nghĩa) | — | **50,7%** | 0% |
| `llm_ten` (tên + nghệ sĩ) | 51,4% | **+8,7 điểm** | **38,3%** | 5,6% |
| `llm_ten_tag` (+ tag) | 72,6% | +29,8 điểm | 44,8% | 3,1% |

Hai cách đọc bắt buộc:

1. **`llm_ten` chỉ hơn mức đoán bừa 8,7 điểm.** Đọc tên bài gần như không cho thêm thông tin tâm
   trạng trên bộ này.
2. **72,6% của `llm_ten_tag` không phải bằng chứng chất lượng.** Nhãn T2 *sinh ra từ tag*, nên cho
   LLM xem tag là cho nó dò lại chính bảng trọng số. Hai hệ dùng chung đầu vào thì khớp là đương
   nhiên. Bằng chứng: đo bằng tiêu chí **không** dùng tag — vị trí trong không gian valence×energy —
   thì cả hai biến thể LLM đều **kém hơn** bảng tay (38,3% và 44,8% so với 50,7%).

### 29.2 Nhánh mở rộng — 1.600 bài **tag bó tay**

| nhãn dùng để huấn luyện T3 | số bài có nhãn | macro-F1 | accuracy |
|---|---|---|---|
| chỉ bảng tay T2 | 12.245 | **0,5656** | 0,7069 |
| tay + `llm_ten` | 13.842 (**+1.597**) | **0,5236** | 0,6430 |

**Thêm nhãn LLM làm bộ phân loại tụt 0,042 macro-F1 (−7,4% tương đối).** Độ phủ tăng 13%, chất
lượng giảm đủ để đổi lại là lỗ. Nhãn LLM ở nhánh này chỉ khớp vị trí âm thanh **30,5%**.

### 29.3 Tách theo độ phổ biến — lo ngại rò rỉ trí nhớ **không** thành hiện thực

Docstring của module đặt ra đúng lo ngại này: LLM biết sẵn bài nổi tiếng nên chỉ kết quả ở nhóm bài
ít người nghe mới khái quát được. Số thực tế đi **ngược** dự đoán:

| nhóm phổ biến | `llm_ten` trùng T2 | `llm_ten_tag` trùng T2 | n |
|---|---|---|---|
| ít nghe nhất (25%) | **57,0%** | **81,8%** | 387 |
| 25–50% | 53,2% | 69,9% | 363 |
| 50–75% | 44,7% | 65,1% | 375 |
| nổi nhất (25%) | 50,6% | 73,1% | 375 |

Nhóm **ít nghe nhất lại khớp cao nhất**, ở cả hai biến thể. Nên 51,4% ở mục 29.1 **không** do LLM
nhớ bài nổi tiếng. Giả thuyết (chưa kiểm): bài ít nghe trong bộ này nghiêng về thể loại khuôn mẫu
(metal, ambient) có tên bài báo hiệu tâm trạng rõ hơn nhạc pop nổi tiếng. Không dùng giả thuyết này
làm kết luận.

### 29.4 Kết luận và cách viết vào báo cáo

**L1 không dùng được cho hệ thống.** Viết đúng như vậy, đừng che: một hướng đã thử, đo tử tế bằng
hai nhánh và một phép kiểm độ phổ biến, và nó thất bại. Giá trị của nó là:

1. **Phủ định một giải pháp hiển nhiên.** "Hạn chế lớn nhất là 43,8% catalogue không có nhãn tag →
   nhờ LLM đọc tên bài gán bù" là hướng ai cũng nghĩ ra; giờ có số cho thấy nó làm hỏng bộ phân
   loại, không phải chỉ phỏng đoán.
2. **Chỉ ra bảng tay T2 mạnh hơn tưởng.** Theo tiêu chí âm thanh độc lập, T2 (50,7%) hơn cả hai
   biến thể LLM. Bảng trọng số tag tự đặt không phải mắt xích yếu nhất.
3. **Đo được ảnh hưởng của tag lên LLM.** Hai biến thể khác nhau đúng một điều (có cho xem tag hay
   không), cùng mô hình, cùng prompt, `temperature = 0` — nên mọi chênh lệch đều do tag. Tính trên
   các bài **cả hai biến thể đều chọn một nhóm thật**:

   | tập bài | n | khớp nhau | tag lật quyết định |
   |---|---|---|---|
   | 1.500 bài hiệu chuẩn | 1.371 | 62,1% | **37,9%** |
   | 180 bài tập nhãn | 172 | 68,0% | **32,0%** |

   Nếu tính cả `khong_ro` là một dạng lệch thì lần lượt là 43,2% và 35,0%. Dù đếm cách nào, tag
   cũng lật khoảng **một phần ba** quyết định — nó không phải thông tin phụ trợ nhẹ.

### 29.5 File

```
data/processed/llm_labels_openai_compat_gpt-oss-120b_llm_ten_calib.csv       1.500 bài
data/processed/llm_labels_openai_compat_gpt-oss-120b_llm_ten_tag_calib.csv   1.500 bài
data/processed/llm_labels_openai_compat_gpt-oss-120b_llm_ten_expand.csv      1.600 bài
data/processed/llm_labels_openai_compat_gpt-oss-120b_llm_ten{,_tag}_gold.csv   180 bài
data/processed/llm_compare.csv · llm_by_popularity.csv · label_systems_compare.csv
```

```bash
python -m src.mood.labeling_llm --backend openai_compat --stage calib --n-calib 1500
python -m src.mood.labeling_llm --backend openai_compat --stage eval  --n-calib 1500
python -m src.mood.compare_label_systems
```

`track_mood_labels.parquet` **không** bị ghi đè ở bất kỳ bước nào.

---

## 30. P1 — suy nhãn tâm trạng từ **lịch sử nghe** (thầy đề xuất 28/11)

Ý tưởng: suy ngược từ thông tin bài hát + lịch sử nghe. Nếu người nghe bài A cũng nghe B, C, D mà
B, C, D đã biết là `buon`, thì A có xu hướng `buon`. Cụ thể: lấy `item_factors` của ALS chính thức
(289.572 user × 22.557 bài, 32 nhân tố), tìm k bài **đã có nhãn** gần nhất theo cosine, bỏ phiếu có
trọng số. `src/mood/propagate_mood.py`.

Đây là **nguồn thông tin thứ tư**, rời hẳn ba nguồn đang dùng:

| hệ | nguồn |
|---|---|
| T2 bảng tay | tag Last.fm |
| T3 / T4 bộ phân loại | đặc trưng âm thanh |
| L1 LLM | tên bài + nghệ sĩ |
| **P1 lan truyền** | **hành vi đồng-nghe** |

### 30.1 Chọn k — 12.245 bài có nhãn tag, 5 fold theo nghệ sĩ, phiếu tính out-of-fold

Mốc đoán nhóm phổ biến nhất trên tập này: **40,9%**.

| k | trùng nhãn tag | hơn mốc | macro-F1 |
|---|---|---|---|
| 5 | 68,3% | +27,4 điểm | 0,5618 |
| 10 | 70,4% | +29,5 điểm | 0,5812 |
| **25** | **71,1%** | **+30,2 điểm** | **0,5861** |
| 50 | 71,4% | +30,4 điểm | 0,5845 |

Chọn **k = 25**: macro-F1 cao nhất, và k = 50 chỉ hơn 0,3 điểm accuracy nhưng macro-F1 thấp hơn.

Phiếu **bắt buộc** tính out-of-fold. Nếu để mỗi bài nhìn nhãn của chính nó thì cosine = 1 với bản
thân và accuracy ra 100% một cách vô nghĩa — có test chặn (`test_propagate_mood.py`).

### 30.2 Kết quả chính — ghép với âm thanh, cùng giao thức T3

| bộ phân loại T3 huấn luyện trên | nguồn thông tin | macro-F1 | accuracy |
|---|---|---|---|
| chỉ đặc trưng âm thanh | âm thanh | 0,5656 | 0,7069 |
| chỉ lan truyền đồng-nghe (k=25) | lịch sử nghe | 0,5861 | 0,7115 |
| **ghép cả hai** | âm thanh + lịch sử nghe | **0,6518** | **0,7764** |

**+0,0861 macro-F1 so với chỉ âm thanh (+15,2% tương đối).** Dòng đầu tái lập **đúng** 0,5656 của
mục 29.2, nên ba dòng so được với nhau: cùng 12.245 bài, cùng 12 đặc trưng âm thanh gốc, cùng
`GroupKFold` 5 fold theo nghệ sĩ, cùng bộ GBM.

Đây là mức cải thiện lớn nhất mà module tâm trạng đạt được từ một nguồn đặc trưng mới. Để so:
L1 (LLM đọc tên bài) **làm tụt** macro-F1 xuống 0,5236.

### 30.3 Hai hạn chế đã đo

**1. Yếu đi đúng chỗ cần nhất.** Bài tag bó tay thường ít người nghe, mà ALS cần dữ liệu nghe:

| nhóm phổ biến | lan truyền trùng nhãn tag |
|---|---|
| nổi nhất (25%) | 77,6% |
| 50–75% | 74,7% |
| 25–50% | 70,4% |
| **ít nghe nhất (25%)** | **62,0%** |

Giảm đơn điệu, chênh 15,6 điểm giữa hai đầu. Vẫn hơn mốc 40,9% là **+21,1 điểm** ở quartile xấu
nhất, nên dùng được, nhưng phải báo cáo kèm phân tầng. Lưu ý đây là chiều **ngược** với L1, nơi
nhóm ít nghe lại khớp cao nhất (mục 29.3).

**2. Khuếch đại độ lệch nhãn.** Lan truyền cho 9.888 bài tag bó tay cho phân bố:

| | thu_gian | cang_thang | nang_dong | vui | buon |
|---|---|---|---|---|---|
| P1 lan truyền | **45,0%** | 29,9% | 12,9% | 7,7% | 4,6% |
| T4 âm thanh | 29,5% | 24,9% | 15,7% | 15,1% | 14,7% |

P1 dồn 74,9% số bài vào hai nhóm lớn nhất, còn `buon` chỉ 4,6%. Nó kế thừa và làm nặng thêm độ
lệch của nhãn tag. Hai hệ chỉ khớp nhau **37,6%** trên tập này — hai nguồn rời nhau mang thông tin
thật sự khác nhau, và đó cũng là lý do ghép chúng lại được +15,2%.

### 30.4 ⚠️ Rủi ro vòng lặp với bộ gợi ý — **phải đọc trước khi dùng cho hệ thống**

Điểm ghép của A2 là `α·taste(ALS) + (1−α)·mood`. **Nếu `mood` cũng suy từ ALS thì hai số hạng tương
quan với nhau**, và kết luận "+24,3% nhờ thêm tâm trạng" (mục 27) một phần trở thành ALS tự chấm
chính nó.

Hiện `mood_pred` suy từ **đặc trưng âm thanh**, rời hẳn ALS, nên A2 còn sạch. Vì vậy:

- Dùng P1 làm **công cụ đo và đối chiếu**: an toàn, không ảnh hưởng A2. Đây là cách nên làm trước.
- Dùng P1 cho **nhãn sản xuất** (đưa `conghe_*` vào T3/T4): **bắt buộc chạy lại A2** và báo cáo cả
  hai số, vì +24,3% cũ không còn hợp lệ.

`mood_propagated.csv` đã sinh ra nhưng **chưa** đưa vào `track_mood_labels.parquet` hay bất kỳ
bước nào của hệ thống.

### 30.5 File và cách chạy lại

```
src/mood/propagate_mood.py                     · tests/test_propagate_mood.py (7 test)
data/processed/propagate_compare.csv           bảng 3 dòng của mục 30.2
data/processed/mood_propagated.csv             9.888 bài + độ tin cậy (CHƯA dùng)
```

```bash
python -m src.mood.propagate_mood --sweep 5,10,25,50 --fill
```

Cần `data/processed/taste_als_official_binary8.npz` (sinh bởi `src/mood/taste.py`).

---

## 31. M1/M2 — đa phương thức: thêm **tín hiệu âm thanh thật** của bài hát

Đây là đề xuất thứ hai của thầy, hiểu đúng: lấy **âm thanh bài hát** làm một phương thức,
không phải thu giọng người dùng.

### 31.1 Vì sao đáng làm

12 đặc trưng T3 đang dùng (`danceability`, `energy`, `valence`, `acousticness`…) là **mô tả mức
cao do Spotify tính sẵn** — chúng đã nén mất phần âm sắc. Một bản guitar mộc buồn và một bản synth
buồn có thể cùng `valence = 0,3` và `energy = 0,4`, nhưng nghe khác hẳn nhau.

Điều kiện làm được: cột `spotify_preview_url` phục vụ MP3 thật, phủ 100%. Tải **2.000/2.000 bài
thành công, 0 bài hỏng**.

### 31.2 Đặc trưng trích ra — 133 chiều

`src/mood/audio_features.py`, dùng librosa trên preview 30 giây, 22.050 Hz, mono.

| nhóm | số chiều | mang thông tin gì |
|---|---|---|
| MFCC 20 + delta-MFCC 20 | 80 | âm sắc và biến thiên âm sắc |
| chroma 12 | 24 | nội dung hoà âm |
| spectral contrast 7 | 14 | khoảng cách đỉnh–đáy phổ, độ "trong" của tiếng |
| centroid, rolloff, bandwidth, flatness, ZCR, RMS, onset | 14 | độ sáng, độ ồn, độ to, mật độ nhịp |
| tempo | 1 | nhịp ước lượng |

Mỗi nhóm lấy **cả mean và std** qua thời gian: std cho biết bài có đổi sắc thái giữa chừng không —
thứ mà một con số trung bình che mất. Chi phí: ~2,8 giây/bài, 2.000 bài mất 10 phút với 9 tiến trình.

### 31.3 Kết quả — `src/mood/multimodal.py`

Mọi nhánh chạy trên **cùng 2.000 bài**, cùng bộ GBM của T3, cùng 5 fold theo nghệ sĩ. Mốc đoán
nhóm phổ biến nhất trên mẫu này: 42,4%.

| nhánh | số cột | macro-F1 | accuracy | so nhánh 1 |
|---|---|---|---|---|
| 1. chỉ mô tả Spotify | 12 | 0,5106 | 0,6920 | — |
| 2. chỉ tín hiệu âm thanh | 133 | **0,5582** | 0,7390 | **+0,0476** |
| 3. Spotify + tín hiệu | 145 | 0,5810 | 0,7475 | +0,0704 |
| 4. Spotify + đồng-nghe | 17 | 0,6199 | 0,7610 | +0,1093 |
| 5. **cả ba phương thức** | 150 | **0,6696** | **0,7950** | **+0,1590** |

Ba điều đọc ra:

1. **Tín hiệu thô một mình đã hơn 12 mô tả của Spotify** (0,5582 so với 0,5106). Spotify nén 30
   giây nhạc xuống 12 con số và việc đó làm mất thông tin phân loại được — giờ có số chứng minh.
2. **Ba phương thức bổ sung cho nhau, không thay nhau.** Thêm tín hiệu vào Spotify được +0,0704;
   thêm đồng-nghe được +0,1093; có đồng-nghe rồi thêm tín hiệu vẫn được thêm **+0,0497**
   (0,6199 → 0,6696). Nếu chúng mang cùng thông tin thì bước cuối đã không tăng.
3. **+31,1% tương đối** so với chỉ dùng mô tả Spotify.

### 31.4 Chú ý khi trích dẫn số

Mẫu ở đây là **2.000 bài**, không phải 12.245 bài của mục 29 và 30. Vì ít dữ liệu huấn luyện hơn
nên mọi con số thấp hơn: nhánh "chỉ Spotify" ở đây đạt 0,5106 trong khi trên 12.245 bài là 0,5656.
**Không được so 0,6696 với 0,6518 của mục 30** — khác cỡ mẫu. Phép so hợp lệ duy nhất là giữa năm
nhánh trong cùng bảng 31.3.

Muốn một con số so trực tiếp được với mục 29–30 thì phải trích đặc trưng cho cả 12.245 bài: thêm
~4,3 GB tải về và khoảng 65 phút CPU. **Chưa làm.**

### 31.5 Phần "voice" đúng nghĩa vẫn còn thiếu

Đề xuất của thầy nói tới *voice sentiment*. Những gì chạy ở trên lấy **toàn bộ bản phối**, chưa
tách riêng giọng hát. Bước tiếp theo đúng hướng đó:

1. Tách stem bằng Demucs → được track giọng riêng.
2. Trích đặc trưng giọng (hoặc chạy mô hình nhận dạng cảm xúc giọng) trên stem đó.
3. Nối vào nhánh 5 và đo lại.

Chi phí: Demucs mất khoảng 5–10 giây CPU mỗi bài → 2.000 bài mất **3–6 giờ**. Lưu ý trần độ phủ:
23,6% bài có `instrumentalness` > 0,5, tức gần như không có giọng để tách.

Một hướng rẻ hơn đáng thử trước: dùng mô hình nhúng âm thanh đã huấn luyện sẵn (Wav2Vec2 hoặc MERT
qua `transformers`) thay cho đặc trưng thủ công — không cần tách stem, và embedding học được
thường mạnh hơn MFCC.

### 31.6 File

```
src/mood/audio_features.py      · tests/test_audio_features.py (8 test)
src/mood/multimodal.py
data/processed/audio_features_2000.parquet   2.000 × 133 (1,5 MB, không commit — dẫn xuất)
data/processed/multimodal_compare.csv        bảng 31.3
data/audio_previews/                          695 MB mp3 (không commit)
```

```bash
pip install librosa soundfile
python -m src.mood.audio_features --n 2000
python -m src.mood.multimodal --audio data/processed/audio_features_2000.parquet
```

---

## 32. M3 — embedding **pre-trained** thay đặc trưng âm thanh thủ công

Tiếp đúng hướng mục 31.5 đã đề xuất. Câu hỏi: **đặc trưng thủ công (MFCC, chroma, contrast) có
phải cách tốt nhất để đọc tín hiệu âm thanh không**, hay một mô hình đã học từ hàng nghìn giờ
audio đọc tốt hơn.

### 32.1 Ba mô hình, và vì sao không dùng MERT

| tên | mô hình | huấn luyện trên | chiều |
|---|---|---|---|
| `clap` | `laion/clap-htsat-unfused` | tương phản **nhạc** ↔ văn bản | 512 |
| `ast` | `MIT/ast-finetuned-audioset-10-10-0.4593` | AudioSet (527 lớp âm thanh, nhiều nhạc) | 768 |
| `wav2vec2` | `facebook/wav2vec2-base` | **tiếng nói** — đối chứng có chủ đích | 768 |

**MERT-v1-95M bị bỏ dù sát bài toán nhất.** Repo của nó trên Hugging Face đòi
`trust_remote_code=True`, tức tải và **thực thi code lạ** từ Hub trên máy thành viên nhóm. Không
đổi lấy một con số trong bài tập. Cả ba mô hình trên đều có class gốc trong `transformers`.

`wav2vec2` ở đây **không phải để thắng**: nó là đối chứng để tách hai giả thuyết — "embedding tốt
hơn vì nhiều chiều hơn" so với "embedding tốt hơn vì được huấn luyện đúng miền". Nếu một mô hình
tiếng nói 768 chiều cũng thắng thì lời giải thích là số chiều.

Mỗi preview 30 giây cắt **3 cửa sổ 10 giây**, embed từng cửa sổ rồi lấy trung bình — cả ba mô
hình đều có độ dài đầu vào cố định (~10 giây), nên nếu chỉ lấy 10 giây đầu thì nhánh pre-trained
chỉ thấy 1/3 lượng thời gian nhánh librosa thấy và chênh lệch đo được sẽ lẫn hiệu ứng độ phủ.

### 32.2 Kết quả

Cùng 2.000 bài, cùng bộ GBM của T3, cùng `GroupKFold` 5 fold theo nghệ sĩ. Mốc đoán nhóm phổ
biến nhất: **42,4%**.

| nhánh | số cột | macro-F1 | accuracy | so librosa |
|---|---|---|---|---|
| 1. librosa thủ công | 133 | 0,5582 | 0,7390 | — |
| 2. **`ast`** | 768 | **0,6403** | **0,7880** | **+0,0820** |
| 2. `clap` | 512 | 0,6266 | 0,7780 | +0,0684 |
| 2. `wav2vec2` | 768 | 0,5300 | 0,7205 | **−0,0283** |
| 3. librosa + `ast` | 901 | 0,6412 | 0,7915 | +0,0830 |
| 3. librosa + `clap` | 645 | 0,6296 | 0,7785 | +0,0714 |
| 3. librosa + `wav2vec2` | 901 | 0,5564 | 0,7425 | −0,0018 |
| 4. librosa + cả ba embedding | 2.181 | 0,6446 | 0,7885 | +0,0864 |
| 5. Spotify + librosa + cả ba | 2.193 | 0,6406 | 0,7890 | +0,0824 |

### 32.3 Bốn điều đọc được

**1. Embedding pre-trained thắng đặc trưng thủ công rõ rệt.** `ast` một mình đạt 0,6403 so với
0,5582 của 133 đặc trưng librosa — hơn **+14,7% tương đối**. Đây là mức cải thiện lớn thứ hai
module tâm trạng đạt được từ một nguồn đặc trưng mới, sau lan truyền đồng-nghe.

**2. Đối chứng tiếng nói THẤT BẠI, và đó là kết quả có giá trị.** `wav2vec2` cũng 768 chiều,
cũng pre-trained, nhưng **kém hơn librosa** (0,5300 so với 0,5582). Vậy lời giải thích "nhiều
chiều nên tốt hơn" bị loại: thứ quyết định là **miền huấn luyện**. Một mô hình học từ tiếng nói
không biết gì hữu ích về tâm trạng âm nhạc, dù vẫn là mô hình âm thanh.

**3. Đặc trưng thủ công gần như vô dụng khi đã có `ast`.** 0,6403 → 0,6412 khi thêm cả 133 cột
librosa, tức **+0,0009**. AST đã bao trọn thông tin mà MFCC/chroma/contrast mang lại. Nếu chọn
một biểu diễn âm thanh duy nhất cho sản xuất thì là `ast`, không cần kéo theo librosa.

**4. Và 12 mô tả Spotify cũng không thêm gì.** 0,6446 → 0,6406 khi thêm chúng vào — nhỏ hơn một
chút, tức nằm trong mức nhiễu. Mục 31 kết luận tín hiệu âm thanh hơn mô tả Spotify; mục này đẩy
thêm một bước: khi đã có embedding đúng miền thì **mô tả Spotify không còn đóng góp đo được nào**.

### 32.4 Hạn chế phải nêu trong báo cáo

**Chỉ có một lần chạy CV cho mỗi nhánh, KHÔNG có khoảng tin cậy.** `GroupKFold` không trộn nên
chạy lại ra đúng số cũ; muốn có độ biến động thật thì phải lặp CV với các cách chia khác nhau
hoặc bootstrap theo bài. Vì vậy:

- Các chênh lệch **lớn** (+0,082 của `ast`; −0,028 của `wav2vec2`) nhiều khả năng là thật.
- Các chênh lệch **nhỏ** (+0,0009 của librosa thêm vào `ast`; −0,004 của Spotify) **không kết
  luận được** — chúng có thể là nhiễu. Khi viết báo cáo, nói "không đo được đóng góp", đừng nói
  "làm tệ đi".

Hai hạn chế khác giữ nguyên từ mục 31: mẫu **2.000 bài** chứ không phải 12.245, nên **không so
trực tiếp** với 0,5656 hay 0,6518 của các mục trước; và mẫu chỉ gồm bài có nhãn tag nên kế thừa
mọi thiên lệch của T2.

### 32.5 Ghép với hành vi đồng-nghe — cấu hình cho sản xuất

Nhóm đã quyết (29/11) đưa lịch sử nghe vào bộ phân loại sản xuất. Bảng dưới cho biết nên ghép
với biểu diễn âm thanh nào. Cùng 2.000 bài, cùng fold, phiếu đồng-nghe tính **out-of-fold** và
loại hết bài của nghệ sĩ nằm trong fold kiểm tra.

| nhánh | số cột | macro-F1 | accuracy | so librosa |
|---|---|---|---|---|
| 6. Spotify + đồng-nghe | 17 | 0,6199 | 0,7610 | +0,0617 |
| 8. Spotify + librosa + đồng-nghe *(tốt nhất của mục 31)* | 150 | 0,6696 | 0,7950 | +0,1114 |
| 7. `wav2vec2` + đồng-nghe | 773 | 0,6430 | 0,7735 | +0,0847 |
| 7. `clap` + đồng-nghe | 517 | 0,6940 | 0,8070 | +0,1358 |
| 7. **`ast` + đồng-nghe** | **773** | **0,7065** | **0,8225** | **+0,1483** |
| 9. TẤT CẢ (Spotify + librosa + cả ba embedding + đồng-nghe) | 2.198 | 0,7158 | 0,8275 | +0,1576 |

**Kiểm chứng:** nhánh 6 ra đúng **0,6199** và nhánh 8 ra đúng **0,6696**, trùng khít hai con số
mục 31.3 đã báo cáo. Hai nhánh đó đi qua code mới (`audio_embed.py` gọi `colisten_votes`) nhưng
cho kết quả y hệt đường cũ (`multimodal.py`) — xác nhận không có gì bị đổi khi tách module.

**Khuyến nghị: dùng `ast` + `conghe_*` — 773 cột, macro-F1 0,7065.** So với cấu hình tốt nhất
của mục 31 (Spotify + librosa + đồng-nghe, 0,6696) thì hơn **+0,0369** trong khi *bỏ được* cả 12
mô tả Spotify lẫn 133 đặc trưng librosa.

Nhánh 9 nhỉnh hơn (0,7158) nhưng chỉ **+0,0093** với **2.198 cột thay vì 773** — nằm trong vùng
nhiễu đã nêu ở 32.4, nên **không kết luận được là tốt hơn thật**. Chọn nhánh 7 cho gọn.

> ### ⚠️ Bắt buộc chạy lại A2
>
> Quyết định đưa `conghe_*` vào bộ phân loại sản xuất kích hoạt đúng rủi ro vòng lặp đã ghi trong
> `decisions.md` ngày 28/11. Điểm ghép của A2 là `α·taste(ALS) + (1−α)·mood`. Khi `mood` cũng suy
> từ nhân tố ALS thì **hai số hạng tương quan**, và kết luận "+24,3% nhờ thêm tâm trạng" (mục 27)
> một phần trở thành ALS tự chấm chính nó.
>
> A2 **chưa** được chạy lại với cấu hình này. Mọi con số A2 hiện có trong báo cáo đang ứng với
> `mood_pred` suy từ đặc trưng âm thanh, **không** ứng với cấu hình sản xuất mới. Phải chạy lại
> và **báo cáo cả hai số**, kèm giải thích vì sao chúng khác nhau.

---

## 33. A2 chạy lại với bộ phân loại SẢN XUẤT có hành vi đồng-nghe

Nhóm quyết 29/11 đưa lịch sử nghe vào bộ phân loại sản xuất. Việc này kích hoạt đúng rủi ro vòng
lặp đã ghi trong `decisions.md` 28/11, nên mục 32.5 đặt điều kiện **bắt buộc chạy lại A2**. Đây
là kết quả.

### 33.1 Bộ phân loại sản xuất

`src/mood/train_production.py`: 12 mô tả Spotify + 5 cột `conghe_*` (phiếu nhãn từ k = 25 láng
giềng trong không gian nhân tố ALS). Huấn luyện trên 12.245 bài có nhãn tag nằm trong catalogue,
dự đoán cho cả 22.557 bài.

| cấu hình | số cột | macro-F1 | accuracy |
|---|---|---|---|
| 12 mô tả Spotify *(hiện tại)* | 12 | 0,5656 | 0,7069 |
| **Spotify + đồng-nghe** *(sản xuất mới)* | 17 | **0,6518** | **0,7764** |

Hai con số này **trùng khít** mục 30, xác nhận đường code sản xuất cho cùng kết quả như thí nghiệm
P1 — nên mọi chênh lệch A2 phía dưới không phải do pipeline bị xê dịch.

**Phiếu lúc huấn luyện và lúc dự đoán phải tính khác nhau**, và đây là chỗ sai âm thầm nếu lẫn:

- *huấn luyện* — bài có nhãn tự nằm trong pool bỏ phiếu, nên phiếu tính **out-of-fold theo nghệ
  sĩ**. Không chỉ để tránh rò rỉ khi đo: nếu để bài tự bỏ phiếu cho chính nó (cosine = 1) thì mô
  hình học "tin phiếu vô điều kiện", rồi lúc dự đoán bài chưa có nhãn lại không có phiếu tự thân
  → phân bố đặc trưng lệch hẳn giữa lúc học và lúc dùng.
- *dự đoán* — bài chưa có nhãn không nằm trong pool nên không phải loại gì; bài đã có nhãn thì
  loại chính nó (leave-self-out).

### 33.2 Kết quả A2 — NDCG@3, set1

Cùng ALS chính thức (`binary`/8 vòng), cùng bộ chia, cùng `--n-users 60000`. Dòng "chính thức" là
**chạy lại trong cùng môi trường**, không phải trích số cũ.

| hồ sơ tâm trạng | n_cases | chỉ gu | ghép 0,5 | mức tăng | phân biệt tâm trạng |
|---|---|---|---|---|---|
| chính thức *(đặc trưng âm thanh)* | 18.001 | 0,4922 | 0,6120 | **+24,3%** | +0,3605 |
| **sản xuất mới** *(+ đồng-nghe)* | 16.336 | 0,4977 | 0,6045 | **+21,5%** | +0,3491 |

Dòng "chính thức" tái lập **đúng từng chữ số** bảng mục 27.2 (0,4922 / 0,6120 / +24,3% / +0,3605).

Thứ hạng trọng số ghép **không đổi**: 0,3 → 0,5424; **0,5 → 0,6045**; 0,7 → 0,5677. Kết luận thiết
kế `taste_weight = 0,5` vẫn đứng.

### 33.3 So cặp — con số nào kết luận được

Hai lần chạy **không cùng tập cặp đánh giá** (18.001 so với 16.336; chỉ 12.799 trùng nhau), nên
bảng trên trộn hai hiệu ứng. Bảng dưới chỉ lấy 12.799 cặp chung, CI 95% bootstrap ghép cặp,
4.000 lần lấy lại.

| chỉ số | chính thức | mới | hiệu | CI 95% | kết luận được? |
|---|---|---|---|---|---|
| taste, set1 | 0,4951 | 0,4982 | +0,0031 | [−0,0005, +0,0066] | không |
| taste, set2 | 0,4662 | 0,4628 | −0,0034 | [−0,0072, +0,0002] | không |
| mood, set3 | 0,4055 | 0,4020 | −0,0035 | [−0,0091, +0,0019] | không |
| hybrid30, set1 | 0,5582 | 0,5542 | −0,0040 | [−0,0087, +0,0011] | không |
| **hybrid50, set1** | 0,6163 | 0,6121 | −0,0041 | [−0,0085, +0,0000] | **không** |
| hybrid70, set1 | 0,5705 | 0,5713 | +0,0008 | [−0,0031, +0,0047] | không |
| phân biệt tâm trạng của taste | 0,0289 | 0,0354 | +0,0065 | [−0,0005, +0,0136] | không |
| **phân biệt tâm trạng của hybrid50** | 0,3710 | 0,3608 | **−0,0103** | [−0,0177, −0,0032] | **có** |

Mức tăng nhờ ghép, trên phần giao: **+24,5% → +22,9%**.

### 33.4 Đọc ra

**1. Kết luận A2 KHÔNG đổ.** Ghép tâm trạng vẫn hơn chỉ-gu rất xa (+22,9% trên phần giao), và
`taste_weight = 0,5` vẫn là tốt nhất. Đổi nguồn nhãn tâm trạng sang bộ phân loại có đồng-nghe
**không phá luận điểm trung tâm của đồ án**.

**2. Mức tăng thấp hơn, nhưng phần giảm KHÔNG kết luận được.** `hybrid50` ở set1 giảm 0,0041 với
CI [−0,0085, +0,0000] — chạm 0, nên đúng cách nói là *"không đo được chênh lệch"*, không phải
*"tệ hơn"*. Con số công bố nên là **+21,5%** (lần chạy đầy đủ mới) cạnh **+24,3%** (chính thức),
kèm giải thích hai lần chạy khác tập cặp.

**3. Lo ngại vòng lặp: KHÔNG chứng minh được ở cỡ mẫu này.** Giả thuyết là nhãn tâm trạng suy từ
ALS sẽ làm mô hình gu trông "ít mù tâm trạng" hơn một cách giả tạo. Mức phân biệt của `taste`
đúng là tăng 0,0289 → 0,0354, **đúng chiều** giả thuyết, nhưng CI [−0,0005, +0,0136] **chứa 0**.
Vậy: chiều của bằng chứng phù hợp với lo ngại, nhưng **chưa đủ để khẳng định**. Báo cáo phải nói
đúng mức đó, không được viết thành "đã xác nhận vòng lặp" mà cũng không được bỏ qua.

**4. Thứ duy nhất kết luận được là mức phân biệt tâm trạng của bản ghép giảm 0,0103.** Nhỏ, và
không đổi bất cứ quyết định thiết kế nào.

### 33.5 Hạn chế phương pháp của A2 — phát hiện khi làm mục này

**A2 không thể so chéo hai cấu hình tâm trạng một cách công bằng, do thiết kế.** `mood_pred` vừa
là thứ *được đánh giá* vừa là thứ *định nghĩa bài kiểm tra*: `build_candidates` dùng `mood_pred`
để quyết bài bị che nào tính là "đúng tâm trạng". Đổi `mood_pred` là đổi cả đáp án, không chỉ đổi
bộ xếp hạng.

Bằng chứng: số cặp đánh giá được tụt 18.001 → 16.336, và phân bố nhóm của các cặp lệch đi
(`vui` 8,4% → 5,5%, `thu_gian` 42,5% → 46,4%). Ngay cả khi ghép cặp theo (user, nhóm), các bài
bên trong từng tập vẫn khác nhau — nên bảng 33.3 kiểm soát được *cặp nào* vào đánh giá nhưng
**không** kiểm soát được *bài nào* trong mỗi tập.

Hệ quả: **A2 ở dạng hiện tại không đo được "bộ phân loại tâm trạng tốt hơn có giúp gợi ý tốt hơn
không".** Muốn đo được phải cố định đáp án bằng **một** nguồn nhãn độc lập — đúng vai của 180 bài
do người gán — rồi chỉ thay điểm tâm trạng mà bộ xếp hạng dùng. Việc này cần sửa
`evaluate_four_sets` tách hai vai trò, **chưa làm**.

### 33.6 Lỗi đã mắc và đã sửa

Lần chạy đầu của mục này **sai**: `--track-mood` chỉ truyền cho `api.load_mood_profiles`, nhưng
`api.mood_scores` và `api.user_mood_target` đọc qua cache nội bộ `_profile_arrays` vốn gọi
`load_mood_profiles()` **không tham số**. Kết quả: tập ứng viên dựng theo nhãn mới mà xếp hạng
bằng điểm nhãn cũ — ghép 0,5 ra 0,5926 thay vì 0,6045, tức **lỗi này một mình làm mất 0,0119**.
Không có thông báo lỗi nào; chỉ lộ ra khi đọc code.

Thêm một ràng buộc cùng loại: `mood_centroids.json` **học từ `mood_pred`** và `slider_to_mood`
dùng nó, nên đổi hồ sơ mà giữ tâm nhóm cũ cũng là lệch cấu hình.

Đã sửa bằng `api.use_profiles(profiles, centroids)` — **một chỗ duy nhất** chọn hồ sơ, xoá cả ba
cache cùng lúc. `evaluate_four_sets` giờ in ra file đang dùng và cảnh báo nếu nhận nhãn mới mà
thiếu tâm nhóm. 4 test chặn lỗi quay lại (`tests/test_use_profiles.py`).

### 33.7 File

```
src/mood/train_production.py                    · bộ phân loại sản xuất
tests/test_use_profiles.py                      · 4 test chặn lỗi lẫn cấu hình
data/processed/track_mood_conghe.parquet        · hồ sơ tâm trạng mới (không commit)
data/processed/mood_centroids_conghe.json       · tâm nhóm khớp
data/processed/production_compare_conghe.csv    · bảng 33.1
data/processed/four_sets_summary_n3_official_binary8_conghe.csv          · bảng 33.2 dòng mới
data/processed/four_sets_summary_n3_official_binary8_chinhthuc_rerun.csv · bảng 33.2 dòng đối chứng
data/processed/a2_conghe_paired.csv             · bảng 33.3
```

`track_mood.parquet`, `mood_centroids.json` và mọi artifact A2 đã công bố **không bị ghi đè**.

```bash
python -m src.mood.train_production --tag conghe
python -m src.mood.mood_space --track-mood data/processed/track_mood_conghe.parquet \
    --out data/processed/mood_centroids_conghe.json
python -m src.mood.evaluate_four_sets --split official --n-per-set 3 --n-users 60000 \
    --als-weighting binary --als-iterations 8 \
    --track-mood data/processed/track_mood_conghe.parquet \
    --centroids data/processed/mood_centroids_conghe.json --mood-tag conghe
# đối chứng cùng môi trường
python -m src.mood.evaluate_four_sets --split official --n-per-set 3 --n-users 60000 \
    --als-weighting binary --als-iterations 8 --mood-tag chinhthuc_rerun
```

---

## 34. Mở rộng âm thanh ra **cả catalogue** — phần hơn của AST giữ được

Mọi con số mục 31–32 đứng trên mẫu **2.000 bài**, nên không so trực tiếp được với mục 29–30 và
không trả lời được câu hỏi quan trọng nhất: phần hơn của embedding pre-trained là thật, hay chỉ
là hiệu ứng mẫu nhỏ? Mục này mở rộng ra cả catalogue để trả lời.

### 34.1 Tải preview cho cả catalogue

`src/mood/audio_features.py` thêm `catalogue_tracks()`: lấy **mọi** bài trong catalogue chính thức
có link nghe, **không đòi có nhãn tag**. Khác với `sample_tracks()` ở đúng điểm đó, và lý do là
bắt buộc: bộ phân loại sản xuất phải dự đoán cho cả 22.557 bài, nên đặc trưng nó dùng cũng phải
phủ cả 22.557 bài, kể cả bài không có nhãn.

| | |
|---|---|
| catalogue có `spotify_preview_url` | **22.557 / 22.557 (100%)** |
| tải thành công | **22.556** |
| thất bại | **1** — `TRYWBZN128F931E5DC` "Voodoo Ray" (A Guy Called Gerald) |
| file hỏng (< 10 KB hoặc không giải mã được) | **0** |
| dung lượng | **7,7 GB** (trung bình 355 KB/bài) |

Bài thất bại trả **HTTP 404**, thử lại 3 lần đều vậy — Spotify đã rút file, không phải lỗi mạng.
Tỉ lệ 1/22.557 = 0,004%. Ghi lại vì nó có ích: bộ phân loại sản xuất cần đường rẽ cho bài không
có âm thanh, và giờ có đúng một bài thật để kiểm chứng đường rẽ đó.

Thêm cờ `--chi-tai`: chỉ tải mp3, không trích librosa. Cấu hình sản xuất khuyến nghị không dùng
librosa, nên trích nó cho 22.556 bài là ~2 giờ CPU không đổi lấy kết quả nào.

### 34.2 Embedding AST cho 22.556 bài

| | |
|---|---|
| kết quả | **22.556 bài × 768 chiều**, 98 MB |
| bài hỏng | **0** |
| thời gian | **~58 phút** trên MPS (12 lô × ~570 giây) |
| NaN / Inf | **0 / 0** |

`--shard 2000` cắt lô và ghi đĩa từng lô. Chặng này gom hết trong RAM rồi mới ghi, nên không có
điểm lưu thì một lần hỏng ở phút 100 là mất sạch 100 phút; có lô thì chạy lại chỉ mất tối đa ~10
phút, và lô đã có file thì bỏ qua.

**Kiểm tra then chốt:** 2.000 bài trùng với lần chạy 29/11 (mục 32) cho sai lệch tuyệt đối lớn
nhất **0,00e+00** — bit giống bit. Đường cắt lô tính ra đúng y hệt đường một-lần, không trôi số
vì gộp lô khác nhau.

### 34.3 So cấu hình trên 12.244 bài có nhãn

Cùng giao thức mục 31–32: `GroupKFold` 5 fold theo `artist`, `random_state = 42`, phiếu đồng-nghe
tính out-of-fold. Tập đánh giá là 12.245 bài có nhãn tag trừ 1 bài 404 = **12.244 bài**, gấp 6,1
lần mẫu cũ. Mốc đoán nhóm phổ biến nhất: 40,9%.

| nhánh | cột | macro-F1 | accuracy | so mốc Spotify |
|---|---|---|---|---|
| 1. chỉ Spotify (12 mô tả) | 12 | 0,5634 | 0,7052 | — |
| 2. `ast` pre-trained | 768 | 0,6793 | 0,8028 | +0,1159 |
| 3. Spotify + `ast` | 780 | 0,6808 | 0,8052 | +0,1174 |
| 6. Spotify + đồng-nghe *(chính thức nay)* | 17 | 0,6468 | 0,7729 | +0,0834 |
| **7. `ast` + đồng-nghe** *(ứng viên)* | 773 | **0,7273** | **0,8315** | **+0,1639** |
| 8. Spotify + `ast` + đồng-nghe | 785 | 0,7255 | 0,8320 | +0,1621 |

Số nhánh giữ nguyên cách đánh của mục 32 để đối chiếu được; nhánh 4, 5, 9 cần librosa nên không
có ở đây.

### 34.4 Phần hơn của AST **không** phải hiệu ứng mẫu nhỏ

| | mẫu 2.000 bài (mục 32) | 12.244 bài (mục 34) |
|---|---|---|
| Spotify + đồng-nghe | 0,6199 | 0,6468 |
| `ast` + đồng-nghe | 0,7065 | 0,7273 |
| **khoảng cách** | **0,0866** | **0,0805** |

Khoảng cách co lại 0,0061 khi tập đánh giá to lên 6,1 lần — không đáng kể. Đây là câu trả lời cho
lo ngại ở mục 32.4. Trên tập đầy đủ, `ast` + đồng-nghe hơn cấu hình chính thức hiện tại **+12,4%
tương đối**.

### 34.5 Spotify không còn đóng góp gì khi đã có AST

Thêm 12 mô tả Spotify vào `ast` + đồng-nghe làm macro-F1 **giảm** 0,7273 → 0,7255. Chênh 0,0018,
nhỏ hơn nhiễu fold, nên **không** đọc được thành "Spotify làm hại". Đọc được thành: 12 mô tả mức
cao của Spotify không mang thêm thông tin nào mà tín hiệu âm thanh thật chưa có.

Hệ quả cho thiết kế: cấu hình sản xuất nên là **`ast` + `conghe_*`, 773 cột, bỏ hẳn Spotify** —
ít cột hơn, và bỏ được một nguồn dữ liệu ngoài mà ta không kiểm soát (`danceability`, `valence`…
là số Spotify tính sẵn, đã có lần bị rút API công khai).

### 34.6 Hạn chế

- **Không có khoảng tin cậy.** Một lần chia 5 fold. Khoảng cách 0,0805 lớn gấp nhiều lần nhiễu
  fold thường thấy nên hướng của nó đáng tin, nhưng chữ số thứ ba thì chưa. Muốn có khoảng tin
  cậy phải lặp CV nhiều cách chia (~1 giờ).
- **Chưa dựng `mood_pred` sản xuất bằng cấu hình này.** Bảng trên là macro-F1 nội bộ của bộ phân
  loại, chưa phải số A2. Đổi cấu hình chính thức thì **A2 phải chạy lại lần nữa** (cùng lý do như
  mục 32.5), và TV2 phải chạy lại phần gu vì `track_mood.parquet` đổi.
- **Chưa so với librosa trên tập này.** Nhánh 1, 3, 4, 5, 9 của mục 32 cần librosa cho 22.556 bài
  (~2 giờ CPU). Mục 32 đã cho thấy `ast` > librosa trên mẫu 2.000 bài (0,6403 so với 0,5582).
- **1 bài không có âm thanh** (404). Mọi cấu hình có embedding sẽ thiếu bài này.

### 34.7 File và cách chạy lại

```
data/processed/audio_catalogue_22557.parquet       · danh sách track_id đã có mp3 (không commit)
data/processed/audio_embed_ast_22556.parquet       · embedding AST, 98 MB (không commit)
data/processed/audio_embed_ast_22556.lo*.parquet   · 12 lô trung gian, xoá được sau khi ghép
data/processed/audio_embed_compare_catalogue.csv   · bảng 34.3
```

```bash
# 1. tải preview cho cả catalogue (~7,7 GB; chạy lại chỉ tải phần thiếu)
python -m src.mood.audio_features --catalogue --chi-tai --download-workers 16 \
    --out data/processed/audio_catalogue_22557.parquet

# 2. embedding AST, cắt lô 2.000 bài (~58 phút MPS)
python -m src.mood.audio_embed --stage embed --model ast --n 22556 \
    --audio data/processed/audio_catalogue_22557.parquet --shard 2000

# 3. so cấu hình trên 12.244 bài có nhãn (~10 phút)
python -m src.mood.audio_embed --stage compare --model ast --n 22556 \
    --audio data/processed/audio_catalogue_22557.parquet --dong-nghe --bo-librosa \
    --out data/processed/audio_embed_compare_catalogue.csv
```

---

## 35. Cấu hình `ast` + đồng-nghe: bộ phân loại tốt hơn, **A2 lại xấu hơn**

Mục 34 cho thấy `ast` + `conghe_*` hơn hẳn về macro-F1. Mục này dựng `mood_pred` sản xuất bằng
cấu hình đó rồi chạy A2, để xem bộ phân loại tốt hơn có làm gợi ý tốt hơn không. Câu trả lời
không đơn giản, và **đó mới là kết quả**.

`track_mood.parquet` và `mood_centroids.json` chính thức **không bị ghi đè**.

### 35.1 Bộ phân loại — tốt hơn đơn điệu

`train_production.py --tag ast --embed …`: cờ `--embed` **thay** 12 mô tả Spotify bằng embedding
AST, không ghép. Lý do ở mục 34.5. Ba cấu hình đo trên **cùng 12.244 bài** huấn luyện, cùng
`GroupKFold` theo nghệ sĩ.

| cấu hình | cột | macro-F1 | accuracy | độ tin cậy tb |
|---|---|---|---|---|
| 12 mô tả Spotify *(hiện tại)* | 12 | 0,5634 | 0,7052 | 0,6964 |
| Spotify + đồng-nghe | 17 | 0,6490 | 0,7746 | 0,7835 |
| **`ast` + đồng-nghe** | 773 | **0,7237** | **0,8295** | **0,8542** |

Hai số đầu tái lập mục 34.3: 0,5634 khớp từng chữ số; 0,6490 so với 0,6468 và 0,7237 so với
0,7273 lệch vì phiếu ở đây tính bằng `oof_votes` (chia fold theo nghệ sĩ) còn mục 34.3 dùng
`colisten_votes` (pool loại hết bài của nghệ sĩ trong fold test) — hai cách tính phiếu khác nhau,
không phải pipeline xê dịch.

Một bài không có embedding (bài 404 ở mục 34.1) rơi vào đường điền trung bình cột. Đường rẽ cho
bài thiếu âm thanh vì vậy đã chạy thật một lần, không chỉ tồn tại trên giấy.

### 35.2 Phân bố nhãn lệch mạnh hơn

| nhóm | chính thức | `conghe` | `ast` |
|---|---|---|---|
| vui | 10,61% | 8,64% | **7,39%** |
| buon | 9,85% | 8,00% | 7,55% |
| thu_gian | 30,97% | 34,78% | **36,85%** |
| nang_dong | 14,88% | 14,89% | 13,62% |
| cang_thang | 33,69% | 33,69% | 34,58% |

Bộ phân loại tốt hơn mà đoán `vui` **ít hơn** (10,61% → 7,39%) là chuyện cần kiểm, không nên bỏ
qua. Hai khả năng: nhãn tag vốn đã lệch và AST bám theo mạnh hơn; hoặc AST bị kéo về nhóm đa số.
Phân biệt được bằng 180 bài người gán, chưa làm.

### 35.3 A2 — ba cấu hình, cùng môi trường

| cấu hình | số cặp | chỉ gu (set1) | ghép 0,5 (set1) | mức tăng |
|---|---|---|---|---|
| chính thức *(đối chứng chạy lại)* | 18.001 | 0,4922 | 0,6120 | **+24,3%** |
| `conghe` | 16.336 | 0,4977 | 0,6045 | **+21,5%** |
| `ast` | 15.800 | 0,4974 | 0,5951 | **+19,6%** |

Mức tăng nhờ ghép **giảm đơn điệu** đúng theo chiều bộ phân loại tốt lên. Mức phân biệt tâm trạng
(set1 − set2) của `taste` thì **tăng** đơn điệu: +0,0208 → +0,0338 → +0,0315 trên toàn bộ cặp,
và +0,0335 → +0,0397 → +0,0457 trên tập cặp chung.

### 35.4 Ghép cặp trên 10.641 cặp có ở cả ba

Bootstrap ghép cặp 4.000 lần trên (user, nhóm), `rng = 42`. So với cấu hình chính thức:

| bộ xếp hạng | thước đo | `conghe` | `ast` |
|---|---|---|---|
| `taste` | set1 | +0,0031 [−0,0010, +0,0074] | **+0,0069 [+0,0026, +0,0112]** |
| `taste` | mức phân biệt | +0,0062 [−0,0017, +0,0138] | **+0,0122 [+0,0037, +0,0206]** |
| `hybrid50` | set1 | −0,0042 [−0,0087, +0,0006] | **−0,0115 [−0,0164, −0,0067]** |
| `hybrid50` | mức phân biệt | **−0,0101 [−0,0178, −0,0022]** | **−0,0258 [−0,0342, −0,0175]** |

In đậm là CI 95% **không chứa 0**. Với `ast` thì **cả bốn** đều không chứa 0 — khác hẳn mục 33,
nơi mọi CI đều chạm 0 và phải viết "không đo được chênh lệch".

### 35.5 Hai cách đọc, dữ liệu này **không tách được**

**A — vòng lặp.** Nhãn tâm trạng ngày càng đoán được từ lịch sử nghe, nên trục tâm trạng bớt độc
lập với trục gu, nên ghép hai trục thêm được ít hơn. Bằng chứng: `taste` — bộ xếp hạng **không
dùng tâm trạng chút nào** — lại giỏi phân biệt tâm trạng hơn khi nhãn tốt lên.

**B — nhãn đúng hơn.** Người nghe nhạc vốn có tính nhất quán về tâm trạng. Nhãn càng sát thật thì
tương quan thật đó càng hiện ra, nên `taste` phân biệt tâm trạng tốt hơn là **đúng**, không phải
rò rỉ. Và `hybrid50` giảm chỉ vì bài kiểm tra đổi, không vì gợi ý tệ đi.

Cả hai dự đoán **đúng bốn dấu như nhau**. Không được chọn một cách đọc rồi báo cáo như thể đã
chứng minh.

### 35.6 Vì sao A2 không phân xử được — lần thứ hai

Đúng hạn chế ghi ở `decisions.md` 30/11 và mục 34.6: `mood_pred` vừa là thứ **được đánh giá** vừa
là thứ **định nghĩa bài kiểm tra**. `build_candidates` dùng nó để quyết bài bị che nào tính là
"đúng tâm trạng".

Bằng chứng số cặp: 18.001 → 16.336 → **15.800**. Và ngay trên 10.641 cặp chung thì **12 bài ứng
viên trong mỗi lượt vẫn khác nhau** giữa ba cấu hình. Ghép cặp kiểm soát được *cặp nào*, không
kiểm soát được *bài nào* trong mỗi tập.

Nói gọn: **macro-F1 đo trên bài kiểm tra cố định, A2 đo trên bài kiểm tra di động.** Hai con số
ngược chiều không phải nghịch lý — chúng trả lời hai câu hỏi khác nhau, và chỉ một trong hai có
đề bài không xê dịch.

### 35.7 Kết luận và khuyến nghị

**Chưa đổi cấu hình chính thức.** Không phải vì AST kém: macro-F1 0,7237 so với 0,6490 là số đo
trên đề bài cố định, và nó hơn 11,5% tương đối. Mà vì A2 **không trả lời được** câu "bộ phân loại
tốt hơn có làm gợi ý tốt hơn không", và đây là lần thứ hai nó không trả lời được.

Thứ phân xử được là **180 bài người gán**: cố định đáp án bằng nhãn người, rồi chỉ thay điểm xếp
hạng. Đang chờ hai người gán xong. Đổi cấu hình chính thức bây giờ nghĩa là TV2 chạy lại phần gu,
A2 chạy lại lần thứ ba, và sửa số trong slide — trả cái giá đó trước khi có đề bài cố định thì
không đáng.

Điều **đã** kết luận được, và đáng đưa vào báo cáo môn học: hai thước đo ngược chiều nhau ở đây
là một ví dụ sạch về chuyện **chọn sai thước đo thì cải tiến thật trông như thụt lùi**. Đó là
phát hiện về phương pháp, không phải thất bại của mô hình.

### 35.8 File và cách chạy lại

```
data/processed/track_mood_ast.parquet                        · hồ sơ tâm trạng ast (không commit)
data/processed/mood_centroids_ast.json                        · tâm nhóm khớp
data/processed/production_compare_ast.csv                     · bảng 35.1
data/processed/four_sets_summary_n3_official_binary8_ast.csv  · bảng 35.3 dòng ast
data/processed/a2_ast_paired.csv                              · bảng 35.4
models/mood_classifier_ast.joblib                             · mô hình 773 cột
```

```bash
python -m src.mood.train_production --tag ast \
    --embed data/processed/audio_embed_ast_22556.parquet
python -m src.mood.mood_space --track-mood data/processed/track_mood_ast.parquet \
    --out data/processed/mood_centroids_ast.json
python -m src.mood.evaluate_four_sets --split official --n-per-set 3 --n-users 60000 \
    --als-weighting binary --als-iterations 8 \
    --track-mood data/processed/track_mood_ast.parquet \
    --centroids data/processed/mood_centroids_ast.json --mood-tag ast
```

**Lưu ý:** `mood_space.py` ghi hình ra `reports/figures/mood_space.png` bằng đường dẫn **cố định**,
không theo `--out`. Chạy lệnh trên sẽ ghi đè hình của bản chính thức — phục hồi bằng
`git checkout -- mood-model/reports/figures/mood_space.png`.

---

## 36. Nhãn người gán: hai người đồng thuận **rất yếu** (κ = 0,18)

Hân (người gán 1) và Thy (người gán 2) đã gán hết 180/180 bài của mẫu mù
(`build_label_set.py`, mục 23). Mục này chấm mức đồng thuận **trước** phán quyết — con số này
là cuối cùng, phán quyết sau đó không làm nó đổi (xem docstring `score_agreement.py`: sau phán
quyết nhãn chốt không còn độc lập với người gán nên kappa mất nghĩa).

Kết quả không như mong đợi, và nó đổi cả kế hoạch dùng bộ nhãn này.

### 36.1 Số đo đồng thuận

Cả 180 bài đều có nhãn của cả hai người, `nghe_duoc = 1` toàn bộ (không bài nào link lỗi).
`nhan_nhu.csv` rỗng theo thiết kế (Như là người phán quyết) nên bị loại khỏi phép tính.

| chỉ số | giá trị | KTC 95% (bootstrap 4.000 lần, rng = 42) |
|---|---|---|
| Scott's pi (= Fleiss cho 2 người), 6 mã | 0,1616 | — |
| Cohen's kappa, 6 mã *(có `khong_ro`)* | **0,1819** | [0,1103; 0,2568] |
| Cohen's kappa, 5 nhóm *(bỏ `khong_ro`)* | 0,2213 | [0,1295; 0,3149] |
| Trùng khớp hoàn toàn | **30,6%** (55/180) | — |
| Bài bất đồng → phải phán quyết | **125/180 = 69,4%** | — |

Theo thang Landis–Koch: 0,00–0,20 là **rất yếu**, 0,21–0,40 là **yếu**. Khoảng tin cậy
**không chứa 0** — nên đồng thuận này là thật, không phải ngẫu nhiên — nhưng **toàn bộ khoảng
nằm trong hai mức thấp nhất của thang**. Bỏ `khong_ro` ra chỉ nhích κ lên 0,22, hai khoảng tin
cậy gối nhau nhiều nên không nói được là khác biệt.

### 36.2 Bảng nhầm lẫn giữa hai người

Dòng = Hân, cột = Thy. Đường chéo = 55 bài trùng.

| Hân ↓ / Thy → | vui | buon | thu_gian | nang_dong | cang_thang | khong_ro |
|---|---|---|---|---|---|---|
| **vui** | **8** | 0 | 1 | 12 | 2 | 1 |
| **buon** | 4 | **9** | 12 | 6 | 9 | 2 |
| **thu_gian** | 14 | 3 | **10** | 6 | 1 | 2 |
| **nang_dong** | 4 | 0 | 0 | **15** | 10 | 1 |
| **cang_thang** | 0 | 1 | 0 | 3 | **9** | 3 |
| **khong_ro** | 3 | 1 | 1 | 8 | 15 | **4** |

Bất đồng **không rải đều**. Các ô lớn nhất đều cùng một hướng: `thu_gian`→`vui` (14),
`khong_ro`→`cang_thang` (15), `buon`→`thu_gian` (12), `vui`→`nang_dong` (12),
`nang_dong`→`cang_thang` (10). Nhãn của Thy gần như luôn **nằm cao hơn trên trục năng lượng**.

Phân bố biên nói cùng một điều: Hân thiên về nửa trầm (`buon` 42, `thu_gian` 36), Thy thiên về
nửa mạnh (`nang_dong` 50, `cang_thang` 46, `buon` chỉ 14).

### 36.3 Lệch trên trục năng lượng là **có hệ thống**

Quy mỗi nhóm về toạ độ `manual_centroids` trong `configs/mood_config.yaml` rồi so từng cặp
(139 bài, bỏ bài có `khong_ro`). Kiểm định dấu hai phía:

| trục | Thy cao hơn | Thy thấp hơn | bằng | lệch TB | p (kiểm định dấu) |
|---|---|---|---|---|---|
| valence | 52 | 30 | 57 | +0,042 | 1,98 × 10⁻² |
| **năng lượng** | **57** | **16** | 66 | **+0,150** | **1,53 × 10⁻⁶** |

Trên trục năng lượng, Thy nghe cùng một bài là mạnh hơn Hân với tỷ lệ 57 : 16 — đây là **lệch
hiệu chuẩn giữa hai người**, không phải nhiễu. Đó là loại bất đồng *sửa được* bằng tài liệu
hướng dẫn chặt hơn và một vòng gán thử có đối chiếu, chứ không phải bằng thêm người gán.

Đo riêng từng trục thì đồng thuận khá hơn hẳn mức 5 nhóm:

| cách gộp | số nhóm | trùng khớp | Cohen's kappa |
|---|---|---|---|
| 5 nhóm (gốc) | 5 | 36,7% | +0,2213 |
| năng lượng cao / thấp | 2 | 69,8% | **+0,4140** |
| tích cực / tiêu cực | 2 | 70,5% | +0,3538 |
| 4 góc (valence × năng lượng) | 4 | 48,2% | +0,2785 |
| gộp `vui`+`nang_dong` | 4 | 48,2% | +0,2785 |
| gộp `nang_dong`+`cang_thang` | 4 | 46,0% | +0,2691 |

Hai người **nhất trí tương đối** về bài này mạnh hay trầm (κ = 0,41, mức trung bình), nhưng
không nhất trí về việc gọi nó là tên gì trong 5 nhóm. Gộp thành 4 nhóm **không cứu được**: mọi
cách gộp 4 nhóm đều kẹt ở κ ≈ 0,27–0,28.

### 36.4 Cột `do_tu_tin` không dùng được

| `do_tu_tin` của Hân | n | trùng khớp với Thy |
|---|---|---|
| 1 (đoán) | 51 | 33,3% |
| 2 (khá chắc) | 128 | 29,7% |
| 3 (rất chắc) | 1 | 0,0% |

Bài Hân tự nhận là **đoán** lại trùng với Thy **nhiều hơn** bài Hân thấy khá chắc. Cột này
không mang thông tin dự báo nào về độ tin của nhãn, nên **không được dùng để lọc gold**.

Lý do một phần nằm ở công cụ: `do_tu_tin` mặc định là `2` trong trang gán nhãn (TASKS.md mục 6),
và Thy để nguyên mặc định ở 179/180 bài — tức cột này với Thy là hằng số, không phải phép đo.

### 36.5 `khong_ro` bị dùng quá mức cho phép

`docs/huong_dan_gan_nhan_mood.md` ghi "đừng dùng quá 10% số bài". Hân dùng **32/180 = 17,8%**,
Thy **13/180 = 7,2%**. Đáng chú ý là 15 trong 32 bài Hân ghi `khong_ro` thì Thy gọi là
`cang_thang` — tức phần lớn chỗ Hân bí là nhạc mạnh/ồn, không phải nhạc trung tính.

### 36.6 Việc này có nghĩa gì cho đồ án

Ba hệ quả, xếp theo mức nghiêm trọng.

**1. Trần đo của bộ nhãn này rất thấp.** Nếu hai người chỉ trùng nhau 30,6% thì không có cách
gán nhãn máy nào "khớp gold" quá mức đó mà vẫn diễn giải được — phần vượt lên chỉ là khớp với
lựa chọn riêng của người phán quyết. **Mọi tỷ lệ khớp với máy ở mục 37 phải đọc cùng con số
30,6% này**, không được đọc một mình.

**2. 180 bài này không phán xử được câu hỏi `ast` vs cấu hình chính thức.** Mục 35 kết lại bằng
khuyến nghị "đợi 180 bài người gán" để có đề bài cố định. Giả định ngầm của khuyến nghị đó là
nhãn người đủ ổn định để làm đáp án. Với κ = 0,18 thì giả định **sai**: 125/180 bài sẽ mang nhãn
do **một người duy nhất** (người phán quyết) quyết định, nên "gold" không phải đồng thuận mà là
phiếu cá nhân. Chênh macro-F1 cần phân xử là 0,6490 vs 0,7237; một đáp án có κ = 0,18 không đủ
phân giải để tách hai số đó.

**3. Nhưng bộ nhãn vẫn có giá trị — ở mức khác.** κ = 0,41 trên trục năng lượng là đo được.
Nó cho phép kiểm một câu hỏi hẹp hơn và vẫn đúng việc: **mô hình có đặt bài đúng nửa trên/nửa
dưới trục năng lượng không**. Câu hỏi 5-nhóm thì chưa đủ nền để hỏi.

### 36.7 Sửa cách phán quyết: chọn giữa hai nhãn + bài chứng

Mục 36.6 nêu hai chỗ hỏng. Hai chỗ đó sửa được **không cần ai nghe lại bài nào**, nên sửa luôn
trong `score_agreement.py`.

**a) Người phán quyết chọn giữa đúng hai nhãn hai người đã bỏ.** `phan_quyet.csv` giờ có hai cột
`lua_chon_1` / `lua_chon_2` — hai nhãn đó, **giấu tên ai là ai**, thứ tự đảo ngẫu nhiên. Mọi bài
chốt được vì vậy có **đa số 2/3 thật**. Chọn mã thứ ba thì ba phiếu chia 1–1–1, bài đó ghi
`nguon_chot = phan_quyet_khac` và **không vào gold**.

Căn cứ cho việc ép chọn một trong hai: 114/125 bài bất đồng chỉ lệch **một** trục hoặc có
`khong_ro` một bên, nên gần như luôn có một trong hai nhãn là bảo vệ được.

| kiểu lệch trong 125 bài | số bài |
|---|---|
| lệch một trục valence | 46 |
| có `khong_ro` một bên | 37 |
| lệch một trục năng lượng | 31 |
| **lệch cả hai trục** | **11** |

Giấu tên không phải chi tiết thẩm mỹ: biết cột nào của ai thì người phán quyết có thể nghiêng về
một người một cách hệ thống, và vì một người đã lệch hiệu chuẩn (mục 36.3) thì cái nghiêng đó
truyền thẳng vào gold.

**b) Trộn 25 bài chứng để đo chính người phán quyết.** 25 bài lấy từ 55 bài **hai người đã đồng
thuận**, lấy đều theo nhãn, trộn lẫn không đánh dấu. Người phán quyết gán cả 150 bài như nhau.
Tỷ lệ khớp đồng thuận trên 25 bài đó là thước đo độ tin của chính người đó.

Nhiễu cho bài chứng không lấy bừa: lấy một trong **hai nhóm có tâm tự đặt gần nhất** — và hai
nhóm gần nhất trùng đúng các ô nhầm lẫn lớn nhất mà hai người gán thật đã tạo ra ở mục 36.2
(`vui`↔`nang_dong`, `buon`↔`thu_gian`, `nang_dong`↔`cang_thang`).

Kiểm lại bài chứng có lẫn được không:

| kiểm | kết quả |
|---|---|
| cặp phương án chỉ xuất hiện ở bài chứng | **0/25** |
| đáp án nằm ở `lua_chon_1` | 12/25 (cần ~12–13) |
| vị trí dòng, chia 3 phần file 150 dòng | 11 / 5 / 9 |
| nhãn đáp án | 6 nhãn, mỗi nhãn 4–5 bài |
| lọt nhãn máy (`mood_label`, `mood_pred`, `llm_nhom`, `mood_source`, `track_id`) | không |

Không có cặp phương án nào là dấu hiệu nhận ra bài chứng, nên nhìn vào file không phân biệt được.

**Ngưỡng đọc kết quả:** khớp **≥ 85%** là điều kiện *cần* để tin phán quyết ở 125 bài khó; dưới
85% là người phán quyết cũng lệch. Bài chứng là bài **dễ** theo định nghĩa (hai người vốn đã đồng
ý), nên tỷ lệ này là **chặn trên**: sai ở bài dễ là bằng chứng chắc, đúng ở bài dễ chỉ là điều
kiện cần, không phải điều kiện đủ.

*Giới hạn còn lại, ghi ra để không tự lừa:* 4 trong 55 bài đồng thuận là hai người cùng ghi
`khong_ro`. "Cùng thấy không rõ" là một kiểu đồng thuận khác với "cùng thấy buồn", nhưng bỏ
chúng ra là làm tập bài chứng dễ hơn thực tế, nên giữ.

### 36.8 Những cách **không** chữa được κ thấp

Đã đo, không phải phỏng đoán:

| cách | vì sao không dùng |
|---|---|
| thêm người gán thứ 4 | không chữa được **lệch hiệu chuẩn**, chỉ cộng thêm một độ lệch nữa |
| gộp nhóm | mọi cách gộp 4 nhóm kẹt ở κ 0,269–0,279 (mục 36.3) |
| lọc theo `do_tu_tin` | ngược dấu, và với Thy là hằng số (mục 36.4) |
| bỏ `khong_ro` cho số đẹp | chọn đúng phần hai người dám quyết — tập dễ hơn |

Cách **có cơ sở** để chữa thật, nếu nhóm còn thời gian: **đổi câu hỏi từ "chọn 1 trong 5" sang
"chấm 2 trục"** (hai thanh 1–5 cho valence và năng lượng). Ba lý do, tất cả đo được từ dữ liệu
hiện có:

1. Hai người **vốn đã nhất trí khá** về hai trục (κ 0,414 năng lượng / 0,354 valence) so với
   0,182 về tên nhóm. Cái phá κ là bước ép hai trục liên tục thành một cái tên.
2. **Lệch hiệu chuẩn trừ được khỏi số, không trừ được khỏi tên nhóm.** Lệch của Thy là +0,150 có
   hệ thống trên trục năng lượng; với điểm số thì chuẩn hoá z theo từng người xoá đúng phần đó.
   Với tên nhóm không có phép trừ nào — đây là lý do kỹ thuật quyết định.
3. `mood_space.py` đã có `group_probabilities(valence, energy, centroids)`, nên chấm trục đổ
   thẳng vào kiến trúc hiện tại, không cần cầu nối.

Thước đo khi đó là **Krippendorff's α (thang interval)** hoặc ICC, nơi lệch 1 bậc không bị tính
nặng như lệch 4 bậc — điều κ hiện tại không phân biệt (`thu_gian` vs `vui` nặng y như `buon` vs
`cang_thang`).

Giá: Hân và Thy nghe lại 180 bài, và sửa `gan_nhan.html` thành hai thanh kéo. **Chưa làm** —
chờ số bài chứng ở 36.7 để biết có cần hay không.

Bất kể chọn gì, một việc rẻ nên làm: **buổi hiệu chuẩn 20 bài** ba người nghe cùng nhau, chỗ nào
lệch thì bàn và **ghi lại mốc bằng chữ**, tập trung vào trục năng lượng vì đó là chỗ đo được
lệch. Bỏ bước này là lý do phổ biến nhất khiến κ ra ~0,2.

### 36.9 Đã chạy, còn lại

- [x] `nhan_han.csv`, `nhan_thy.csv` — 180/180, mã nhóm hợp lệ, `item_id` khớp đúng
      `mood_gold_blind.csv`.
- [x] Đổi luật phán quyết sang **chọn giữa hai nhãn** + trộn **25 bài chứng** (36.7).
      11 test mới trong `tests/test_adjudication.py`; toàn bộ 176 test pass.
- [x] `score_agreement.py --xuat-tranh-chap --bai-chung 25` → `annotation/phan_quyet.csv`,
      **150 bài** (125 tranh chấp + 25 bài chứng) và khoá ở
      `annotation/PHAN_QUYET_KEY_KHONG_MO.csv`.
- [ ] Như phán quyết 150 bài: điền `mood_chinh` = **một trong** `lua_chon_1` / `lua_chon_2`.
      **Không mở file khoá.**
- [ ] Chạy `score_agreement.py` (không cờ) → độ tin người phán quyết + `mood_gold.csv` +
      bảng khớp với nhãn máy → mục 37.
- [ ] Nếu bài chứng < 85%: dừng việc dùng gold ở mức 5 nhóm, chuyển sang hướng chấm 2 trục (36.8).

**Chưa mở nhãn máy.** Mục này cố ý *không* chạy phần so với T2/T4/LLM, dù code đã sẵn. Người
phán quyết là Như — cũng là người đọc báo cáo này. Đưa tỷ lệ khớp của máy ra trước khi phán quyết
xong là mở một đường cho nhãn máy ảnh hưởng tới nhãn gold, đúng cái mà thiết kế gán mù dựng lên
để chặn.

---

## 37. Neo ẩn trong phiếu v2: đo **trôi hiệu chuẩn** thay vì đoán mò

Vòng 2 chuyển sang chấm điểm 1–5 trên ba trục (mục 36.7). Buổi hiệu chuẩn 20 bài
(`C001`–`C020`, nằm ngoài 180 bài chính) đã xong, cả ba người chốt chung một bản
điểm: `annotation/v2/hieu_chuan_ban_v2.csv`, 20/20 bài đủ `valence` và `energy`.

### 37.1 Bản hiệu chuẩn có mạch lạc không

Đối chiếu với mô tả `valence`/`energy` của Spotify trên đúng 20 bài đó:

| Trục | Spearman ρ | p |
|---|---:|---:|
| `valence` | **+0,644** | 0,0022 |
| `energy` | **+0,720** | 0,0003 |

Cả hai dương và có ý nghĩa trên n = 20 — thang 1–5 của nhóm xếp hạng cùng chiều
với Spotify, không tùy tiện.

Đáng chú ý là **chỗ lệch**: C005 *Wandering Star* (Portishead) Spotify chấm
valence 0,710 còn nhóm cho 2; C016 *The Black Pearl* (Klaus Badelt) Spotify
0,069 còn nhóm cho 4. Ở cả hai bài con người đúng hơn — trip-hop u ám bị Spotify
đọc thành tích cực, nhạc phim hùng tráng bị đọc thành tiêu cực. Tức là ba người
**nghe thật** chứ không bám theo con số có sẵn.

### 37.2 Điểm yếu của bản hiệu chuẩn

Mức 1 và mức 5 **mỗi trục chỉ tựa vào đúng một bài**: `energy` = 5 chỉ có C012,
`energy` = 1 chỉ có C014, `valence` = 1 chỉ có C012. Bốn bài Spotify chấm
`energy` 0,78–0,87 đều được nhóm cho 4. Mà `energy` lại đúng là trục đã lệch hệ
thống ở vòng 1 (57:16, sign test p = 1,53·10⁻⁶), nên đây là chỗ mỏng nhất.
`chon_neo()` vì vậy **ghim hai đầu mỗi trục trước**, phần còn lại mới trải đều
các ô — có test chạy qua 25 seed xác nhận không seed nào đánh rơi hai đầu.

### 37.3 Thiết kế neo ẩn

12 bài neo rút từ bản hiệu chuẩn, trộn vào 180 bài chính, **đánh lại mã trung
lập `B001`–`B192`**. Để nguyên `C0xx` là lộ ngay từ cái nhìn đầu tiên.

| Thuộc tính | Giá trị |
|---|---|
| Phiếu | 192 bài = 180 chính + 12 neo |
| Phủ của neo | `valence` 1–5 đủ, `energy` 1–5 đủ |
| Mã | `B001`–`B192`, không suy ra được mã gốc |
| Ba phiếu | **cùng tập mã, khác thứ tự dòng** |
| Rải neo | mỗi khối 16 dòng đúng 1 bài neo |
| Đáp án | `annotation/v2/NEO_KEY_KHONG_MO.csv`, người gán không mở |

Ba người cùng mã để chấm chéo được theo mã; khác thứ tự để không ai đối chiếu
phiếu với nhau theo số dòng. Hệ quả: không còn một trang HTML dùng chung, mỗi
người một trang `gan_nhan_v2_<tên>.html`.

**Rải đều, không xáo thuần.** Bản đầu xáo ngẫu nhiên thuần cho kết quả dồn cục:
phiếu của Hân có 7/12 neo nằm trong một phần ba đầu và một khoảng trống **75
dòng** liền (dòng 98 → 173) không bài neo nào. Neo tồn tại chính là để bắt trôi
hiệu chuẩn **giữa chừng**, nên chỗ không có neo là chỗ không đo được. Sau khi
chia khối:

| Phiếu | Vị trí 12 bài neo | Chia 1/3 | Khoảng trống lớn nhất |
|---|---|---|---:|
| `nhu` | 4, 24, 34, 54, 69, 92, 110, 121, 144, 156, 173, 185 | 4/4/4 | 23 |
| `han` | 8, 27, 44, 51, 66, 95, 102, 117, 129, 150, 164, 189 | 4/4/4 | 29 |
| `thy` | 3, 19, 39, 51, 79, 89, 98, 116, 141, 145, 169, 179 | 4/4/4 | 28 |

Đánh đổi: người gán biết "cứ khoảng 16 bài có 1 bài neo", nhưng vẫn không suy ra
được **bài nào**, nên thông tin đó không dùng được để gian lận.

### 37.4 Vì sao thang số hơn hẳn bài chứng vòng 1

Bài chứng vòng 1 ép chọn 1 trong 2 nhãn nên có **sàn đoán mò 50%**: với n = 25
phải đạt ≥ 19/25 (76%) thì KTC Wilson mới loại được giả thuyết đoán bừa; 17/25
cho [48,4%; 82,8%], không kết luận được gì. Thang 1–5 **không có sàn đoán mò** —
đo được **độ lệch có dấu**, tức biết luôn người đó chấm *cao hơn* hay *thấp hơn*
thước chung bao nhiêu, chứ không chỉ đúng/sai.

Độ nhạy phụ thuộc nhiễu chấm `sd`, hiện **chưa biết** vì chưa có phiếu nào nộp.
Mức lệch trung bình nhỏ nhất mà KTC 95% không chứa 0:

| `sd` | n = 12 | n = 20 | n = 25 |
|---:|---:|---:|---:|
| 0,5 | 0,28 | 0,22 | 0,20 |
| 0,7 | 0,40 | 0,31 | 0,27 |
| 0,8 | 0,45 | 0,35 | 0,31 |
| 1,0 | 0,57 | 0,44 | 0,39 |
| 1,2 | 0,68 | 0,53 | 0,47 |

Với `sd` ≈ 0,8 thì 12 neo bắt được lệch từ **0,45 bậc** trở lên. Nếu phiếu nộp
về cho thấy `sd` lớn hơn 1,0 thì 12 neo là hơi mỏng, cần nâng lên 20 — đó là lý
do `--neo N` để tham số chứ không đóng cứng.

### 37.5 Giới hạn phải nói rõ

1. **Neo chỉ kín trước mắt thường, không kín trước người cố tình.** `mood_gold_blind_v2.csv`
   nằm trong repo, ai dò hiệu hai tập theo tên bài là ra ngay 12 bài thừa. Đây là
   biện pháp **thủ tục** (hướng dẫn ghi rõ không được tìm), đúng bằng mức bảo đảm
   mà bài chứng vòng 1 có.
2. **Không đo được buổi hiệu chuẩn đã giúp bao nhiêu.** Chỉ bản chốt chung được
   lưu, không còn phiếu riêng từng người *trước* khi thảo luận. Vì vậy không có
   số trước/sau cho mục phương pháp. Nếu ba phiếu riêng còn trong Downloads hoặc
   trong localStorage của `hieu_chuan_20_bai.html` thì nên lấy lại.
3. **Chưa có bước chấm.** Module đọc phiếu đã nộp để tính độ lệch có dấu theo
   từng người × từng trục (kèm KTC, và Krippendorff's α interval / ICC cho mức
   đồng thuận chung) **chưa viết**. Phải có trước khi ba người nộp phiếu.

Đã chạy: 199/199 test xanh (180 cũ + 19 test mới trong `tests/test_neo_v2.py`).

---

## 38. Bước chấm phiếu v2: đo được những gì vòng 1 không đo nổi

`src/mood/score_neo_v2.py`. Chưa ai nộp phiếu nên **chưa có số thật**; toàn bộ
phần dưới là kiểm chứng trên dữ liệu giả có **cài sẵn độ lệch biết trước**, để
chắc module tìm đúng thứ cần tìm trước khi phiếu thật về.

### 38.1 α và ICC tự cài, đối chiếu số tính tay

Môi trường không có `krippendorff`, `pingouin` hay `statsmodels`, nên cài bằng
numpy thay vì thêm phụ thuộc. Kiểm trên ma trận lệch hằng số 1 bậc
(A = [1,2,3,4], B = A + 1):

| Đại lượng | Tính tay | Code |
|---|---:|---:|
| Krippendorff's α (interval) | 0,70833 | **0,70833** |
| ICC(2,1) đồng thuận tuyệt đối | 0,76923 | **0,76923** |
| ICC(2,k) | 0,86957 | **0,86957** |
| α sau chuẩn hoá z từng người | 1,0 | **1,0** |

Dòng cuối là cả luận điểm của vòng 2: **lệch hiệu chuẩn hằng số bị trừ sạch khỏi
điểm số**, α nhảy từ 0,708 lên 1,0. Không có phép nào tương ứng cho tên nhóm rời
(mục 36.8) — đó là lý do vòng 1 không cứu được bằng cách này.

Dùng ICC **đồng thuận tuyệt đối**, không phải nhất quán: hai người xếp hạng giống
hệt nhau nhưng một người luôn cộng 1 bậc thì vẫn phải bị trừ điểm, vì đó đúng là
thứ đang truy. ICC nhất quán sẽ cho 1,0 và bỏ sót hoàn toàn.

### 38.2 Phục hồi lệch và trôi cài sẵn

Dựng ba người chấm giả trên đúng phiếu thật (192 bài, nhiễu sd = 0,45):
`han` lệch **+0,80 bậc** `energy` suốt buổi, `thy` **trôi +1,50 bậc** `energy` từ
đầu đến cuối, `nhu` chuẩn.

| Cài sẵn | Module đo được | Kết luận |
|---|---|---|
| `han` lệch +0,80 | **+0,67** bậc, KTC [+0,35; +0,98], cờ `dang_ke` bật | bắt được, KTC chứa giá trị thật |
| `thy` trôi +1,50 (dốc thật +0,78/100 bài) | **+0,61/100 bài**, p_holm = 7,0·10⁻¹⁴ | bắt được |
| `nhu` không lệch | mọi trục `dang_ke = False` | không báo động giả |
| `han` lệch nhưng **không** trôi | dốc −0,10/100, p_holm = 1,0 | **không nhầm lệch thành trôi** |

### 38.3 Hai phát hiện phải ghi ra

**(a) `lech_tb` là ước lượng CHẶN DƯỚI, không phải ước lượng đúng.**
Bộ neo cố ý phủ cả thang 1–5 nên luôn có bài nằm ở biên, mà đáp án 5 thì chấm cao
hơn kiểu gì cũng vẫn ra 5. Cài +0,80 đo ra +0,42 đến +0,67 tuỳ bộ neo rơi vào
đâu — **luôn hụt, không bao giờ vượt**. Đã thêm cột `n_het_tran`/`n_het_san` đếm
số bài neo không còn chỗ lệch, và test khẳng định `0 < đo được < cài sẵn` ở cả ba
mức 0,8 / 1,2 / 1,6. Bộ neo thật đỡ hơn bộ giả: trục `energy` chỉ có 1 bài kịch
trần và 1 bài kịch sàn.

**(b) Trôi KHÔNG đo được trên 12 bài neo.** Cùng trần thang đó: 6/12 bài neo có
đáp án `energy` ≥ 4 nên trôi lên chỉ đi được 0–1 bậc. Với trôi cài sẵn +1,50 bậc,
`do_troi()` trên bài neo chỉ ra **+0,11/100 bài, p = 0,70** — trượt hoàn toàn. Ví
dụ cụ thể: bài neo ở dòng 141 có đáp án `energy` = 5, trôi tại đó là +1,10, nhưng
độ lệch ghi nhận **buộc phải bằng 0**.

Vì vậy thêm `do_troi_180()`: đo trôi trên **180 bài thật**, mốc so là trung bình
những người còn lại. n = 180 thay vì 12, và kết quả là +0,61/100 (p_holm =
7,0·10⁻¹⁴) thay vì +0,11 (p = 0,70). Đánh đổi: chỉ bắt được trôi **tương đối** —
cả nhóm cùng trôi một hướng thì triệt tiêu, mà đó đúng là phần bài neo (có mốc
tuyệt đối) bắt được. **Hai cách bù nhau, phải đọc cùng nhau.**

### 38.4 Hiệu chỉnh nhiều phép kiểm

Bảng trôi có 3 người × 3 trục = 9 phép kiểm. Lần chạy thử có `thy lyrics_chorus`
ra p = 0,039 — dương tính giả đúng như kỳ vọng khi kiểm 9 lần ở mức 0,05. Thêm
Holm–Bonferroni: p = 0,039 → **p_holm = 0,311** (hết ý nghĩa), còn trôi thật giữ
nguyên 7,0·10⁻¹⁴. Báo cáo đọc `p_holm`, không đọc `p` thô.

### 38.5 Ngưỡng và chặn

- `dang_ke` = KTC 95% không chứa 0 **và** |lệch| ≥ **0,5 bậc**. Chỉ dùng p < 0,05
  thì một lệch 0,1 bậc cũng kêu, mà 0,1 bậc trên thang 5 mức không có nghĩa thực
  tiễn nào — hai người về cơ bản đang chọn cùng một mức và làm tròn khác nhau.
- Chưa ai nộp đủ thì **dừng**, phải có `--cho-phep-thieu` mới chạy. Chấm giữa
  chừng là tự nhìn kết quả rồi chấm tiếp — cùng loại nhiễm như xem nhãn máy.
- Điểm ngoài thang 1–5, thiếu cột, hoặc phiếu không khớp key đều báo lỗi rõ thay
  vì bỏ qua âm thầm.
- Đồng thuận chỉ tính trên **180 bài thật**; tính cả bài neo vào là thổi phồng, vì
  neo là bài cả nhóm đã thống nhất từ trước.

Đã chạy: **227/227 test xanh** (199 cũ + 28 mới trong `tests/test_score_neo_v2.py`).

---

## 39. Nhúng lời bài hát vào phiếu: bỏ 576 lượt bấm ra Google

### 39.1 Vì sao phải bỏ nút Google

Phiếu v2 có trục `lyrics_chorus`, tức là người chấm **bắt buộc** phải đọc lời điệp
khúc. Bản phiếu cũ chỉ có một nút mở Google với truy vấn dựng sẵn. Với 192 bài ×
3 người là **576 lượt** chuyển tab, đợi tải, tìm đoạn chorus, rồi quay lại.

Ngoài chuyện chậm, cách đó còn **mâu thuẫn với chính quy tắc 2 của hướng dẫn**:
trang kết quả Google cho một bài hát thường hiện ngay thể loại, và với nhiều bài
là cả nhãn mood — đúng ba thứ quy tắc 2 cấm nhìn. Nút ấy vừa tốn thời gian vừa
là lỗ rò phương pháp; bỏ được là lợi cả hai mặt.

### 39.2 Nguồn lời và độ phủ thực tế

Nguồn: **lrclib.net** — API công khai, không cần khóa, chỉ gửi đi tên bài và tên
nghệ sĩ. Có cờ `instrumental`, nên biết **chắc** bài nào không lời thay vì để
người chấm tự đoán rồi chấm `NA` nhầm.

`src/mood/fetch_lyrics.py` tra ba nấc: khớp chính xác → cắt hậu tố phát hành
(`- Remastered 2011`, `(Live)`, `(feat. X)`) rồi khớp lại → tra mờ và chỉ nhận kết
quả **trùng tên nghệ sĩ**. Nấc ba chặt vì tra mờ dễ trả về bản cover của người
khác, mà lời cover lệch thì trục `lyrics_chorus` sai thẳng.

Trên 200 bài không trùng (192 bài phiếu + 20 bài hiệu chuẩn, chồng nhau 12 bài neo):

| | Số bài |
|---|---:|
| Khớp chính xác ngay | 187 |
| Phải tra mờ | 1 |
| Không có trên lrclib | 12 |
| **Có lời** | **167** |
| Xác nhận là nhạc không lời | 21 |

12 bài không tìm thấy vẫn giữ nút tra Google riêng cho bài đó, kèm nhắc lại
**không được đoán lời từ tên bài** (quy tắc ngoại lệ 2 của trục lời).

### 39.3 Rút đoạn điệp khúc: 132/167 bài

Dán nguyên lời đầy đủ thì người chấm vẫn phải tự dò đoạn nào là chorus. `tach_chorus()`
rút sẵn, theo ba nấc giảm dần độ tin cậy:

| Cách tìm ra | Số bài |
|---|---:|
| Nhãn `[Chorus]` có sẵn trong lời | 1 |
| Khối (cách nhau bằng dòng trống) có các dòng lặp nhiều nhất | 95 |
| Cụm 4 dòng liên tiếp lặp lại | 23 |
| Cụm 3 dòng liên tiếp lặp lại | 3 |
| Cụm 2 dòng liên tiếp lặp lại | 10 |
| **Rút được** | **132 / 167 (79,0%)** |
| Không có đoạn nào lặp → hiện thẳng lời đầy đủ | 35 |

Đoạn rút ra dài trung bình **4,6 dòng**, dài nhất **12 dòng** (trần `TRAN_KHOI`).
So trùng có hạ chuẩn (bỏ dấu câu, hạ chữ thường, gộp khoảng trắng) vì nguồn hay
viết khác dấu câu giữa hai lần lặp — `"Oh, baby!"` và `"Oh baby"` phải tính là một.

#### Hai lỗi tìm ra khi mở phiếu thật ra xem

Bản đầu chấm điểm khối bằng cách **so trùng nguyên khối**: khối nào xuất hiện lại
y hệt nhiều lần nhất thì là chorus. Mở phiếu ra, bài đầu tiên đã sai ngay.

**B179 — *Free Your Mind* (En Vogue).** Hook thật là *"Free your mind / And the rest
will follow"*, các dòng của nó lặp **9 lần**. Nhưng mỗi lần lặp nguồn lại ngắt dòng
một kiểu (`"Free your mind"` đứng riêng, rồi `"Free your mind, and the rest will
follow"` một dòng), nên **không khối nào trùng nguyên văn quá 2 lần** — và máy trả
về một khổ phụ lặp đúng 2 lần, hoàn toàn không phải điệp khúc.

Sửa: chấm điểm mỗi khối bằng **độ lặp trung bình của từng dòng trong khối** thay vì
độ lặp của cả khối. Cách này miễn nhiễm với chuyện ngắt dòng khác nhau giữa các lần
lặp. Tác động trên 167 bài có lời: **giữ nguyên 114, đổi 53**, trong đó 32 bài đoạn
mới có độ lặp cao hơn hẳn (ví dụ *The Pimp and the Priest* — The Dear Hunter: lặp
trung bình 4,0 → 16,0), 14 bài trả về **cả khối thay cho một cụm 2–4 dòng** nên điểm
độ-lặp thấp hơn chút nhưng đoạn trọn vẹn hơn. Độ phủ 129 → 132.

**Lỗi thứ hai lộ ra ngay sau đó:** đoạn dài nhất lên tới **24 dòng** — đó là cả một
đoạn nhạc, gọi là "điệp khúc" là sai. Thêm trần `TRAN_KHOI = 12` (phân vị 90 của độ
dài khối là 8 dòng, chỉ 4/132 bài vượt 12); khối vượt trần rơi xuống nấc cửa sổ
trượt. Dài nhất còn 12, trung bình 5,0 → 4,6.

Cả hai ca đã khoá lại bằng test (`test_chon_hook_lap_nhieu_chu_khong_chon_kho_lap_nguyen_van`,
`test_khoi_qua_dai_khong_duoc_goi_la_diep_khuc`). Sửa `tach_chorus` không phải tải
lại mạng: `python -m src.mood.fetch_lyrics --tinh-lai` rút lại từ lời đã có trong cache.

Phiếu luôn in **cách máy tìm ra** ngay cạnh đoạn chorus ("khối lặp lại 4 lần",
"cụm 2 dòng lặp lại 2 lần"), kèm nút mở lời đầy đủ. Người chấm thấy máy rút sai
thì tự chọn lại — đây là gợi ý, không phải phán quyết.

### 39.4 Lời bị che tới khi nghe đủ 20 giây

Nhúng lời vào trang tạo ra một nguy cơ mà bản dùng nút Google không có: lời nằm
ngay dưới nút phát, đọc trước khi nghe là hỏng đúng thứ vòng 2 dựng lên để đo —
tách bạch nhạc và lời. Nên khung lời **bị che** cho tới khi một trong ba điều kiện
đạt: nghe đủ 20 giây, hoặc đã chấm xong cả `valence` lẫn `energy`, hoặc đã đánh
dấu `nghe_duoc = 0` (link hỏng thì không thể nghe).

Vẫn có nút mở sớm. Khoá này là **nhắc nhở, không phải rào chắn** — trang chạy hoàn
toàn trong trình duyệt người chấm, mọi rào chắn đều mở được bằng F12. Mục đích là
làm việc đúng dễ hơn việc sai, không phải cưỡng chế.

Thêm nút **chép vào ô trích**: điền đoạn chorus đang hiện vào cột `chorus_trich`,
bỏ hẳn việc gõ tay cột tùy chọn ấy.

### 39.5 Giới hạn, nói thẳng

1. **Lời lrclib do cộng đồng đóng góp**, không phải bản chép chính thức. Khớp đúng
   (tên bài, nghệ sĩ) chặn được phần lớn nhầm lẫn nhưng không chặn hết: lời có thể
   chép từ một bản phát hành khác của cùng bài.
2. **Đoạn chorus là máy đoán.** 35/167 bài không có đoạn lặp nào nên không rút được;
   với 132 bài còn lại, nấc "cụm 2 dòng" (10 bài) yếu nhất — hai dòng trùng nhau
   chưa chắc đã là điệp khúc. Mục 39.3 kể hai ca sai tìm được chỉ bằng việc mở
   phiếu thật ra xem bài đầu tiên; rất có thể còn ca khác chưa lộ.
3. **21 bài báo instrumental vẫn nên nghe kiểm.** Cờ `instrumental` của lrclib cũng
   do cộng đồng đặt; trục lời chấm `NA` thì cứ theo tai mình, đừng theo cờ.
4. **Lời bài hát có bản quyền.** Kho tải về nằm ở `data/external/loi_bai_hat.json`,
   bị `.gitignore` chặn nên không vào repo. Nhưng file HTML sinh ra **có nhúng lời
   bên trong** và ba file ấy hiện đang được git theo dõi — xem mục 39.6.

### 39.6 Phiếu HTML không vào git nữa

`annotation/v2/gan_nhan_v2_*.html` nay nặng 312 KB mỗi file (trước 71 KB) vì chứa
lời của 162 bài. Đẩy lên GitHub là **phát tán lại lời bài hát có bản quyền** trên
một repo công khai, nên **bốn file HTML trong `annotation/v2/` bị gỡ khỏi git**
(`git rm --cached`) và chặn bằng `.gitignore`: `annotation/v2/*.html`.

Hệ quả với quy trình nhóm: **Hân và Thy không `git pull` ra phiếu của mình được
nữa**, phải nhận file qua Drive/Zalo. Đổi lại repo không mang theo lời bài hát.

Khả năng tái lập **không mất gì**: hai lệnh dựng lại toàn bộ từ đầu.

```bash
python -m src.mood.fetch_lyrics          # tải kho lời về data/external/
python -m src.mood.make_label_tool_v2    # sinh lại 4 file HTML
```

Những gì **vẫn nằm trong git** và đủ để kiểm chứng số liệu mục này: mã nguồn
(`fetch_lyrics.py`, `make_label_tool_v2.py`, template), ba phiếu CSV 192 dòng,
`NEO_KEY_KHONG_MO.csv`, và `tests/test_fetch_lyrics.py`. Người đọc báo cáo dựng
lại được phiếu y hệt mà không cần file HTML trong repo.

Đã chạy: **248/248 test xanh** (227 cũ + 21 mới trong `tests/test_fetch_lyrics.py`).

Ngoài pytest, phiếu còn được kiểm bằng **DOM giả (jsdom)**: nạp đúng file HTML sinh
ra, nhập tên người gán nhãn, rồi kiểm 8 nhóm hành vi — lời bị che lúc đầu, mở ra sau
khi `heard = 20`, nút lời đầy đủ, nút chép vào ô trích, khoá đóng lại khi đổi bài,
nhánh instrumental, nhánh không tìm thấy lời, và việc xem lời **không** làm bài bị
tính nhầm là đã chấm. Kiểm này chạy một lần bằng tay (jsdom không nằm trong
`requirements.txt`, dự án không có hạ tầng test JS), không phải test hồi quy.

---

## 40. Phiếu phán quyết v2: luật chốt nhãn và bộ xuất phiếu mù

### 40.1. Trạng thái phiếu lúc kiểm (2026-12-20)

| Người | valence | energy | lyrics_chorus | Ghi chú |
|---|---|---|---|---|
| han | 192/192 | 192/192 | 192/192 (161 số + 31 `NA`) | nộp đủ |
| thy | 0/192 | 0/192 | 0/192 | file chỉ thêm một dấu BOM, chưa chấm ô nào |
| nhu | 0/192 | 0/192 | 0/192 | chưa chấm |

Kiểm toàn vẹn phiếu của Hân: 192 mã `item_id` khớp đúng tập gốc, **0 dòng bị sửa
metadata** (`link_nghe_30s`, `link_spotify`, `ten_bai`, `nghe_si`), **0 ô ngoài thang**
1–5 (hoặc `NA` ở trục lời). Phân bố không bị dồn một mức: valence 10/45/84/40/13,
energy 6/30/49/77/30, lyrics 27/55/29/28/22 + 31 `NA`.

Thay đổi duy nhất trong `nhan_thy_v2.csv` là **một dấu BOM ở đầu file** — dấu vết
của việc mở bằng Excel rồi lưu lại mà không điền gì (`git diff` đúng 1 dòng
thêm, 1 dòng bớt, cùng là dòng tiêu đề).

### 40.2. Chấm bài neo của Hân: lệch thấp 0,58 bậc ở trục valence

Chạy `python -m src.mood.score_neo_v2 --labellers han` trên 12 bài neo ẩn:

| Trục | n_neo | lệch_tb | KTC 95% | đáng kể |
|---|---|---|---|---|
| valence | 12 | **−0,583** | [−1,008; −0,159] | **có** |
| energy | 12 | +0,083 | [−0,420; +0,587] | không |
| lyrics_chorus | 10 | 0,000 | [−0,674; +0,674] | không |

Hân chấm valence **thấp hơn thước chung 0,58 bậc**, và đây là **chặn dưới**: 3/12 bài
neo có đáp án chạm trần thang nên phần lệch về phía đó không ghi nhận được (mục 38).
Không có dấu hiệu trôi giữa buổi: dốc trên 100 bài là −0,29 (valence), −0,08 (energy),
−0,50 (lời), `p_holm = 1,0` cả ba.

Hệ quả: khi gộp nhãn gold phải xét bù lệch này cho trục valence, nếu không thì
nhãn gold bị kéo thấp theo một người.

### 40.3. Luật xếp loại từng ô (bài × trục)

`src/mood/xuat_phan_quyet_v2.py` cài đúng luật ở `docs/huong_dan_gan_nhan_v2.md`
mục 5 lớp 1, cộng hai mở rộng cần thiết:

| Tình huống | Loại | Nhãn gold |
|---|---|---|
| lệch 0 bậc | `chot` | điểm chung |
| lệch 1 bậc (2 người) | `chot` | trung bình (có thể là `x,5`) |
| lệch ≥ 2 bậc (2 người) | `tranh_chap` | — |
| 3 người, **có** cặp trong ±1 | `chot` | trung vị |
| 3 người, **không** cặp nào trong ±1 | `tranh_chap` | — |
| một bên `NA`, một bên số (trục lời) | `tranh_chap_na` | — |
| cả nhóm đều `NA` | `chot` | `NA` |
| dưới 2 người chấm | `thieu` | — |

Hai mở rộng so với hướng dẫn, và lý do:

1. **Ca 3 người không cặp nào trong ±1** (ví dụ 1–3–5). Hướng dẫn chỉ nói "lấy
   trung vị", nhưng ở ca này trung vị là 3 trong khi hai trong ba người cho rằng
   bài nằm hẳn ở một đầu thang — trung vị không đại diện cho ai. Xếp là tranh chấp.
2. **`NA` phải khác ô trống.** `pd.to_numeric(errors="coerce")` biến cả `"NA"` lẫn
   ô trống thành `NaN`, mất hẳn loại `tranh_chap_na`. Nên module tự đọc CSV bằng
   `csv.DictReader` và giữ chuỗi thô. `nghe_duoc = 0` thì bỏ hết điểm của người đó
   trên cả ba trục, kể cả khi còn điểm sót trong ô.

### 40.4. Vì sao phiếu phán quyết bắt chấm đủ cả ba trục

Thiết kế đầu tiên là mỗi dòng ghi rõ "chỉ chấm trục valence". Cách đó **làm hỏng
bài chứng**: bài chứng lấy từ các bài đã đồng thuận cả ba trục, nên nó là dòng duy
nhất phải chấm đủ ba — người phán quyết nhìn là biết ngay dòng nào đang bị kiểm,
và bài chứng hết tác dụng.

Nên phiếu để mỗi dòng chấm đủ ba trục, bài tranh chấp và bài chứng trông y hệt
nhau. Điểm thừa ở các trục không tranh chấp bị bỏ qua lúc gộp, chỉ giữ để đối
chiếu. Có một test khoá riêng tính chất này
(`test_bai_chung_trong_y_het_bai_tranh_chap`): bỏ cột `item_id` ra thì tập "hình
dạng dòng" của hai nhóm phải bằng nhau.

### 40.5. Tính mù của phiếu

Phiếu `phan_quyet_v2.csv` đánh mã mới `P001`…, trộn thứ tự (`seed = 42`), và chỉ
giữ link nghe + tên bài + nghệ sĩ. Không có mã gốc `B\d{3}`, không có điểm cũ,
không có tên người chấm. Đường về nằm trong `PHAN_QUYET_V2_KEY_KHONG_MO.csv` —
**không mở trước khi phán quyết xong**, cùng quy ước với `NEO_KEY_KHONG_MO.csv`.

Trang `phan_quyet_v2.html` dùng lại `load_tracks` + `build_html` của
`make_label_tool_v2` nên có sẵn lời bài hát và khoá 20 giây như phiếu chính; file
này bị `.gitignore` chặn (dòng 47, `annotation/v2/*.html`) vì nhúng lời có bản quyền.

### 40.6. Chạy thử — chưa phải kết quả thật

**Chưa xuất được phiếu phán quyết thật**: phán quyết là so điểm giữa các người
chấm, cần ít nhất 2 phiếu đã chấm, hiện chỉ có 1. Module dừng và báo lỗi rõ thay
vì ghi ra một phiếu rỗng nghĩa.

Để kiểm đường ống, đã chạy thử với **một phiếu thứ hai dựng giả** (nhiễu quanh
điểm của Hân: ~45% lệch 0 bậc, ~40% lệch 1 bậc, ~15% lệch 2–3 bậc) trong thư mục
tạm, không ghi vào `annotation/`. Mọi con số dưới đây là **của dữ liệu giả, không
phải của nhóm**, chỉ dùng để xác nhận đường ống chạy và phiếu đúng hình dạng:
81 bài vào phiếu (59 bài có ô tranh chấp + 22 bài chứng), 67 ô tranh chấp, HTML
146 KB có lời 66/81 bài. Kiểm rò rỉ trên phiếu sinh ra: 0 mã `B\d{3}`, 3 trục đều
trống, thứ tự HTML khớp CSV, khoá JSON mỗi bài đúng 10 khoá không định danh.

**Cập nhật 20/12 (chiều):** Thy đã nộp phiếu, phiếu phán quyết thật đã xuất —
số thật ở **mục 41**, không phải mục này.

### 40.7. Hạn chế đã biết

1. Ô `thieu` (dưới 2 người chấm) **không** vào phiếu phán quyết vì không có tranh
   chấp để xử, nhưng cũng chưa chốt được nhãn gold. Module in cảnh báo riêng kèm
   danh sách bài; cách xử lý là người còn thiếu chấm bù, không phải phán quyết.
2. Bù lệch hiệu chuẩn (mục 40.2) **chưa** được cài vào bước gộp nhãn gold — hiện
   mới đo được lệch, chưa trừ.
3. Bài chứng chỉ đo được **tính nhất quán của người phán quyết với thước chung**,
   không đo được người đó có đúng hơn hai người kia hay không.
4. Phiếu phán quyết chưa có bước gộp ngược về nhãn gold; cần một module nữa đọc
   phiếu đã chấm + key để xuất `mood_gold_v2`.

Đã chạy: **280/280 test xanh** (248 cũ + 32 mới trong `tests/test_xuat_phan_quyet_v2.py`).

---

## 41. Hai phiếu đủ: vòng 2 **cứu được trục năng lượng**, nhưng **mất trục sắc thái**

Hân và Thy đã nộp đủ 192/192 bài trên cả ba trục. Như chưa chấm (sẽ đóng vai
người phán quyết). Mọi số dưới đây là **số thật**, chạy bằng
`python -m src.mood.score_neo_v2 --labellers han,thy` và
`python -m src.mood.xuat_phan_quyet_v2`.

### 41.1. Kiểm toàn vẹn và phân bố điểm

Cả hai phiếu: 192 mã khớp đúng tập gốc, 0 dòng bị sửa metadata, 0 ô ngoài thang,
thứ tự dòng khác nhau (mỗi người một phiếu trộn riêng, đúng thiết kế).

| Người | Trục | 1 | 2 | 3 | 4 | 5 | `NA` | mức trội |
|---|---|---|---|---|---|---|---|---|
| han | valence | 10 | 45 | 84 | 40 | 13 | — | 44% |
| han | energy | 6 | 30 | 49 | 77 | 30 | — | 40% |
| han | lyrics_chorus | 27 | 55 | 29 | 28 | 22 | 31 | 29% |
| thy | valence | 9 | 25 | **150** | 7 | 1 | — | **78%** |
| thy | energy | 19 | 31 | 88 | 42 | 12 | — | 46% |
| thy | lyrics_chorus | 17 | 58 | 44 | 21 | 8 | 44 | 30% |

**Thy chấm 150/192 bài ở mức 3 trên trục valence** — 78%, gần như không dùng
thang. Các trục khác của Thy và cả ba trục của Hân đều rải bình thường (trội
29–46%). Đây là xu hướng dồn về giữa (central tendency), và nó chi phối gần hết
phần còn lại của mục này.

### 41.2. Đồng thuận: κw tăng mạnh ở năng lượng, đứng yên ở sắc thái

Đã bổ sung **Cohen's κ có trọng số bậc hai** vào `score_neo_v2.py` — hướng dẫn mục
5 lớp 2 gọi đây là chỉ số chính cho 2 người chấm nhưng repo chưa hề có. Tự cài
bằng numpy, đối chiếu số tính tay (K=3, a=[1,1,2,3], b=[1,2,2,3] → κw = 0,8).

| Trục | **κw** | α | α sau chuẩn z | ICC(2,1) | ICC(2,k) | Spearman | vòng 1 (trục nhị phân) |
|---|---|---|---|---|---|---|---|
| valence | **0,348** yếu | 0,339 | 0,410 | 0,349 | 0,518 | 0,373 | 0,354 |
| energy | **0,618** tốt | 0,595 | 0,701 | 0,619 | 0,765 | 0,702 | 0,414 |
| lyrics_chorus | **0,617** tốt | 0,616 | 0,643 | 0,619 | 0,764 | 0,640 | — |

Đọc kết quả này theo đúng câu hỏi vòng 2 đặt ra (mục 36.8):

* **Trục năng lượng — thành công.** Đây là trục hỏng của vòng 1 (κ 0,414, lệch
  hiệu chuẩn 57:16). Nay κw = 0,618, **vào hẳn mức "tốt"**. Và quan trọng hơn: lệch
  hệ thống vẫn còn (Hân chấm energy cao hơn Thy **0,52 bậc**) nhưng nay **trừ được**
  — α nhảy 0,595 → 0,701 sau chuẩn hoá z. Đây đúng là luận điểm để bỏ nhãn rời
  sang thang số: lệch thước đo trừ được khỏi điểm số, không trừ được khỏi tên nhóm.
* **Trục sắc thái — thất bại.** κw 0,354 (vòng 1) → 0,348 (vòng 2): **không nhúc
  nhích**. Chuẩn hoá z cũng chỉ kéo α 0,339 → 0,410, vẫn yếu.

Nguyên nhân trục sắc thái không cải thiện đọc thẳng ra từ 41.1: κ đo lượng thông
tin hai người cùng mang, mà một người chấm 78% ở cùng một mức thì gần như không
mang thông tin nào. Có test khoá riêng tính chất này
(`test_kappa_w_mot_nguoi_cham_hang_so_thi_kappa_ve_0`): người chấm hằng số cho
κ = 0 **kể cả khi hai người hay trùng nhau**.

> **Bẫy phải tránh khi viết báo cáo:** đồng thuận ±1 trên trục valence là
> **91,7%**, cao nhất trong ba trục, nghe như trục tốt nhất. Thực ra nó cao *vì*
> Thy dồn về 3: chấm 3 cho mọi bài thì tự khắc nằm trong ±1 của gần hết mọi
> điểm. Đây đúng là ca hướng dẫn mục 5 lớp 2 cảnh báo ("có thể cao một cách giả
> tạo nếu cả hai người đều chỉ chấm quanh mức 3"). **Phải báo κw kèm phân bố
> điểm, không báo ±1 một mình.**

### 41.3. Bài neo: cả hai cùng chấm valence thấp hơn thước chung

| Người | Trục | lệch_tb | KTC 95% | đáng kể |
|---|---|---|---|---|
| han | valence | −0,583 | [−1,008; −0,159] | **có** |
| han | energy | +0,083 | [−0,420; +0,587] | không |
| han | lyrics_chorus | 0,000 | [−0,674; +0,674] | không |
| thy | valence | −0,417 | [−0,989; +0,155] | không |
| thy | energy | −0,333 | [−0,828; +0,161] | không |
| thy | lyrics_chorus | −0,111 | [−0,921; +0,699] | không |

Chỉ lệch valence của Hân vượt ngưỡng đáng kể, nhưng **cả hai người đều âm trên
trục valence** (−0,58 và −0,42) và đều là chặn dưới (3/12 neo chạm trần thang).
Hai người cùng lệch một chiều so với bản hiệu chuẩn chốt trong buổi họp nghĩa là
buổi hiệu chuẩn chốt điểm valence cao hơn cách cả hai thật sự chấm khi làm một
mình — lệch này **không** trừ được bằng chuẩn hoá z (z chỉ trừ lệch *giữa hai
người*, không trừ lệch *chung của cả nhóm*).

Không ai trôi trong buổi: `p_holm = 1,0` cho cả 6 tổ hợp người × trục trên neo,
và cho cả 6 tổ hợp trên 180 bài thật.

### 41.4. Phiếu phán quyết thật

```
         truc  n_so_sanh_duoc  n_khop_0_bac  n_lech_1_bac  n_tranh_chap  n_tranh_chap_na  ty_le_±1
      valence             192            92            84            16                0     91,7%
       energy             192            78            96            18                0     90,6%
lyrics_chorus             192            72            60            14               17     83,9%
```

**77 bài vào phiếu = 55 bài có ô tranh chấp + 22 bài chứng trộn ẩn**, tổng **65 ô
tranh chấp**. Trục lời đóng góp nhiều nhất (14 lệch ≥ 2 bậc + **17 ca một bên `NA`
một bên số**) — hai người bất đồng cả về chuyện bài đó *có* lời chorus dùng được hay
không, không chỉ về sắc thái của lời.

Tám ô lệch xa nhất:

| item_id | trục | điểm | lệch |
|---|---|---|---|
| B109 | lyrics_chorus | han=5, thy=1 | 4 |
| B184 | valence | han=5, thy=2 | 3 |
| B120 | lyrics_chorus | han=4, thy=1 | 3 |
| B003 | lyrics_chorus | han=5, thy=2 | 3 |
| B009 | lyrics_chorus | han=4, thy=1 | 3 |
| B190 | energy | han=1, thy=3 | 2 |
| B135 | lyrics_chorus | han=5, thy=3 | 2 |
| B119 | energy | han=4, thy=2 | 2 |

Kiểm rò rỉ trên phiếu thật: 0 mã gốc `B\d{3}` trong cả CSV lẫn HTML, ba trục đều
trống, không lộ điểm cũ / tên người / loại dòng, mã `P001`–`P077` liên tục, 22 bài
chứng rải từ vị trí 1 đến 76, key khớp 1–1 với phiếu, khoá JSON mỗi bài đúng 10
khoá không định danh.

### 41.5. Hệ quả nghiêm trọng: nhãn gold trục valence gần như không có độ phân giải

Nhãn gold tạm (chỉ các ô đã chốt, chưa tính phán quyết):

| Trục | n chốt | TB | SD | % nằm trong [2,5; 3,5] |
|---|---|---|---|---|
| valence | 176 | 2,89 | **0,63** | **84,1%** (148/176) |
| energy | 174 | 3,27 | 0,95 | 55,2% (96/174) |
| lyrics_chorus | 161 | 2,67 | 1,09 | 31,7% (51/161) |

Quy đổi sang hệ mô hình theo hướng dẫn ($v = (\bar v - 1)/4$): valence gold ra
**0,47 ± 0,16** trên đoạn [0, 1]. Hơn 4/5 số bài nằm trong một dải rộng 0,25.

Đây là vấn đề cho đúng mục đích vòng 2: tập gold sinh ra để chấm thẳng toạ độ và
xác suất 5 nhóm qua `api.group_probabilities(v, e)`. Trục valence mà chỉ còn dải
0,47 ± 0,16 thì **không phân biệt nổi `vui` với `buon`** — đúng cặp nhóm mà trục
valence sinh ra để tách. Trục energy (SD 0,95) và trục lời (SD 1,09) thì dùng được
bình thường.

Lưu ý điều này **không** phải do luật chốt "lệch 1 bậc thì lấy trung bình". Luật đó
chỉ làm mịn, không làm co: trục energy chịu đúng luật ấy mà SD vẫn 0,95. Nguồn co
là phân bố đầu vào ở 41.1.

### 41.6. Khuyến nghị

1. **Thy chấm lại trục valence** trên 192 bài, có bảng mức 1–5 của hướng dẫn mục 3
   mở sẵn bên cạnh, và một mốc cụ thể cho mức 1 và mức 5. Hai trục kia giữ nguyên,
   không chấm lại. Đây là việc rẻ nhất có thể cứu được trục valence.
2. Nếu không kịp: **báo cáo vòng 2 theo hai trục energy + lyrics_chorus**, và nói
   thẳng trục valence không đạt (κw 0,348) kèm nguyên nhân đo được ở 41.1. Thà
   báo hai trục chắc còn hơn ba trục mà một trục không có độ phân giải.
3. Lệch chung của cả nhóm trên trục valence (41.3) phải ghi là hạn chế dù có chấm
   lại hay không — chuẩn hoá z không trừ được nó.

Đã chạy: **287/287 test xanh** (280 cũ + 7 mới cho κ trọng số bậc hai).

---

## 42. Bước gộp nhãn gold v2: chốt từ hai phiếu + phán quyết

`src/mood/gop_nhan_gold_v2.py`. Chạy sau khi người phán quyết điền xong
`phan_quyet_v2.html` và xuất ra `annotation/v2/nhan_phanquyet_v2.csv`.

### 42.1. Luật chốt, và chỗ luật hướng dẫn chưa phủ

| Tình huống ô | Gold | `nguon` |
|---|---|---|
| đã chốt sẵn, lệch 0 bậc | điểm chung | `khop` |
| đã chốt sẵn, lệch 1 bậc | trung bình | `trong_khoang` |
| đã chốt sẵn, cả nhóm `NA` | `NA` | `na_dong_thuan` |
| tranh chấp, 3 điểm số | **trung vị 3 người** | `phan_quyet_trung_vi` |
| tranh chấp `NA`, ≥ 2 phiếu `NA` | `NA` | `na_da_so` |
| tranh chấp `NA`, 1 phiếu `NA`, hai số còn lại lệch ≤ 1 | trung bình hai số | `da_so_co_loi` |
| tranh chấp `NA`, 1 phiếu `NA`, hai số còn lại lệch ≥ 2 | **không chốt** | `chua_chot` |

Hàng cuối là ca hướng dẫn mục 5 không phủ, và nó có thật. Trục lời có hai câu
hỏi chồng lên nhau: *bài này có lời chorus dùng được không* và *lời đó buồn hay
vui*. Khi đúng một phiếu trả lời `NA`, đa số 2/3 đã quyết là **có** lời — nên
không lấy `NA` làm gold được. Nhưng lá phiếu thứ ba đã tiêu vào câu hỏi thứ
nhất, còn hai phiếu cho số thì vẫn cách nhau ≥ 2 bậc, nên **không còn ai gỡ thế
kẹt** ở câu hỏi thứ hai.

Hai kiểu rơi vào ca này:

* người phán quyết cho `NA`, hai người chấm lệch nhau ≥ 2 bậc;
* một người chấm cho `NA`, người kia và người phán quyết lệch ≥ 2 bậc.

Chọn **trả `None` và đánh cờ `chua_chot`** thay vì ép trung bình: trung bình của
1 và 5 là 3, một con số **không ai trong ba người chấm**. Module in ra danh sách
kèm cả ba điểm để quyết tay. Chạy thử với phán quyết ngẫu nhiên ra 6/180 ô kiểu
này; phán quyết thật sẽ ít hơn vì không ai chấm ngẫu nhiên.

### 42.2. Đo người phán quyết bằng 22 bài chứng

Bài chứng là bài hai người đã đồng thuận, nhãn gold ở đó chốt xong **trước** khi
phán quyết — nên so điểm người phán quyết với nhãn đó là một phép kiểm độc lập.
Có một test khoá riêng việc điểm người phán quyết trên bài chứng **không** được
thay nhãn gold đã chốt (`test_gop_khong_dung_diem_pq_cho_o_da_chot`): nếu thay
thì bài chứng hết là bài chứng.

Không tính κ trên bài chứng: nhãn gold của ô lệch 1 bậc là trung bình nên có giá
trị `x,5`, không xếp vào bảng chéo 5×5 được. Báo lệch có dấu + đồng thuận ±1.
Riêng trên các ô **đã phán quyết** thì hai bên đều là số nguyên, nên có tính κw
của người phán quyết với từng người chấm — nghiêng hẳn về một người thì thấy ngay.

Chạy thử bằng phán quyết **ngẫu nhiên** cho đồng thuận ±1 chỉ 32% (valence), 55%
(energy), 58% (lời) — dưới xa ngưỡng 80%. Tức bài chứng **bắt được** người phán
quyết không nhất quán, đúng việc nó sinh ra để làm.

### 42.3. Đầu ra

`annotation/mood_gold_v2.csv`, **180 bài chính** (12 bài neo để ngoài: đã có điểm
chốt từ buổi hiệu chuẩn và không phải bài đánh giá). Gỡ mù qua ba chặng:
`P###` → `PHAN_QUYET_V2_KEY_KHONG_MO.csv` → `B###` →
`NEO_KEY_KHONG_MO.csv` → `M###` → `KEY_KHONG_MO_TRUOC_KHI_GAN.csv` → `track_id`.
Đã kiểm: 180/180 bài ra đủ `track_id`, 0 bài thiếu.

Cột: `item_id`, `ma_goc`, `track_id`, `ten_bai`, `nghe_si`, `<trục>_gold`,
`nguon_<trục>`, và `v_gold`, `e_gold` quy đổi về [0, 1] theo công thức
$(\bar s - 1)/4$ của hướng dẫn. Kèm `mood_gold_v2_tung_o.csv` giữ điểm gốc từng
người để truy ngược.

**Số gold thật chưa có** — chờ phán quyết. Mọi con số trong mục này là của lần
chạy thử bằng phiếu phán quyết dựng ngẫu nhiên, chỉ để xác nhận đường ống và
các nhánh luật chạy đúng.

Đã chạy: **306/306 test xanh** (287 cũ + 19 mới trong `tests/test_gop_nhan_gold_v2.py`).

---

## 43. Nhãn gold v2 — số thật: **cứu được trục năng lượng, mất trục sắc thái**

Như phán quyết mù 77 bài (55 tranh chấp + 22 bài chứng) ngày 21/12, điền thẳng
vào `annotation/v2/phan_quyet_v2.csv`. Chạy:

```
python -m src.mood.gop_nhan_gold_v2 --phan-quyet annotation/v2/phan_quyet_v2.csv
```

Đầu ra: `annotation/mood_gold_v2.csv` (180 bài, bảng rộng) và
`mood_gold_v2_tung_o.csv` (bảng dài, giữ điểm gốc từng người).

### 43.1. Phiếu phán quyết hợp lệ

77/77 dòng có điểm, đủ ba trục, **0 ô trống**, **0 ô sai thang**, `nghe_duoc = 1`
ở cả 77 dòng. Mã `P001`–`P077` khớp 1:1 với key.

### 43.2. Độ tin người phán quyết trên 22 bài chứng — **trục lời không đạt**

Bài chứng là bài hai người chấm đã đồng thuận trên **cả ba trục**, trộn ẩn vào
phiếu. Gold của chúng không phụ thuộc người phán quyết, nên so được.

| Trục | n | Lệch TB có dấu | Lệch tuyệt đối TB | Trong ±1 | Lệch ≥ 2 bậc |
|---|---|---|---|---|---|
| valence | 22 | +0,432 | 0,705 | **86,4%** | 4,5% |
| energy | 22 | +0,273 | 0,455 | **90,9%** | 0,0% |
| lyrics_chorus | 14 | +0,571 | 1,071 | **57,1%** | **35,7%** |

Ngưỡng đặt ở 80% trong ±1. Valence và energy đạt; **trục lời trượt rõ**.

Năm ô trượt ≥ 2 bậc đều rơi vào ô **hai người chấm khớp nhau tuyệt đối** —
tức là những ô dễ nhất trong bộ:

| Bài | Hân \| Thy | Gold | Phán quyết | Lệch |
|---|---|---|---|---|
| B016 | 2 \| 2 | 2,0 | 4 | +2,0 |
| B042 | 2 \| 2 | 2,0 | 4 | +2,0 |
| B116 | 1 \| 1 | 1,0 | 3 | +2,0 |
| B138 | 1 \| 1 | 1,0 | 3 | +2,0 |
| B106 | 5 \| 5 | 5,0 | 3 | −2,0 |

Nguyên nhân đo được: **56% điểm lời của người phán quyết là mức 3** (36/64 ô có
điểm), và tỷ lệ này **giống nhau ở bài chứng (57%) lẫn bài tranh chấp (56%)**,
nên không phải do bài khó mà là thói quen chấm. Trên trục energy cùng người ấy
trải tốt (mức 3 chỉ chiếm 22% ở bài tranh chấp, 41% ở bài chứng).

Đây đúng là bệnh Thy mắc ở trục valence (78% mức 3, mục 41.5), lần này do bài
chứng bắt được thay vì phải đợi so hai phiếu.

**Ngược lại, phán đoán `NA` thì không có vấn đề:** 8/8 ô `NA` của người phán
quyết khớp tuyệt đối với gold. Việc nhận ra bài nào không có chorus dùng được
là đáng tin; chỉ thang 1–5 mới là chỗ trượt. Vì vậy nguồn `na_da_so` **không**
bị gắn cờ độ tin.

κw của người phán quyết với từng người chấm, tính trên các ô đã phán quyết:

| Trục | n ô | κw với Hân | Lệch TB | κw với Thy | Lệch TB |
|---|---|---|---|---|---|
| valence | 16 | 0,271 | +0,06 | 0,259 | +0,88 |
| energy | 18 | 0,439 | −0,61 | 0,457 | +0,94 |
| lyrics_chorus | 25 | 0,252 | −0,38 | 0,438 | +0,33 |

**Không đọc bảng này như số đo độ tin.** Các ô ở đây được chọn *vì* hai người
lệch nhau ≥ 2 bậc, nên dải giá trị bị thu hẹp theo đúng chiều làm κ tụt. Bảng
này chỉ để xem người phán quyết có nghiêng hẳn về một bên không — và câu trả
lời là **không**: κw với hai người xấp xỉ nhau ở cả ba trục.

### 43.3. Kiểm chứng ngoài: đối chiếu với mô tả Spotify

| Trục | ρ trên 180 bài gold | ρ ở buổi hiệu chuẩn 20 bài (mục 37) |
|---|---|---|
| energy | **+0,691** (p = 6,6e-27, n = 180) | +0,720 (p = 0,0003, n = 20) |
| valence | **+0,435** (p = 1,1e-09, n = 180) | +0,644 (p = 0,0022, n = 20) |

Energy **giữ nguyên tương quan khi mẫu to gấp 9 lần** — nhãn energy đang đo một
thứ có thật và tái lập được. Valence tụt từ +0,644 xuống +0,435.

Tách theo nguồn chốt ô:

| Nguồn chốt | n | valence ρ | n | energy ρ |
|---|---|---|---|---|
| hai người khớp hoàn toàn | 85 | +0,358 | 74 | +0,664 |
| trong khoảng ±1 | 80 | +0,479 | 89 | +0,728 |
| **người phán quyết chốt** | 15 | **+0,596** | 17 | **+0,757** |

Ô do người phán quyết chốt là nhóm **khớp Spotify cao nhất ở cả hai trục**.
Cỡ mẫu nhỏ (n = 15 và 17) và có thiên lệch chọn mẫu — bài gây tranh chấp có thể
là bài âm thanh đặc trưng hơn — nên **không kết luận người phán quyết chấm chuẩn
hơn hai người chấm**. Nhưng nó loại bỏ khả năng phán quyết bừa trên valence và
energy, và ăn khớp với 86,4% / 90,9% ở mục 43.2.

### 43.4. Cờ độ tin trên trục lời

Chốt (người dùng quyết 21/12): **giữ 24 ô, gắn cờ**, không loại. Loại hẳn làm
mất 14% dữ liệu của một trục vốn chỉ còn 147 bài; gắn cờ thì người dùng nhãn
vẫn lọc được.

`gop_nhan_gold_v2.py` thêm cột `tin_cay_<trục>` cho **trục nào người phán quyết
trượt ngưỡng 80%**, tính từ số đo bài chứng chứ không gõ cứng tên trục — người
phán quyết khác hoặc vòng gán nhãn khác sẽ trượt ở trục khác. Ô lấy giá trị từ
*con số* của người phán quyết (`phan_quyet_trung_vi`, `da_so_co_loi`) ghi `thap`.

Kết quả: `tin_cay_lyrics_chorus` = **thấp 24 / cao 156**. Valence và energy đạt
ngưỡng nên không sinh cột cờ.

Trong lúc viết test cho hàm này, test bắt được một lỗi: `NaN < 80` trả về
`False`, nên trục **không đủ bài chứng để đo** sẽ lọt qua như thể đã đạt. Đã
sửa bằng cách tách `NaN` ra trước khi so sánh — không đo được thì phải nghi ngờ.

### 43.5. Mức phụ thuộc vào người phán quyết bị chặn

| Trục | Ô phụ thuộc phán quyết | Hai người tự chốt |
|---|---|---|
| valence | 15 / 180 (8%) | 165 |
| energy | 17 / 180 (9%) | 163 |
| lyrics_chorus | 25 / 180 (14%) | 155 |

Phân bố nguồn chốt đầy đủ trên 192 ô (gồm 12 bài neo):

| Trục | khớp | trong ±1 | trung vị 3 người | NA đồng thuận | NA đa số | đa số có lời | chưa chốt |
|---|---|---|---|---|---|---|---|
| valence | 92 | 84 | 16 | — | — | — | 0 |
| energy | 78 | 96 | 18 | — | — | — | 0 |
| lyrics_chorus | 72 | 60 | 14 | 29 | 1 | 11 | 5 |

### 43.6. Nhãn gold cuối

```
valence        n=180  TB 2,94  SD 0,64  [1,0; 5,0]   -> v_gold 0,485 ± 0,160
energy         n=180  TB 3,26  SD 0,93  [1,0; 5,0]   -> e_gold 0,565 ± 0,231
lyrics_chorus  n=147  TB 2,68  SD 1,01  (NA 29, trống 4)
```

**track_id thiếu: 0** — gỡ mù ba chặng (`P###` → `B###` → `M###` → `track_id`)
phủ đủ 180/180 bài, TV2 dùng được ngay.

Energy có độ trải **gấp 1,45 lần** valence và được Spotify xác nhận ở mục 43.3.
Valence khớp đúng dự báo ở mục 41.5 (dự báo SD 0,63, thực tế 0,64): **84% số
bài nằm trong [2,5; 3,5]**, quy ra 0,485 ± 0,160 trên [0, 1] — không tách nổi
`vui` khỏi `buon`.

### 43.7. Bốn ô còn kẹt, chờ quyết tay

Cả bốn ở trục lời, cùng một thế: Thy cho `NA`, Hân cho số, người phán quyết cho
số cách Hân ≥ 2 bậc (luật `chua_chot`, mục 42.1).

| Bài | Mã gốc | Tên bài | Nghệ sĩ |
|---|---|---|---|
| B032 | M126 | Global A Go-Go | Joe Strummer and the Mescaleros |
| B102 | M084 | Always Never | Porcupine Tree |
| B127 | M168 | Bring Back the Apocalypse | Sleepytime Gorilla Museum |
| B170 | M069 | Oh Jim | Lou Reed |

Ô thứ năm (`chua_chot`) rơi vào bài neo, không thuộc 180 bài đánh giá.

### 43.8. Kết luận dùng được gì

| Trục | κw vòng 2 | Gold SD | ρ với Spotify | Phán quyết | Dùng được? |
|---|---|---|---|---|---|
| energy | 0,618 | 0,93 | +0,691 | 90,9% | **Có — kết quả chính của vòng 2** |
| valence | 0,348 | 0,64 | +0,435 | 86,4% | **Không** — báo cáo là không đạt |
| lyrics_chorus | 0,617 | 1,01 | — | 57,1% | Chỉ 156 ô cờ `cao`; phần `NA` dùng toàn bộ |

Vòng 2 đạt đúng một nửa mục tiêu: **chấm theo trục cứu được trục năng lượng**
(κw 0,414 → 0,618, mục 41.2) nhưng không cứu được trục sắc thái. Hạn chế phải
ghi vào báo cáo cuối, ngoài chuyện valence không đạt:

- **Cả hai người chấm đều lệch âm trên valence** so với bản hiệu chuẩn (−0,58
  và −0,42 bậc, mục 40.2). Chuẩn hoá z không trừ được lệch chung cả nhóm.
- **Lệch hiệu chuẩn của Hân chưa được trừ** khỏi nhãn gold. Quyết định 21/12:
  không trừ — chỉ Hân đạt mức đáng kể còn Thy thì không, trừ một người mà không
  trừ người kia tạo ra lệch mới; KTC rộng ([−1,01; −0,16]); nền chỉ có 12 bài
  neo; và trục valence dù sao cũng đã hỏng nên trừ hay không không cứu được gì.
- **24 ô trục lời có độ tin thấp**, đã gắn cờ.
- Tỷ lệ đồng thuận ±1 của valence là 91,7% (mục 41.3) nhưng **cao giả tạo** vì
  Thy dồn 78% về mức 3 — phải đọc kèm κw, không được trích riêng.

Đã chạy: **311/311 test xanh** (306 cũ + 5 mới cho cờ độ tin).

---

## 44. Phiếu vòng 3 — chấm lại riêng trục valence

Nhóm chốt 22/12: chọn phương án (a) ở TASKS — Thy chấm lại **chỉ trục valence**
trên đúng 192 bài cũ. Hai trục kia giữ nguyên kết quả vòng 2.

```
python -m src.mood.xuat_phieu_valence_v3 --nguoi thy
```

Ra ba file trong `annotation/v2/`: `valence_v3_thy.csv` (phiếu trống),
`VALENCE_V3_KEY_KHONG_MO_THY.csv` (key gỡ mù), `gan_nhan_v3_valence_thy.html`.

### 44.1. Ba thứ phải khác vòng 2, nếu không sẽ lặp lại đúng lỗi cũ

**Mã mới và thứ tự mới.** Thy đang giữ `nhan_thy_v2.csv` — có mã `B###` kèm
điểm cũ của chính mình. Dùng lại mã đó là mời cô ấy tra ngược rồi neo vào đáp
án cũ, và phép đo "chấm lại" mất sạch ý nghĩa. Phiếu vòng 3 đánh mã
`V001`–`V192`, trộn bằng `seed = 43` (vòng 2 dùng 42). Đo được: **0/192 bài
giữ nguyên vị trí** so với phiếu vòng 2 của Thy.

**Thang mốc nghe được cho cả 5 mức, mở sẵn trong trang.** Đây là phần chữa
đúng nguyên nhân. Vòng 2 Thy dồn 78% về mức 3 vì không có điểm tựa cho hai đầu
thang — mô tả bằng chữ ("rất tiêu cực") không đủ để neo. Mốc lấy từ buổi hiệu
chuẩn 20 bài, là **điểm cả ba người đã thống nhất**, và 20 bài đó nằm **ngoài**
192 bài phải chấm nên không rò đáp án:

| Mức | Bài mốc | Nghệ sĩ |
|---|---|---|
| 1 | Saffron's Curse | Cradle of Filth |
| 2 | In Death - Is Death | Meshuggah |
| 3 | Hidden Faces | Neurosis |
| 4 | I Don't Wanna Dance | Eddy Grant |
| 5 | Buggley Eyes | NOFX |

Mỗi mốc có nút nghe riêng, dùng player tách khỏi bài đang chấm nên không làm
rối đồng hồ 20 giây.

**Giấu lời bài hát.** Hướng dẫn mục 3: valence chấm **chỉ bằng tai**. Vòng này
không chấm trục lời nữa nên không còn lý do gì hiện lời — và hiện lời thì
valence có nguy cơ trôi theo sắc thái ca từ, tức là đo nhầm trục. Chế độ
`valence_only` gỡ hẳn khối lời khỏi DOM; module cũng xoá trường lời trước khi
nhúng, nên file HTML **không mang theo lời** (99 KB so với 317 KB của phiếu v2).

### 44.2. Chế độ `valence_only` trong template

Thêm vào `label_tool_v2_template.html`, bật bằng `mode="valence_only"`:

- gỡ khối trục Energy, trục Lời, ô trích chorus và toàn bộ khối lời
- `statusOf` tính xong khi có điểm valence, không chờ hai trục kia
- bộ cột CSV rút còn 8: `item_id, link_nghe_30s, link_spotify, ten_bai,
  nghe_si, valence, nghe_duoc, ghi_chu`
- tên file tải về `nhan_<tên>_v3_valence.csv`, không đụng phiếu vòng 2
- **tắt phím tắt của hai trục đã gỡ** — `q/w/e/r/t` và `a/s/d/f/g` nếu để
  nguyên vẫn ghi ngầm vào `r.e`, `r.l` và bị nuốt mất
- khoá `localStorage` mang theo tên chế độ nên không đè trạng thái vòng 2

### 44.3. Kiểm trước khi gửi

Kiểm rò rỉ và tính đúng đắn trên file thật, **15/15 đạt**: không có mã `B###`
trong CSV lẫn HTML; mọi ô điểm trống; đúng bộ 8 cột; không còn cột lời; lời đã
rỗng trong HTML; đủ 192 bài; mã `V001`–`V192` liên tục; key 1:1 và phủ đúng tập
bài vòng 2; 0/192 trùng vị trí; 0 dòng lệch metadata; `MODE = valence_only`;
thang mốc đủ 5 mức và mốc nào cũng có link nghe.

Chạy thử trang bằng DOM giả trong Node (không có jsdom nên tự dựng): trang
**chạy hết `init()` không ném lỗi**, gỡ đúng 4 phần tử, xuất CSV đúng 8 cột,
tên file đúng, `statusOf` trả `done` khi chỉ có valence. Dựng lại phiếu v2 và
phiếu hiệu chuẩn từ template đã sửa rồi chạy cùng phép thử — **không hồi quy**:
vẫn đủ 11 cột, vẫn trả `part` khi mới có một trục.

Trong lúc kiểm, bắt được một lỗi có sẵn của `make_label_tool_v2.py`:
`out_path.relative_to(MOOD_ROOT)` ném `ValueError` làm hỏng cả lần chạy khi
`--v2-dir` nằm ngoài repo — cùng loại lỗi đã ghi cho `mood_space.py`. Đã sửa.

11 test mới (`tests/test_xuat_phieu_valence_v3.py`), tổng **322/322 xanh**.

### 44.4. Việc còn lại của vòng 3

- Gửi `gan_nhan_v3_valence_thy.html` cho Thy qua Drive/Zalo (file bị
  `.gitignore` chặn như mọi phiếu HTML khác). Dặn gõ `thy` vào ô "tên bạn" và
  **không mở** `VALENCE_V3_KEY_KHONG_MO_THY.csv`.
- Thy chấm xong → viết bước gộp vòng 3: thay cột valence của Thy, giữ nguyên
  Hân, tính lại κw / α / ICC và dựng lại `mood_gold_v2.csv`.
- **Phải báo cáo cả hai lần chấm.** Vòng 3 là lần chấm thứ hai trên cùng bài
  sau khi đã biết kết quả vòng 2 không đạt — đó là một can thiệp, không phải
  một phép đo độc lập. Báo cáo phải nói rõ đã chấm lại, lý do, và cả hai bộ số.

---

## 45. Demo web chuyển sang chạy bằng nhãn gold v2

Ngày 22/12. Trước đó demo (`demo/`, một commit duy nhất `14f0b9c` ngày 29/11) chưa
đụng tới kể từ khi dựng, trong khi nhãn gold v2 đã xong ngày 21/12.

### 45.1 Phát hiện: bảng tâm trạng của demo chạy bằng số của Spotify

`demo/export_catalogue.py` đọc `annotation/KEY_KHONG_MO_TRUOC_KHI_GAN.csv` rồi lấy
hai cột `valence`, `energy` ở đó. Hai cột ấy bắt nguồn từ `track_mood.parquet`, và
hợp đồng `docs/data_contracts.md` ghi rõ chúng là "**giá trị gốc**". Kiểm trực tiếp:

| Cột | Số bài đối chiếu | Lệch tuyệt đối lớn nhất với `Music_Info.csv` |
|---|---|---|
| `valence` | 50.683 | 0,000000000 |
| `energy` | 50.683 | 0,000000000 |

Tức là **đặc trưng gốc của Spotify, giống từng số**. Hệ quả: tọa độ từng bài trên
bảng 2 chiều, và số hạng độ gần — **40% điểm mood** — đều là số của Spotify. Phần
mô hình nhóm đóng góp chỉ là vector xác suất `p_*` và `mood_pred`.

Nặng hơn: trong danh mục 180 bài, ngay cả vector đó cũng không được giữ. Bản cũ chỉ
lưu nhóm thắng kèm `confidence` rồi dựng lại phần còn lại bằng `(1 − confidence)/4`
chia đều cho bốn nhóm kia. Vậy 60% còn lại của điểm mood cũng không phải xác suất thật.

### 45.2 Đã sửa

Danh mục nay dựng từ `annotation/mood_gold_v2.csv` ghép `annotation/mood_gold_blind.csv`
qua cột `ma_goc`, nối **180/180 bài, không hụt bài nào**:

- Tọa độ `v`, `e` = `v_gold`, `e_gold` — điểm 1–5 của hai người gán nhãn, đã gộp và
  phán quyết theo hướng dẫn mục 5, quy về [0, 1].
- Vector xác suất 5 nhóm tính bằng chính hỗn hợp Gaussian của
  `mood_space.group_probabilities` áp lên tọa độ người chấm. Vì `demo/` không nạp
  được `mood-model/src` (hai repo cùng có gói tên `src`), hàm được viết lại bằng thư
  viện chuẩn; **khớp bản gốc tới 1,3e-15** trên 2.000 điểm ngẫu nhiên.
- Trường `mood` suy từ chính tọa độ gold, không còn là `mood_pred` của máy.
- Bỏ hẳn `mood_pred`, `mood_confidence`, `tags`.

Công thức xếp hạng không đổi và vẫn khớp code thật: `0,6·p_target + 0,4·prox`,
σ = 0,15 (`configs/mood_config.yaml` dòng 167–168), rồi
`α·norm(taste) + (1−α)·norm(mood)` (`evaluate_catalogue.py` dòng 254).

### 45.3 Đổi nguồn làm nhóm xô lệch hẳn — và đó là số phải báo cáo

Mẫu 180 bài được phân tầng theo **nhãn máy**, đều 36 bài mỗi nhóm. Chấm lại nhóm
bằng tọa độ người nghe thì phân bố vỡ:

| Nhóm | Theo nhãn máy | Theo tọa độ gold |
|---|---|---|
| vui | 36 | 56 |
| buon | 36 | **9** |
| thu_gian | 36 | **65** |
| nang_dong | 36 | 24 |
| cang_thang | 36 | 26 |

**109/180 bài (60,6%) đổi nhóm.** Nguyên nhân đọc được từ độ phân tán:

| Nguồn tọa độ | valence TB ± SD | energy TB ± SD | Số bài trong bán kính 0,15 quanh tâm |
|---|---|---|---|
| Nhãn máy (Spotify) | 0,458 ± 0,265 | 0,688 ± 0,240 | 25 |
| Gold v2 (người chấm) | 0,485 ± 0,160 | 0,565 ± 0,231 | **46** |

Người chấm nén về giữa thang — đúng cái bệnh mục 43.8 đã ghi cho trục valence. Nhiều
bài rơi quanh tâm không gian, mà `thu_gian` (tâm 0,402 / 0,478) là nhóm gần giữa
nhất, nên nó hút 65 bài còn `buon` chỉ còn 9.

Nghĩa là: **playlist "Buồn" trên demo chỉ có 9 bài.** Đây không phải lỗi code mà là
hệ quả trực tiếp của độ nén trong nhãn người — chính thứ vòng 3 đang chữa. Khi trình
bày phải nói rõ, đừng để người xem tưởng demo hỏng.

> ⚠️ **Số đã cũ — đừng mang lên slide.** Toàn bộ mục 45.3 đo trên gold **vòng 2**.
> Sau phán quyết vòng 3 (mục 51.5): `buon` **9 → 16 bài**, `thu_gian` **65 → 58**,
> `nang_dong` **24 → 12**, SD valence **0,160 → 0,218**, số bài trong bán kính 0,15
> quanh tâm **46 → 36**. Nhóm nhỏ nhất **không còn là "Buồn" mà là "Năng động" (12)**.
> Kết luận định tính thì giữ nguyên — người chấm vẫn nén về giữa thang, chỉ là nhẹ
> hơn sau thang mốc. Khi trình bày dùng số ở mục 51.5.

### 45.4 Rò rỉ: đã bịt phần nhãn máy, nhưng nay file chứa đáp án gold

`demo/catalogue.js` **nằm trong Git**. Đo đối chiếu với phiếu vòng 3 vừa xuất:
**180 trong 192 bài của phiếu có mặt trong file đó**; chỉ 12 bài neo là không có.
Cả 5 bài mốc của thang hiệu chuẩn đều **không** có mặt (kiểm cả 5, đều 0 kết quả),
nên thang mốc vòng 3 an toàn.

Bản cũ rò `mood_pred`, `mood_confidence` và `tags` — đã bỏ. Nhưng sau khi đổi nguồn,
file lại chứa **chính điểm gold của 180 bài Thy đang chấm lại**, nên đã thêm vào
`.gitignore`; file đang được theo dõi nên còn cần `git rm --cached demo/catalogue.js`.
Khóa sổ vòng 3 thì bỏ dòng ignore và commit lại.

Rò qua API phục vụ thì vẫn còn theo thiết kế: `/api/recommend` trả `mood` từng bài,
`/api/collection?mood=` liệt kê trọn nhóm, giao diện in nhãn nhóm cạnh mỗi bài. Nay
`mood` là nhóm suy từ gold chứ không phải nhãn máy, nhưng với người đang gán nhãn thì
vẫn là đáp án. **Đừng gửi demo cho ai đang gán nhãn.**

### 45.5 Đã kiểm

- 21 test mới (`tests/test_demo_catalogue.py` 13, `tests/test_demo_recommender.py` 8),
  **21/21 qua**. Có test chốt: không lọt `confidence`/`tags`/`mood_pred`; tọa độ khớp
  từng ô với `v_gold`/`e_gold`; `mood` luôn là argmax của `p`; nghịch đảo 2×2 viết tay
  khớp `np.linalg.inv`; đứng đúng tâm một nhóm thì nhóm đó thắng (chốt thứ tự nhóm).
- Chạy thật máy chủ: đăng ký → phiên → `/api/recommend` → `/api/discover` đều 200.
  Ở (v, e) = (0,8 / 0,8) danh sách đầu là Miles Kane, Ska-P, Bruce Springsteen
  "Rosalita", En Vogue "Free Your Mind" — hợp với góc vui + mạnh.
- `python -m demo.backend.seed_users --users 3` chạy được: 3 tài khoản, 205 lượt nghe.
- Đường cá nhân hóa còn nguyên: có lịch sử thì `personalized = True` và kéo α đổi thứ
  tự; không có lịch sử thì α bị bỏ qua, α = 0 và α = 1 cho cùng danh sách.
- `node --check` qua trên cả 4 file JS đã sửa.
- Cờ `--mood-profiles` giữ lại làm chế độ đối chiếu người/máy; giao diện in rõ đang
  chạy nguồn nào.

### 45.6 Còn thiếu

- Chưa có hành trình cảm xúc T7 trong demo (`mood_journey` đã có trong hợp đồng API).
  `PIPELINE_TONG.md` dòng 261–263 gọi đây là "thứ dễ gây ấn tượng nhất mà nhóm đang có".
- `PIPELINE_TONG.md` vẫn ghi S14 giao diện demo `[ ]` **CHƯA CÓ** (dòng 62 và 88); tài
  liệu đề ngày 22/11, demo về sau một tuần.
- Nhánh gu của demo vẫn là ALS trên lịch sử **mô phỏng** (`make_synthetic`, 240 user).
  README cũ trỏ `--als-model reports/results/taste_repro/als_model.npz`; **thư mục đó
  không tồn tại**, đã sửa lại README.
- Công thức mood vẫn tồn tại ba bản: `api.py`, `demo/backend/model.py`, `demo/ranking.js`.
  Nay chốt bằng test nên lệch sẽ bị bắt, nhưng chưa gộp về một chỗ.
- `tests/` ở gốc repo (của nhánh gu) **hỏng sẵn từ trước**: `test_core.py` không import
  được `src.hybrid` và `src.run`, `test_split_evaluate.py` có 1 test đỏ. Không liên quan
  thay đổi này.

---

## 46. Hành trình cảm xúc T7 trên demo

Ngày 22/12. `PIPELINE_TONG.md` dòng 261–263 gọi T7 là "thứ dễ gây ấn tượng nhất mà
nhóm đang có" nhưng demo chưa có. Nay có ở cả hai bản.

### 46.1 Thuật toán giữ nguyên bản gốc

Cùng `src/mood/journey.py`: nội suy tuyến tính từ tâm nhóm A tới tâm nhóm B **gồm cả
hai đầu mút**, mỗi điểm lấy bài có `mood_score` cao nhất **chưa dùng**.

Hai điểm bám sát bản gốc:

- **Không chuẩn hóa điểm mood.** `recommend` chuẩn hóa vì còn trộn với điểm gu;
  `journey` thì không, đúng như `build_playlist` dùng thẳng `api.mood_scores`.
- **Không trộn điểm gu.** Bước T7 trong module cũng chỉ xếp theo tâm trạng.

Nhân tiện gộp phần tính điểm trong demo về một chỗ: `slider_weights` và `mood_scores`
nay là hàm riêng, `recommend` và `journey` cùng gọi. Đã kiểm việc gộp **không đổi kết
quả** `recommend` trên 3 trường hợp (hai góc khác nhau và một tài khoản có lịch sử).

Endpoint mới `GET /api/journey?from=&to=&steps=`, số bước 2–12. Kiểm đầu vào: nhóm
sai → 400, `steps` = 1 / 99 / `abc` → 400, chưa đăng nhập → 401.

### 46.2 Tọa độ gold trùng nhau rất nhiều — phát hiện ngoài dự tính

Gold là trung bình hai điểm 1–5 rồi quy về [0, 1], nên mọi giá trị đều là **bội của
0,125**: valence và energy mỗi trục chỉ nhận 9 giá trị. Hệ quả đo được:

| Số liệu | Giá trị |
|---|---|
| Số bài | 180 |
| Số tọa độ (valence, energy) khác nhau | **44** |
| Số bài trùng tọa độ với ít nhất một bài khác | **163 / 180** |
| Ô đông nhất | 19 bài tại (0,500 / 0,625) |

Bài trùng tọa độ thì trùng luôn cả vector xác suất lẫn độ gần, tức **trùng điểm mood
tuyệt đối**. Lúc dựng hành trình, "bài điểm cao nhất" ở mỗi bước thường là một thế hòa
tới 19 bài, và bài được chọn phụ thuộc hoàn toàn vào cách phá hòa.

Điều này không chỉ ảnh hưởng demo: **mọi thứ hạng dựng trên tọa độ gold đều gặp**.
Bước gộp vòng 3 và phần so gold với 4 hệ nhãn máy phải tính tới — xếp hạng theo gold
không phải một thứ tự xác định nếu chưa chốt cách phá hòa.

### 46.3 Hai bản cài từng cho hai playlist khác nhau

Bản tĩnh và bản máy chủ ban đầu ra **hai danh sách khác hẳn** trên cùng cung buồn → vui,
dù điểm khớp tới 4 chữ số. Truy ra hai nguyên nhân, cả hai đã sửa:

1. **Phá hòa khác nhau.** Bản máy chủ dùng `np.argsort(..., kind="stable")` trên danh
   sách `track_id` đã sắp, tức hòa thì lấy id nhỏ hơn. Bản tĩnh duyệt theo thứ tự
   danh mục và giữ bài gặp trước. Nay cả hai phá hòa theo `track_id` tăng dần.
2. **Tâm nhóm khác nhau.** `ranking.js` gõ cứng hằng số làm tròn trong RESULTS T4,
   lệch tâm thật tới 1,7e-4 ở hiệp phương sai → trọng số lệch 4,0e-4. Nay
   `export_catalogue.py` nhúng tâm nhóm đã học vào `musicCatalogueMeta.tam_nhom` và
   bản tĩnh dùng số đó; hằng số cũ chỉ còn là đường lui.

Sau khi sửa, hai bản chọn **đúng cùng 8 bài, cùng thứ tự**, điểm khớp trong 2e-4.
`tests/test_demo_hai_ban_khop.py` chạy thật `node` để chốt — đây là test bảo vệ chỗ
dễ trôi nhất, vì cùng một công thức đang nằm ở ba nơi.

### 46.4 Kết quả chạy thật

Cung buồn → vui, 8 bước (bản máy chủ; bản tĩnh ra y hệt):

| Bước | Mục tiêu (v, e) | Bài | Nhóm | mood_score |
|---|---|---|---|---|
| 1 | 0,310 / 0,589 | The Pimp and the Priest — The Dear Hunter | buon | 0,4942 |
| 2 | 0,359 / 0,597 | Flying Officer — Skalpel | buon | 0,5191 |
| 3 | 0,408 / 0,605 | Actionist Respoke — Mouse on Mars | buon | 0,5131 |
| 4 | 0,457 / 0,612 | Should've Said No — Taylor Swift | vui | 0,5130 |
| 5 | 0,506 / 0,620 | Party Weirdo — Moloko | vui | 0,5330 |
| 6 | 0,555 / 0,627 | Love Bites — Def Leppard | vui | 0,5123 |
| 7 | 0,604 / 0,635 | Sexual Eruption — Snoop Dogg | vui | 0,5574 |
| 8 | 0,653 / 0,643 | With David Bowie — Veruca Salt | vui | 0,5606 |

Nhóm chuyển từ `buon` sang `vui` ở bước 4, đúng giữa cung. Không bài nào lặp.

### 46.5 Không mở thêm đường rò

Thứ trả về **cố tình không có tọa độ từng bài**. `target_v`/`target_e` là điểm mục
tiêu, suy được từ tâm nhóm mà `/api/session` vốn đã công khai; còn tọa độ bài là
`v_gold`/`e_gold`, tức đáp án vòng gán nhãn. Hình vẽ cũng chỉ vẽ đoạn thẳng mục tiêu,
không vẽ bài. Có test chốt tập trường trả về đúng 10 khóa và không chứa `v` hay `e`.

### 46.6 Đã kiểm

- **34 test demo, 34/34 qua** (13 danh mục + 17 bộ gợi ý + 4 đối chiếu hai bản);
  mood-model vẫn **322/322**. Tổng 356.
- Bản tĩnh chạy thật trong DOM giả dựng tay (máy không có jsdom): bấm *Tạo hành trình*
  → 8 hàng đánh số 1–8, hình vẽ 10 phần tử; kéo còn 4 bài → 4 hàng; bấm lại → về gợi ý,
  hình ẩn, hết số thứ tự.
- Đối chiếu id trong DOM: cả 73 id mà hai file JS gọi đều có trong HTML tương ứng.
- `node --check` qua trên 4 file JS.
- Một test bị chính nó bắt lỗi: `target_v` làm tròn 4 chữ số nên hai bước liền nhau
  lệch tới 1e-4; so bằng đúng là sai, đã đổi sang so trong sai số làm tròn.

---

## 47. Chấm bốn hệ nhãn máy bằng nhãn người — lần đầu có trọng tài

Ngày 22/12. Module `compare_label_systems.py` mở đầu bằng đúng giới hạn của nó: *"Lệch
nhau chỉ khoanh được vùng có vấn đề, **không nói được hệ nào sai**. Muốn biết hệ nào sai
thì phải có nhãn người."* Nhãn gold v2 xong ngày 21/12 nên giới hạn đó đã gỡ được.

Module mới: `src/mood/compare_gold_systems.py` · `python -m src.mood.compare_gold_systems`
· ra `data/processed/gold_vs_systems.csv`.

### 47.1 Vì sao phải có nhãn người mới so được

T2 chỉ tồn tại ở bài **có** tag cảm xúc, T4-mô-hình chỉ tồn tại ở bài **không** có tag.
Đo trên 180 bài: **0 bài có cả hai**. Hai hệ loại trừ nhau theo thiết kế nên trước nay
không có tập bài chung để so. Gold phủ **180/180** nên nó là thước đo chung đầu tiên.

| Hệ | Đầu vào | Phủ trên tập gold |
|---|---|---|
| T2 bảng tag | tag | 60 / 180 |
| T4 mô hình thật đoán | âm thanh | 120 / 180 |
| L1 LLM tên bài | tên | 179 / 180 |
| L1 LLM tên + tag | tên + tag | 173 / 180 |

### 47.2 Cách chấm: giữ gold ở dạng liên tục

Cố ý **không** quy gold về nhóm rồi so nhãn-với-nhãn. Argmax trên tọa độ gold làm lệch
hẳn phân bố (65/180 bài dồn vào `thu_gian`, `buon` còn 9, 60,6% bài đổi nhóm — mục 45.3).
Thay vào đó: hệ dự đoán nhóm m thì quy m về **tâm** của nó, rồi hỏi tâm ấy đoán tọa độ
người chấm tốt tới đâu.

### 47.3 Trục energy — trục đạt, nên đây là số dùng được

| Hệ | n | Spearman | MAE | Lệch TB có dấu |
|---|---|---|---|---|
| T2 bảng tag | 60 | **+0,639** | 0,192 | +0,114 |
| T4 mô hình thật đoán | 120 | +0,537 | 0,169 | +0,111 |
| L1 LLM tên bài | 179 | +0,475 | 0,185 | +0,111 |
| L1 LLM tên + tag | 173 | +0,465 | 0,176 | +0,084 |

Tất cả p < 1e-4.

**Đây là lần đầu T4 được chấm bằng tai người: ρ = +0,537 trên đúng 120 bài mà mô hình
thật sự phải đoán.** Trước nay T4 chỉ được chấm bằng chính hệ nhãn sinh từ tag.

⚠️ **Không được đọc bảng này như một cuộc đua.** T2 và T4 nằm trên hai tập bài **rời
nhau hoàn toàn**: T2 được chấm ở 60 bài *có* tag cảm xúc, T4 ở 120 bài *không* có tag.
Đó là hai bài toán khác nhau, không phải hai lời giải cho cùng một bài toán. Câu đúng
phải nói: *bảng tag bám tai người tốt ở chỗ nó có tag; mô hình âm thanh bám được ρ 0,537
ở chỗ không còn tag để bám.*

### 47.4 Trục valence — chỉ báo, không phải kết luận

Vòng 2 trục valence κw 0,348, **không đạt**, và Thy đang chấm lại (mục 44). Mọi số dưới
đây phải đi kèm câu đó.

> ⚠️ **Hai lần sửa về sau, đọc kèm:** (1) mục 51.4 chạy lại bằng gold vòng 3 — thứ tự giữ
> nguyên nhưng khoảng cách LLM với mô hình âm thanh thu 0,261 → 0,140; (2) mục 52.5
> bootstrap thẳng hiệu số ρ — **CI 95% còn chứa 0**, nên không được phát biểu là LLM
> "vượt" mô hình âm thanh, chỉ được nói ước lượng điểm nghiêng về phía đó.

| Hệ | n | Spearman | MAE |
|---|---|---|---|
| L1 LLM tên bài | 179 | +0,564 | 0,119 |
| L1 LLM tên + tag | 173 | +0,540 | 0,119 |
| T2 bảng tag | 60 | +0,412 | 0,120 |
| T4 mô hình thật đoán | 120 | +0,303 | 0,151 |

Đáng chú ý và hơi khó chịu: **một hệ chỉ đọc tên bài và tên nghệ sĩ lại bám valence của
người nghe tốt hơn mô hình âm thanh** (+0,564 so với +0,303). Chưa kết luận được vì
thước đo chính đang hỏng — nhưng nếu vòng 3 cho valence đạt mà thứ hạng này giữ nguyên
thì đó là một phát hiện phải báo cáo, không được giấu.

### 47.5 Năm nhóm là thứ có thật trên tai người

Phép đo thô hơn nhưng trả lời câu quan trọng hơn: **định nghĩa năm nhóm có thật không.**
Lấy trung bình tọa độ gold của các bài mà mỗi hệ xếp vào từng nhóm, rồi so thứ tự với
thứ tự tâm nhóm.

| Hệ | Thứ tự energy | Thứ tự valence |
|---|---|---|
| T2 bảng tag | **+1,000** | +0,975 |
| T4 mô hình thật đoán | **+1,000** | +1,000 |
| L1 LLM tên bài | **+1,000** | +1,000 |
| L1 LLM tên + tag | **+1,000** | +1,000 |

**Cả bốn hệ xếp đúng hoàn toàn thứ tự năm nhóm trên thang người chấm** (7/8 ô bằng +1,
ô còn lại +0,975). Ví dụ với T2 trên trục energy: `thu_gian` 0,333 < `buon` 0,479 <
`vui` 0,521 < `nang_dong` 0,615 < `cang_thang` 0,865 — đúng chiều tâm nhóm.

Bốn hệ này dùng ba nguồn thông tin rời nhau (tag, âm thanh, tên bài) và đều hội tụ về
cùng một thứ tự trên tai người. Đây là bằng chứng mạnh nhất cho tới giờ rằng **năm nhóm
không phải do nhóm tự đặt ra rồi tự xác nhận**. Kruskal-Wallis cũng bác giả thuyết các
nhóm cùng phân phối ở cả 8 ô (energy p < 1e-4; valence yếu hơn: T2 p = 0,022, T4 p = 0,006).

### 47.6 Cả bốn hệ đều đọc energy cao hơn người khoảng +0,1

Cột lệch TB ở mục 47.3 cùng dấu dương và cùng độ lớn: +0,114 / +0,111 / +0,111 / +0,084.
Bốn hệ độc lập về nguồn tin mà lệch giống nhau thì không phải lỗi của hệ nào.

Giải thích hợp lý nhất: tâm nhóm được học trên **energy của Spotify**, còn gold là tai
người, và hai thang không cùng gốc — thang Spotify nằm cao hơn khoảng 0,1. Khớp với số
đo ở mục 45.3 (energy máy TB 0,688 so với gold 0,565).

**Chưa được áp hiệu chỉnh này lên toàn catalogue.** 180 bài phân tầng theo nhãn máy
(đều 36 bài/nhóm), không đại diện 22.557 bài, nên con số lệch đang bị chính thiết kế mẫu
làm lệch. Phải ước lượng lại có trọng số theo phân bố nhóm thật trước khi dùng.

### 47.7 Báo kèm: khớp nhãn theo argmax

Chỉ để tham khảo, vì argmax làm lệch phân bố (mục 45.3): T2 35,0% · T4 41,7% ·
L1 tên 43,0% · L1 tên + tag 46,8%. Con số thấp ở đây **không** mâu thuẫn với thứ tự nhóm
đúng hoàn toàn ở 47.5: xếp đúng chiều và trúng đúng ô là hai việc khác nhau.

### 47.8 Hạn chế

- Trục valence chưa dùng được; chờ vòng 3.
- T2 và T4 không so trực tiếp với nhau được (0 bài chung).
- 180 bài phân tầng theo nhãn máy → không đại diện catalogue.
- Tọa độ gold chỉ nhận 9 giá trị mỗi trục nên có rất nhiều hạng đồng điểm (mục 46.2);
  Spearman từng bài vì thế bị kéo xuống đôi chút so với dữ liệu liên tục thật sự.
- n của T2 chỉ 60; khoảng tin cậy chưa tính. Bootstrap là việc kế tiếp.

### 47.9 Đã kiểm

14 test mới (`tests/test_compare_gold_systems.py`), **336/336 test mood-model qua**.
Có test chốt: dưới 10 bài thì trả `NaN` thay vì tương quan vô nghĩa; hệ hoàn hảo cho
ρ = 1 và MAE = 0; **đảo ngược thứ tự nhóm phải cho ρ = −1** (nếu không phép đo không
phát hiện được sai chiều); chỉ tính trên bài hệ đó thật sự dám gán nhãn; nhãn lạ ngoài
5 nhóm bị bỏ chứ không làm hỏng bảng.

---

## 48. Vòng 3 — trục valence chấm lại: thang mốc đã gỡ được chỗ nghẽn

Thy trả phiếu `annotation/v2/valence_v3_thy.csv` (192/192 ô đã chấm). Bước gộp:
`python -m src.mood.gop_valence_v3`. Hân **không** chấm lại, nên gold valence mới =
Thy vòng 3 × Hân vòng 2 trên đúng 180 bài chính cũ.

### 48.1 Phân bố điểm — chỗ hỏng của vòng 2 đã hết

| Phiếu | mức 1 | 2 | 3 | 4 | 5 | tỷ lệ mức 3 | SD | entropy |
|---|---|---|---|---|---|---|---|---|
| Thy vòng 2 | 9 | 25 | **150** | 7 | 1 | **78,1%** | 0,588 | 1,082 |
| **Thy vòng 3** | 14 | 46 | 68 | 58 | 6 | **35,4%** | **0,981** | **1,978** |
| Hân vòng 2 | 10 | 45 | 84 | 40 | 13 | 43,8% | 0,963 | 1,969 |

Entropy tối đa trên 5 mức là log₂5 = 2,322. Vòng 2 Thy ở 1,082 — chưa tới một nửa.
Vòng 3 là 1,978, **cao hơn cả Hân** (1,969). Nói cách khác phiếu mới không chỉ đỡ dồn
hơn, nó đã dàn trải ngang người chấm vốn không có vấn đề gì.

### 48.2 Bài neo — thang mốc kéo Thy về gần chuẩn chung

12 bài neo có điểm chốt sẵn từ buổi hiệu chuẩn, nằm ngoài 180 bài đánh giá.

| Phiếu | trong ±1 | khớp | MAE | lệch TB | κw |
|---|---|---|---|---|---|
| Thy vòng 2 | 91,7% | 33,3% | 0,750 | −0,417 | 0,653 |
| **Thy vòng 3** | 91,7% | **41,7%** | **0,667** | **−0,333** | **0,706** |
| Hân vòng 2 | 100% | 25,0% | 0,750 | −0,583 | 0,791 |

Cải thiện có nhưng nhỏ, và 12 điểm thì không kết luận được gì chắc. Trôi theo vị trí
dòng vẫn không đáng kể: dốc −0,171 điểm/100 bài (p = 0,788), vòng 2 là +0,194 (p = 0,699).
Cả hai vòng đều không có dấu hiệu mỏi tay.

### 48.3 Đồng thuận hai người — κw 0,348 → 0,509

Trên 180 bài chính:

| Cặp | n | trong ±1 | khớp | MAE | lệch TB | κw | Spearman |
|---|---|---|---|---|---|---|---|
| Thy_v2 × Hân_v2 | 180 | 91,7% | 47,2% | 0,617 | −0,206 | 0,348 | +0,373 |
| **Thy_v3 × Hân_v2** | 180 | 90,6% | 43,9% | 0,667 | **−0,044** | **0,509** | **+0,499** |
| Thy_v2 × Thy_v3 | 180 | 96,1% | 45,6% | 0,583 | −0,161 | 0,490 | +0,542 |

**Phải đọc kỹ chỗ này, vì ba cột đi ngược chiều nhau.** Tỷ lệ trong ±1 *giảm* (91,7% →
90,6%), khớp hoàn toàn *giảm* (47,2% → 43,9%), MAE *tăng* (0,617 → 0,667) — trong khi
κw và Spearman tăng mạnh. Không mâu thuẫn: khi một người chấm 78% bài ở mức 3 thì họ
tự động nằm trong ±1 của gần như mọi điểm 2–4 của người kia. Ba cột đầu **thưởng cho
việc không chấm gì cả**. κw thì không, vì nó trừ đi phần trùng do ngẫu nhiên dựa trên
chính phân bố biên của mỗi người. Đây là lý do mục 41.2 đã ghi "phải báo κw kèm phân bố".

Bộ chỉ số đầy đủ, đặt cạnh trục energy vốn đã đạt:

| Bộ | n | κw | α | **α sau chuẩn z** | ICC(2,1) | ICC(2,k) |
|---|---|---|---|---|---|---|
| valence Thy_v2 × Hân_v2 | 180 | 0,348 | 0,339 | **0,410** | 0,350 | 0,518 |
| **valence Thy_v3 × Hân_v2** | 180 | **0,509** | **0,511** | **0,512** | 0,511 | 0,676 |
| energy Thy_v2 × Hân_v2 | 180 | 0,618 | 0,595 | **0,701** | 0,619 | 0,765 |

Dòng **α sau chuẩn z** là kết quả đáng chú ý nhất của cả vòng 3. Chuẩn hoá z theo từng
người xoá đi khác biệt về *thang* và chỉ chừa lại bất đồng về *từng bài*:

- Vòng 2: α 0,339 → 0,410 sau chuẩn z. Chênh **+0,071** — một phần đáng kể bất đồng
  chỉ là chuyện hai người dùng hai thang khác nhau.
- Vòng 3: α 0,511 → 0,512. Chênh **+0,001**. Khoảng cách biến mất.

Thang mốc đã làm đúng việc nó sinh ra để làm: gỡ phần lệch do thang. Phần 0,489 còn
thiếu để đạt α = 1 bây giờ là bất đồng thật trên từng bài, và **thang mốc không chữa
được phần đó**. Đáng lưu ý là trục energy vẫn còn chênh +0,106 ở chỗ này — tức energy
đạt κw cao hơn nhưng *vẫn* còn lệch thang chưa gỡ, điều vòng 3 của valence đã làm xong.

### 48.4 Gold valence mới

| Cách chốt | Vòng 2 | Vòng 3 |
|---|---|---|
| khớp hoàn toàn | 85 | 79 |
| trong ±1, gold = trung bình | 80 | 84 |
| **lệch ≥ 2 → phải phán quyết** | **15** | **17** |

Khối lượng phán quyết gần như không đổi (15 → 17 ô: 15 ô lệch 2 bậc, 2 ô lệch 3 bậc).
Đổi lại là κw cao hơn 0,16. 163/180 bài đã có gold valence; 17 ô còn lại chờ Như phán quyết.

Tọa độ gold dàn trải hơn hẳn:

| | Vòng 2 | Vòng 3 (163 bài) |
|---|---|---|
| SD của `v_gold` | 0,160 | **0,212** |
| số bài ở `v_gold` = 0,5 | 75 | **36** |
| ô (v, e) đông nhất | 19 bài | **12 bài** |

Trên 163 bài chốt được cả hai vòng: MAE 0,298, lệch trung bình +0,083, **87 bài đổi
điểm**. Phân nhóm theo argmax tọa độ gold đổi **25/163 bài**; `nang_dong` tụt từ 24
xuống 8 bài còn `buon` tăng từ 9 lên 15 — đúng hướng mong đợi khi trục valence giãn ra,
vì `nang_dong` và `vui` chỉ khác nhau ở valence.

### 48.5 Chấm lại bốn hệ nhãn máy bằng gold mới

Chạy `compare_gold_systems --gold data/processed/mood_gold_v3_tam.csv`. Để so công bằng,
gold vòng 2 cũng chạy lại **trên đúng 163 bài đó** (`mood_gold_v2_163.csv`) — con số ở
mục 47 tính trên 180 bài nên không đặt cạnh đây được.

Spearman từng bài, trục valence, cùng 163 bài:

| Hệ | đầu vào | n | gold vòng 2 | **gold vòng 3** | Δ |
|---|---|---|---|---|---|
| L1 LLM tên + tag | tên + tag | 156 | +0,561 | **+0,549** | −0,012 |
| L1 LLM tên bài | tên | 162 | +0,537 | **+0,481** | −0,056 |
| T4 mô hình âm thanh | âm thanh | 112 | +0,297 | **+0,371** | **+0,074** |
| T2 bảng tag | tag | 51 | +0,336 | **+0,355** | +0,019 |

**Thứ tự không đổi: LLM đọc tên vẫn đứng trên mô hình âm thanh.** Nhưng khoảng cách
giữa hệ tốt nhất và mô hình âm thanh thu từ 0,264 xuống **0,178** — và mô hình âm thanh
là hệ duy nhất *tốt lên* khi đổi gold. Cách đọc hợp lý: gold vòng 2 co về giữa, mà hệ
nào cũng đoán quanh giữa thì hệ đoán co nhất được lợi. Gold giãn ra thì lợi thế đó mất
bớt. Kết luận ở 47.4 vì vậy **vẫn đứng, nhưng yếu đi**, và phải báo kèm con số này.

MAE tăng ở cả bốn hệ (ví dụ L1 tên + tag: 0,118 → 0,143). Đừng đọc đó là "tệ đi":
thang gold giãn ra 33% thì sai số tuyệt đối tăng theo. **MAE không so được giữa hai
gold khác độ phân tán; Spearman thì có.**

Thứ tự 5 nhóm (`spearman_nhóm`) vẫn vững: trục energy +1,000 cả bốn hệ; trục valence
L1 tên +1,000, ba hệ còn lại +0,900. T2 trên trục valence lên +0,900 từ +0,821.
Kruskal-Wallis trục valence nay có ý nghĩa ở **cả bốn** hệ, kể cả T2 (p = 0,037, n = 51)
— vòng 2 trên tập này T2 không đạt.

Trục energy không đổi vì vòng 3 không chạm vào nó (mục 48.6).

### 48.6 Hai lỗi bắt được khi viết bước này

1. **`isinstance(gold, (int, float))` loại nhầm mọi điểm.** `np.int64` **không** là
   `int` của Python, mà `score_neo_v2.doc_phieu` trả về đúng kiểu đó. Hệ quả: toàn bộ
   163 ô đã chốt bị ghi `NaN`. Lỗi lộ ra vì bảng so gold cũ báo "0 bài chốt được cả hai
   vòng" — nếu không có dòng so đó thì file gold rỗng vẫn trôi qua.
2. **`statistics.mean` cắt cụt số nguyên numpy.** `statistics.mean([np.int64(3),
   np.int64(4)])` trả `np.int64(3)`, không phải 3,5 — hàm này ép kết quả về lại kiểu
   đầu vào. Hệ quả: cả 84 ô "trong ±1, gold = trung bình" bị làm tròn xuống, lặng lẽ.
   Dấu hiệu lộ ra: `v_gold` chỉ nhận giá trị bội của 0,25, bốn mức nửa bậc (0,125 /
   0,375 / 0,625 / 0,875) đều bằng 0 — trong khi vòng 2 có đủ 9 mức. Đã ép `float()`
   trước khi vào `xep_loai`, kèm test khoá tính chất.

   Bước gộp vòng 2 (`gop_nhan_gold_v2.py`) **không** dính lỗi này: nó đọc ô qua
   `xuat_phan_quyet_v2.doc_o`, hàm đó có `float(v)`. Chỉ bước mới dính, vì nó dùng
   `doc_phieu` (đọc bằng `pd.to_numeric` → `int64`).

Sửa kèm: `compare_gold_systems.main` ném `ValueError` khi `--out` là đường dẫn tương
đối (`Path.relative_to`), làm hỏng cả lần chạy sau khi đã in xong kết quả.

### 48.7 Hạn chế

- κw 0,509 nằm ở mức "vừa" (0,41–0,60), **chưa tới mức "tốt"** mà trục energy đạt
  (0,618). Valence dùng được rồi, nhưng vẫn là trục yếu hơn và phải báo như vậy.
- 17 ô lệch ≥ 2 bậc chưa phán quyết → mọi số ở 48.5 tính trên 163 bài, không phải 180.
- Hân không chấm lại, nên một nửa của mỗi cặp điểm vẫn là phiếu vòng 2. Không tách được
  phần cải thiện nào do thang mốc, phần nào do Thy đã quen việc sau một vòng.
- Thy giữ `nhan_thy_v2.csv` trong repo, file đó có cả tên bài lẫn điểm cũ của chính cô
  ấy. Mã `V###` chỉ chặn tra cứu nhầm, không chặn tra cứu cố ý (mục 45.6).

### 48.8 Đã kiểm

18 test mới (`tests/test_gop_valence_v3.py`), **354/354 test mood-model qua** ở bước này.
Test khoá: `nghe_duoc = 0` phải xoá điểm kể cả khi ô điểm còn số; gỡ mù phải đưa điểm
đi theo bài chứ không theo chỗ ngồi; entropy đạt log₂5 khi 5 mức đều nhau và 0 khi dồn
một mức; Spearman trả `NaN` khi một bên là hằng số; và **ô (3, 4) kiểu `int64` phải ra
gold 3,5** — test chặn trực tiếp lỗi thứ hai ở 48.6.

---

## 49. Bảng cảm xúc từ lời bài hát: 91,5% số dòng không đọc lời

TV2 nộp `lyrics_sentiment_presentation.csv` (27.756 dòng). Đã chuyển vào
`data/external/` (nằm trong `.gitignore`, đúng TASKS VI-b) và soi bằng
`python -m src.mood.danh_gia_nhan_loi`.

### 49.1 Cột `track_id` không phải track_id

Giá trị thật là chuỗi `"<tên bài>\t<nghệ sĩ>"`, ví dụ `"#1\tAnimal Collective"` — không
nối được với `Music_Info.csv` theo `docs/data_contracts.md`. Nối lại theo cặp (tên bài,
nghệ sĩ) chuẩn hoá chữ thường: **27.756/27.756 dòng tìm được `track_id` thật**, không
dòng nào trượt, không khoá nào trùng. Bản đã nối ghi ra `data/processed/nhan_loi_da_noi.csv`.

Độ phủ: 27.756/50.683 bài của catalogue (54,8%).

### 49.2 Ba loại dòng, chỉ một loại là kết quả đọc lời

Dòng nào có `mood_scores` dạng một-nóng (bốn giá trị 0,05 + một giá trị 0,55, tổng
**0,75** chứ không phải 1,0), `confidence` đúng 0,30, `language = unknown` và `themes`
rỗng thì không phải kết quả đọc lời.

| Loại | n | tỷ lệ | confidence TB | có `themes` | có `language` |
|---|---|---|---|---|---|
| dự phòng → `thu_gian` | 22.499 | **81,1%** | 0,300 | 0 | 0 |
| dự phòng → nhóm khác | 2.887 | 10,4% | 0,300 | 0 | 0 |
| **đọc lời thật** | **2.370** | **8,5%** | 0,821 | 2.370 | 2.370 |

Ba dấu hiệu trùng khít nhau tuyệt đối: 25.386 dòng một-nóng **chính xác** là 25.386
dòng `language = unknown`, **chính xác** là 25.386 dòng `themes` rỗng, **chính xác** là
25.386 dòng `confidence = 0,30`. Không có dòng nào nằm lưng chừng. Đây là một nhánh
dự phòng trong code, không phải LLM trả lời kém.

Thêm: `top_mood` lệch khỏi argmax của chính `mood_scores` ở **35 dòng**, và có 1 dòng
`top_mood = "love"` — một nhãn không nằm trong 5 nhóm (bài *Breathe In* — Frou Frou,
mà argmax điểm của chính nó là `happy`).

### 49.3 Nhánh dự phòng chấm theo TÊN BÀI

Nếu nhánh dự phòng đọc lời thì tỷ lệ tên bài chứa từ khoá của nhóm phải xấp xỉ nhóm nền.
Đo thực tế:

| Nhóm | n | tên chứa từ khoá | nhóm nền `thu_gian` | gấp |
|---|---|---|---|---|
| `cang_thang` | 749 | 46,2% | 0,8% | **59×** |
| `buon` | 893 | 23,5% | 1,4% | **17×** |
| `vui` | 617 | 54,0% | 3,7% | **15×** |
| `nang_dong` | 628 | 57,5% | 4,2% | **14×** |

(Từ khoá do bước kiểm này tự đặt, không lấy từ hệ sinh nhãn: `cang_thang` = war/kill/
death/dark/fear/blood/hate, v.v.)

Gấp 14–59 lần không phải trùng hợp. Nhánh dự phòng khớp từ khoá trong **tên bài**; tên
nào không khớp gì thì rơi về `thu_gian`. Hệ quả kép:

- Nó **không** là tín hiệu mới từ lời. Nó là cùng tín hiệu với hệ L1 "LLM đọc tên bài"
  đã đo ở mục 47, chỉ thô hơn nhiều.
- Nó sai nặng ở nhạc nặng: *"...and Heavens Cried Blood"* — Swallow the Sun (funeral
  doom) bị gán `vui`; *"(Rock) Superstar"* — Cypress Hill bị gán `nang_dong` thuần theo
  chữ "rock".

Nếu lấy `top_mood` làm nhãn mà không lọc, **81,1% catalogue thành `thu_gian`**. Nhãn đó
đi vào bất kỳ bước nào phía sau cũng hỏng bước đó.

### 49.4 Phần đọc lời thật có tín hiệu — nhưng chưa kiểm được bằng gold

**Không chấm được bằng nhãn người.** Trong 180 bài gold, 101 bài có mặt trong file
nhưng chỉ **6 bài** thuộc phần đọc lời thật; 95 bài còn lại nhận nhãn dự phòng. Sáu bài
thì không đo được gì.

Kiểm độc lập duy nhất làm được là đối chiếu với valence/energy của Spotify trên 2.370
bài đọc lời thật:

| Nhóm | n | valence TB | energy TB |
|---|---|---|---|
| `buon` | 1.165 | 0,450 | 0,693 |
| `thu_gian` | 186 | 0,466 | 0,617 |
| `cang_thang` | 620 | 0,485 | 0,758 |
| `vui` | 161 | 0,530 | 0,660 |
| `nang_dong` | 237 | 0,563 | 0,794 |

Kruskal-Wallis: valence H = 50,65 (p < 10⁻⁴), energy H = 123,25 (p < 10⁻⁴). **Có tín
hiệu thật**, cả hai trục đều tách được.

Nhưng thứ tự 5 nhóm thì lệch: `spearman_nhóm` chỉ **+0,600** ở valence (p = 0,285) và
**+0,800** ở energy (p = 0,104) — so với +0,900…+1,000 mà cả bốn hệ ở mục 47 đạt được.
Chỗ sai cụ thể: `cang_thang` ngồi giữa thang valence (0,485) thay vì ở đầu thấp, và
`buon` lại thấp nhất ở valence nhưng energy tới 0,693. Lưu ý thước đo ở đây là đặc trưng
Spotify, **không** phải gold người chấm, nên yếu hơn mục 47 và không đặt cạnh nhau được.

Phân bố nhóm cũng rất lệch: `buon` chiếm 1.165/2.370 (49,2%) còn `vui` chỉ 161 (6,8%).

### 49.5 Việc TV2 cần làm trước khi file này dùng được

1. **Thêm cột `method`** (ví dụ `llm` / `fallback_title`) để bước sau lọc được. Hiện
   không có cách nào phân biệt ngoài việc dò chữ ký một-nóng — một mẹo mà không ai đọc
   file sẽ nghĩ ra.
2. **Đổi tên cột `track_id`** thành `title_artist`, và thêm `track_id` thật.
3. **Chạy lại phần 25.386 dòng dự phòng.** Tỷ lệ 8,5% gợi ý khâu lấy lời mới là chỗ
   nghẽn, không phải khâu gọi LLM — kho lời hiện có đúng 200 mục
   (`data/external/loi_bai_hat.json`) và 5 mục (`loi_bai_hat_catalogue.json`).
4. **Ưu tiên 180 bài gold.** Chỉ cần 180 bài đó có lời thật là nhãn lời trở thành hệ
   thứ năm chấm được bằng trọng tài người, đặt thẳng vào bảng mục 47/48.5. Hiện tại
   nó không vào bảng đó được.
5. `mood_scores` nên tổng bằng 1 (hoặc nói rõ nó không phải phân phối xác suất), và
   `top_mood` phải khớp argmax — hiện lệch 35 dòng.

### 49.6 Đã kiểm

14 test mới (`tests/test_danh_gia_nhan_loi.py`), **368/368 test mood-model qua**.
Test khoá: nhận diện dòng dự phòng ở **bất kỳ** nhóm nào chứ không riêng `thu_gian`;
nối (tên bài, nghệ sĩ) bỏ qua hoa thường và khoảng trắng thừa; `Music_Info` có khoá
trùng thì **báo lỗi** chứ không nhân đôi dòng; `top_mood` lệch argmax phải được ghi lại
cả hai; thiếu nhóm trong `mood_scores` thì báo lỗi; trung bình theo nhóm chỉ tính phần
đọc lời thật.

---

## 50. Phiếu phán quyết vòng 3 — 17 ô valence còn lại

Dựng bằng `python -m src.mood.xuat_phan_quyet_v3`. Chốt bằng
`python -m src.mood.gop_valence_v3 --phan-quyet <phiếu đã chấm>`.

### 50.1 Vì sao vẫn phải chấm mới

`annotation/v2/nhan_nhu_v2.csv` **rỗng — 0/192 ô** ở cả ba trục. Như là người
phán quyết chứ không phải người chấm, nên không có sẵn điểm thứ ba để lấy trung vị.
17 ô tranh chấp bắt buộc phải nghe mới.

### 50.2 Phiếu có gì

39 bài = **17 ô tranh chấp** + **12 bài neo** + **10 bài chứng đồng thuận**.
Bài tranh chấp chỉ chiếm 44%, nên nhìn phiếu không đoán ra bài nào đang tranh chấp.
Thứ tự ba loại trộn thật sự (`TCTTCTNTCTTNNTCNTTCNCTTCCTTNNNNTNCNNTCT`), không
xếp khối.

Bốn chỗ khác phiếu phán quyết vòng 2, mỗi chỗ có lý do:

| | Vòng 2 (`P###`) | Vòng 3 (`Q###`) |
|---|---|---|
| Trục phải chấm | cả 3 | **chỉ valence** |
| Seed trộn | 42 | **44** (khác cả 43 của phiếu Thy) |
| Bài chứng | 22 bài đồng thuận | **12 neo + 10 đồng thuận** |
| Thang mốc 5 bậc | không có | **có, mở sẵn trong trang** |

Thay đổi đáng kể nhất là **hai loại bài chứng thay vì một**:

- **12 bài neo** có `valence_chot` từ buổi hiệu chuẩn — một mốc **tuyệt đối**.
  Vòng 2 không có loại này: bài chứng của nó chỉ là "hai người kia đồng ý với nhau",
  mà hai người cùng sai một chiều thì bài chứng đó không phát hiện được gì.
- **10 bài chứng đồng thuận** lấy từ 79 bài Thy_v3 và Hân_v2 **khớp hoàn toàn**.
  Không lấy bài "trong ±1" vì gold ở đó là nửa bậc (3,5), không so thẳng được với
  một điểm nguyên của người phán quyết.

Hạn chế phải ghi: buổi hiệu chuẩn **có cả Như tham gia chấm**, nên 12 bài neo đo
"còn giữ đúng thang đã thống nhất không", không phải một thước hoàn toàn độc lập.
Mười bài chứng đồng thuận thì độc lập với Như.

### 50.3 Luật chốt và cổng tin cậy

Ô tranh chấp chốt bằng **trung vị ba điểm** (Thy_v3, Hân_v2, Như) — đúng luật
`phan_quyet_trung_vi` của vòng 2. Trung vị chứ không trung bình: với ba số, trung vị
là điểm của người ở giữa nên một điểm lệch xa không kéo được kết quả.

Cổng tin cậy giữ nguyên ngưỡng vòng 2: **80% trong ±1** trên bài chứng. Bước gộp
chấm riêng từng loại bài chứng và in cờ `dat_nguong` cho từng loại; dưới ngưỡng thì
vẫn áp điểm nhưng **in cảnh báo bắt buộc ghi vào báo cáo**. Ô nào người phán quyết
bỏ trống thì giữ nguyên `tranh_chap`, không ép số.

Đã chạy thử cả hai nhánh bằng phiếu giả trước khi giao:

| Phiếu giả | Kết quả |
|---|---|
| chấm đúng hết bài chứng | neo 100% / đồng thuận 100% trong ±1, **180/180 bài chốt** |
| lệch 2 bậc ở neo + bỏ trống 3 ô | neo 50% → **cờ `dat_nguong = False`** + cảnh báo; 177/180 chốt, 3 ô giữ nguyên tranh chấp |

### 50.4 Chuỗi gỡ mù và chỗ cất đáp án

`Q###` → `B###` (`PHAN_QUYET_V3_KEY_KHONG_MO.csv`) → `M###` (`NEO_KEY_KHONG_MO.csv`)
→ `track_id` (`KEY_KHONG_MO_TRUOC_KHI_GAN.csv`).

Key của vòng này chứa sẵn `thy_v3`, `han_v2` và `gold_tam` của từng bài, nên **đã
thêm vào `.gitignore`** cho tới khi phán quyết xong — cùng cách đã làm với
`demo/catalogue.js` (mục 45.6). Trang HTML đã nằm trong `annotation/v2/*.html` sẵn có.
Lời bài hát bị gỡ hẳn khỏi trang: valence chấm chỉ bằng tai (hướng dẫn mục 3).

### 50.5 Đã kiểm

16 test mới (`tests/test_phan_quyet_v3.py`), **384/384 test mood-model qua**.
Test khoá: **phiếu mù không mang theo bất kỳ cột điểm nào** và ô `valence` trống
hoàn toàn; ba loại bài phải trộn lẫn chứ không xếp khối; bài "trong ±1" không được
chọn làm bài chứng; mã `Q###` lạ thì báo lỗi thay vì bỏ qua; trung vị của (1, 4, 5)
phải ra 4; ô phán quyết bỏ trống thì giữ nguyên `tranh_chap`; điểm phán quyết
**không được đụng vào ô đã chốt**; và `ghi_gold` quy đúng về thang [0, 1] đồng thời
**giữ nguyên trục energy**.

---

## 51. Phán quyết xong — nhãn gold valence đủ 180 bài

Như chấm 39/39 bài phiếu `Q###`, gộp bằng
`python -m src.mood.gop_valence_v3 --phan-quyet annotation/v2/phan_quyet_v3_valence_da_cham.csv`.
**180/180 bài có nhãn valence.**

### 51.1 Người phán quyết có đáng tin không

| Loại bài chứng | n | trong ±1 | khớp | MAE | lệch TB | đạt ngưỡng 80% |
|---|---|---|---|---|---|---|
| neo (mốc hiệu chuẩn) | 12 | 83,3% | 25,0% | 1,000 | **−0,833** | ✓ |
| chứng đồng thuận | 10 | **100%** | 60,0% | 0,400 | **0,000** | ✓ |

Hai thước nói hai chuyện khác nhau, và chỗ chúng khác nhau mới là thông tin.

Trên **bài chứng đồng thuận**, Như khớp gần như hoàn hảo: 100% trong ±1, lệch trung
bình đúng 0,000. Nghĩa là cô ấy đọc bài y hệt cách gold vòng này đang đọc.

Trên **bài neo**, Như chấm thấp hơn mốc hiệu chuẩn **0,833 bậc** — mức lệch lớn nhất
trong cả nhóm. Đặt cạnh nhau:

| Người | lệch TB trên 12 bài neo |
|---|---|
| Thy vòng 3 | −0,333 |
| Thy vòng 2 | −0,417 |
| Hân vòng 2 | −0,583 |
| **Như (phán quyết)** | **−0,833** |

**Cả bốn phiếu đều âm.** Không ai chấm cao hơn mốc, và không ai chấm bằng. Đây là tín
hiệu mạnh hơn nhiều so với "một người lệch": hoặc cả nhóm đã trôi xuống trên trục
valence kể từ buổi hiệu chuẩn, hoặc 12 mốc đó vốn được đặt cao. Hạn chế 41.6 từng ghi
"cả hai người cùng chấm valence thấp hơn bản hiệu chuẩn" — nay có người thứ ba, cùng
chiều, biên độ lớn hơn.

Hệ quả phải nói rõ khi báo cáo: **nhãn gold dựng từ điểm người chấm, không phải từ
mốc hiệu chuẩn**, nên nó thừa hưởng nguyên phần dịch xuống này. Gold nhất quán nội
bộ (κw 0,509, bài chứng 100%) nhưng lệch khoảng −0,5 bậc so với thang đã chốt ở buổi
hiệu chuẩn.

### 51.2 Mười bảy ô được chốt thế nào

Gold = trung vị ba điểm. Như nghiêng về Hân **8 ô**, về Thy **3 ô**, nằm chính giữa
**6 ô**. Ở **15/17 ô, gold bằng đúng điểm của Như** — tức điểm cô ấy rơi vào giữa hoặc
trùng một trong hai người. Chỉ 2 ô điểm của Như nằm ngoài khoảng và bị trung vị kéo về:

| Bài | Thy_v3 | Hân_v2 | Như | gold |
|---|---|---|---|---|
| B016 *Only Holding On* — Eyes Set to Kill | 4 | 2 | 5 | **4** |
| B069 *Wendy Clear* — blink-182 | 2 | 4 | 5 | **4** |

Hai ô lệch 3 bậc đều ngã về phía Hân: B184 *Rosalita* (Springsteen) Thy 2 / Hân 5 →
gold **5**; B179 *Free Your Mind* (En Vogue) Thy 2 / Hân 5 → gold **4**.

### 51.3 Nhãn gold cuối cùng

| Nguồn chốt | Vòng 2 | Vòng 3 |
|---|---|---|
| khớp hoàn toàn | 85 | 79 |
| trong ±1, trung bình | 80 | 84 |
| phán quyết, trung vị 3 người | 15 | 17 |

Phân bố `v_gold` giãn ra rõ: đỉnh ở 0,500 tụt từ **75 xuống 40 bài**, trong khi 0,750
tăng từ 9 lên 29 và 0,250 từ 11 lên 18.

| | Vòng 2 | Vòng 3 |
|---|---|---|
| SD của `v_gold` | 0,160 | **0,218** |
| số tọa độ (v, e) khác nhau | 44 | **47** |
| ô đông nhất | 19 bài | **13 bài** |
| bài có `p_max` < 0,3 (rất mơ hồ) | 34 | **23** |
| `p_max` trung bình | 0,432 | **0,475** |

Phân nhóm theo argmax, **33/180 bài đổi nhóm**:

| Nhóm | Vòng 2 | Vòng 3 |
|---|---|---|
| vui | 56 | **64** |
| thu_gian | 65 | **58** |
| cang_thang | 26 | **30** |
| buon | 9 | **16** |
| nang_dong | 24 | **12** |

`buon` từ 9 lên 16 bài — vẫn là nhóm nhỏ nhất thì không, nay `nang_dong` mới nhỏ nhất
(12). `nang_dong` tụt một nửa vì nó chỉ khác `vui` ở trục valence; valence giãn ra thì
nhiều bài rơi hẳn sang `vui`.

### 51.4 Chấm lại bốn hệ nhãn máy, đủ 180 bài

Đây là lần đầu so được **cùng 180 bài** giữa hai phiên bản gold (mục 48.5 chỉ có 163).

| Hệ | đầu vào | n | gold v2 | **gold v3** | Δ |
|---|---|---|---|---|---|
| L1 LLM tên + tag | tên + tag | 173 | +0,540 | **+0,516** | −0,024 |
| L1 LLM tên bài | tên | 179 | +0,564 | **+0,499** | −0,065 |
| T4 mô hình âm thanh | âm thanh | 120 | +0,303 | **+0,375** | **+0,072** |
| T2 bảng tag | tag | 60 | +0,412 | **+0,372** | −0,040 |

Ba thay đổi về thứ hạng:

1. **Hai hệ LLM đổi chỗ cho nhau**: vòng 2 "tên bài" đứng trên "tên + tag"; với gold
   vòng 3 thì ngược lại. Chênh nhỏ (0,017) nên đừng đọc nặng.
2. **T4 vượt T2** (+0,375 so với +0,372) — nhưng gần như hòa, và hai hệ này **0 bài
   chung** nên vẫn không phải một cuộc đua (quyết định 22/12).
3. **Khoảng cách hệ tốt nhất với mô hình âm thanh thu gần một nửa**: 0,261 → 0,140.
   Mô hình âm thanh lại là hệ duy nhất tốt lên, đúng như dự đoán ở 48.5 trên 163 bài.

Kết luận 47.4 giữ **hướng** nhưng phải phát biểu yếu đi, và phải báo kèm con số thu hẹp
này — một phần lợi thế của LLM ở vòng 2 đến từ việc gold khi đó co về giữa.

> ⚠️ **Sửa lại sau mục 52.5.** Câu "LLM đọc tên bài **vượt** mô hình âm thanh" là phát
> biểu quá mạnh. Bootstrap thẳng hiệu số ρ trên 114 bài cả hai hệ cùng gán nhãn cho
> **+0,165 với CI 95% [−0,019; +0,349]** — còn chứa 0. Cách nói đúng: *ước lượng điểm
> nghiêng về LLM, hướng nhất quán qua cả hai phiên bản gold, nhưng chưa đủ bằng chứng
> ở mức 95%.* Bảng ρ trong mục này vẫn đúng; chỉ cách diễn giải phải sửa.

Trục energy **không đổi một chữ số nào** (T2 +0,639 · T4 +0,537 · L1 tên +0,475 ·
L1 tên + tag +0,465) — đúng như phải thế, vì vòng 3 không chạm vào energy. Đây cũng là
phép kiểm chéo cho bước gộp: nếu energy xê dịch thì bước gộp đã ghi nhầm cột.

Thứ tự 5 nhóm giữ nguyên độ vững: energy +1,000 cả bốn hệ, valence L1-tên +1,000 và
ba hệ còn lại +0,900. Kruskal-Wallis trục valence **mạnh lên ở cả bốn hệ**: T2
p 0,022 → **0,0135**, T4 p 0,006 → **0,0006**, L1 tên H 35,2 → **45,6**, L1 tên + tag
H 47,3 → **52,4**.

### 51.5 Đã áp vào đâu

- `annotation/mood_gold_v2.csv` **đã ghi đè** bằng gold vòng 3 (180/180 valence).
  Bản vòng 2 giữ lại ở `annotation/mood_gold_v2_truoc_vong3.csv` — file này không nằm
  trong git nên không có cách nào lấy lại nếu mất.
- `demo/catalogue.js` dựng lại: playlist nay là **vui 64 · thu_gian 58 · cang_thang 30
  · buon 16 · nang_dong 12**. Số bài dồn quanh tâm màn hình giảm từ **57 xuống 36/180**,
  nên bản đồ valence–energy trên demo đỡ chụm hơn hẳn.
- Dòng cảnh báo trong `export_catalogue.py` sửa lại cho đúng: nhãn gold nay là valence
  vòng 3 + energy vòng 2.
- **384/384 test mood-model** và **34/34 test demo** qua sau khi đổi gold.
  (`tests/test_core.py` ở thư mục gốc vẫn hỏng sẵn từ trước, không liên quan.)

### 51.6 Việc mục 45.3 phải sửa lại

Mục 45.3 và dòng ghi chú trình bày "playlist Buồn chỉ còn 9 bài" **đã lỗi thời**:
nay là **16 bài**, và nhóm nhỏ nhất đổi thành `nang_dong` (12 bài). Nguyên nhân cũng
đổi theo — không còn là "nhãn người nén về giữa thang" mà là "`nang_dong` chỉ khác
`vui` ở valence, nên valence giãn ra thì nó mất bài".

---

## 52. Lệch energy có trọng số theo catalogue, và khoảng tin cậy cho mọi con số

Bước mới: `python -m src.mood.trong_so_lech_energy`. Trả lời hai câu đã treo từ mục 47.6
và 47.8.

### 52.1 Hồ bài thật lệch tới đâu so với mẫu 180 bài

180 bài được lấy phân tầng **đều 12 bài mỗi ô** `label_status` × `mood_pred` (15 ô), tức
6,67% mỗi ô. Hồ bài thật (22.133 bài có preview trong catalogue chính thức) thì không đều
chút nào:

| Ô nặng nhất | tỷ lệ hồ bài | tỷ lệ mẫu | trọng số |
|---|---|---|---|
| labeled × cang_thang | 22,64% | 6,67% | **3,394** |
| labeled × thu_gian | 17,77% | 6,67% | **2,664** |
| conflict × buon | 3,02% | 6,67% | **0,453** |
| conflict × nang_dong | 3,06% | 6,67% | **0,459** |

Chênh **7,5 lần** giữa trọng số lớn nhất và nhỏ nhất. Giá phải trả: **cỡ mẫu hữu hiệu
tụt còn 105,8/180 bài (59%)** — gán trọng số mua được tính đại diện bằng cách trả bớt
lực thống kê, nên khoảng tin cậy ở đây rộng hơn số thô.

### 52.2 Lệch energy +0,1 **sống sót** qua phép gán trọng số

Bootstrap phân tầng 5.000 lần (lấy lại **trong từng ô**, giữ nguyên 12 bài mỗi ô —
lấy lại trên cả 180 bài một cục là sai thiết kế).

| Hệ | n | lệch thô | lệch **có trọng số** | CI 95% |
|---|---|---|---|---|
| **Spotify thô (không qua nhóm)** | 180 | +0,1232 | **+0,1266** | **[+0,099; +0,156]** |
| T4 mô hình âm thanh | 120 | +0,1106 | +0,1151 | [+0,080; +0,149] |
| T2 bảng tag | 60 | +0,1137 | +0,0913 | [+0,040; +0,146] |
| L1 LLM tên bài | 179 | +0,1107 | +0,1018 | [+0,069; +0,135] |
| L1 LLM tên + tag | 173 | +0,0838 | +0,0795 | [+0,046; +0,115] |

**Cả năm CI đều không chứa 0.** Trọng số gần như không làm xê dịch con số (+0,123 →
+0,127 ở dòng Spotify thô). Kết luận: lệch energy **không phải tạo tác của thiết kế
mẫu** — nó là lệch thật, ở quy mô catalogue.

Dòng "Spotify thô" là dòng quan trọng nhất: bốn hệ kia đều phải đi qua bước quy nhóm
về tâm, mà tâm lại tính từ chính đặc trưng Spotify, nên chúng không tách được "lệch do
thang Spotify" khỏi "lệch do cách chia nhóm". Đo thẳng đặc trưng gốc thì tách được, và
nó cho con số lớn nhất.

Trục valence thì ngược lại — trọng số **làm đổi kết luận**: lệch thô của hai hệ LLM khác
0 rõ (−0,059 và −0,048, CI không chứa 0) nhưng **có trọng số thì CI chứa 0**
(−0,0301 [−0,063; +0,002] và −0,0255 [−0,059; +0,005]). Chỉ T4 còn lệch chắc chắn
(−0,0978 [−0,137; −0,057]).

### 52.3 Câu quyết định: dịch đều hay nén dãi

Đây mới là chỗ trả lời "có nên hiệu chỉnh tâm nhóm không", và câu trả lời **không phải
là "lệch lớn nên sửa"**.

`mood_score` so một điểm mục tiêu với tọa độ từng bài **trong cùng một không gian**.
Dịch cả tâm nhóm lẫn tọa độ bài đi cùng một lượng thì mọi khoảng cách giữ nguyên →
**thứ tự xếp hạng không đổi một chút nào**. Hiệu chỉnh một lệch đều là làm một việc
không có tác dụng gì. Chỉ lệch **phụ thuộc mức** mới bóp méo khoảng cách và đổi thứ hạng.

Kiểm bằng Bland–Altman (hồi quy hiệu số theo **trung bình hai thước**):

| Trục | dốc Bland–Altman | CI 95% | p | dốc nếu hồi quy theo gold | SD máy / SD gold | Kết luận |
|---|---|---|---|---|---|---|
| valence | +0,2687 | [+0,102; +0,439] | 0,0036 | −0,4509 | 1,217 | **phụ thuộc mức** |
| energy | +0,0438 | [−0,068; +0,151] | 0,476 | −0,2594 | 1,038 | **dịch đều** |

**Trục energy là một phép dịch đều.** Dốc 0,044, CI chứa 0 thoải mái, p = 0,48; và SD
của Spotify chỉ hơn SD của gold 4%. Nên **không hiệu chỉnh tâm nhóm** — việc đó không
đổi được một thứ hạng nào.

Chú ý cột "dốc nếu hồi quy theo gold": −0,2594 và −0,4509, tức **ngược dấu hoàn toàn**
với Bland–Altman. Đó là bẫy hồi quy về trung bình: gold có sai số đo (κw 0,509–0,618),
nên hồi quy hiệu số theo chính gold tự sinh dốc âm giả dù hai thước chỉ lệch nhau một
hằng số. Nếu đọc theo con số đó thì sẽ kết luận ngược — rằng Spotify nén dãi energy —
và đi sửa một thứ không hỏng.

Bland–Altman **chỉ bớt chứ không xoá hẳn** thiên lệch này (một nửa nhiễu của gold vẫn
nằm trong trung bình hai thước; có test dựng sẵn ca lệch đều để khoá tính chất ấy).
Nhưng phần còn lại luôn đẩy dốc về phía **âm**, nên cả hai kết luận ở bảng trên đều an
toàn: thiên lệch chống lại chúng chứ không tạo ra chúng.

### 52.4 Lệch thuộc về thang Spotify hay về việc cả nhóm trôi khỏi mốc

Nhãn gold dựng từ điểm người chấm, mà cả nhóm lại chấm thấp hơn mốc hiệu chuẩn (mục
51.1). Vậy bao nhiêu phần của +0,127 là do thang Spotify, bao nhiêu là do nhóm trôi?

| Trục | gold − mốc (bậc) | quy về thang [0, 1] |
|---|---|---|
| valence | −0,500 | **−0,1250** |
| energy | −0,125 | **−0,0312** |

Trục energy gần như không trôi: chỉ −0,031, và Hân thậm chí chấm **cao hơn** mốc
(+0,083 bậc). Nên trong +0,127 thì tối đa 0,031 là do nhóm trôi; phần còn lại
**~+0,096 là lệch thật giữa thang Spotify và tai người**.

Trục valence thì ngược: gold trôi −0,125, lớn hơn cả độ lệch quan sát được (−0,062).
Lấy mốc hiệu chuẩn làm chuẩn thì Spotify valence đọc thấp hơn tới −0,187, chứ không
phải −0,062. Nghĩa là **con số lệch trên trục valence không đọc được nếu chưa chọn mốc
tham chiếu** — gold và bản hiệu chuẩn cho hai câu trả lời khác hẳn nhau.

### 52.5 ❗ Hiệu số Spearman: kết luận 47.4 **không đứng vững** ở mức 95%

Mục 47.4 và 51.4 ghi "LLM đọc tên bài vượt mô hình âm thanh trên trục valence". Bootstrap
thẳng **hiệu số** ρ, trên các bài cả hai hệ cùng gán nhãn:

| Cặp | trục | n chung | hiệu ρ | CI 95% | Kết luận |
|---|---|---|---|---|---|
| L1 tên + tag − T4 | valence | 114 | +0,1651 | **[−0,019; +0,349]** | **chưa kết luận** |
| L1 tên bài − T4 | valence | 120 | +0,1021 | [−0,089; +0,296] | chưa kết luận |
| L1 tên + tag − L1 tên bài | valence | 172 | +0,0043 | [−0,088; +0,092] | chưa kết luận |
| L1 tên + tag − T4 | energy | 114 | −0,2138 | [−0,440; +0,009] | chưa kết luận |
| L1 tên bài − T4 | energy | 120 | −0,1661 | [−0,368; +0,045] | chưa kết luận |

**Không cặp nào có CI loại được số 0.** Ước lượng điểm vẫn nghiêng về LLM ở valence
(+0,165) và về mô hình âm thanh ở energy (−0,214), nhưng ở n ≈ 115 thì chưa đủ bằng
chứng ở mức 95%.

Phải sửa cách phát biểu trong báo cáo: không nói "LLM **vượt** mô hình âm thanh", mà
nói "**ước lượng điểm** nghiêng về LLM (+0,165), nhưng CI 95% [−0,019; +0,349] còn chứa
0 trên 114 bài chung — chưa kết luận được". Hướng thì nhất quán qua cả hai phiên bản
gold, nên nó là giả thuyết đáng theo, không phải kết quả đã chứng minh.

Lý do phải bootstrap hiệu số thay vì nhìn hai CI: **hai CI chồng nhau không có nghĩa là
hiệu số bằng 0**. Hai hệ chấm trên cùng một bộ bài nên sai số của chúng tương quan với
nhau; chỉ bootstrap thẳng hiệu số mới trả lời đúng câu "hệ nào hơn". Ở đây cả hai cách
đều cho "chưa kết luận", nhưng chúng trùng nhau là tình cờ chứ không phải quy luật.

### 52.6 Khoảng tin cậy cho các ρ ở mục 47 và 51.4

| Hệ | valence ρ [CI 95%] | energy ρ [CI 95%] |
|---|---|---|
| Spotify thô | +0,461 [+0,355; +0,552] | +0,691 [+0,604; +0,763] |
| L1 LLM tên + tag | +0,516 [+0,384; +0,625] | +0,465 [+0,343; +0,582] |
| L1 LLM tên bài | +0,499 [+0,378; +0,605] | +0,475 [+0,362; +0,579] |
| T4 mô hình âm thanh | +0,375 [+0,195; +0,544] | +0,537 [+0,383; +0,669] |
| T2 bảng tag | +0,372 [**+0,114; +0,614**] | +0,639 [+0,518; +0,754] |

T2 đúng như lo ngại ở 47.8: n = 60 cho khoảng **rộng 0,50 đơn vị** trên trục valence.
Mọi phát biểu xếp hạng có T2 trong đó đều không dùng được. Riêng chuyện "T4 vượt T2"
ghi ở 51.4 thì còn không kiểm được bằng cách nào — hai hệ có **0 bài chung**.

### 52.7 Chốt lại: có hiệu chỉnh tâm nhóm không

**Không.** Ba lý do, theo thứ tự quan trọng:

1. Lệch energy là **dịch đều** (dốc 0,044, p = 0,48). Dịch đều triệt tiêu trong mọi phép
   xếp hạng dựa trên khoảng cách, nên hiệu chỉnh không đổi được kết quả nào.
2. Thứ cần sửa, nếu có, là chỗ **nhãn trục trong giao diện**: thanh trượt energy đặt ở
   0,8 ứng với cái mà người nghe gọi là ≈ 0,67. Đó là việc của phần hiển thị, không
   phải của mô hình.
3. Trục valence **có** phụ thuộc mức (dốc +0,269, SD rộng hơn gold 22%) — thứ mà một
   phép dịch không chữa được. Nhưng đây cũng là trục yếu hơn (κw 0,509) nên ghi thành
   hạn chế, chưa đụng tới.

### 52.8 Hạn chế

- Trọng số **chỉ** chữa được chệch theo `label_status` × `mood_pred`. Hồ bài gốc còn lọc
  bỏ bài không có link nghe thử và bài không có tên, và `label_status = suspect` bị loại
  khỏi `STATUSES`. Nên mọi con số ở đây là "không chệch **trong phần catalogue có
  preview**", không phải không chệch tuyệt đối.
- Cỡ mẫu hữu hiệu chỉ còn 59% sau gán trọng số.
- Bootstrap phân tầng giả định 12 bài trong mỗi ô là mẫu ngẫu nhiên đơn giản của ô đó.
  Đúng theo `build_label_set.stratified_sample`, nhưng nếu `mood_pred` của hồ bài đã đổi
  kể từ lúc lấy mẫu thì giả định này hỏng.
- Bland–Altman còn thiên lệch dư, chỉ là theo chiều an toàn cho kết luận ở đây.

### 52.9 Đã kiểm

18 test mới (`tests/test_trong_so_lech_energy.py`), **402/402 test mood-model qua**.
Test khoá: ô rỗng vẫn hiện trong bảng tỷ lệ (nếu không, phép chia trọng số lệch chỉ số);
mẫu giống hồ bài thì mọi trọng số bằng 1; ô chiếm 90% hồ bài mà chỉ 50% mẫu thì trọng số
gấp đúng 9 lần; **bootstrap phải lấy lại trong từng ô** chứ không trộn giữa các ô; dịch
đều cho kết luận "dịch đều" và nén dãi gấp đôi cho "phụ thuộc mức"; và một test
tham số hoá ba mức nhiễu chốt rằng hồi quy theo gold sinh dốc âm giả còn Bland–Altman
bớt được nhưng **chưa về 0**.

## 53. Hạn chế — bản gộp để đưa vào báo cáo

Các hạn chế đã nằm rải ở mục 2.6, 6.4, 7.4, 8.3, 26, 30.3, 32.4, 33.5, 34.6, 40.7.
Mục này gộp lại những cái **phải nói khi bảo vệ**, kèm số và cách phát biểu.

### 53.1 Độ tin của nhãn người: hai trục khác hẳn nhau, không gộp làm một

| Trục | κw | α sau chuẩn z | ICC(2,1) | Đọc là |
|---|---|---|---|---|
| valence (vòng 3) | **0,509** | 0,512 | 0,511 | vừa |
| energy (vòng 2) | **0,618** | 0,701 | 0,619 | tốt |

**Không được nói "độ đồng thuận của nhãn người là 0,56".** Trung bình hai trục này
giấu mất chuyện trục valence yếu hơn hẳn, mà valence lại là trục quyết định nhóm
`vui`/`buon`. Mọi kết luận dựa trên valence đều phải kèm κw 0,509.

Trục energy còn khoảng cách α → α-sau-chuẩn-z là **+0,106**, nghĩa là vẫn còn lệch
thang giữa hai người chấm mà chưa gỡ. Trục valence sau thang mốc chỉ còn **+0,001**.

### 53.2 Vòng 3 là can thiệp, không phải phép đo độc lập

κw valence **0,348 → 0,509** là con số đẹp nhất của module, và nó **không phải** kết
quả của một lần đo lại độc lập: vòng 3 chạy *sau khi* đã biết vòng 2 hỏng (78,1% số ô
dồn vào mức 3), người chấm biết mình đang chấm lại, và thang mốc 5 bài được thêm vào
đúng để chữa lỗi đó.

Phát biểu đúng: *"sau khi thêm thang mốc và chấm lại, κw tăng từ 0,348 lên 0,509"* —
nêu cả hai số, nêu rõ thứ tự thời gian. **Không** phát biểu thành "độ đồng thuận của
nhóm là 0,509" như thể đó là một lần đo.

### 53.3 Nhãn gold valence thấp hơn thang mốc khoảng nửa bậc

Chấm trên 12 bài neo, cả **bốn** phiếu đều lệch âm so với mốc hiệu chuẩn:

| Phiếu | lệch (bậc) |
|---|---|
| Thy vòng 3 | −0,333 |
| Thy vòng 2 | −0,417 |
| Hân vòng 2 | −0,583 |
| Như (phán quyết) | −0,833 |

Cùng một hướng ở cả bốn người nên đây không phải nhiễu cá nhân: **nhãn gold mang sẵn
một phép dịch xuống ~0,5 bậc** (≈ 0,125 trên thang [0, 1]) so với chuẩn hiệu chuẩn.
Hệ quả: mọi con số "lệch so với gold" trên trục valence **chỉ đọc được khi đã nói rõ
lấy gold hay thang mốc làm chuẩn**. Trục energy không bị — gold chỉ trôi −0,031 và
Hân thậm chí chấm cao hơn mốc.

### 53.4 Không kết luận được hệ nhãn nào hơn hệ nào

Bootstrap thẳng hiệu số ρ (không nhìn hai CI chồng nhau — xem 52.5):

| Cặp | trục | n chung | hiệu ρ | CI 95% |
|---|---|---|---|---|
| L1 tên + tag − T4 | valence | 114 | +0,1651 | **[−0,019; +0,349]** |
| L1 tên bài − T4 | valence | 120 | +0,1021 | [−0,089; +0,296] |
| L1 tên + tag − T4 | energy | 114 | −0,2138 | [−0,440; +0,009] |

**Không cặp nào loại được 0.** Câu "LLM đọc tên bài vượt mô hình âm thanh" ở mục 47.4
là phát biểu quá mạnh và đã được sửa. Cách nói đúng: ước lượng điểm nghiêng về LLM,
hướng nhất quán qua cả hai phiên bản gold, nhưng **chưa kết luận được** trên 114 bài.

Hai chỗ tệ hơn: **T2 trên trục valence có CI rộng 0,50 đơn vị** ([+0,114; +0,614],
n = 60) nên mọi phát biểu xếp hạng có T2 đều không dùng được; và **T4 với T2 có 0 bài
chung** nên "T4 vượt T2" ở mục 51.4 không kiểm được bằng cách nào cả.

### 53.5 Bảng cảm xúc từ lời bài hát gần như không dùng được

**25.386/27.756 dòng (91,5%)** không đọc lời mà đoán theo từ khóa trong tên bài
(mục 49). Trong 180 bài gold chỉ **6 bài** có nhãn đọc lời thật → **module lời hiện
không có một con số đánh giá nào bằng nhãn người**. Dùng thẳng `top_mood` thì 81,1%
kho nhạc thành `thu_gian`.

Khi trình bày: nêu phần 2.370 bài đọc thật có tín hiệu (Kruskal-Wallis valence
H = 50,65, energy H = 123,25, đều p < 1e-4) và nói rõ phần còn lại chưa dùng được.

### 53.6 Cỡ mẫu

- **180 bài gold / 22.557 bài kho nhạc** = 0,8%. Chọn theo tầng `label_status` ×
  `mood_pred` nên đại diện được cho các tầng, không đại diện cho phân bố kho nhạc.
- Sau khi gán trọng số theo catalogue, **cỡ mẫu hữu hiệu còn 105,8/180 (59%)** vì ô
  `labeled × cang_thang` chiếm 22,64% kho nhạc nhưng chỉ 6,67% mẫu (trọng số 3,394).
- Mọi CI ở mục 52 đã tính trên cỡ mẫu hữu hiệu này, không phải trên 180.

### 53.7 Thang Spotify lệch so với tai người, và lệch khác nhau ở hai trục

| Trục | lệch có trọng số | CI 95% | dạng lệch |
|---|---|---|---|
| energy | +0,1266 | [+0,099; +0,156] | **dịch đều** (Bland–Altman p = 0,48) |
| valence | −0,0301 | [−0,063; +0,002] | **phụ thuộc mức** (dốc +0,269, p = 0,004) |

Trục energy dịch đều nên **không ảnh hưởng thứ hạng gợi ý** (dịch cả tâm nhóm lẫn
tọa độ bài thì khoảng cách giữ nguyên) — chỉ ảnh hưởng cách đọc nhãn trục, đã sửa ở
giao diện. Trục valence thì **SD của máy rộng hơn gold 22%**, tức máy chấm mạnh tay
hơn ở hai đầu thang; đây là hạn chế thật, chưa xử lý.

### 53.8 Quy trình gán nhãn

- **Như vừa thiết kế phiếu phán quyết vừa là người phán quyết.** Mù về điểm (mã
  `Q###`, 0 điểm rò, kiểm lại ở 50.5) nhưng không mù về thiết kế — biết 17 ô nào là
  ô tranh chấp về mặt cấu trúc phiếu. Lệch −0,833 bậc trên bài neo là lớn nhất trong
  bốn phiếu.
- **Gold = chính điểm của Như ở 15/17 ô.** Hai ô còn lại bị trung vị kéo lại (B016,
  B069). Nói cách khác, 17 ô tranh chấp về thực chất do một người quyết.
- Hân **không chấm lại** valence vòng 3, nên trục valence chỉ có một phiếu vòng 3
  (Thy) đối chiếu với một phiếu vòng 2 (Hân) — hai vòng khác nhau, khác điều kiện.
- Còn **4 ô lời** chưa chốt: B032, B102, B127, B170.
- `demo/catalogue.js` bản cũ từng rò nhãn máy và sau đó rò điểm gold; đã bịt và đưa
  vào `.gitignore`, **nhưng chưa xác nhận được có ai trong nhóm mở ra xem chưa**.

## 54. Bản nhãn lời thứ hai của Hân (`title_filled`) — chỉ thêm cột, chưa chạy lại

Nhận ngày 23/12 lúc 15:08, chuyển vào `data/external/lyrics_sentiment_title_filled.csv`
(5,8 MB, 27.756 dòng, `data/*` đã chặn nên không vào repo).

### 54.1 Cái đã thêm

Bốn cột mới so với bản `presentation`: **`method`** (`llm` / `fallback_title`),
`status`, `error`, và `title`/`artist` **tách riêng** khỏi `track_id` (cột `track_id`
vẫn còn giữ dạng `"<tên>\t<nghệ sĩ>"` nhưng giờ không cần nữa). Đây đúng hai thứ đã
đề nghị ở mục 49.6 — bước sau không còn phải suy đoán.

### 54.2 Cái **chưa** thay đổi: phần dự phòng còn nguyên

| Chỉ số | bản `presentation` | bản `title_filled` |
|---|---|---|
| dòng `fallback_title` | 25.386 (91,5%) | **25.385 (91,5%)** |
| dòng đọc lời thật | 2.370 | **2.371** |
| `confidence` của phần dự phòng | đúng 0,30 | **đúng 0,30** |
| `language = unknown` | 25.386 | **25.385** |
| giữ mẫu 4×0,05 + 1×0,55 | 25.386 | **25.385/25.385** |

Đối chiếu từng bài theo (tên, nghệ sĩ) trên cả 27.756 dòng: **đúng 1 dòng đổi điểm**
(*Somebody Told Me* — The Killers, `tense` → `energetic`, nay là nhãn `llm`
confidence 0,85). 27.755 dòng còn lại **giống hệt từng con số**.

Nghĩa là tên file `title_filled` không phải "đã điền lại bằng lời" mà là "đã đánh dấu
phần điền theo tên bài". Hân thêm nhãn cho nhánh dự phòng, **không chạy lại nó**.

### 54.3 Chỗ nghẽn vẫn y nguyên

Trong 180 bài gold: 101 bài có mặt, trong đó **6 bài** `llm` và **95 bài**
`fallback_title`, 79 bài không có mặt. Không đổi một bài nào so với mục 49.4.

→ **Module lời vẫn không có con số đánh giá nào bằng nhãn người.** Kết luận ở mục 49
giữ nguyên toàn bộ, và câu trong báo cáo ("91,5% rơi vào nhánh dự phòng, chỉ 6/180
bài gold có lời đọc thật") **không cần sửa** — tỷ lệ mới 25.385/27.756 vẫn làm tròn
thành 91,5%.

### 54.4 Lợi ích phụ: xác nhận cách suy ngược ở mục 49 là đúng

Cột `method` của Hân là đáp án thật, cho phép chấm lại phép suy ngược từ dấu vân tay
số (`danh_gia_nhan_loi.py`, mục 49.2):

| | Hân: `llm` | Hân: `fallback_title` |
|---|---|---|
| suy ngược: thật | **2.370** | 0 |
| suy ngược: dự phòng | 1 | **25.385** |

**Khớp 27.755/27.756 = 99,9964%.** Một bài lệch duy nhất chính là bài Hân vừa chấm
lại, tức trên dữ liệu cũ phép suy ngược **đúng tuyệt đối**. Mục 49 không có kết luận
nào phải rút lại, và cột `du_phong` tự suy vẫn dùng được cho bản cũ.

Dù vậy vẫn nên dùng `method` từ nay: suy ngược đúng là **tính chất của lần chạy này**
(ba dấu hiệu trùng khít, không dòng nào lưng chừng), không phải bảo đảm — xem 49.6.

## 55. Nhãn lời chạy lại trên 180 bài gold — lần đầu chấm được bằng nhãn người

Hân chạy lại riêng bộ gold, nhận 23/12 lúc 16:20:
`data/external/gold_lyrics_sentiment_full_rerun.csv`, 167 dòng, **`method = llm` cả
167**, confidence trung bình 0,835. Đây là lần đầu nhánh lời có nhãn người để đối
chiếu — trước đó chỉ 6/180 bài có lời đọc thật (mục 49.4, 54.3).

Lệnh: `python -m src.mood.cham_nhan_loi_gold`. Đầu ra: `data/processed/nhan_loi_cham_gold.csv`.

### 55.1 Phủ được bao nhiêu, và vì sao thiếu

| | n |
|---|---|
| dòng trong phiếu | 167 |
| khớp vào 180 bài gold | **151** |
| chấm được (bỏ 1 dòng `status = error`, 1 dòng `top_mood = unknown`) | **149** |
| bài gold **không** có trong phiếu | **29** |
| dòng phiếu **không** thuộc gold (chấm thừa) | 16 |

29 bài gold vắng mặt gần như đều là **nhạc không lời**: Ratatat, Hans Zimmer, Sleep,
Roni Size, Explosions in the Sky, Leftfield, Skalpel, Pariah, Holy Fuck… Hai dòng
không chấm được cũng cùng loại (*Avratz* — Infected Mushroom, `top_mood = unknown`;
*Aberinkula* — The Mars Volta, `status = error`).

→ **Hạn chế cấu trúc, không phải lỗi:** nhánh lời không bao giờ phủ được ~16% kho nhạc
là nhạc không lời. Khác hẳn T4/Spotify vốn chấm được mọi bài có preview.

### 55.2 Chấm bằng nhãn gold

Hai cách quy phân phối lời về tọa độ (bootstrap phân vị 5.000 lần, hạt 42):

| cách | trục | n | ρ | CI 95% | p | MAE | lệch TB |
|---|---|---|---|---|---|---|---|
| cứng (`top_mood` → tâm nhóm) | valence | 149 | **+0,2256** | [+0,060; +0,383] | 0,0057 | 0,232 | **−0,164** |
| cứng | energy | 149 | +0,1441 | **[−0,022; +0,305]** | 0,0796 | 0,209 | +0,088 |
| mềm (kỳ vọng Σ p·μ) | valence | 149 | +0,1818 | [+0,019; +0,343] | 0,0265 | 0,207 | −0,133 |
| mềm | energy | 149 | **+0,3442** | [+0,182; +0,496] | 0,0000 | 0,186 | +0,112 |

Hai điều đáng chú ý:

1. **Cách mềm tốt hơn hẳn ở energy** (+0,344 so với +0,144) nhưng **kém hơn ở valence**
   (+0,182 so với +0,226). Phân phối đầy đủ mang thêm thông tin về cường độ, còn nhãn
   đỉnh thì sắc hơn về sắc thái.
2. **Lệch valence âm (−0,164 và −0,133)**: lời bài hát đọc ra **buồn hơn** cái tai nghe
   thấy. Nhất quán với phân bố ở 55.3.

### 55.3 Xếp đúng thứ tự nhóm, nhưng lệch nặng về phía buồn

| nhóm lời | n | tâm valence | gold valence | tâm energy | gold energy |
|---|---|---|---|---|---|
| vui | 13 | 0,653 | 0,683 | 0,643 | 0,490 |
| thu_gian | 17 | 0,402 | 0,537 | 0,478 | 0,493 |
| buon | **68** | 0,310 | 0,517 | 0,589 | 0,577 |
| cang_thang | **37** | 0,295 | 0,463 | 0,876 | 0,645 |
| nang_dong | 14 | 0,490 | 0,598 | 0,795 | 0,652 |

- **Thứ tự nhóm trên trục valence: ρ = +1,000** — năm nhóm xếp đúng hoàn toàn theo
  thang người nghe. Trục energy chỉ +0,600.
- Nhưng **Kruskal-Wallis không đạt ở cả hai trục**: valence H = 9,01 (p = 0,0609),
  energy H = 6,81 (p = 0,1461). Thứ tự đúng mà biên độ tách chưa đủ để kết luận.
- **105/149 bài (70,5%) bị xếp vào `buon` hoặc `cang_thang`**, trong khi nhãn gold có
  `vui` là nhóm lớn nhất (64/180). Nhóm `buon` của lời có gold valence 0,517 — tức
  **giữa thang**, người nghe không thấy những bài đó buồn.

### 55.4 So với các hệ nhãn máy khác — hệ yếu nhất trên cả hai trục

Thêm vào bảng ở mục 52.6 (cùng cách bootstrap, cùng bộ gold):

| Hệ | valence ρ | energy ρ |
|---|---|---|
| Spotify thô | +0,461 | +0,691 |
| L1 LLM (tên + tag) | +0,516 | +0,465 |
| L1 LLM (tên bài) | +0,499 | +0,475 |
| T4 mô hình âm thanh | +0,375 | +0,537 |
| T2 bảng tag | +0,372 | +0,639 |
| **Lời (cứng)** | **+0,226** | **+0,144** |
| **Lời (mềm)** | **+0,182** | **+0,344** |

Bootstrap thẳng **hiệu số** ρ trên bài chung (nhánh lời − hệ kia):

| so với | trục | n chung | hiệu ρ | CI 95% |
|---|---|---|---|---|
| T4 mô hình âm thanh | valence | 149 | −0,1499 | [−0,340; +0,040] |
| T4 mô hình âm thanh | energy | 149 | **−0,4202** | **[−0,587; −0,257]** |
| T2 bảng tag | valence | 48 | −0,2068 | [−0,499; +0,077] |
| T2 bảng tag | energy | 48 | **−0,4440** | **[−0,724; −0,164]** |

**Đây là cặp hệ đầu tiên trong cả đồ án có CI hiệu số loại được 0** (mục 52.5 không
cặp nào loại được). Kết luận chắc: **nhánh lời kém hơn mô hình âm thanh và kém hơn
bảng tag trên trục energy**, ở mức tin cậy 95%. Trên trục valence thì vẫn chưa kết
luận được — CI còn chứa 0, đúng như mọi cặp khác.

Hợp lý về mặt nội dung: **năng lượng là thuộc tính của bản phối, không phải của lời**.
Một bài lời buồn hoàn toàn có thể phối dồn dập. Lời nói được về sắc thái (valence,
thứ tự nhóm ρ = +1,000) nhưng gần như không nói được về cường độ.

### 55.5 Kết luận cho cấu hình sản xuất

**Giữ nguyên quyết định loại nhánh lời khỏi cấu hình chính thức** (mục 49.5), nay có
bằng chứng bằng nhãn người thay vì chỉ bằng dấu hiệu nội bộ:

- ρ thấp nhất trong sáu hệ trên cả hai trục.
- Kém hơn T4 trên trục energy ở mức có ý nghĩa 95%.
- Không phủ được ~16% kho nhạc (nhạc không lời) — hạn chế cấu trúc, không sửa được
  bằng cách chạy thêm.
- Lệch hệ thống −0,16 trên trục valence (đọc buồn hơn tai nghe).

Thứ còn dùng được: **thứ tự năm nhóm trên trục valence đúng hoàn toàn (ρ = +1,000)**,
nên lời vẫn là tín hiệu phụ đáng cân nhắc cho *sắc thái* nếu sau này có cách ghép
trọng số — nhưng không dùng cho *năng lượng*, và không dùng làm nguồn chính.

## 56. Chốt nốt 4 ô `lyrics_chorus` còn treo

Bốn ô B032, B102, B127, B170 nằm treo từ vòng 2 (mục 43). Chốt ngày 23/12.

### 56.1 Vì sao kẹt — là thế kẹt cơ học, không phải thiếu thông tin

Cả bốn ô cùng một kiểu: **Thy đánh `NA`** (nói không có chorus dùng được), Hân
chấm một số, người phán quyết chấm một số, và **hai số đó cách nhau đúng 2 bậc**.

Đa số 2/3 nói là *có* lời nên không lấy `NA` làm gold được, nhưng lá phiếu thứ ba
đã tiêu vào chuyện "có lời hay không" nên không còn ai gỡ thế kẹt. `chot_o_tranh_chap`
trả `None, "chua_chot"` và in cảnh báo yêu cầu quyết tay.

| ô | bài | Hân | phán quyết | lệch |
|---|---|---|---|---|
| B032 | *Global A Go-Go* — Joe Strummer and the Mescaleros | 5 | 3 | 2 |
| B102 | *Always Never* — Porcupine Tree | 2 | 4 | 2 |
| B127 | *Bring Back the Apocalypse* — Sleepytime Gorilla Museum | 1 | 3 | 2 |
| B170 | *Oh Jim* — Lou Reed | 1 | 3 | 2 |

### 56.2 Đọc lại lời: hai ô có chorus thật, hai ô bộ dò trượt

- **B102** chorus lặp 3 lần, **B170** chorus lặp 6 lần → `NA` của Thy khó biện minh.
- **B032** 48 dòng lời, không có đoạn lặp → `NA` có cơ sở.
- **B127** `cach_chorus` ghi "không tìm thấy đoạn lặp", nhưng đọc ra thì **đây là lỗi
  của bộ dò**: cả bài chỉ có 6 dòng và toàn bộ là điệp khúc, không còn gì khác để so
  nên thuật toán không nhận ra. Chorus thực tế có tồn tại.

### 56.3 Cách chốt: sửa quy tắc, không quyết tay

Quyết tay 4 ô trong khi 176 ô kia ra từ một thủ tục cố định thì phá mất tính nhất
quán của bộ gold. Thay vào đó **thu hẹp điều kiện `chua_chot`** trong
`chot_o_tranh_chap`:

| lệch giữa hai phiếu số | trước 23/12 | từ 23/12 |
|---|---|---|
| 1 bậc | `da_so_co_loi`, gold = trung bình | không đổi |
| **2 bậc** | `chua_chot` | **`da_so_co_loi_lech`, gold = trung bình** |
| ≥ 3 bậc | `chua_chot` | không đổi |

Giữ nguyên ranh giới ở 3 bậc vì lý lẽ ban đầu vẫn đúng ở đó: trung bình của 1 và 5
là 3, một con số **không ai trong ba người chấm** và cách mỗi phiếu 2 bậc. Lệch đúng
2 bậc thì trung bình chỉ cách mỗi phiếu 1 bậc — chấp nhận được.

Nguồn mới `da_so_co_loi_lech` cũng được thêm vào `NGUON_THEO_SO_PHAN_QUYET` nên bốn ô
này hạ `tin_cay_lyrics_chorus` từ `cao` xuống **`thap`**: gold có dính số của người
phán quyết thì phải ghi nhận.

Kết quả: B032 → **4**, B102 → **3**, B127 → **2**, B170 → **2**.

### 56.4 Kiểm sau khi ghi

Module vòng 2 có `--out` trỏ thẳng vào `mood_gold_v2.csv`, mà file đó **nay chứa
valence vòng 3** — chạy lại cả module sẽ lặng lẽ kéo valence về vòng 2. Vì vậy chỉ
gọi đúng hàm `chot_o_tranh_chap` vừa sửa rồi ghi hai cột lời, và đối chiếu với bản
sao trước khi sửa:

| cột | số dòng khác |
|---|---|
| `valence_gold`, `energy_gold`, `v_gold`, `e_gold` | **0** |
| `nguon_valence`, `nguon_energy` | **0** |
| `lyrics_chorus_gold`, `nguon_lyrics_chorus`, `tin_cay_lyrics_chorus` | 4 |

Phân bố nguồn sau khi chốt: `khop` 66, `trong_khoang` 57, `na_dong_thuan` 28,
`phan_quyet_trung_vi` 14, `da_so_co_loi` 10, **`da_so_co_loi_lech` 4**, `na_da_so` 1.
**`chua_chot` còn 0 ô.**

29 ô `lyrics_chorus_gold` vẫn để trống — đó là 28 ô `na_dong_thuan` cộng 1 ô
`na_da_so`, tức **phán quyết `NA` có chủ đích**, không phải chỗ thiếu.

### 56.5 Xác nhận chéo ngoài dự tính

29 ô người chấm đánh `NA` so với 29 bài gold mà pipeline đọc lời của Hân không trả về
(mục 55.1): **trùng nhau 28/29**.

Hai nguồn hoàn toàn độc lập — một bên là ba người nghe rồi quyết, một bên là pipeline
tự động đi lấy lời — mà gần như thống nhất tuyệt đối về việc bài nào không có lời
dùng được. Đây là bằng chứng độc lập rằng khoảng trống ở mục 55.1 **đúng là hạn chế
cấu trúc** (nhạc không lời), không phải lỗi pipeline.

Một bài lệch duy nhất: *what's happenin'* — Young Money, người chấm cham được (nhạc
rap, có lời) nhưng pipeline không trả về. Đó mới là chỗ pipeline thiếu thật.

## 57. Phân xử ba cấu hình bằng nhãn gold — lời hứa ở mục 35.7, làm nốt

Mục 35.7 kết lại bằng *"thứ phân xử được là 180 bài người gán: cố định đáp án bằng nhãn
người, rồi chỉ thay điểm xếp hạng. Đang chờ hai người gán xong."* Hai người gán xong từ
mục 51 (24/12), nhưng **phép so chưa ai chạy**: `compare_gold_systems.py` chỉ chấm
T2/T4/L1, không có bản `conghe` và `ast`. Mục này làm nốt bằng
`src/mood/cham_cau_hinh_gold.py` (11 test).

### 57.1 Vì sao gold phân xử được còn A2 thì không

Trong A2, `mood_pred` đóng hai vai: vừa bị chấm điểm, vừa định nghĩa bài kiểm tra — đổi
mô hình là đổi đề (18.001 → 15.800 cặp, mục 35.6). Ở đây đáp án là tọa độ người chấm,
**cố định** với cả ba cấu hình; chỉ nhãn máy thay đổi. Đề bài không xê dịch. Đây đúng là
thiết kế mà mục 35.7 cần.

### 57.2 Ba cấu hình chỉ khác nhau trên 120 bài

| | chính thức | + đồng-nghe | AST + đồng-nghe |
|---|---|---|---|
| phủ gold | 180/180 | 180/180 | 180/180 |
| `mood_source = model` | 120 | 120 | 120 |
| `mood_source = tag` | 60 | 60 | 60 |

Chính thức khác AST ở **63 bài, toàn bộ nằm trong 120 bài `model`**; trên 60 bài `tag`
cả ba ra **y hệt nhau** (0/60 khác) vì hồ sơ lấy 70% nhãn tag. Gộp 60 bài đó vào chỉ làm
loãng hiệu số, nên tập chính là **120 bài `model`** — trùng khít tập T4 n = 120 ở mục 51.4.

### 57.3 Kết quả — không cặp nào loại được 0

Bootstrap phân vị 5.000 lần, seed 42, hiệu số lấy theo cặp trên bài chung (mục 52.5).
Tâm nhóm dùng tâm riêng của từng cấu hình; chạy lại với tâm chung cho **kết quả giống
hệt tới 4 chữ số** ở phần hiệu số, nên chênh lệch không đến từ việc ước lượng lại tâm.

**Chấm từng cấu hình (120 bài `model`):**

| cấu hình | trục | ρ | CI 95% | MAE |
|---|---|---|---|---|
| Chính thức (12 Spotify) | valence | +0,3754 | [+0,190; +0,549] | 0,179 |
| Spotify + đồng-nghe | valence | +0,3626 | [+0,173; +0,531] | 0,189 |
| AST + đồng-nghe | valence | +0,3674 | [+0,174; +0,537] | 0,191 |
| Chính thức (12 Spotify) | energy | +0,5370 | [+0,369; +0,680] | 0,169 |
| Spotify + đồng-nghe | energy | +0,5467 | [+0,408; +0,669] | 0,167 |
| **AST + đồng-nghe** | energy | **+0,5667** | [+0,415; +0,692] | 0,166 |

**Bootstrap hiệu số ρ (120 bài `model`):**

| A − B | trục | hiệu ρ | CI 95% | loại được 0 |
|---|---|---|---|---|
| AST − chính thức | valence | −0,0081 | [−0,168; +0,139] | ✗ |
| AST − chính thức | energy | +0,0297 | [−0,151; +0,216] | ✗ |
| đồng-nghe − chính thức | valence | −0,0129 | [−0,188; +0,155] | ✗ |
| đồng-nghe − chính thức | energy | +0,0097 | [−0,133; +0,161] | ✗ |
| AST − đồng-nghe | valence | +0,0048 | [−0,188; +0,202] | ✗ |
| AST − đồng-nghe | energy | +0,0200 | [−0,143; +0,179] | ✗ |

Chạy lại trên đủ 180 bài: hiệu số còn nhỏ hơn (|Δρ| ≤ 0,019), vẫn **không cặp nào loại
được 0** — đúng như dự đoán ở 57.2, thêm 60 bài giống hệt nhau chỉ làm loãng.

### 57.4 Đọc kết quả này thế nào cho đúng

Chỗ dễ đọc sai nhất: **đây không phải "gold không dùng được"**, mà là một con số có nội
dung.

1. **Chênh macro-F1 khổng lồ không chuyển thành chênh đo được trên nhãn người.**
   Macro-F1 đi từ 0,5634 lên 0,7273 (+29,1% tương đối). Trên tọa độ người chấm, chênh
   lệch lớn nhất quan sát được là **+0,030 ρ** ở trục energy. Hai con số lệch nhau hai
   bậc độ lớn.

2. **Vì sao hợp lý:** macro-F1 đo khả năng khớp **nhãn sinh từ tag**. Bản `ast` +
   đồng-nghe có thêm phiếu đồng-nghe ALS, mà nhãn đích lại cũng sinh từ tag — nên một
   phần mức tăng là học cách **tái tạo chính quy trình gán nhãn tag**, không phải học
   tâm trạng mà tai người nghe thấy. Khi đổi sang đáp án người chấm, phần đó biến mất.
   Đây là cùng một họ vấn đề với vai trò kép của `mood_pred` ở mục 35.6.

3. **Nhưng không được đọc thành "ba cấu hình như nhau".** Với n = 120, CI hiệu số rộng
   khoảng ±0,18 — nghiên cứu này chỉ phát hiện được chênh lệch lớn hơn ~0,18 ρ. Chênh
   thật có thể là 0, cũng có thể là 0,10 mà ta không thấy. Phát biểu đúng: **chênh thật
   (nếu có) nhỏ hơn hẳn mức mà macro-F1 gợi ý.**

4. **Hướng thì nhất quán.** AST dẫn ở trục energy trong cả 4 biến thể (+0,030 / +0,009
   tâm riêng, +0,030 / +0,009 tâm chung) và kém một chút ở valence (−0,008 / −0,017).
   Nhất quán về dấu, nhưng biên độ quá nhỏ để kết luận.

### 57.5 Quyết định

**Giữ nguyên cấu hình chính thức: LightGBM trên 12 đặc trưng Spotify.**

Lý do không đổi sang `ast` + đồng-nghe, xếp theo sức nặng:

- Phép phân xử công bằng **đã chạy** và **không cho bằng chứng** AST tốt hơn trên nhãn
  người (57.3).
- A2 từng cho AST **kém hơn** (−0,0115, CI loại 0 — mục 35.4), dù bằng một đề bài xê
  dịch nên không tính là bằng chứng chống AST.
- Chi phí đổi: trích AST cho toàn bộ 22.557 bài (~7,1 GB, ~1,9 h GPU), TV2 chạy lại
  nhánh gu, A2 chạy lại lần thứ ba.

Lợi ích duy nhất còn đứng vững của bản AST là **bỏ được phụ thuộc vào API đặc trưng
Spotify** — đáng giá về mặt kỹ thuật nhưng không phải lý do để đổi trong phạm vi đồ án.

### 57.6 Đã kiểm

- `tests/test_cham_cau_hinh_gold.py` — 11 test. Gồm hai test đối chứng: hai cấu hình gán
  y hệt nhau phải ra hiệu số đúng 0; một cấu hình gán ngẫu nhiên thì CI **phải** loại
  được 0 (chứng minh phép đo có khả năng phát hiện chênh lệch khi chênh lệch tồn tại
  thật — nếu không có test này thì "không loại được 0" có thể chỉ là code hỏng).
- Tâm riêng và tâm chung cho hiệu số trùng tới 4 chữ số → kết quả không phụ thuộc việc
  ước lượng lại tâm nhóm.
- Đầu ra: `data/processed/cham_cau_hinh_gold.csv` (24 dòng: 2 cách tâm × 2 tập × 6 cặp).
