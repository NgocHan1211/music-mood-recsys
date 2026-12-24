# Moodwave — Demo gợi ý nhạc DS300

## Bản web có tài khoản, cơ sở dữ liệu và mô hình ALS

Mở terminal tại thư mục gốc của repo, nơi có thư mục `demo`, rồi chạy:

```powershell
python -m demo.backend.server
```

Mở **http://127.0.0.1:8000** trên trình duyệt. Chọn **Tạo tài khoản**, nhập email và mật khẩu từ 8 ký tự. **Trang chủ** có playlist mood, tuyển tập nghệ sĩ và các bài được phát nhiều trong 7 ngày gần đây trên Moodwave. Dùng thanh tìm kiếm để tìm tên bài hoặc nghệ sĩ. Vào **Theo tâm trạng** để kéo mood và đổi gợi ý. Vào **Hành trình** để chọn tâm trạng đang có và tâm trạng muốn tới, rồi nhận một danh sách đi dần từ đầu này sang đầu kia. Mở **Lịch sử nghe** để xem các preview đã phát. Khi có lượt nghe thuộc catalogue ALS, thanh **Cân bằng gợi ý** dùng lịch sử đó để cá nhân hóa. Nhấn Ctrl+C để dừng server. Nếu máy báo thiếu NumPy hoặc pandas, cài bằng `python -m pip install numpy pandas`.

Danh mục mẫu chưa có tên album phát hành và ảnh bìa gốc. Mục album trình bày các tuyển tập gom theo nghệ sĩ, còn playlist gom bài theo nhóm tâm trạng suy từ **tọa độ bộ nhãn người gán Gold v3** (tệp vẫn giữ tên `mood_gold_v2.csv` theo lịch sử phiên bản; xem mục Dữ liệu và xếp hạng). Vì gold nén về giữa thang nên năm playlist lệch nhau nhiều về số bài, khác hẳn mẫu phân tầng đều 36 bài/nhóm của nhãn máy. Mục đang hot tổng hợp số lượt phát preview từ mọi tài khoản trên bản cài này. Tài khoản mới bắt đầu với lịch sử rỗng. Mật khẩu được băm, phiên có hạn và lịch sử nghe chi tiết chỉ trả về cho chính tài khoản đó.

### Dữ liệu người dùng mô phỏng

Chạy từ thư mục gốc để thêm 20 tài khoản mẫu vào SQLite:

```powershell
python -m demo.backend.seed_users
```

Đăng nhập bằng `demo01@moodwave.test` hoặc `demo02@moodwave.test`, mật khẩu `MoodwaveDemo2026!`. Các tài khoản có lịch sử khác nhau từ bộ sinh mô phỏng của nhánh ALS. Lượt nghe mẫu nằm trong sáu ngày gần đây để có thể trình diễn mục **Đang hot**. Script chạy lại sẽ bỏ qua tài khoản đã tồn tại và giữ nguyên lịch sử hiện có. Có thể đổi số lượng bằng `--users`. Các tài khoản này dành cho demo cục bộ.

| Phần | Vị trí | Công nghệ |
|---|---|---|
| Frontend | `demo/frontend/` | HTML, CSS, JavaScript và Fetch gọi API |
| Backend | `demo/backend/server.py` | Python HTTP server và JSON API, phục vụ cục bộ |
| Cơ sở dữ liệu | `data/processed/moodwave.sqlite3` | SQLite, lưu tài khoản, phiên đăng nhập, bài hát và lượt nghe |
| Mô hình | `demo/backend/model.py`, `src/models.py` | Python, NumPy và ALS của repo |

Khi trình phát bắt đầu phát preview, frontend gửi lượt nghe lên backend. Khi kéo mood, frontend gửi valence, energy và α đến `/api/recommend`. Backend truy vấn lịch sử SQLite, dùng `ALS.fold_in()` tạo vector cho tài khoản từ các bài đã nghe, tính điểm gu với factor bài hát, rồi ghép với điểm mood. Tài khoản mới xếp theo mood. Link Spotify mở bài trên dịch vụ bên ngoài; lịch sử trong web ghi nhận các preview được phát trong trình nghe của demo.

**Nhánh tâm trạng dùng bộ nhãn người gán Gold v3; nhánh gu vẫn là ALS mô phỏng.** Tọa độ tâm trạng của 180 bài lấy từ `annotation/mood_gold_v2.csv` (tên tệp giữ theo lịch sử phiên bản) — điểm người nghe chấm, không phải máy đoán. Nhánh gu thì chưa có artifact ALS chính thức trong checkout, nên backend huấn luyện ALS thật trên lịch sử **mô phỏng** để trình diễn end-to-end; thanh **Cân bằng gợi ý** vì thế chỉ minh họa cơ chế, không phải số đánh giá.

Khi có artifact `als_model.npz` do runner của repo xuất, nạp bằng `--als-model <đường dẫn>`. Chưa có runner nào trong repo sinh sẵn file này — phải chạy [runner của nhóm](../docs/RUN_REAL_TASTE_MODEL.md) trước.

Để đối chiếu người với máy, đổi tọa độ về hồ sơ máy:

```powershell
python -m demo.backend.server --mood-profiles mood-model/data/processed/track_mood.parquet --mood-centroids mood-model/data/processed/mood_centroids.json
```

Lưu ý `valence`/`energy` trong `track_mood.parquet` là **đặc trưng gốc của Spotify** (hợp đồng `docs/data_contracts.md`), không phải đầu ra mô hình; phần mô hình đóng góp là vector xác suất `p_*`. Dòng trạng thái trên giao diện luôn ghi rõ đang chạy nguồn nào. Cơ sở dữ liệu chỉ phục vụ trên loopback và nằm trong thư mục đã được Git ignore.

## Bản HTML tĩnh trước đó

Mở [index.html](index.html) trực tiếp bằng trình duyệt. Các thao tác xếp hạng chạy trong trang và không cần cài Python hay khởi động máy chủ. Nghe thử và mở Spotify cần kết nối mạng.

## Trình bày demo

1. Kéo điểm trên bảng tâm trạng hoặc chỉnh hai thanh **Sắc thái** và **Năng lượng**. Danh sách 8 bài cập nhật ngay (bản có máy chủ trả 12 bài). Có thể dùng các nút chọn nhanh để chuyển giữa năm nhóm.
2. Bấm nút phát cạnh bài để nghe đoạn preview. Nếu nguồn preview không tải được, dùng **Mở Spotify** ngay trên trình nghe.
3. Bấm **Tạo hành trình** trong khung *Hành trình cảm xúc*. Chọn ví dụ Buồn → Vui, 8 bài. Danh sách đánh số từ 1 tới 8 và hình nhỏ phía trên vẽ đường đi trên mặt phẳng sắc thái–năng lượng. Kéo thanh số bài để đổi độ dài. Bấm lại nút đó để quay về gợi ý thường.
4. Bấm **♡** ở một vài bài. Thanh **Cân bằng gợi ý** sẽ bật. Kéo từ 0% tới 100% gu để thấy thứ tự đổi giữa ưu tiên tâm trạng và ưu tiên các bài tương tự bài đã thích. Các bài đã thích được bỏ khỏi danh sách ứng viên. Dùng **Xóa bài đã thích** để bắt đầu lại.

## Dữ liệu và xếp hạng

- `catalogue.js` chứa 180 bài dựng từ `annotation/mood_gold_v2.csv` ghép với `annotation/mood_gold_blind.csv` qua cột `ma_goc` để lấy URL nghe thử. Tọa độ `v`/`e` là `v_gold`/`e_gold`: điểm 1–5 của hai người gán nhãn, đã gộp, hiệu chuẩn và phán quyết theo hướng dẫn mục 5, quy về [0, 1]. Mẫu được phân tầng theo **nhãn máy** cho nghiên cứu mood nên phân bố của nó khác catalogue chính thức.
- `catalogue.js` **không còn** `mood_pred`, `mood_confidence` hay `tags`. Ba cột đó là đáp án và nguồn sinh nhãn của vòng gán nhãn; để lọt ra là hỏng phép đo. Trường `mood` hiện nay suy từ chính tọa độ người chấm.
- Điểm mood dùng công thức trong `mood-model/src/mood/api.py`: 60% mức khớp phân phối mood, 40% độ gần Euclid với điểm người dùng chọn, σ = 0,15 — khớp `configs/mood_config.yaml`. Xác suất 5 nhóm của mỗi bài tính bằng chính hỗn hợp Gaussian của `mood_space.group_probabilities` áp lên tọa độ gold, nên là vector thật chứ không còn dựng lại từ nhóm thắng.
- **Hành trình cảm xúc (T7).** Nội suy tuyến tính từ tâm nhóm A tới tâm nhóm B, gồm cả hai đầu mút; mỗi điểm lấy bài có `mood_score` cao nhất **chưa dùng**. Cùng thuật toán `mood-model/src/mood/journey.py`, và **không trộn điểm gu** — bước T7 trong module cũng chỉ xếp theo tâm trạng. Bản có máy chủ gọi `GET /api/journey?from=&to=&steps=`, số bước từ 2 tới 12.
- Hành trình chỉ trả về **điểm mục tiêu** trên đoạn thẳng, không trả tọa độ thật của từng bài: tọa độ bài là `v_gold`/`e_gold`, tức đáp án của vòng gán nhãn. Hình vẽ cũng chỉ vẽ đoạn thẳng đó.
- Tọa độ gold là bội của 0,125 (trung bình hai điểm 1–5 rồi quy về [0, 1]), nên **180 bài chỉ nằm trên 47 tọa độ khác nhau**; ô đông nhất có 13 bài (trước phán quyết cuối: 44 tọa độ, ô đông nhất 19 bài). Mỗi bước hành trình vì thế thường là một thế hòa, và bài được chọn trong nhóm hòa là tùy cách phá hòa. Cả hai bản đều phá hòa theo `track_id` tăng dần để cho cùng kết quả; `tests/test_demo_hai_ban_khop.py` chốt lại.
- Nhánh gu: bản có máy chủ dùng `ALS.fold_in()` trên lịch sử nghe trong SQLite. Bản tĩnh không có ALS nên chỉ so theo nghệ sĩ của các bài đã thích; lượt thích lưu trong bộ nhớ trang, xóa khi tải lại. Khi chưa có lượt thích, demo xếp theo mood.
- Mỗi nhánh điểm được chuẩn hóa trong tập ứng viên. Điểm cuối bằng `α × gu + (1−α) × mood`, với α lấy từ thanh cân bằng. Đây là bản trình diễn tương tác trên mẫu 180 bài. Các chỉ số G1 và A2 trong báo cáo đến từ pipeline đánh giá riêng.

Tạo lại danh mục mẫu từ thư mục gốc bằng `python demo/export_catalogue.py`. Script chỉ dùng thư viện chuẩn Python; nó đọc `mood_centroids.json` nếu có, nếu không thì dùng hằng số làm tròn trong RESULTS mục T4 và in rõ đã dùng nguồn nào.

> ⚠️ **`catalogue.js` chứa đáp án của vòng gán nhãn.** Tọa độ trong đó chính là điểm gold của 180 bài.
> Vòng gán nhãn **đã khóa sổ** nên file không còn làm hỏng phép đo nào đang chạy, nhưng nó vẫn nằm
> ngoài Git (`.gitignore` ở thư mục gốc). Dựng lại bất cứ lúc nào bằng `python demo/export_catalogue.py`.
> Nếu sau này mở thêm một vòng gán nhãn mới, **đừng gửi thư mục `demo/` cho người đang gán**.
