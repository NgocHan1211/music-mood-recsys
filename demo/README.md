# Moodwave — Demo gợi ý nhạc DS300

## Bản web có tài khoản, cơ sở dữ liệu và mô hình ALS

Mở terminal tại thư mục gốc của repo, nơi có thư mục `demo`, rồi chạy:

```powershell
python -m demo.backend.server
```

Mở **http://127.0.0.1:8000** trên trình duyệt. Chọn **Tạo tài khoản**, nhập email và mật khẩu từ 8 ký tự. **Trang chủ** có playlist mood, tuyển tập nghệ sĩ và các bài được phát nhiều trong 7 ngày gần đây trên Moodwave. Dùng thanh tìm kiếm để tìm tên bài hoặc nghệ sĩ. Vào **Theo tâm trạng** để kéo mood và đổi gợi ý. Mở **Lịch sử nghe** để xem các preview đã phát. Khi có lượt nghe thuộc catalogue ALS, thanh **Cân bằng gợi ý** dùng lịch sử đó để cá nhân hóa. Nhấn Ctrl+C để dừng server. Nếu máy báo thiếu NumPy hoặc pandas, cài bằng `python -m pip install numpy pandas`.

Danh mục mẫu chưa có tên album phát hành và ảnh bìa gốc. Mục album trình bày các tuyển tập gom theo nghệ sĩ, còn playlist gom bài theo nhóm mood dự đoán. Mục đang hot tổng hợp số lượt phát preview từ mọi tài khoản trên bản cài này. Tài khoản mới bắt đầu với lịch sử rỗng. Mật khẩu được băm, phiên có hạn và lịch sử nghe chi tiết chỉ trả về cho chính tài khoản đó.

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

**Dùng mô hình của nhóm.** Checkout hiện thiếu dữ liệu huấn luyện và artifact ALS chính thức. Ở chế độ mặc định, backend huấn luyện ALS thật trên lịch sử **mô phỏng**, gắn với 180 bài mẫu thực để trình diễn end-to-end. Khi có artifact `als_model.npz` do runner của repo xuất, có thể nạp bằng:

```powershell
python -m demo.backend.server --als-model reports/results/taste_repro/als_model.npz --mood-profiles mood-model/data/processed/track_mood.parquet --mood-centroids mood-model/data/processed/mood_centroids.json
```

Hai tùy chọn mood được dùng khi có artifact. Nếu bỏ chúng, hệ thống dùng tâm mood trong báo cáo và hồ sơ rút gọn của 180 bài. Danh sách kết quả dựa trên các bài mẫu có mặt trong factor ALS. Có thể tạo artifact gu từ dữ liệu chính thức bằng [runner của nhóm](../docs/RUN_REAL_TASTE_MODEL.md). Cơ sở dữ liệu chỉ phục vụ trên loopback và nằm trong thư mục đã được Git ignore.

## Bản HTML tĩnh trước đó

Mở [index.html](index.html) trực tiếp bằng trình duyệt. Các thao tác xếp hạng chạy trong trang và không cần cài Python hay khởi động máy chủ. Nghe thử và mở Spotify cần kết nối mạng.

## Trình bày demo

1. Kéo điểm trên bảng tâm trạng hoặc chỉnh hai thanh **Sắc thái** và **Năng lượng**. Danh sách 8 bài cập nhật ngay. Có thể dùng các nút chọn nhanh để chuyển giữa năm nhóm.
2. Bấm nút phát cạnh bài để nghe đoạn preview. Nếu nguồn preview không tải được, dùng **Mở Spotify** ngay trên trình nghe.
3. Bấm **♡** ở một vài bài. Thanh **Cân bằng gợi ý** sẽ bật. Kéo từ 0% tới 100% gu để thấy thứ tự đổi giữa ưu tiên tâm trạng và ưu tiên các bài tương tự bài đã thích. Các bài đã thích được bỏ khỏi danh sách ứng viên. Dùng **Xóa bài đã thích** để bắt đầu lại.

## Dữ liệu và xếp hạng

- `catalogue.js` chứa 180 bài từ cặp CSV gán nhãn trong `mood-model/annotation/`. Ghép theo `item_id` để lấy tên, nghệ sĩ, URL nghe thử, tọa độ valence–energy, nhóm dự đoán và confidence. Mẫu được phân tầng cho nghiên cứu mood nên phân bố của nó khác catalogue chính thức.
- Điểm mood dùng công thức trong `mood-model/src/mood/api.py`: 60% mức khớp phân phối mood, 40% độ gần Euclid với điểm người dùng chọn, σ = 0,15. Demo dựng Gaussian từ các thống kê làm tròn trong phần T4 của báo cáo. Mỗi bài trong mẫu chỉ có xác suất của nhóm đứng đầu, nên phần xác suất còn lại được chia đều cho bốn nhóm khác.
- Checkout thiếu factor ALS đã huấn luyện và hồ sơ xác suất đầy đủ. Điểm gu của demo lấy độ giống cao nhất với các bài đã thích, dựa trên nghệ sĩ hoặc tỷ lệ tag chung. Lượt thích lưu trong bộ nhớ của trang, xóa khi tải lại. Khi chưa có lượt thích, demo xếp theo mood.
- Mỗi nhánh điểm được chuẩn hóa trong tập ứng viên. Điểm cuối bằng `α × gu + (1−α) × mood`, với α lấy từ thanh cân bằng. Đây là bản trình diễn tương tác trên mẫu 180 bài. Các chỉ số G1 và A2 trong báo cáo đến từ pipeline đánh giá riêng.

Tạo lại danh mục mẫu từ thư mục gốc bằng `python demo/export_catalogue.py`. Script chỉ dùng thư viện chuẩn Python.
