# Ablation engagement cho mô hình gu

Đây là thí nghiệm **validation-only** trên `train.csv`, không mở `test.csv`. Mỗi user giữ 85% tương tác làm inner-train và 15% làm validation. Ba tín hiệu proxy được tính lại trên inner-train sau khi chia. Một số bài validation có thể không có trong catalogue inner-train và được đếm riêng.

## Các biến thể

- Popularity, ALS binary, ALS log-playcount.
- Proxy đủ ba tín hiệu: log playcount chặn 60, percentile playcount trong lịch sử user, playcount tương đối so với trung bình của track trong inner-train. Tỉ lệ lớn hơn hoặc bằng 2 được chặn về 1.
- Ba biến thể lần lượt bỏ từng tín hiệu; trọng số còn lại được chuẩn hóa về tổng 1. Vì vậy đây là ablation phân bổ lại trọng số, không phải giữ nguyên đóng góp từng tín hiệu.

Proxy sử dụng trọng số tương đối 0,4/0,2/0,2 rồi chuẩn hóa; confidence là `1 + 10 * log1p(playcount) * (0.5 + proxy_score)`. Hai file dữ liệu không chứa thông tin nghệ sĩ nên không thể tính lại `artist_evidence`. Công thức từng tín hiệu cũng không được cung cấp đầy đủ: **không gọi đây là ablation chính xác của bốn tín hiệu Thy**. Cần Music Info (track_id, artist) và code preprocessing gốc để tái tạo đủ bốn tín hiệu.

## Cách chạy PowerShell

Trong `han_music_starter`, chạy:

```powershell
$env:OPENBLAS_NUM_THREADS=1
.\.venv\Scripts\python.exe -m src.ablate_engagement --train "C:\Users\Hp X2 G3\Downloads\datads300\train.csv" --max-train-users 10000 --eval-users 2000 --factors 32 --iterations 8 --out runs\ablation_proxy_10k_01
```

Dùng tên output mới nếu thư mục trên đã tồn tại và không rỗng. `validation_metrics.csv` chứa kết quả; `bootstrap_comparisons.csv` chứa hiệu NDCG@10 và khoảng tin cậy bootstrap 95% ghép cặp theo user. `manifest.json` ghi thiết lập. Kết quả là thăm dò: chọn nhiều biến thể trên cùng validation có thể dẫn tới quá khớp validation. CI không chứng minh tương đương khi bao gồm 0; cần thiết kế equivalence test có ngưỡng nếu muốn kết luận tương đương.

**So sánh lịch sử:** chương trình cũ chia validation và một phần test nội bộ, sau đó bỏ phần test nội bộ. Chương trình mới giữ phần train còn lại nên kết quả không phải so sánh ghép cặp với báo cáo cũ. Các feature engagement cũ được tính trước validation split nên có nguy cơ rò rỉ; không diễn đạt chênh 1,8% cũ là kết luận chắc chắn.

Tập test chính thức từng được xem nhiều lần trong dự án, do đó báo cáo rõ đây không còn là test hoàn toàn chưa từng được xem; không dùng nó cho vòng chọn biến thể này.
