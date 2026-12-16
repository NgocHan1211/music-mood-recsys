# Hướng dẫn gán nhãn tâm trạng v2 — Thang 1–5 theo 3 trục (Valence · Energy · Lời Chorus)

**Đọc hết trang này trước buổi hiệu chuẩn 20 bài và trước khi mở file gán nhãn.** Mất khoảng 10 phút.

---

## 1. Vì sao chuyển sang cách gán v2

Ở vòng 1 (gán 1 trong 6 nhóm rời `vui`, `buon`, `thu_gian`, `nang_dong`, `cang_thang`, `khong_ro`), hai người gán chỉ đạt Cohen's $\kappa = 0,1819$ (125/180 bài tranh chấp). Phân tích nguyên nhân cho thấy:
- Không phải do gán ẩu, mà do **lệch hiệu chuẩn trục năng lượng** (một người nghe cùng một bài là mạnh hơn người kia với tỷ lệ 57:16) và **ranh giới tên nhóm mơ hồ** giữa 5 nhãn.
- Trên chính hai trục cơ bản, hai người nhất trí tốt hơn hẳn ($\kappa = 0,414$ ở năng lượng và $0,354$ ở sắc thái).

Vì vậy, vòng 2 chuyển sang **chấm điểm thang 1–5 trên 3 trục độc lập**:
1. **`valence`** — sắc thái cảm xúc của **âm thanh/giai điệu** (tiêu cực ↔ tích cực).
2. **`energy`** — cường độ/năng lượng của **âm thanh** (yên tĩnh ↔ dữ dội).
3. **`lyrics_chorus`** — sắc thái cảm xúc của **lời bài hát (đoạn điệp khúc / chorus)** (tiêu cực ↔ tích cực, hoặc `NA`).

Lợi ích:
- **Dễ chấm và trực quan hơn:** không phải ép một bài nằm giữa ranh giới vào duy nhất 1 tên nhóm.
- **Tách bạch nhạc và lời:** không còn bối rối với các bài *"nhạc vui nhưng lời buồn"* (hoặc ngược lại).
- **Đo đồng thuận theo khoảng sai số:** chênh 1 bậc (ví dụ `3` và `4`) được coi là hợp lý, và lệch thang đo cá nhân có thể chẩn đoán/chuẩn hóa được bằng thống kê.
- **Khớp thẳng với mô hình:** điểm `valence` và `energy` quy đổi trực tiếp về $[0, 1]$ để so với không gian tâm trạng và hàm `group_probabilities(v, e)` của hệ thống.

---

## 2. Bốn quy tắc bắt buộc (giữ tính mù)

1. **Nghe âm thanh trước, đọc lời sau.** Phát ít nhất **20 giây** đoạn preview 30s rồi chấm `valence` và `energy` **trước khi** đọc lời chorus. Điều này tránh để nội dung lời làm lệch cảm nhận về giai điệu. Trang HTML **che lời cho tới khi bạn nghe đủ 20 giây** (hoặc đã chấm xong cả `valence` lẫn `energy`) — khoá này là nhắc nhở, không phải rào chắn, vẫn có nút mở sớm cho trường hợp link preview hỏng.
2. **Lời bài hát đã nhúng sẵn trong trang, không cần ra Google.** Mỗi bài hiện sẵn đoạn điệp khúc (kèm nút xem lời đầy đủ), tải trước từ lrclib.net nên trang chạy ngoại tuyến. **TUYỆT ĐỐI KHÔNG** xem tag Last.fm, thể loại (genre), nhãn mood trên Spotify/AllMusic, bình luận người nghe, và **không hỏi ChatGPT/LLM** bài này thuộc tâm trạng gì. Việc bỏ nút Google còn có lợi phụ về phương pháp: trang kết quả Google thường hiện ngay genre và nhãn mood — đúng thứ quy tắc này cấm nhìn.
3. **Không bàn bạc khi đang chấm phiếu chính thức.** Chỉ thảo luận trong **buổi hiệu chuẩn 20 bài** ban đầu. Sang phiếu chính thức (`B001`–`B192`), mỗi người chấm hoàn toàn độc lập cho đến khi nộp file.
4. **Không mở file đáp án máy.** Tuyệt đối không mở `annotation/KEY_KHONG_MO_TRUOC_KHI_GAN.csv` (và `PHAN_QUYET_KEY_KHONG_MO.csv` nếu có) cho đến khi toàn bộ đợt gán kết thúc.
5. **Không mở `annotation/v2/NEO_KEY_KHONG_MO.csv`.** File này ghi bài nào là bài neo ẩn và đáp án đồng thuận của nó. Mở trước khi nộp phiếu là neo mất sạch tác dụng đo.

---

## 3. Thang điểm chi tiết 1–5 cho từng trục

### Trục 1: `valence` — Sắc thái cảm xúc của âm nhạc (CHỈ nghe nhạc, bỏ qua nghĩa lời)

Hỏi bản thân: *"Nếu mình không hiểu ngôn ngữ bài này, chỉ nghe hòa âm, giai điệu và sắc thái giọng hát, âm thanh này nghe tối/đau buồn/giận dữ hay sáng/tươi vui?"*

| Điểm | Nhãn mức | Mô tả cảm giác & dấu hiệu âm thanh |
|---:|---|---|
| **1** | Rất tiêu cực | Rất tối, u ám, đau đớn, tuyệt vọng, giận dữ hoặc đe dọa rõ rệt. Hợp âm thứ/nghịch nặng, giọng gào gắt hoặc rên rỉ u sầu. |
| **2** | Hơi tiêu cực | Hơi buồn, man mác, trầm lắng, hoài niệm buồn, hoặc hơi căng/lạnh. Nghiêng về tối nhưng không quá cực đoan. |
| **3** | Trung tính / Pha trộn | Không rõ vui hay buồn; nghiêm túc, đều đều, máy móc, mơ màng, hoặc vừa có nét sáng vừa có nét tối cân bằng nhau. |
| **4** | Hơi tích cực | Dễ chịu, ấm áp, tươi sáng vừa phải, lạc quan nhẹ, nghe thấy thoải mái hoặc phấn chấn nhẹ. |
| **5** | Rất tích cực | Rất tươi sáng, rạng rỡ, hân hoan, vui vẻ rõ rệt, dễ khiến người nghe mỉm cười hoặc cảm thấy bùng nổ niềm vui. |

> **Lưu ý quan trọng:** `valence` **KHÔNG** phụ thuộc độ to hay tốc độ. Một bài acoustic chậm rãi, êm ái, ấm áp vẫn có thể là `valence = 4`. Một bài rock/metal trống dồn cực mạnh mang sắc thái đau khổ hoặc hung hãn vẫn là `valence = 1` hoặc `2`.

---

### Trục 2: `energy` — Cường độ & năng lượng âm thanh

Hỏi bản thân: *"Âm thanh này có cường độ vật lý và mức độ thúc đẩy/kích hoạt cao đến đâu?"* (Đây là trục từng lệch hệ thống nhiều nhất ở vòng 1 — hãy neo thật kỹ trong buổi hiệu chuẩn 20 bài).

| Điểm | Nhãn mức | Mô tả cảm giác & dấu hiệu âm thanh |
|---:|---|---|
| **1** | Rất thấp (Yên tĩnh) | Rất chậm, thưa nhạc cụ, nhẹ nhàng, êm ả (piano/guitar mộc chậm, ambient, ballad rất nhẹ). Nghe có thể nằm thư giãn hoặc ngủ. |
| **2** | Thấp (Êm / Vừa nhẹ) | Nhịp chậm–vừa, âm lượng ôn hòa, có trống/nhịp nhẹ nhưng không thúc ép. Phù hợp ngồi làm việc, uống cà phê. |
| **3** | Trung bình | Nhịp rõ ràng, đều đặn, phối khí đầy đủ mức phổ thông (pop/indie/R&B tốc độ vừa). Không quá êm nhưng cũng chưa dồn dập. |
| **4** | Cao (Mạnh / Sôi động) | Nhịp nhanh hoặc beat mạnh, âm thanh dày, rõ lực đẩy, tạo cảm giác muốn gõ nhịp, vận động hoặc bị cuốn đi (dance, pop-rock, hip-hop mạnh). |
| **5** | Rất cao (Dữ dội / Bùng nổ) | Rất dày, rất gắt hoặc dồn dập liên tục; trống/bass đánh cực mạnh, guitar méo tiếng nặng, gào thét hoặc EDM cao trào cực đại. Nghe liên tục lâu sẽ thấy căng/mệt. |

> **Lưu ý chống lệch hiệu chuẩn:**
> - Nếu một bài chỉ có nhịp pop/rock bình thường, hãy để ở mức **3**, đừng đẩy lên 4–5.
> - Để dành mức **5** cho những bài thực sự dày, gắt, bùng nổ mạnh; để dành mức **1** cho những bài thực sự rất êm, thưa, yên tĩnh.

---

### Trục 3: `lyrics_chorus` — Sắc thái cảm xúc của lời bài hát (trích đoạn Chorus)

Chỉ chấm trục này **SAU KHI** đã chấm xong `valence` và `energy`. Tập trung vào **đoạn điệp khúc (Chorus)** — phần lặp lại và mang thông điệp cảm xúc chính của bài.

| Điểm | Nhãn mức | Nội dung cảm xúc của đoạn Chorus |
|---:|---|---|
| **1** | Rất tiêu cực | Đau khổ sâu sắc, tan vỡ, tuyệt vọng, căm ghét, giận dữ, bạo lực, tự hủy hoại, mất mát nặng nề. |
| **2** | Hơi tiêu cực | Buồn bã, cô đơn, nuối tiếc, nhớ nhung, lo âu, bất mãn, mỉa mai/châm biếm tối màu. |
| **3** | Trung tính / Kể chuyện | Mô tả sự việc, triết lý, trừu tượng, lời rời rạc/chơi chữ, hoặc xen lẫn cả tích cực lẫn tiêu cực cân bằng nhau. |
| **4** | Hơi tích cực | Ấm áp, yêu thương, hy vọng, động viên, vui vẻ nhẹ, tận hưởng khoảnh khắc. |
| **5** | Rất tích cực | Hạnh phúc tràn đầy, ăn mừng, tự tin rực rỡ, tình yêu nồng nhiệt tích cực, lạc quan mạnh mẽ. |
| **`NA`** | Không áp dụng | Dùng khi **không thể chấm lời** (xem quy tắc bên dưới). |

> **Đoạn chorus trên trang là do máy rút, có thể sai.** Máy tìm đoạn lặp lại nhiều
> nhất trong lời (ưu tiên nhãn `[Chorus]` nếu nguồn có sẵn, rồi tới khối cách nhau
> bằng dòng trống, cuối cùng là cụm 2–4 dòng lặp). Dòng chữ nhỏ cạnh tiêu đề ghi rõ
> máy dựa vào đâu. Thấy đáng ngờ thì bấm **lời đầy đủ** rồi tự chọn đoạn. Bài không
> có đoạn nào lặp (rap kể chuyện, post-rock) thì trang hiện thẳng lời đầy đủ.

#### Quy tắc xử lý ngoại lệ cho `lyrics_chorus`
1. **Nhạc không lời (instrumental):** ghi `NA` (và có thể ghi chú `"nhạc không lời"`).
2. **Không tìm thấy lời hoặc ngôn ngữ không hiểu** (và không dịch nhanh nghĩa chính được): ghi `NA`, **tuyệt đối không đoán mò từ tên bài**.
3. **Bài không có điệp khúc rõ ràng** (ví dụ: rap kể chuyện, post-rock ít lời, bài cấu trúc tự do): chấm theo **câu/đoạn lặp lại nhiều nhất** hoặc **đoạn lời nghe được trong 30 giây preview**. Nếu lời quá mơ hồ/ít ỏi → ghi `NA`.
4. **Nhạc và lời trái ngược nhau** (ví dụ: giai điệu rất tươi sáng nhưng chorus nói về chia tay/tuyệt vọng): **giữ nguyên sự tương phản đó!** Chấm `valence` cao (4–5) theo nhạc và `lyrics_chorus` thấp (1–2) theo lời, kèm ghi chú ngắn `"nhạc vui lời buồn"`.
5. **Cột `chorus_trich` (tùy chọn):** bấm nút **chép vào ô trích** là trang tự điền đoạn chorus đang hiện vào ô này, để người phán quyết đối chiếu sau này (không phải gõ tay).

---

## 4. Quy trình 3 bước

### Bước 1: Buổi hiệu chuẩn chung 20 bài (~45 phút, cả 3 người)
- Mở file **`annotation/v2/hieu_chuan_20_bai.html`** (hoặc `hieu_chuan_20_bai.csv`). File `.html` cũng không có trong git, nhận qua Drive/Zalo như phiếu chính.
- **20 bài hiệu chuẩn (`C001`–`C020`) nằm hoàn toàn NGOÀI 180 bài chính thức**, nên thảo luận thoải mái mà không làm lộ hay ảnh hưởng tập đánh giá 180 bài.
- Quy trình buổi họp:
  1. Nghe từng bài (hoặc làm theo từng cụm 5 bài), cả 3 người tự ghi nháp điểm `(valence, energy, lyrics_chorus)` trước khi nói.
  2. Giơ/đọc điểm cùng lúc. Bài nào có 2 người chênh **$\ge 2$ bậc** ở bất kỳ trục nào thì dừng lại 1–2 phút thảo luận *vì sao mình chấm mức đó*.
  3. Ghi lại các **mốc chuẩn nội bộ** thống nhất được (ví dụ: *"bài C004 là chuẩn energy = 2, bài C011 là chuẩn energy = 4"*) để giữ chung một thước đo trước khi tách ra làm độc lập.

### Bước 2: Chấm độc lập 192 bài (mỗi người một phiếu riêng)
- Mở **đúng phiếu mang tên mình**: `gan_nhan_v2_han.html`, `..._thy.html` hoặc `..._nhu.html`. Bấm đôi là chạy, không cần cài đặt, không cần mạng (lời bài hát đã nhúng sẵn trong file).

> **File này KHÔNG có trong git.** Phiếu nặng 312 KB vì nhúng lời 162 bài, mà lời bài
> hát có bản quyền nên nhóm quyết định không đẩy lên repo công khai. `git pull` sẽ
> **không** ra file — Như gửi tay qua Drive/Zalo. Tải về, đặt vào
> `mood-model/annotation/v2/` rồi mở. (Ai có môi trường chạy được thì tự dựng lại bằng
> `python -m src.mood.fetch_lyrics` rồi `python -m src.mood.make_label_tool_v2`.)
- Gõ tên mình vào ô **"tên bạn"** ở góc trên.
- Cứ khoảng 25–30 bài bấm **"Lưu file CSV"** một lần để sao lưu chắc chắn.
- Xong 192 bài, bấm **"Lưu file CSV"** để tải về `nhan_<tên>_v2.csv` và đặt vào thư mục `mood-model/annotation/v2/` (ghi đè file trống cùng tên).

> **Vì sao 192 chứ không phải 180, và vì sao ba phiếu khác thứ tự nhau**
>
> Trong phiếu có **12 bài neo ẩn** lấy từ buổi hiệu chuẩn, trộn lẫn vào 180 bài chính và **đánh lại mã `B001`–`B192`** nên nhìn không phân biệt được. Cả nhóm đã thống nhất điểm cho 12 bài đó rồi, nên chúng dùng để đo **mình có trôi khỏi thước chung giữa chừng hay không** — đặc biệt trục `energy`, trục đã lệch hệ thống ở vòng 1. Neo rải đều, cứ khoảng 16 bài có một bài.
>
> Ba người có **cùng tập mã nhưng khác thứ tự dòng**, nên không ai đối chiếu phiếu với nhau theo số dòng được. Vì vậy phải mở đúng phiếu tên mình; mở nhầm phiếu người khác là thứ tự sai hoàn toàn.
>
> **Đừng cố tìm xem bài nào là neo.** Biết rồi thì chính mình mất thước đo, và phần phương pháp của báo cáo mất theo.
- Nếu làm bằng Google Sheets/Excel: mở `mood-model/annotation/v2/nhan_<tên>_v2.csv`, điền đủ các cột sau và tải lại dạng CSV UTF-8:

| Cột | Bắt buộc? | Giá trị hợp lệ |
|---|---|---|
| `item_id`, `link_nghe_30s`, `link_spotify`, `ten_bai`, `nghe_si` | *(có sẵn)* | Không sửa |
| **`valence`** | Bắt buộc (khi `nghe_duoc = 1`) | `1`, `2`, `3`, `4`, `5` |
| **`energy`** | Bắt buộc (khi `nghe_duoc = 1`) | `1`, `2`, `3`, `4`, `5` |
| **`lyrics_chorus`** | Bắt buộc (khi `nghe_duoc = 1`) | `1`, `2`, `3`, `4`, `5`, hoặc `NA` |
| `chorus_trich` | Tùy chọn | 1–2 câu chorus đã dùng để chấm |
| **`nghe_duoc`** | Bắt buộc | `1` (nghe được) hoặc `0` (cả 2 link lỗi) |
| `ghi_chu` | Tùy chọn | Ghi chú ngắn nếu cần |

> Nếu cả link preview 30s và link Spotify đều lỗi: đặt `nghe_duoc = 0` và để trống `valence`, `energy`, `lyrics_chorus`.

### Bước 3: Phán quyết các bài chênh $\ge 2$ bậc (người thứ 3)
- Sau khi các người chấm nộp đủ phiếu, xuất danh sách **các bài/trục bị tranh chấp** (chênh $|s_1 - s_2| \ge 2$, hoặc một bên chấm số – một bên `NA` ở trục lời).
- Trộn ẩn ~20–25 bài chứng (lấy từ các bài 2 người đã đồng thuận) vào danh sách phán quyết để kiểm tra độ nhất quán của chính người phán quyết.
- Người thứ 3 chấm mù (không thấy tên người chấm, không thấy nhãn máy) cho các trục tranh chấp.

---

## 5. Quy định tính độ đồng thuận theo khoảng & Chốt nhãn Gold

Vì thang 1–5 có **thứ tự liên tục**, hai người chấm `3` và `4` gần nhau hơn nhiều so với `1` và `5`. Nhóm **không** đánh giá bằng tỷ lệ khớp chính xác tuyệt đối, mà kết hợp **hai lớp thước đo** tính riêng cho từng trục (`valence`, `energy`, `lyrics_chorus`):

### Lớp 1: Đồng thuận theo khoảng sai số (Within-$\pm 1$ Agreement) — trực quan & làm luật phán quyết

Với điểm của 2 người chấm $s_A, s_B \in \{1, 2, 3, 4, 5\}$ trên cùng một trục:

| Khoảng cách $\|s_A - s_B\|$ | Phân loại | Xử lý cho tập Gold |
|---|---|---|
| **$0$** | Khớp hoàn toàn (Exact) | **Chốt luôn:** $s_{\text{gold}} = s_A$ |
| **$1$** | **Đồng thuận theo khoảng (Within-$\pm 1$)** | **Chốt luôn (không cần phán quyết):** $s_{\text{gold}} = \dfrac{s_A + s_B}{2}$ |
| **$\ge 2$** | **Tranh chấp (Disagreement)** | Đưa sang **người thứ 3 phán quyết mù** ($s_C$). Khi có $s_C$: lấy **trung vị** $\text{median}(s_A, s_B, s_C)$ làm $s_{\text{gold}}$ (nếu $|s_C - s_A| \le 1$ hoặc $|s_C - s_B| \le 1$ thì bài có đa số 2/3 trong khoảng $\pm 1$). |
| Một bên số, một bên `NA` *(trục lời)* | Tranh chấp tính khả dụng | Người thứ 3 kiểm tra lại xem có lời chorus hợp lệ không để chốt. |

* **Ngưỡng đọc Within-$\pm 1$:** $\ge 80\%$ là tốt; $70\%$–$79\%$ là chấp nhận được (ghi chú hạn chế); $< 70\%$ cho thấy hai người vẫn dùng thước đo khác nhau.

### Lớp 2: Chỉ số thống kê chuẩn (chống ảo giác ngẫu nhiên)

Within-$\pm 1$ dễ hiểu nhưng có thể cao một cách giả tạo nếu cả hai người đều chỉ chấm quanh mức `3`. Vì vậy báo cáo **bắt buộc đi kèm** các chỉ số có hiệu chỉnh ngẫu nhiên (tính trên điểm gốc **trước** phán quyết):

1. **Quadratic Weighted Cohen's $\kappa$ ($\kappa_w$)** *(chỉ số chính cho 2 người chấm)*:
   $$\kappa_w = 1 - \frac{\sum_{i,j} w_{ij} O_{ij}}{\sum_{i,j} w_{ij} E_{ij}}, \quad w_{ij} = \frac{(i - j)^2}{(K - 1)^2} = \frac{(i - j)^2}{16}$$
   * Phạt rất nhẹ khi lệch 1 bậc ($w = 1/16 = 0,0625$), phạt tăng mạnh theo bình phương khi lệch 2, 3, 4 bậc ($4/16$, $9/16$, $16/16$).
   * **Ngưỡng diễn giải:** $< 0,20$ rất yếu · $0,21$–$0,40$ yếu · **$0,41$–$0,60$ trung bình (mức thực tế hay gặp cho cảm xúc nhạc)** · **$0,61$–$0,80$ tốt** · $> 0,80$ rất tốt.
2. **Krippendorff's $\alpha$ (thang ordinal / interval):**
   * Xử lý tự nhiên các ô `NA` ở trục `lyrics_chorus` và mở rộng trực tiếp khi có 3 người chấm.
3. **ICC (Intraclass Correlation) & Tương quan Spearman/Pearson ($r$):**
   * Đo mức độ đồng biến thứ hạng; nếu $r$ cao nhưng $\kappa_w$ thấp → dấu hiệu **lệch hiệu chuẩn thang đo** (một người chấm luôn cao hơn người kia ~1 bậc).
4. **Kiểm tra lệch hệ thống & Chuẩn hóa z-score (chẩn đoán):**
   * Tính độ lệch trung bình $\overline{s_A - s_B}$ và kiểm định Wilcoxon ghép cặp. Nếu có lệch hệ thống rõ rệt, có thể báo cáo thêm kết quả sau khi chuẩn hóa z-score theo từng người chấm ($z_{u,i} = (s_{u,i} - \mu_u)/\sigma_u$) như phân tích bổ trợ.

### Quy đổi tập Gold sang hệ thống mô hình
- Quy đổi `valence` và `energy` về đoạn $[0, 1]$:
  $$v_{\text{gold}} = \frac{\bar{v} - 1}{4}, \qquad e_{\text{gold}} = \frac{\bar{e} - 1}{4}$$
- Dùng $(v_{\text{gold}}, e_{\text{gold}})$ để đánh giá trực tiếp độ chính xác tọa độ và xác suất 5 nhóm qua `api.group_probabilities(v, e)` mà không phải ép người gán chọn tên nhóm.
- Trục `lyrics_chorus` được giữ riêng để phân tích tác động của lời bài hát và kiểm tra các ca mâu thuẫn nhạc–lời.
