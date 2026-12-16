"""Kiểm bộ rút đoạn điệp khúc và việc nhúng lời vào phiếu HTML.

Không test phần gọi mạng: `tai_mot_bai` phụ thuộc lrclib.net nên test sẽ giòn và
chậm. Phần đáng kiểm là `tach_chorus` — chỗ duy nhất máy *suy luận* chứ không
chỉ chép, và là chỗ nếu sai thì người chấm đọc nhầm đoạn.
"""
from __future__ import annotations

import json

import pytest

from src.mood.fetch_lyrics import HAU_TO, _chuan, danh_sach_bai, tach_chorus
from src.mood.make_label_tool_v2 import build_html, load_lyrics, load_tracks

CO_NHAN = """[Verse 1]
Dòng mở đầu không lặp
Dòng thứ hai cũng vậy

[Chorus]
Đây là điệp khúc
Hai câu là đủ

[Verse 2]
Một đoạn khác hẳn
"""

KHOI_LAP = """Mở bài một
Mở bài hai

Điệp khúc dòng A
Điệp khúc dòng B

Đoạn giữa khác

Điệp khúc dòng A
Điệp khúc dòng B
"""

KHONG_LAP = """Dòng một
Dòng hai
Dòng ba
Dòng bốn
Dòng năm
Dòng sáu
"""


def test_lay_dung_khoi_sau_nhan_chorus():
    ch, cach = tach_chorus(CO_NHAN)
    assert ch == "Đây là điệp khúc\nHai câu là đủ"
    assert "nhãn" in cach
    # Không được nuốt sang [Verse 2].
    assert "Một đoạn khác hẳn" not in ch


def test_khoi_lap_lai_duoc_chon_ke_ca_khi_khong_co_nhan():
    ch, cach = tach_chorus(KHOI_LAP)
    assert ch == "Điệp khúc dòng A\nĐiệp khúc dòng B"
    assert "2 lần" in cach
    assert "Đoạn giữa khác" not in ch


def test_khong_co_doan_lap_thi_tra_rong_chu_khong_doan_bua():
    ch, cach = tach_chorus(KHONG_LAP)
    assert ch == ""
    assert "không tìm thấy" in cach


def test_khong_co_dong_trong_van_tim_duoc_bang_cua_so_truot():
    # Lời dán liền một mạch (nguồn hay trả kiểu này), không có khối nào cả.
    loi = "\n".join(["a một", "a hai", "lặp X", "lặp Y", "b ba", "lặp X", "lặp Y", "b bốn"])
    ch, cach = tach_chorus(loi)
    assert ch == "lặp X\nlặp Y"
    assert "cụm 2 dòng" in cach


def test_so_trung_bo_qua_dau_cau_va_hoa_thuong():
    # Cùng một câu hát nhưng nguồn viết khác dấu câu ở lần lặp thứ hai.
    loi = "Mở đầu\n\nOh, baby!\nCome back\n\nGiữa bài\n\nOh baby\ncome back...\n"
    ch, cach = tach_chorus(loi)
    assert ch in ("Oh, baby!\nCome back", "Oh baby\ncome back...")
    assert "2 lần" in cach


def test_chuan_hoa_bo_dau_cau():
    assert _chuan("Oh, Baby!") == _chuan("oh baby")
    assert _chuan("don’t  stop") == "don't stop"


@pytest.mark.parametrize(
    "ten,mong",
    [
        ("Creep - Remastered 2011", "Creep"),
        ("Hey Jude (Remastered)", "Hey Jude"),
        ("Song - Live at Wembley", "Song"),
        ("Alone (feat. Someone)", "Alone"),
        ("Tên bài bình thường", "Tên bài bình thường"),
        # Không được cắt nhầm dấu gạch là một phần của tên bài.
        ("Love - Hate", "Love - Hate"),
    ],
)
def test_cat_hau_to_phat_hanh(ten, mong):
    assert (HAU_TO.sub("", ten).strip() or ten) == mong


def test_gom_bai_khong_trung_tu_nhieu_phieu(tmp_path):
    chung = "item_id,link_nghe_30s,link_spotify,ten_bai,nghe_si\n"
    (tmp_path / "nhan_a_v2.csv").write_text(
        chung + "B001,u,s,Bài Một,NS A\nB002,u,s,Bài Hai,NS B\n", encoding="utf-8")
    (tmp_path / "nhan_b_v2.csv").write_text(
        chung + "B009,u,s,Bài Hai,NS B\nB010,u,s,Bài Một,NS A\n", encoding="utf-8")
    (tmp_path / "hieu_chuan_20_bai.csv").write_text(
        chung + "C001,u,s,Bài Ba,NS C\n", encoding="utf-8")

    bai = danh_sach_bai(tmp_path)
    # Ba người cùng tập bài, chỉ khác thứ tự → chỉ được tải một lần mỗi bài.
    assert sorted(bai) == [("Bài Ba", "NS C"), ("Bài Hai", "NS B"), ("Bài Một", "NS A")]


def _phieu(tmp_path):
    p = tmp_path / "nhan_x_v2.csv"
    p.write_text(
        "item_id,link_nghe_30s,link_spotify,ten_bai,nghe_si,valence,energy,"
        "lyrics_chorus,chorus_trich,nghe_duoc,ghi_chu\n"
        "B001,u1,s1,Bài Có Lời,NS A,,,,,,\n"
        "B002,u2,s2,Bài Thiếu,NS B,,,,,,\n",
        encoding="utf-8",
    )
    return p


def test_nhung_loi_dung_bai_va_bai_thieu_thi_de_rong(tmp_path):
    kho = {
        "Bài Có Lời\tNS A": {
            "loi": "x\n\ny\ny", "chorus": "y\ny",
            "cach_chorus": "khối lặp lại 2 lần", "khong_loi": False,
            "cach_tim": "khớp chính xác",
        }
    }
    t = load_tracks(_phieu(tmp_path), kho)
    assert t[0]["chorus"] == "y\ny" and t[0]["loi"].startswith("x")
    # Bài không có trong kho phải để rỗng, tuyệt đối không mượn lời bài khác.
    assert t[1]["loi"] == "" and t[1]["chorus"] == ""
    assert t[1]["cach_tim"] == "chưa tải kho lời"


def test_khong_co_kho_loi_van_sinh_duoc_phieu(tmp_path):
    t = load_tracks(_phieu(tmp_path), load_lyrics(tmp_path / "khong_ton_tai.json"))
    assert len(t) == 2 and all(x["loi"] == "" for x in t)
    html = build_html(t, "tiêu đề", "main")
    assert "B001" in html


def test_phieu_van_khong_lo_bai_neo_sau_khi_them_loi(tmp_path):
    """Thêm cột lời không được kéo theo cột nào tố cáo bài nào là neo."""
    t = load_tracks(_phieu(tmp_path), {})
    assert set(t[0]) == {"id", "url", "sp", "name", "artist",
                         "loi", "chorus", "cach_chorus", "khong_loi", "cach_tim"}


def test_loi_duoc_nhung_that_vao_html_khong_can_mang(tmp_path):
    kho = {"Bài Có Lời\tNS A": {
        "loi": "câu một\ncâu hai", "chorus": "câu hai",
        "cach_chorus": "cụm 2 dòng lặp lại 2 lần", "khong_loi": False,
        "cach_tim": "khớp chính xác"}}
    html = build_html(load_tracks(_phieu(tmp_path), kho), "t", "main")
    assert "câu một" in html and "câu hai" in html
    # Và không còn đẩy người chấm ra trang tìm kiếm cho bài đã có lời.
    assert "lyrics chorus" not in html


def test_json_nhung_vao_html_phai_doc_lai_duoc(tmp_path):
    """Lời có dấu nháy, xuống dòng, ký tự lạ — phải không phá cú pháp JS."""
    kho = {"Bài Có Lời\tNS A": {
        "loi": 'don\'t "stop" <b>me</b>\nnow\\yeah', "chorus": "now",
        "cach_chorus": "x", "khong_loi": False, "cach_tim": "y"}}
    html = build_html(load_tracks(_phieu(tmp_path), kho), "t", "main")
    i = html.index("const TRACKS =")
    doan = html[html.index("[", i):html.index("\n", html.index("[", i))].rstrip(";")
    lai = json.loads(doan)
    assert lai[0]["loi"] == 'don\'t "stop" <b>me</b>\nnow\\yeah'


# --- Hai ca dưới đây là lỗi tìm ra khi mở phiếu thật ra xem, không phải ca bịa ---

def test_chon_hook_lap_nhieu_chu_khong_chon_kho_lap_nguyen_van():
    """Bài thật: "Free Your Mind" (En Vogue).

    Hook lặp 9 lần nhưng mỗi lần xuống dòng một kiểu, nên so trùng NGUYÊN KHỐI
    đếm được ít và thua một khổ phụ lặp đúng 2 lần. Phải chấm điểm khối theo độ
    lặp của từng dòng mới ra đúng điệp khúc.
    """
    loi = "\n".join([
        "Khổ phụ dòng A", "Khổ phụ dòng B", "",
        "Hook một", "Hook hai", "",
        "Khổ phụ dòng A", "Khổ phụ dòng B", "",   # lặp nguyên văn 2 lần
        "Hook một, hook hai",                      # cùng nội dung, khác cách ngắt dòng
        "Hook một", "", "Hook một", "Hook hai", "",
        "Hook một", "Hook hai",
    ])
    ch, cach = tach_chorus(loi)
    assert "Hook" in ch and "Khổ phụ" not in ch
    # Số lần báo ra phải là độ lặp thật của dòng tiêu biểu, không phải 2.
    assert "2 lần" not in cach


def test_khoi_qua_dai_khong_duoc_goi_la_diep_khuc():
    """Khối 15 dòng là cả một đoạn, không phải chorus — phải rơi xuống nấc cửa sổ."""
    dai = [f"dòng dài {i}" for i in range(15)]
    loi = "\n".join(dai + [""] + dai + ["", "ngắn một", "ngắn hai", "", "ngắn một", "ngắn hai"])
    ch, cach = tach_chorus(loi)
    assert len(ch.split("\n")) <= 12
    assert "dòng dài" not in ch
    assert ch == "ngắn một\nngắn hai"


def test_nhan_chorus_cung_phai_chiu_tran_do_dai():
    loi = "[Chorus]\n" + "\n".join(f"dòng {i}" for i in range(20))
    ch, _ = tach_chorus(loi)
    assert len(ch.split("\n")) <= 12 if ch else True
