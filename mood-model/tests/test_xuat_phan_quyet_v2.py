"""Test cho bước xuất phiếu phán quyết v2.

Hai thứ phải khoá chặt:

1. **Luật xếp loại** đúng như `docs/huong_dan_gan_nhan_v2.md` mục 5 lớp 1 —
   nhất là ranh giới lệch 1 bậc (chốt) với lệch 2 bậc (phán quyết), và ca
   "một bên `NA` một bên số" mà `pd.to_numeric` sẽ nuốt mất.
2. **Tính mù của phiếu**: không còn mã gốc `B\\d{3}`, không còn điểm cũ, không
   còn tên người chấm, và **bài chứng trông y hệt bài tranh chấp** (nếu bài
   chứng lộ ra thì nó hết là bài chứng).
"""
from __future__ import annotations

import csv
import re

import pytest

from src.mood.build_label_set_v2 import TRUC
from src.mood.xuat_phan_quyet_v2 import (
    COT_PHIEU,
    chon_bai_chung,
    doc_o,
    doc_phieu_tho,
    dung_phieu,
    phan_loai_o,
    thong_ke_dong_thuan,
    xep_loai,
)


# --- Luật xếp loại ----------------------------------------------------------


@pytest.mark.parametrize(
    "diem, loai, gold",
    [
        ([3.0, 3.0], "chot", 3.0),            # khớp hoàn toàn
        ([3.0, 4.0], "chot", 3.5),            # trong ±1 -> trung bình, có .5
        ([4.0, 3.0], "chot", 3.5),            # thứ tự không đổi kết quả
        ([1.0, 2.0], "chot", 1.5),
        ([3.0, 5.0], "tranh_chap", None),     # đúng ngưỡng 2 bậc -> phán quyết
        ([1.0, 5.0], "tranh_chap", None),
        ([5.0, 1.0], "tranh_chap", None),
    ],
)
def test_hai_nguoi(diem, loai, gold):
    l, g, _ = xep_loai(diem)
    assert (l, g) == (loai, gold)


def test_ranh_gioi_1_va_2_bac():
    """Chỗ dễ sai nhất: 1 bậc chốt luôn, 2 bậc phải phán quyết."""
    assert xep_loai([2.0, 3.0])[0] == "chot"
    assert xep_loai([2.0, 4.0])[0] == "tranh_chap"


@pytest.mark.parametrize(
    "diem, loai, gold",
    [
        ([2.0, 3.0, 5.0], "chot", 3.0),       # cặp (2,3) trong ±1 -> trung vị
        ([1.0, 1.0, 5.0], "chot", 1.0),       # cặp (1,1) trong ±1 -> trung vị
        ([3.0, 3.0, 3.0], "chot", 3.0),
        ([1.0, 3.0, 5.0], "tranh_chap", None),  # không cặp nào trong ±1
    ],
)
def test_ba_nguoi(diem, loai, gold):
    l, g, _ = xep_loai(diem)
    assert (l, g) == (loai, gold)


def test_ba_nguoi_khong_cap_nao_gan_thi_trung_vi_khong_cuu_duoc():
    """1-3-5: trung vị là 3 nhưng không ai chấm gần 3 cả hai phía.

    Nếu lấy trung vị ở đây thì nhãn gold thành 3 dù hai trong ba người cho rằng
    bài này ở hẳn đầu kia của thang -> vẫn phải đưa người thứ tư/phán quyết.
    """
    loai, gold, cach = xep_loai([1.0, 3.0, 5.0])
    assert loai == "tranh_chap"
    assert gold is None
    assert "không cặp nào" in cach


def test_na_lan_voi_so_la_tranh_chap():
    loai, gold, cach = xep_loai([3.0, "NA"])
    assert loai == "tranh_chap_na"
    assert gold is None
    assert "NA" in cach


def test_ca_nhom_deu_na_thi_chot_na():
    loai, gold, _ = xep_loai(["NA", "NA"])
    assert (loai, gold) == ("chot", "NA")


def test_mot_nguoi_cham_thi_khong_so_duoc():
    assert xep_loai([3.0])[0] == "thieu"
    assert xep_loai([])[0] == "thieu"


# --- Đọc ô: `NA` khác ô trống ----------------------------------------------


def test_doc_o_phan_biet_na_voi_o_trong():
    assert doc_o({"lyrics_chorus": "NA", "nghe_duoc": "1"}, "lyrics_chorus") == "NA"
    assert doc_o({"lyrics_chorus": "", "nghe_duoc": "1"}, "lyrics_chorus") is None
    assert doc_o({"lyrics_chorus": "na", "nghe_duoc": "1"}, "lyrics_chorus") == "NA"


def test_doc_o_nghe_duoc_0_thi_bo_het_diem():
    """Người chấm bảo không nghe được thì điểm sót lại trong ô không tính."""
    hang = {"valence": "3", "energy": "4", "lyrics_chorus": "2", "nghe_duoc": "0"}
    assert all(doc_o(hang, t) is None for t in TRUC)


def test_doc_o_na_ngoai_truc_loi_thi_bao_loi():
    with pytest.raises(ValueError, match="lyrics_chorus"):
        doc_o({"valence": "NA", "nghe_duoc": "1"}, "valence")


@pytest.mark.parametrize("v", ["0", "6", "3.5", "x"])
def test_doc_o_ngoai_thang_thi_bao_loi(v):
    with pytest.raises(ValueError):
        doc_o({"valence": v, "nghe_duoc": "1"}, "valence")


# --- Dựng phiếu giả rồi chạy cả đường ống -----------------------------------


# Metadata giả KHÔNG được chứa chính mã `B\d{3}`, nếu không phép kiểm rò rỉ mã
# gốc sẽ bắt nhầm chính dữ liệu giả thay vì bắt lỗi thật của bộ sinh phiếu.
def _ten(ma: str) -> str:
    return f"Khuc so {ma[1:]}"


def _hang(ma, v, e, l, nghe_duoc="1"):
    return {
        "item_id": ma,
        "link_nghe_30s": f"https://p.scdn.co/mp3-preview/{ma[1:]}ab",
        "link_spotify": f"https://open.spotify.com/track/{ma[1:]}cd",
        "ten_bai": _ten(ma),
        "nghe_si": f"Nghe si {ma[1:]}",
        "valence": v,
        "energy": e,
        "lyrics_chorus": l,
        "chorus_trich": "",
        "nghe_duoc": nghe_duoc,
        "ghi_chu": "",
    }


@pytest.fixture
def phieu_hai_nguoi():
    """6 bài: 2 đồng thuận cả 3 trục, 4 có ít nhất một trục tranh chấp."""
    a = {
        "B001": _hang("B001", "3", "3", "3"),   # khớp hết
        "B002": _hang("B002", "2", "4", "NA"),  # lệch <=1 hết
        "B003": _hang("B003", "1", "3", "3"),   # valence lệch 3 bậc
        "B004": _hang("B004", "3", "1", "3"),   # energy lệch 3 bậc
        "B005": _hang("B005", "3", "3", "4"),   # lời: số vs NA
        "B006": _hang("B006", "3", "3", "3"),   # thy không nghe được
    }
    b = {
        "B001": _hang("B001", "3", "3", "3"),
        "B002": _hang("B002", "3", "3", "NA"),
        "B003": _hang("B003", "4", "3", "3"),
        "B004": _hang("B004", "3", "4", "3"),
        "B005": _hang("B005", "3", "3", "NA"),
        "B006": _hang("B006", "", "", "", nghe_duoc="0"),
    }
    return {"han": a, "thy": b}


def test_phan_loai_o_dung_tren_phieu_dung_san(phieu_hai_nguoi):
    o = phan_loai_o(phieu_hai_nguoi, sorted(phieu_hai_nguoi["han"]))
    g = o.set_index(["item_id", "truc"]).phan_loai

    assert g["B001", "valence"] == "chot"
    assert g["B003", "valence"] == "tranh_chap"
    assert g["B004", "energy"] == "tranh_chap"
    assert g["B005", "lyrics_chorus"] == "tranh_chap_na"
    # B006: thy nghe_duoc=0 -> chỉ còn 1 người, không so được
    assert all(g["B006", t] == "thieu" for t in TRUC)


def test_thong_ke_khong_tinh_o_thieu_vao_mau_so(phieu_hai_nguoi):
    """Bài 1 người chấm không được làm loãng tỷ lệ đồng thuận."""
    o = phan_loai_o(phieu_hai_nguoi, sorted(phieu_hai_nguoi["han"]))
    tk = thong_ke_dong_thuan(o).set_index("truc")
    for t in TRUC:
        assert tk.loc[t, "n_o"] == 6
        assert tk.loc[t, "n_thieu"] == 1
        assert tk.loc[t, "n_so_sanh_duoc"] == 5
    # valence: B001,B002,B004,B005 chốt / B003 tranh chấp -> 4/5
    assert tk.loc["valence", "ty_le_trong_khoang_1"] == pytest.approx(4 / 5)


def test_bai_chung_chi_lay_bai_dong_thuan_ca_ba_truc(phieu_hai_nguoi):
    o = phan_loai_o(phieu_hai_nguoi, sorted(phieu_hai_nguoi["han"]))
    tc = set(o[o.phan_loai.isin(["tranh_chap", "tranh_chap_na"])].item_id)
    chung = chon_bai_chung(o, tc, n=10)
    assert set(chung) == {"B001", "B002"}      # B006 bị loại vì có trục "thieu"
    assert not (set(chung) & tc)


# --- Tính mù của phiếu ------------------------------------------------------


def test_phieu_phan_quyet_mu(phieu_hai_nguoi):
    o = phan_loai_o(phieu_hai_nguoi, sorted(phieu_hai_nguoi["han"]))
    phieu, key = dung_phieu(o, phieu_hai_nguoi, n_chung=10)

    assert list(phieu.columns) == COT_PHIEU
    # B003, B004, B005 tranh chấp + B001, B002 làm chứng.
    # B006 KHÔNG vào phiếu: chỉ 1 người chấm nên không có tranh chấp để xử.
    assert len(phieu) == 5

    tho = phieu.to_csv(index=False)
    assert not re.search(r"\bB\d{3}\b", tho), "lộ mã gốc"
    for w in ("han", "thy", "cac_diem", "gold", "tranh_chap", "chung"):
        assert w not in tho, f"lộ {w}"

    # ba trục phải trống để người phán quyết không bị neo theo điểm cũ
    for t in TRUC:
        assert (phieu[t] == "").all()

    assert list(phieu.item_id) == [f"P{i:03d}" for i in range(1, 6)]


def test_bai_chung_trong_y_het_bai_tranh_chap(phieu_hai_nguoi):
    """Nếu bài chứng nhận ra được thì nó hết tác dụng làm bài chứng."""
    o = phan_loai_o(phieu_hai_nguoi, sorted(phieu_hai_nguoi["han"]))
    phieu, key = dung_phieu(o, phieu_hai_nguoi, n_chung=10)

    loai = dict(zip(key.ma_pq, key.loai))
    assert set(loai.values()) == {"tranh_chap", "chung"}

    # bỏ cột định danh ra thì hai nhóm không khác nhau ở bất kỳ cột nào
    kieu = {}
    for _, r in phieu.iterrows():
        dau = tuple((c, r[c] == "") for c in COT_PHIEU if c != "item_id")
        kieu.setdefault(loai[r.item_id], set()).add(dau)
    assert kieu["tranh_chap"] == kieu["chung"]


def test_key_phu_het_phieu_va_giu_duoc_duong_ve(phieu_hai_nguoi):
    o = phan_loai_o(phieu_hai_nguoi, sorted(phieu_hai_nguoi["han"]))
    phieu, key = dung_phieu(o, phieu_hai_nguoi, n_chung=10)

    assert set(key.ma_pq) == set(phieu.item_id)
    assert len(key) == len(phieu)
    assert key.item_id.is_unique

    # mọi bài tranh chấp phải ghi rõ trục nào tranh chấp
    tc = key[key.loai == "tranh_chap"]
    assert (tc.truc_tranh_chap.str.len() > 0).all()
    # bài chứng thì không trục nào tranh chấp
    assert (key[key.loai == "chung"].truc_tranh_chap == "").all()

    ve = dict(zip(key.ma_pq, key.item_id))
    ten = dict(zip(phieu.item_id, phieu.ten_bai))
    for ma_pq, ma_goc in ve.items():
        assert ten[ma_pq] == _ten(ma_goc)        # metadata không bị xáo nhầm bài


def test_cung_seed_thi_ra_cung_phieu(phieu_hai_nguoi):
    o = phan_loai_o(phieu_hai_nguoi, sorted(phieu_hai_nguoi["han"]))
    a, ka = dung_phieu(o, phieu_hai_nguoi, n_chung=10, seed=42)
    b, kb = dung_phieu(o, phieu_hai_nguoi, n_chung=10, seed=42)
    assert a.equals(b)
    assert ka.equals(kb)


# --- Đọc phiếu thật ---------------------------------------------------------


def test_doc_phieu_tho_thieu_file_thi_bao_ro(tmp_path):
    with pytest.raises(FileNotFoundError, match="khong_ai_ca"):
        doc_phieu_tho(["khong_ai_ca"], tmp_path)


def test_doc_phieu_tho_doc_duoc_bom_excel(tmp_path):
    """Excel lưu CSV UTF-8 thì chèn BOM vào đầu -> cột đầu thành `\\ufeffitem_id`."""
    p = tmp_path / "nhan_x_v2.csv"
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(_hang("B001", "3", "3", "3")))
        w.writeheader()
        w.writerow(_hang("B001", "3", "3", "3"))
    assert doc_phieu_tho(["x"], tmp_path)["x"]["B001"]["valence"] == "3"
