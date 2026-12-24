"""Test cho bước gộp nhãn gold v2.

Trọng tâm là **luật chốt ô tranh chấp**, nhất là nhánh `NA` ở trục lời: ở đó
lá phiếu thứ ba có thể bị tiêu vào câu hỏi "bài này có lời dùng được không"
thay vì vào câu hỏi "lời buồn hay vui", và khi đó ô vẫn kẹt. Ép một con số cho
ô kẹt là bịa nhãn, nên phải trả None và đánh cờ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mood.build_label_set_v2 import TRUC
from src.mood.gop_nhan_gold_v2 import (
    NGUON_THEO_SO_PHAN_QUYET,
    NGUONG_TIN_CAY,
    _ten_nguon,
    chot_o_tranh_chap,
    do_tin_nguoi_phan_quyet,
    gop,
    truc_phan_quyet_kem,
)
from src.mood.xuat_phan_quyet_v2 import phan_loai_o


# --- Luật chốt ô tranh chấp -------------------------------------------------


@pytest.mark.parametrize(
    "hai, pq, gold, nguon",
    [
        # Ba điểm số: trung vị
        ([1.0, 5.0], 4.0, 4.0, "phan_quyet_trung_vi"),
        ([1.0, 4.0], 2.0, 2.0, "phan_quyet_trung_vi"),
        ([2.0, 5.0], 3.0, 3.0, "phan_quyet_trung_vi"),
        # Trung vị không bị kéo bởi điểm cực đoan của người phán quyết
        ([3.0, 4.0], 1.0, 3.0, "phan_quyet_trung_vi"),
    ],
)
def test_ba_diem_so_lay_trung_vi(hai, pq, gold, nguon):
    assert chot_o_tranh_chap(hai, pq) == (gold, nguon)


def test_hai_phieu_na_thi_gold_la_na():
    """han cho số, thy `NA`, người phán quyết `NA` -> 2/3 nói không có lời."""
    assert chot_o_tranh_chap([3.0, "NA"], "NA") == ("NA", "na_da_so")


def test_mot_phieu_na_thi_bo_na_ra_lay_trung_binh():
    """Đa số 2/3 nói CÓ lời -> `NA` là phiếu thiểu số, bỏ ra."""
    gold, nguon = chot_o_tranh_chap([3.0, "NA"], 4.0)
    assert (gold, nguon) == (3.5, "da_so_co_loi")


def test_mot_phieu_na_ma_hai_so_con_lai_van_lech_xa_thi_chua_chot():
    """Lá phiếu thứ ba tiêu vào chuyện 'có lời hay không' nên hết người gỡ.

    Hai kiểu đều phải ra `chua_chot`, không được ép trung bình:
    trung bình của 1 và 5 là 3 — một con số không ai trong ba người chấm.
    """
    # người phán quyết cho NA, hai người chấm lệch 4 bậc
    assert chot_o_tranh_chap([1.0, 5.0], "NA") == (None, "chua_chot")
    # một người chấm cho NA, người kia và người phán quyết lệch 3 bậc
    assert chot_o_tranh_chap([5.0, "NA"], 2.0) == (None, "chua_chot")


def test_mot_phieu_na_va_hai_so_gan_nhau_thi_van_chot_duoc():
    """Ranh giới: lệch 1 bậc chốt thường, lệch 2 bậc chốt bằng trung bình."""
    assert chot_o_tranh_chap([4.0, "NA"], 3.0) == (3.5, "da_so_co_loi")
    assert chot_o_tranh_chap([4.0, "NA"], 2.0) == (3.0, "da_so_co_loi_lech")


def test_chua_phan_quyet_thi_khong_bia_gold():
    assert chot_o_tranh_chap([1.0, 5.0], None) == (None, "chua_phan_quyet")


# --- Tên nguồn chốt phải khớp đúng chuỗi của `xep_loai` ---------------------


@pytest.mark.parametrize(
    "cach, mong",
    [
        ("khớp hoàn toàn", "khop"),
        ("trong khoảng ±1, gold = trung bình", "trong_khoang"),
        ("cả nhóm đều NA", "na_dong_thuan"),
        ("đa số trong ±1, gold = trung vị (lệch 2)", "trung_vi_3_nguoi"),
    ],
)
def test_ten_nguon_khop_chuoi_co_dau(cach, mong):
    """Lỗi đã gặp thật: bảng tra viết khoá không dấu nên mọi ô rơi vào
    `chot_khac`, crosstab mất hết thông tin phân loại."""
    assert _ten_nguon(cach) == mong


def test_moi_cach_chot_cua_xep_loai_deu_co_ten():
    """Khoá chặt: `xep_loai` đổi chuỗi mà quên cập nhật bảng tra thì test đỏ."""
    from src.mood.xuat_phan_quyet_v2 import xep_loai

    mau = [
        [3.0, 3.0],            # khớp hoàn toàn
        [3.0, 4.0],            # trong khoảng ±1
        ["NA", "NA"],          # cả nhóm đều NA
        [2.0, 3.0, 5.0],       # đa số trong ±1
    ]
    for gia_tri in mau:
        loai, _, cach = xep_loai(gia_tri)
        assert loai == "chot"
        assert _ten_nguon(cach) != "chot_khac", f"chưa đặt tên cho {cach!r}"


# --- Gộp cả bảng ------------------------------------------------------------


def _hang(ma, v, e, l, nghe_duoc="1"):
    return {
        "item_id": ma, "link_nghe_30s": "u", "link_spotify": "s",
        "ten_bai": f"Khuc {ma[1:]}", "nghe_si": "NS",
        "valence": v, "energy": e, "lyrics_chorus": l,
        "chorus_trich": "", "nghe_duoc": nghe_duoc, "ghi_chu": "",
    }


@pytest.fixture
def bo_ba():
    """B001 đồng thuận (làm chứng), B002 valence lệch 3 bậc (tranh chấp)."""
    phieu = {
        "han": {"B001": _hang("B001", "3", "3", "3"),
                "B002": _hang("B002", "1", "3", "3")},
        "thy": {"B001": _hang("B001", "3", "4", "3"),
                "B002": _hang("B002", "4", "3", "3")},
    }
    pq = {
        "P001": _hang("P001", "3", "3", "3"),   # bài chứng B001
        "P002": _hang("P002", "2", "3", "3"),   # bài tranh chấp B002
    }
    key = pd.DataFrame([
        {"ma_pq": "P001", "item_id": "B001", "loai": "chung", "truc_tranh_chap": ""},
        {"ma_pq": "P002", "item_id": "B002", "loai": "tranh_chap",
         "truc_tranh_chap": "valence"},
    ])
    return phieu, pq, key


def test_gop_chot_dung_tung_o(bo_ba):
    phieu, pq, key = bo_ba
    o = phan_loai_o(phieu, ["B001", "B002"])
    dai = gop(phieu, pq, key, o).set_index(["item_id", "truc"])

    # B001 khớp/±1 -> chốt sẵn, không đụng tới điểm người phán quyết
    assert dai.loc[("B001", "valence"), "gold"] == 3.0
    assert dai.loc[("B001", "valence"), "nguon"] == "khop"
    assert dai.loc[("B001", "energy"), "gold"] == 3.5
    assert dai.loc[("B001", "energy"), "nguon"] == "trong_khoang"

    # B002 valence: han=1, thy=4, pq=2 -> trung vị 2
    assert dai.loc[("B002", "valence"), "gold"] == 2.0
    assert dai.loc[("B002", "valence"), "nguon"] == "phan_quyet_trung_vi"


def test_gop_giu_duoc_diem_goc_tung_nguoi(bo_ba):
    phieu, pq, key = bo_ba
    o = phan_loai_o(phieu, ["B001", "B002"])
    dai = gop(phieu, pq, key, o).set_index(["item_id", "truc"])
    r = dai.loc[("B002", "valence")]
    assert (r.diem_han, r.diem_thy, r.diem_phan_quyet) == (1.0, 4.0, 2.0)


def test_gop_khong_dung_diem_pq_cho_o_da_chot(bo_ba):
    """Người phán quyết chấm đủ ba trục trên bài chứng, nhưng điểm đó KHÔNG
    được thay nhãn gold đã chốt — nếu không thì bài chứng hết là bài chứng."""
    phieu, pq, key = bo_ba
    pq["P001"]["energy"] = "1"          # lệch hẳn khỏi gold 3,5
    o = phan_loai_o(phieu, ["B001", "B002"])
    dai = gop(phieu, pq, key, o).set_index(["item_id", "truc"])
    assert dai.loc[("B001", "energy"), "gold"] == 3.5


def test_do_tin_chi_tinh_tren_bai_chung(bo_ba):
    phieu, pq, key = bo_ba
    o = phan_loai_o(phieu, ["B001", "B002"])
    dai = gop(phieu, pq, key, o)
    tin = do_tin_nguoi_phan_quyet(dai, key).set_index("truc")
    # chỉ B001 là bài chứng -> n = 1 trên mỗi trục
    for t in TRUC:
        assert tin.loc[t, "n_bai_chung"] == 1


def test_ma_pq_la_khoa_vao_bang_khong_phai_item_id(bo_ba):
    """Phiếu phán quyết mang mã `P###`; gộp nhầm theo `item_id` là lệch hết bài."""
    phieu, pq, key = bo_ba
    o = phan_loai_o(phieu, ["B001", "B002"])
    dai = gop(phieu, pq, key, o).set_index(["item_id", "truc"])
    # P002 -> B002, điểm phán quyết valence phải là 2, không phải 3 (của P001)
    assert dai.loc[("B002", "valence"), "diem_phan_quyet"] == 2.0
    assert dai.loc[("B001", "valence"), "diem_phan_quyet"] == 3.0


# ---------------------------------------------------------------------------
# Cờ độ tin: trục nào người phán quyết trượt ngưỡng bài chứng thì ô lấy theo
# con số của họ trên trục đó phải bị đánh dấu (mục 43.2).
# ---------------------------------------------------------------------------

def _bang_tin_cay(**pct: float) -> pd.DataFrame:
    """Bảng độ tin giả: {tên trục: % trong ±1}."""
    return pd.DataFrame(
        [{"truc": t, "n_bai_chung": 20, "trong_khoang_1_pct": v}
         for t, v in pct.items()]
    )


def test_truc_duoi_nguong_bi_danh_dau():
    kem = truc_phan_quyet_kem(
        _bang_tin_cay(valence=86.4, energy=90.9, lyrics_chorus=57.1))
    assert kem == {"lyrics_chorus"}


def test_dung_nguong_80_thi_khong_bi_danh_dau():
    """Ngưỡng là `< 80`, không phải `<= 80` — đúng 80% vẫn đạt."""
    assert truc_phan_quyet_kem(_bang_tin_cay(valence=NGUONG_TIN_CAY * 100)) == set()
    assert truc_phan_quyet_kem(_bang_tin_cay(valence=79.9)) == {"valence"}


def test_truc_khong_do_duoc_thi_coi_la_kem():
    """Không đủ bài chứng -> không có số -> phải nghi ngờ, không được cho qua."""
    b = _bang_tin_cay(valence=90.0)
    b.loc[len(b)] = {"truc": "lyrics_chorus", "n_bai_chung": 0,
                     "trong_khoang_1_pct": np.nan}
    assert truc_phan_quyet_kem(b) == {"lyrics_chorus"}


def test_bang_do_tin_rong_thi_khong_gan_co():
    assert truc_phan_quyet_kem(pd.DataFrame()) == set()


def test_na_da_so_khong_bi_gan_co():
    """`na_da_so` là phán đoán CÓ LỜI HAY KHÔNG, không phải điểm 1–5.

    Trên bài chứng phán đoán `NA` đúng 8/8 trong khi thang 1–5 mới là chỗ
    trượt, nên gắn cờ cả `na_da_so` là phạt nhầm.
    """
    assert "na_da_so" not in NGUON_THEO_SO_PHAN_QUYET
    assert "na_dong_thuan" not in NGUON_THEO_SO_PHAN_QUYET
    assert NGUON_THEO_SO_PHAN_QUYET == {"phan_quyet_trung_vi", "da_so_co_loi",
                                        "da_so_co_loi_lech"}


# --- Ô kẹt NA: hai phiếu số còn lại cách >= 2 bậc (đổi quy tắc 23/12) --------

def test_o_ket_na_lay_trung_binh_thay_vi_bo_ngo():
    """Trước 23/12 trả `chua_chot`; nay lấy trung bình hai phiếu số còn lại.

    Bốn ô B032/B102/B127/B170 rơi vào nhánh này: Thy cho `NA`, Hân và người
    phán quyết cách nhau đúng 2 bậc nên lá phiếu thứ ba đã tiêu vào chuyện
    "có lời hay không" (RESULTS mục 56).
    """
    gold, nguon = chot_o_tranh_chap(["NA", 5.0], 3.0)
    assert gold == 4.0
    assert nguon == "da_so_co_loi_lech"


def test_o_ket_na_nhan_nguon_rieng_de_con_dem_duoc():
    """Phải khác `da_so_co_loi` để báo cáo tách được hai nhánh."""
    _, lech = chot_o_tranh_chap(["NA", 1.0], 3.0)
    _, thuong = chot_o_tranh_chap(["NA", 2.0], 3.0)
    assert lech == "da_so_co_loi_lech" and thuong == "da_so_co_loi"


def test_o_ket_na_van_tinh_la_diem_cua_nguoi_phan_quyet():
    """Gold có dính số của người phán quyết -> `tin_cay` phải xuống `thap`."""
    assert "da_so_co_loi_lech" in NGUON_THEO_SO_PHAN_QUYET


def test_hai_na_van_ra_na_khong_bi_quy_tac_moi_nuot():
    gold, nguon = chot_o_tranh_chap(["NA", "NA"], 3.0)
    assert gold == "NA" and nguon == "na_da_so"


def test_o_ket_na_lech_3_bac_tro_len_van_bo_ngo():
    """Ranh giới của quy tắc mới: chỉ lệch ĐÚNG 2 bậc mới ép trung bình.

    Lệch 3–4 bậc thì trung bình cách mỗi phiếu >= 1,5 bậc nên vẫn bỏ ngỏ,
    giữ nguyên lý lẽ ban đầu của `chua_chot`.
    """
    assert chot_o_tranh_chap(["NA", 1.0], 4.0) == (None, "chua_chot")
    assert chot_o_tranh_chap([1.0, "NA"], 5.0) == (None, "chua_chot")
    assert chot_o_tranh_chap([1.0, 5.0], "NA") == (None, "chua_chot")
