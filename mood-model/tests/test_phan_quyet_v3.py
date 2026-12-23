"""Kiểm phiếu phán quyết vòng 3 và bước chốt gold bằng phán quyết."""

import numpy as np
import pandas as pd
import pytest

from src.mood.gop_valence_v3 import (
    NGUONG_TIN_CAY, cham_nguoi_phan_quyet, chot_bang_phan_quyet, doc_phan_quyet,
    ghi_gold,
)
from src.mood.xuat_phan_quyet_v3 import COT_PHIEU, chon_bai_chung, dung_phieu


# --- dựng dữ liệu giả ---------------------------------------------------------

def _o(n_tranh_chap=3, n_khop=5, n_khoang=2):
    """Bảng ô đã phân loại, giống đầu ra `chot_tung_o`."""
    hang = []
    i = 0
    for _ in range(n_tranh_chap):
        i += 1
        hang.append({"item_id": f"B{i:03d}", "thy_v3": 1.0, "han_v2": 4.0,
                     "phan_loai": "tranh_chap", "cach_chot": "lệch 3 bậc",
                     "valence_gold_moi": np.nan})
    for _ in range(n_khop):
        i += 1
        hang.append({"item_id": f"B{i:03d}", "thy_v3": 3.0, "han_v2": 3.0,
                     "phan_loai": "chot", "cach_chot": "khớp hoàn toàn",
                     "valence_gold_moi": 3.0})
    for _ in range(n_khoang):
        i += 1
        hang.append({"item_id": f"B{i:03d}", "thy_v3": 3.0, "han_v2": 4.0,
                     "phan_loai": "chot",
                     "cach_chot": "trong khoảng ±1, gold = trung bình",
                     "valence_gold_moi": 3.5})
    return pd.DataFrame(hang)


def _meta(ma_list):
    return {m: {"link_nghe_30s": f"u/{m}", "link_spotify": f"s/{m}",
                "ten_bai": f"bai {m}", "nghe_si": "x"} for m in ma_list}


def _neo(n=3):
    return pd.DataFrame({
        "item_id": [f"N{i:03d}" for i in range(1, n + 1)],
        "loai": ["neo"] * n,
        "valence_chot": [2.0, 3.0, 4.0][:n],
    })


# --- chọn bài chứng -----------------------------------------------------------

def test_chi_lay_bai_khop_hoan_toan():
    """Bài "trong ±1" có gold nửa bậc (3,5), không so thẳng với điểm nguyên."""
    assert chon_bai_chung(_o(), n=99) == ["B004", "B005", "B006", "B007", "B008"]


def test_chon_dung_so_luong_va_tai_lap_duoc():
    o = _o(n_khop=20)
    a = chon_bai_chung(o, n=6, seed=44)
    assert len(a) == 6
    assert a == chon_bai_chung(o, n=6, seed=44)


# --- dựng phiếu mù ------------------------------------------------------------

def _dung(n_chung=2, n_neo=3):
    o = _o()
    neo = _neo(n_neo)
    meta = _meta(list(o.item_id) + list(neo.item_id))
    return dung_phieu(o, meta, neo, n_chung=n_chung, seed=44)


def test_phieu_khong_mang_theo_diem_nao():
    """Chốt chặn rò: phiếu mù phải trống hết ô điểm."""
    phieu, _ = _dung()
    assert list(phieu.columns) == COT_PHIEU
    assert (phieu.valence == "").all()
    assert (phieu.nghe_duoc == "").all()
    assert "thy_v3" not in phieu.columns and "gold_tam" not in phieu.columns


def test_phieu_gom_du_ba_loai_bai():
    _, key = _dung(n_chung=2, n_neo=3)
    assert key.loai.value_counts().to_dict() == {
        "tranh_chap": 3, "neo": 3, "chung_dong_thuan": 2}


def test_ma_danh_lien_tuc_tu_mot():
    phieu, key = _dung()
    assert phieu.item_id.tolist() == [f"Q{i:03d}" for i in range(1, len(phieu) + 1)]
    assert key.ma_pq.tolist() == phieu.item_id.tolist()


def test_ba_loai_bai_tron_lan_nhau():
    """Nếu xếp theo loại thì người phán quyết đoán ra ngay bài nào tranh chấp."""
    _, key = _dung(n_chung=3, n_neo=3)
    loai = key.loai.tolist()
    khoi = sum(1 for a, b in zip(loai, loai[1:]) if a != b)
    assert khoi >= 3


def test_thieu_metadata_thi_bao_loi():
    o = _o()
    neo = _neo()
    with pytest.raises(ValueError, match="không có metadata"):
        dung_phieu(o, _meta(["B001"]), neo, n_chung=2, seed=44)


# --- đọc phiếu phán quyết đã chấm ---------------------------------------------

def _ghi_phieu_da_cham(tmp_path, key, diem):
    p = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": key.ma_pq, "valence": diem,
                  "nghe_duoc": [1] * len(key)}).to_csv(p, index=False)
    return p


def _ghi_key(tmp_path, key):
    p = tmp_path / "key.csv"
    key.to_csv(p, index=False)
    return p


def test_ma_la_thi_bao_loi(tmp_path):
    _, key = _dung()
    p = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["Q999"], "valence": [3], "nghe_duoc": [1]}).to_csv(
        p, index=False)
    with pytest.raises(ValueError, match="không có trong key"):
        doc_phan_quyet(p, _ghi_key(tmp_path, key))


def test_doc_phan_quyet_gan_dung_bai(tmp_path):
    _, key = _dung()
    diem = list(range(1, len(key) + 1))
    diem = [min(5, d) for d in diem]
    pq = doc_phan_quyet(_ghi_phieu_da_cham(tmp_path, key, diem),
                        _ghi_key(tmp_path, key))
    assert pq.item_id.tolist() == key.item_id.tolist()
    assert pq.diem_pq.tolist() == [float(d) for d in diem]


# --- chấm người phán quyết ----------------------------------------------------

def _pq(loai, diem, chot=None, gold=None):
    n = len(loai)
    return pd.DataFrame({
        "item_id": [f"B{i:03d}" for i in range(n)],
        "loai": loai, "diem_pq": diem,
        "valence_chot_hieu_chuan": chot if chot is not None else [np.nan] * n,
        "gold_tam": gold if gold is not None else [np.nan] * n,
    })


def test_cham_dung_het_thi_dat_nguong():
    pq = _pq(["neo"] * 4, [2.0, 3.0, 4.0, 5.0], chot=[2.0, 3.0, 4.0, 5.0])
    r = cham_nguoi_phan_quyet(pq).set_index("loai").loc["neo"]
    assert r.trong_1 == 1.0 and r.mae == 0.0 and r.dat_nguong


def test_lech_hai_bac_thi_truot_nguong():
    pq = _pq(["neo"] * 4, [4.0, 5.0, 5.0, 5.0], chot=[2.0, 3.0, 4.0, 5.0])
    r = cham_nguoi_phan_quyet(pq).set_index("loai").loc["neo"]
    assert r.trong_1 < NGUONG_TIN_CAY
    assert not r.dat_nguong
    assert r.lech_tb > 0  # chấm cao hơn chuẩn


def test_hai_loai_bai_chung_cham_rieng():
    pq = pd.concat([
        _pq(["neo"] * 3, [2.0, 3.0, 4.0], chot=[2.0, 3.0, 4.0]),
        _pq(["chung_dong_thuan"] * 3, [1.0, 1.0, 1.0], gold=[4.0, 4.0, 4.0]),
    ], ignore_index=True)
    r = cham_nguoi_phan_quyet(pq).set_index("loai")
    assert r.loc["neo", "dat_nguong"]
    assert not r.loc["chung_dong_thuan", "dat_nguong"]


# --- chốt bằng phán quyết -----------------------------------------------------

def test_chot_bang_trung_vi_ba_nguoi():
    o = pd.DataFrame([{"item_id": "B001", "thy_v3": 1.0, "han_v2": 4.0,
                       "phan_loai": "tranh_chap", "cach_chot": "lệch 3 bậc",
                       "valence_gold_moi": np.nan}])
    ra = chot_bang_phan_quyet(o, _pq(["tranh_chap"], [5.0]).assign(item_id=["B001"]))
    assert ra.valence_gold_moi.iloc[0] == 4.0  # trung vị của 1, 4, 5
    assert ra.phan_loai.iloc[0] == "chot"


def test_o_phan_quyet_bo_trong_thi_van_tranh_chap():
    o = pd.DataFrame([{"item_id": "B001", "thy_v3": 1.0, "han_v2": 4.0,
                       "phan_loai": "tranh_chap", "cach_chot": "lệch 3 bậc",
                       "valence_gold_moi": np.nan}])
    ra = chot_bang_phan_quyet(o, _pq(["tranh_chap"], [np.nan]).assign(item_id=["B001"]))
    assert ra.phan_loai.iloc[0] == "tranh_chap"
    assert pd.isna(ra.valence_gold_moi.iloc[0])


def test_khong_dong_den_o_da_chot():
    o = pd.DataFrame([{"item_id": "B001", "thy_v3": 3.0, "han_v2": 3.0,
                       "phan_loai": "chot", "cach_chot": "khớp hoàn toàn",
                       "valence_gold_moi": 3.0}])
    ra = chot_bang_phan_quyet(o, _pq(["chung_dong_thuan"], [5.0]).assign(
        item_id=["B001"]))
    assert ra.valence_gold_moi.iloc[0] == 3.0
    assert ra.cach_chot.iloc[0] == "khớp hoàn toàn"


# --- ghi gold -----------------------------------------------------------------

def test_ghi_gold_quy_ve_thang_0_1(tmp_path):
    cu = tmp_path / "gold_cu.csv"
    pd.DataFrame({"item_id": ["B001", "B002"], "track_id": ["T1", "T2"],
                  "valence_gold": [3.0, 3.0], "v_gold": [0.5, 0.5],
                  "nguon_valence": ["khop", "khop"],
                  "e_gold": [0.5, 0.5]}).to_csv(cu, index=False)
    kem = pd.DataFrame({"item_id": ["B001", "B002"],
                        "valence_gold_moi": [5.0, np.nan],
                        "cach_chot": ["phán quyết, gold = trung vị 3 người",
                                      "lệch 2 bậc"]})
    ra = tmp_path / "gold_moi.csv"
    assert ghi_gold(kem, cu, ra) == 1
    d = pd.read_csv(ra).set_index("item_id")
    assert d.loc["B001", "v_gold"] == 1.0  # (5 − 1) / 4
    assert d.loc["B001", "nguon_valence"] == "phan_quyet_v3"
    assert pd.isna(d.loc["B002", "v_gold"])
    assert d.loc["B002", "nguon_valence"] == "chua_chot_v3"
    assert d.loc["B001", "e_gold"] == 0.5  # trục energy giữ nguyên
