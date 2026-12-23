"""Kiểm bước gộp vòng 3 — trục valence chấm lại."""

import numpy as np
import pandas as pd
import pytest

from src.mood.gop_valence_v3 import (
    chot_tung_o, cham_neo, do_tin_cay, do_troi, doc_phieu_v3, dong_thuan,
    go_mu, phan_bo,
)


def _ghi_phieu(tmp_path, diem, nghe_duoc=None, ten="phieu.csv"):
    n = len(diem)
    d = pd.DataFrame({
        "item_id": [f"V{i + 1:03d}" for i in range(n)],
        "ten_bai": [f"bai {i}" for i in range(n)],
        "valence": diem,
        "nghe_duoc": nghe_duoc if nghe_duoc is not None else [1] * n,
    })
    p = tmp_path / ten
    d.to_csv(p, index=False)
    return p


def _ghi_key(tmp_path, n, ten="key.csv"):
    p = tmp_path / ten
    pd.DataFrame({
        "ma_v3": [f"V{i + 1:03d}" for i in range(n)],
        "ma_v2": [f"B{n - i:03d}" for i in range(n)],  # thứ tự đảo, đúng tinh thần trộn
        "ten_bai": [f"bai {i}" for i in range(n)],
        "nghe_si": ["x"] * n,
    }).to_csv(p, index=False)
    return p


# --- đọc phiếu ---------------------------------------------------------------

def test_doc_phieu_giu_thu_tu_dong(tmp_path):
    d = doc_phieu_v3(_ghi_phieu(tmp_path, [1, 2, 3, 4]))
    assert d.vi_tri.tolist() == [1, 2, 3, 4]
    assert d.index.tolist() == ["V001", "V002", "V003", "V004"]


def test_nghe_duoc_0_thi_bo_diem(tmp_path):
    """`nghe_duoc = 0` là chưa chấm, kể cả khi ô điểm có số sót lại."""
    d = doc_phieu_v3(_ghi_phieu(tmp_path, [3, 4, 5], nghe_duoc=[1, 0, 1]))
    assert d.valence.tolist()[0] == 3
    assert pd.isna(d.valence.iloc[1])
    assert d.valence.iloc[2] == 5


def test_diem_ngoai_thang_thi_bao_loi(tmp_path):
    with pytest.raises(ValueError, match="ngoài thang"):
        doc_phieu_v3(_ghi_phieu(tmp_path, [3, 7, 2]))


def test_thieu_cot_valence_thi_bao_loi(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"item_id": ["V001"], "energy": [3]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="thiếu cột valence"):
        doc_phieu_v3(p)


# --- gỡ mù -------------------------------------------------------------------

def test_go_mu_doi_dung_ma(tmp_path):
    phieu = doc_phieu_v3(_ghi_phieu(tmp_path, [1, 2, 3]))
    ra = go_mu(phieu, _ghi_key(tmp_path, 3))
    assert ra.index.tolist() == ["B003", "B002", "B001"]
    assert ra.valence.tolist() == [1, 2, 3]  # điểm đi theo bài, không theo chỗ


def test_go_mu_thieu_ma_thi_bao_loi(tmp_path):
    phieu = doc_phieu_v3(_ghi_phieu(tmp_path, [1, 2, 3]))
    with pytest.raises(ValueError, match="không có trong key"):
        go_mu(phieu, _ghi_key(tmp_path, 2))


# --- phân bố -----------------------------------------------------------------

def test_phan_bo_dem_du_nam_muc():
    r = phan_bo(pd.Series([3.0] * 8 + [1.0, 5.0]))
    assert r["muc_1"] == 1 and r["muc_3"] == 8 and r["muc_5"] == 1
    assert r["muc_2"] == 0 and r["muc_4"] == 0
    assert r["n"] == 10
    assert r["ty_le_muc_3"] == 0.8


def test_entropy_cao_nhat_khi_nam_muc_deu_nhau():
    deu = phan_bo(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]))["entropy"]
    don = phan_bo(pd.Series([3.0] * 5))["entropy"]
    assert deu == pytest.approx(np.log2(5), abs=1e-4)  # phan_bo làm tròn 4 chữ số
    assert don == 0.0


def test_phan_bo_bo_qua_o_chua_cham():
    r = phan_bo(pd.Series([3.0, np.nan, 4.0]))
    assert r["n"] == 2


# --- bài neo -----------------------------------------------------------------

def _key_neo(chot):
    n = len(chot)
    return pd.DataFrame({
        "item_id": [f"B{i + 1:03d}" for i in range(n)],
        "loai": ["neo"] * n,
        "valence_chot": chot,
    })


def test_cham_neo_do_dung_sai_so_va_do_chech():
    key = _key_neo([3.0, 3.0, 4.0, 2.0])
    diem = pd.Series([4.0, 4.0, 5.0, 3.0], index=key.item_id)  # cao hơn đúng 1 bậc
    r = cham_neo(diem, key)
    assert r["n_neo"] == 4
    assert r["mae"] == 1.0
    assert r["lech_tb"] == 1.0
    assert r["trong_1"] == 1.0
    assert r["khop"] == 0.0


def test_cham_neo_bo_qua_bai_chua_cham():
    key = _key_neo([3.0, 3.0, 4.0])
    diem = pd.Series([3.0, np.nan, 4.0], index=key.item_id)
    assert cham_neo(diem, key)["n_neo"] == 2


def test_do_troi_bat_duoc_doc_duong():
    key = _key_neo([3.0] * 5)
    diem = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=key.item_id)
    vt = pd.Series([1, 2, 3, 4, 5], index=key.item_id)
    r = do_troi(diem, vt, key)
    assert r["doc_moi_100_bai"] == pytest.approx(100.0)
    assert r["r2"] == pytest.approx(1.0)


# --- đồng thuận --------------------------------------------------------------

def test_dong_thuan_khop_het():
    a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    r = dong_thuan(a, a)
    assert r["khop"] == 1.0 and r["mae"] == 0.0 and r["kw"] == pytest.approx(1.0)


def test_spearman_la_nan_khi_mot_ben_hang_so():
    """Người chấm cùng một mức cho mọi bài thì hạng vô nghĩa — phải trả NaN."""
    r = dong_thuan(pd.Series([3.0] * 6), pd.Series([1.0, 2, 3, 4, 5, 1]))
    assert np.isnan(r["spearman"])


def test_do_tin_cay_tra_du_cac_chi_so():
    ma = [f"B{i:03d}" for i in range(1, 11)]
    a = pd.Series(np.arange(1.0, 6.0).repeat(2), index=ma)
    r = do_tin_cay(a, a, ma)
    assert r["n"] == 10
    assert r["kw"] == pytest.approx(1.0)
    assert r["alpha"] == pytest.approx(1.0)


# --- chốt từng ô --------------------------------------------------------------

def test_chot_khop_va_lech_mot_bac():
    ma = ["B001", "B002", "B003"]
    thy = pd.Series([3.0, 3.0, 1.0], index=ma)
    han = pd.Series([3.0, 4.0, 5.0], index=ma)
    o = chot_tung_o(thy, han, ma).set_index("item_id")
    assert o.loc["B001", "valence_gold_moi"] == 3.0
    assert o.loc["B002", "valence_gold_moi"] == 3.5
    assert o.loc["B003", "phan_loai"] == "tranh_chap"
    assert pd.isna(o.loc["B003", "valence_gold_moi"])


def test_diem_int64_van_ra_trung_binh_le():
    """Chặn lỗi `statistics.mean` cắt cụt khi đầu vào là `np.int64`.

    `statistics.mean([np.int64(3), np.int64(4)])` trả `np.int64(3)` chứ không
    phải 3,5 — nó ép kết quả về lại kiểu đầu vào. Phiếu đọc bằng
    `pd.to_numeric` ra đúng kiểu đó, nên lỗi này im lặng làm hỏng mọi ô
    "trong khoảng ±1".
    """
    ma = ["B001"]
    thy = pd.Series(np.array([3], dtype=np.int64), index=ma)
    han = pd.Series(np.array([4], dtype=np.int64), index=ma)
    o = chot_tung_o(thy, han, ma)
    assert o.valence_gold_moi.iloc[0] == 3.5


def test_bai_chi_mot_nguoi_cham_thi_khong_chot():
    ma = ["B001"]
    o = chot_tung_o(pd.Series([3.0], index=ma), pd.Series([np.nan], index=ma), ma)
    assert o.phan_loai.iloc[0] == "thieu"
    assert pd.isna(o.valence_gold_moi.iloc[0])
