"""Kiểm bước gán trọng số theo catalogue và bootstrap phân tầng."""

import numpy as np
import pandas as pd
import pytest

from src.mood.build_label_set import STATUSES
from src.mood.config import GROUPS
from src.mood.trong_so_lech_energy import (
    _lech, bootstrap_trong_o, dung_trong_so, lech_co_deu_khong, lech_so_voi_moc,
    ty_le_o,
)


def _bang(cap, n_moi=None):
    """Bảng giả: `cap` là list (label_status, mood_pred), lặp `n_moi` lần mỗi ô."""
    hang = []
    for st, gr in cap:
        for _ in range(n_moi or 1):
            hang.append({"label_status": st, "mood_pred": gr})
    return pd.DataFrame(hang)


# --- tỷ lệ ô ------------------------------------------------------------------

def test_ty_le_o_luon_du_15_o():
    """Ô rỗng phải hiện với tỷ lệ 0, nếu không phép chia trọng số lệch chỉ số."""
    r = ty_le_o(_bang([("labeled", "vui")], 4))
    assert len(r) == len(STATUSES) * len(GROUPS) == 15
    assert r[("labeled", "vui")] == 1.0
    assert r[("conflict", "buon")] == 0.0


def test_ty_le_o_cong_lai_bang_mot():
    cap = [(s, g) for s in STATUSES for g in GROUPS]
    assert ty_le_o(_bang(cap, 2)).sum() == pytest.approx(1.0)


# --- trọng số -----------------------------------------------------------------

def test_mau_giong_ho_bai_thi_trong_so_deu_bang_mot():
    cap = [(s, g) for s in STATUSES for g in GROUPS]
    mau, ho = _bang(cap, 2), _bang(cap, 20)
    w = dung_trong_so(mau, ho)
    assert np.allclose(w.to_numpy(), 1.0)


def test_o_nhieu_trong_ho_bai_thi_trong_so_lon_hon():
    cap = [("labeled", "vui"), ("labeled", "buon")]
    mau = _bang(cap, 5)                      # 50/50
    ho = _bang([("labeled", "vui")] * 9 + [("labeled", "buon")], 1)  # 90/10
    w = dung_trong_so(mau, ho)
    vui = w[mau.mood_pred.eq("vui").to_numpy()]
    buon = w[mau.mood_pred.eq("buon").to_numpy()]
    assert vui.iloc[0] > buon.iloc[0]
    assert vui.iloc[0] / buon.iloc[0] == pytest.approx(9.0)


def test_trong_so_chuan_hoa_ve_trung_binh_mot():
    cap = [("labeled", "vui"), ("conflict", "buon")]
    w = dung_trong_so(_bang(cap, 3), _bang([("labeled", "vui")] * 4 + [("conflict", "buon")], 1))
    assert w.mean() == pytest.approx(1.0)


def test_o_co_trong_mau_ma_khong_co_trong_ho_bai_thi_bao_loi():
    mau = _bang([("labeled", "vui"), ("conflict", "buon")], 1)
    ho = _bang([("labeled", "vui")], 5)
    with pytest.raises(ValueError, match="không có trong hồ bài"):
        dung_trong_so(mau, ho)


# --- lệch có trọng số -----------------------------------------------------------

def test_lech_khong_trong_so_la_trung_binh_thuong():
    suy = np.array([0.5, 0.7, 0.9]); that = np.array([0.4, 0.4, 0.4])
    assert _lech(suy, that, np.ones(3)) == pytest.approx(0.3)


def test_trong_so_keo_lech_ve_phia_o_duoc_can_nang():
    suy = np.array([1.0, 0.0]); that = np.array([0.0, 0.0])
    assert _lech(suy, that, np.array([3.0, 1.0])) == pytest.approx(0.75)
    assert _lech(suy, that, np.array([1.0, 3.0])) == pytest.approx(0.25)


# --- bootstrap phân tầng ---------------------------------------------------------

def test_bootstrap_giu_nguyen_co_tung_o():
    """Lấy lại phải nằm TRONG ô; trộn giữa các ô là sai thiết kế mẫu."""
    mau = _bang([("labeled", "vui"), ("conflict", "buon")], 5)
    thay = []
    bootstrap_trong_o(lambda c: thay.append(sorted(c)) or 0.0, mau, n_boot=20)
    for c in thay:
        assert len(c) == 10
        assert sum(1 for i in c if i < 5) == 5   # 5 bài ô đầu
        assert sum(1 for i in c if i >= 5) == 5  # 5 bài ô sau


def test_bootstrap_hang_so_cho_khoang_khong_rong():
    mau = _bang([("labeled", "vui")], 10)
    lo, hi = bootstrap_trong_o(lambda c: 0.42, mau, n_boot=50)
    assert lo == pytest.approx(0.42) and hi == pytest.approx(0.42)


def test_bootstrap_tai_lap_duoc_voi_cung_seed():
    mau = _bang([("labeled", "vui"), ("conflict", "buon")], 6)
    f = lambda c: float(np.mean(c))
    assert bootstrap_trong_o(f, mau, 100, seed=7) == bootstrap_trong_o(f, mau, 100, seed=7)


# --- dịch đều hay phụ thuộc mức ---------------------------------------------------

def _bang_truc(gold, may):
    n = len(gold)
    return pd.DataFrame({
        "label_status": ["labeled"] * n, "mood_pred": ["vui"] * n,
        "v_gold": gold, "valence": may,
        "e_gold": gold, "energy": may,
    })


def test_dich_deu_thi_ket_luan_dich_deu():
    g = np.linspace(0.1, 0.9, 60)
    r = lech_co_deu_khong(_bang_truc(g, g + 0.2), n_boot=300).set_index("trục")
    assert r.loc["energy", "kết_luận"] == "dịch đều"
    assert abs(r.loc["energy", "dốc_bland_altman"]) < 0.1


def test_nen_dai_thi_ket_luan_phu_thuoc_muc():
    """Máy trải rộng gấp đôi quanh 0,5 -> hiệu số tăng theo mức."""
    g = np.linspace(0.1, 0.9, 60)
    r = lech_co_deu_khong(_bang_truc(g, 0.5 + 2 * (g - 0.5)), n_boot=300).set_index("trục")
    assert r.loc["energy", "kết_luận"] == "phụ thuộc mức"
    assert r.loc["energy", "dốc_bland_altman"] > 0


@pytest.mark.parametrize("sd", [0.12, 0.2, 0.3])
def test_bland_altman_luon_bot_thien_lech_hon_hoi_quy_theo_gold(sd):
    """Chốt lý do dùng Bland–Altman, và chốt luôn rằng nó CHỈ bớt chứ không xoá hẳn.

    Dựng sẵn ca máy lệch ĐỀU đúng 0,15 (dốc thật = 0) còn gold thì nhiễu. Hồi quy
    theo gold sinh dốc âm giả; Bland–Altman cũng còn âm nhưng ít hơn, vì một nửa
    nhiễu của gold vẫn nằm trong trung bình hai thước.

    Hệ quả cho cách đọc số thật: thiên lệch còn lại đẩy dốc về phía ÂM, nên kết
    luận "dịch đều" (dốc ≈ 0) và "phụ thuộc mức theo chiều dương" đều là kết luận
    an toàn — thiên lệch chống lại chúng chứ không tạo ra chúng.
    """
    rng = np.random.default_rng(0)
    that = rng.uniform(0.1, 0.9, 400)
    g = that + rng.normal(0, sd, 400)
    may = that + 0.15
    r = lech_co_deu_khong(_bang_truc(g, may), n_boot=200).set_index("trục")
    gia = r.loc["energy", "dốc_theo_gold"]
    ba = r.loc["energy", "dốc_bland_altman"]
    assert gia < -0.15                 # dốc giả, trong khi dốc thật là 0
    assert gia < ba < 0                # Bland–Altman bớt được, nhưng chưa về 0


# --- lệch so với mốc hiệu chuẩn ----------------------------------------------------

def test_lech_so_voi_moc_quy_dung_ve_thang_0_1():
    key = pd.DataFrame({"item_id": ["B001", "B002"], "loai": ["neo", "neo"],
                        "energy_chot": [3.0, 3.0]})
    ph = {"a": pd.DataFrame({"energy": [5.0, 5.0]}, index=key.item_id),
          "b": pd.DataFrame({"energy": [5.0, 5.0]}, index=key.item_id)}
    r = lech_so_voi_moc(ph, key, "energy")
    assert r["gold_trừ_mốc_bậc"] == 2.0
    assert r["gold_trừ_mốc_thang01"] == 0.5   # 2 bậc trên thang 5 mức = 0,5


def test_lech_so_voi_moc_lay_trung_binh_cac_phieu():
    key = pd.DataFrame({"item_id": ["B001"], "loai": ["neo"], "energy_chot": [3.0]})
    ph = {"a": pd.DataFrame({"energy": [1.0]}, index=key.item_id),
          "b": pd.DataFrame({"energy": [5.0]}, index=key.item_id)}
    assert lech_so_voi_moc(ph, key, "energy")["gold_trừ_mốc_bậc"] == 0.0
