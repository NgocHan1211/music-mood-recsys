"""Kiểm phép chấm bốn hệ nhãn máy bằng nhãn gold."""

import numpy as np
import pandas as pd
import pytest

from src.mood.compare_gold_systems import (
    TRUC, bang_trung_binh, cham_mot_he, co_nhan, doc_gold, thu_tu_nhom,
)
from src.mood.compare_label_systems import UNKNOWN
from src.mood.config import GROUPS

# Tâm giả, xếp sẵn theo thứ tự tăng dần cả hai trục để test đọc được bằng mắt.
TAM = {g: (0.1 + 0.2 * i, 0.1 + 0.2 * i) for i, g in enumerate(GROUPS)}


def _bang(nhom, v, e, cot="mood_label"):
    return pd.DataFrame({cot: nhom, "v_gold": v, "e_gold": e})


# --- đọc gold ----------------------------------------------------------------

def test_thieu_cot_thi_bao_loi(tmp_path):
    p = tmp_path / "gold.csv"
    pd.DataFrame({"track_id": ["T1"], "v_gold": [0.5]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="thiếu cột"):
        doc_gold(p)


def test_bo_dong_thieu_toa_do(tmp_path):
    p = tmp_path / "gold.csv"
    pd.DataFrame({"track_id": ["T1", "T2", "T3"],
                  "v_gold": [0.5, "", 0.25],
                  "e_gold": [0.5, 0.5, ""]}).to_csv(p, index=False)
    out = doc_gold(p)
    assert list(out["track_id"]) == ["T1"]


def test_doc_gold_tra_ve_so(tmp_path):
    p = tmp_path / "gold.csv"
    pd.DataFrame({"track_id": ["T1"], "v_gold": ["0.375"], "e_gold": ["0.625"]}).to_csv(p, index=False)
    out = doc_gold(p)
    assert out["v_gold"].iloc[0] == pytest.approx(0.375)
    assert out["e_gold"].dtype.kind == "f"


# --- lọc bài có nhãn ---------------------------------------------------------

def test_co_nhan_loai_rong_va_khong_ro():
    s = pd.Series(["vui", "", None, UNKNOWN, "buon"])
    assert list(co_nhan(s)) == [True, False, False, False, True]


# --- chấm từng hệ ------------------------------------------------------------

def test_it_bai_qua_thi_tra_nan():
    """Dưới 10 bài thì không chấm, tránh đưa ra tương quan vô nghĩa."""
    bang = _bang(["vui"] * 5, [0.5] * 5, [0.5] * 5)
    for row in cham_mot_he(bang, "mood_label", TAM):
        assert row["n"] == 5
        assert np.isnan(row["spearman"])


def test_he_hoan_hao_thi_spearman_bang_1():
    nhom = [g for g in GROUPS for _ in range(3)]
    toa_do = [TAM[g][0] for g in nhom]
    bang = _bang(nhom, toa_do, toa_do)
    for row in cham_mot_he(bang, "mood_label", TAM):
        assert row["spearman"] == pytest.approx(1.0)
        assert row["mae"] == pytest.approx(0.0)
        assert row["lệch_tb"] == pytest.approx(0.0)


def test_lech_tb_bat_dung_chieu():
    """Hệ đoán cao hơn người thì `lệch_tb` phải dương."""
    nhom = [g for g in GROUPS for _ in range(3)]
    thap = [TAM[g][0] - 0.1 for g in nhom]
    bang = _bang(nhom, thap, thap)
    for row in cham_mot_he(bang, "mood_label", TAM):
        assert row["lệch_tb"] == pytest.approx(0.1)
        assert row["mae"] == pytest.approx(0.1)


def test_chi_tinh_tren_bai_co_nhan():
    nhom = [g for g in GROUPS for _ in range(3)] + [UNKNOWN] * 5
    toa_do = [TAM[g][0] for g in nhom[:15]] + [0.0] * 5
    bang = _bang(nhom, toa_do, toa_do)
    for row in cham_mot_he(bang, "mood_label", TAM):
        assert row["n"] == 15


# --- thứ tự năm nhóm ---------------------------------------------------------

def test_dung_thu_tu_thi_rho_nhom_bang_1():
    nhom = [g for g in GROUPS for _ in range(2)]
    toa_do = [TAM[g][0] for g in nhom]
    bang = _bang(nhom, toa_do, toa_do)
    for row in thu_tu_nhom(bang, "mood_label", TAM):
        assert row["số_nhóm"] == 5
        assert row["spearman_nhóm"] == pytest.approx(1.0)


def test_nguoc_thu_tu_thi_rho_nhom_bang_am_1():
    """Đảo ngược hẳn phải ra −1, nếu không phép đo không phát hiện được sai chiều."""
    nhom = [g for g in GROUPS for _ in range(2)]
    dao = [TAM[GROUPS[len(GROUPS) - 1 - GROUPS.index(g)]][0] for g in nhom]
    bang = _bang(nhom, dao, dao)
    for row in thu_tu_nhom(bang, "mood_label", TAM):
        assert row["spearman_nhóm"] == pytest.approx(-1.0)


def test_duoi_ba_nhom_thi_khong_do_thu_tu():
    nhom = ["vui"] * 4 + ["buon"] * 4
    bang = _bang(nhom, [0.5] * 8, [0.5] * 8)
    for row in thu_tu_nhom(bang, "mood_label", TAM):
        assert np.isnan(row["spearman_nhóm"])


# --- trung bình theo nhóm ----------------------------------------------------

def test_trung_binh_theo_nhom_dung():
    bang = _bang(["vui", "vui", "buon"], [0.2, 0.4, 0.9], [0.1, 0.3, 0.7])
    tb = bang_trung_binh(bang, "mood_label", TAM).set_index("nhóm")
    assert tb.loc["vui", "gold_valence"] == pytest.approx(0.3)
    assert tb.loc["vui", "n"] == 2
    assert tb.loc["buon", "gold_energy"] == pytest.approx(0.7)


def test_trung_binh_bo_nhom_la():
    """Nhãn không nằm trong 5 nhóm thì bỏ, không được làm hỏng bảng."""
    bang = _bang(["vui", "nhom_la"], [0.2, 0.9], [0.1, 0.7])
    tb = bang_trung_binh(bang, "mood_label", TAM)
    assert list(tb["nhóm"]) == ["vui"]


def test_hai_truc_deu_duoc_cham():
    nhom = [g for g in GROUPS for _ in range(3)]
    toa_do = [TAM[g][0] for g in nhom]
    bang = _bang(nhom, toa_do, toa_do)
    assert {r["trục"] for r in cham_mot_he(bang, "mood_label", TAM)} == set(TRUC)
