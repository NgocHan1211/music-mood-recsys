"""Test cho `src.mood.cham_nhan_loi_gold`."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.mood.cham_nhan_loi_gold import (VE_MA, _khoa, boot_rho, cham,
                                         doc_nhan_loi, noi_gold, tach_nhom,
                                         theo_nhom, thu_tu_nhom, toa_do)
from src.mood.config import GROUPS

TAM = {"vui": (0.65, 0.64), "buon": (0.31, 0.59), "thu_gian": (0.40, 0.48),
       "nang_dong": (0.49, 0.80), "cang_thang": (0.30, 0.88)}


def _phieu(rows) -> pd.DataFrame:
    return pd.DataFrame([
        {"track_id": f"{t}\t{a}", "title": t, "artist": a, "status": st,
         "language": "English", "top_mood": top,
         "mood_scores": json.dumps(sc), "confidence": 0.8,
         "themes": "x", "method": "llm", "error": None}
        for t, a, st, top, sc in rows])


def _ghi(tmp_path, d):
    f = tmp_path / "loi.csv"
    d.to_csv(f, index=False, encoding="utf-8-sig")
    return f


# --- doc_nhan_loi -----------------------------------------------------------

def test_doc_nhan_loi_chuan_hoa_ve_tong_1(tmp_path):
    """Vector của Hân không tổng bằng 1; phải chuẩn hóa trước khi làm trọng số."""
    sc = {"happy": 0.2, "sad": 0.3, "relaxed": 0.4, "energetic": 0.5, "tense": 0.6}
    d = doc_nhan_loi(_ghi(tmp_path, _phieu([("A", "X", "ok", "tense", sc)])))
    assert d[[f"p_{g}" for g in GROUPS]].sum(axis=1).iloc[0] == pytest.approx(1.0)


def test_doc_nhan_loi_doi_ten_nhom_sang_ma_viet(tmp_path):
    sc = {"happy": 1.0, "sad": 0.0, "relaxed": 0.0, "energetic": 0.0, "tense": 0.0}
    d = doc_nhan_loi(_ghi(tmp_path, _phieu([("A", "X", "ok", "happy", sc)])))
    assert d.nhom_loi.iloc[0] == "vui"
    assert d.p_vui.iloc[0] == pytest.approx(1.0)


def test_doc_nhan_loi_danh_dau_dong_loi(tmp_path):
    sc = {"happy": 1.0}
    d = doc_nhan_loi(_ghi(tmp_path, _phieu([
        ("A", "X", "ok", "happy", sc), ("B", "Y", "error", "happy", sc)])))
    assert list(d.loi) == [False, True]


def test_doc_nhan_loi_mood_scores_hong_khong_lam_vo(tmp_path):
    """JSON hỏng -> xác suất rỗng, không ném lỗi giữa chừng."""
    d = _phieu([("A", "X", "ok", "happy", {"happy": 1.0})])
    d.loc[0, "mood_scores"] = "{khong-phai-json"
    out = doc_nhan_loi(_ghi(tmp_path, d))
    assert out[[f"p_{g}" for g in GROUPS]].iloc[0].isna().all()


def test_doc_nhan_loi_thieu_cot_thi_bao(tmp_path):
    d = _phieu([("A", "X", "ok", "happy", {"happy": 1.0})]).drop(columns=["method"])
    with pytest.raises(ValueError, match="Thiếu cột"):
        doc_nhan_loi(_ghi(tmp_path, d))


def test_ve_ma_phu_het_nam_nhom():
    assert sorted(VE_MA.values()) == sorted(GROUPS)


# --- khóa nối ---------------------------------------------------------------

def test_khoa_bo_qua_hoa_thuong_va_khoang_trang():
    a = _khoa(pd.Series(["  Hey Jude "]), pd.Series(["The BEATLES"]))
    b = _khoa(pd.Series(["hey jude"]), pd.Series(["the beatles"]))
    assert a.iloc[0] == b.iloc[0]


# --- toa_do -----------------------------------------------------------------

def test_toa_do_cung_lay_dung_tam_nhom():
    bang = pd.DataFrame({"nhom_loi": ["vui", "cang_thang"]})
    for g in GROUPS:
        bang[f"p_{g}"] = 0.0
    assert list(toa_do(bang, TAM, "cung", 0)) == [0.65, 0.30]
    assert list(toa_do(bang, TAM, "cung", 1)) == [0.64, 0.88]


def test_toa_do_mem_la_ky_vong_tren_phan_phoi():
    """Nửa `vui` nửa `cang_thang` phải ra đúng trung điểm hai tâm."""
    bang = pd.DataFrame({"nhom_loi": ["vui"]})
    for g in GROUPS:
        bang[f"p_{g}"] = 0.5 if g in ("vui", "cang_thang") else 0.0
    assert toa_do(bang, TAM, "mem", 0).iloc[0] == pytest.approx((0.65 + 0.30) / 2)


def test_toa_do_mem_trung_cung_khi_phan_phoi_mot_nong():
    bang = pd.DataFrame({"nhom_loi": ["nang_dong"]})
    for g in GROUPS:
        bang[f"p_{g}"] = 1.0 if g == "nang_dong" else 0.0
    assert (toa_do(bang, TAM, "mem", 1).iloc[0]
            == pytest.approx(toa_do(bang, TAM, "cung", 1).iloc[0]))


# --- bootstrap --------------------------------------------------------------

def test_boot_rho_bao_quanh_uoc_luong_diem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=120)
    y = x + rng.normal(scale=0.8, size=120)
    from scipy.stats import spearmanr
    rho = spearmanr(x, y).statistic
    lo, hi = boot_rho(x, y, n_boot=400)
    assert lo < rho < hi


def test_boot_rho_mau_qua_nho_tra_nan():
    lo, hi = boot_rho(np.arange(5.0), np.arange(5.0), n_boot=50)
    assert np.isnan(lo) and np.isnan(hi)


def test_boot_rho_lap_lai_cho_cung_ket_qua():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=60), rng.normal(size=60)
    assert boot_rho(x, y, n_boot=200) == boot_rho(x, y, n_boot=200)


# --- chấm trên bảng đã nối --------------------------------------------------

def _bang(n=40, seed=0):
    rng = np.random.default_rng(seed)
    nhom = rng.choice(GROUPS, n)
    d = pd.DataFrame({
        "nhom_loi": nhom,
        "v_gold": [TAM[g][0] + rng.normal(scale=0.05) for g in nhom],
        "e_gold": [TAM[g][1] + rng.normal(scale=0.05) for g in nhom],
        "loi": False,
    })
    for g in GROUPS:
        d[f"p_{g}"] = (nhom == g).astype(float)
    return d


def test_cham_bo_qua_dong_loi():
    d = _bang()
    d.loc[d.index[:5], "loi"] = True
    assert cham(d, TAM, "cung")[0]["n"] == len(d) - 5


def test_cham_nhan_ra_tuong_quan_manh_khi_nhan_dung():
    r = cham(_bang(), TAM, "cung")
    assert r[0]["spearman"] > 0.8
    assert r[0]["ci_thấp"] > 0


def test_cham_lech_tb_doi_dau_khi_dich_gold():
    d = _bang()
    d["v_gold"] -= 0.2
    assert cham(d, TAM, "cung")[0]["lệch_tb"] > 0.15


def test_thu_tu_nhom_bang_1_khi_dung_thu_tu():
    out = thu_tu_nhom(_bang(80), TAM)
    assert out[0]["spearman_nhóm"] == pytest.approx(1.0)


def test_tach_nhom_bat_duoc_khac_biet():
    out = tach_nhom(_bang(80))
    assert out[0]["p"] < 0.01


def test_theo_nhom_tra_du_nam_nhom():
    tb = theo_nhom(_bang(100), TAM)
    assert len(tb) == 5
    assert set(tb.nhóm) == set(GROUPS)


# --- nối gold ---------------------------------------------------------------

def test_noi_gold_khop_theo_ten_va_nghe_si(tmp_path):
    loi = doc_nhan_loi(_ghi(tmp_path, _phieu([
        ("Hey Jude", "The Beatles", "ok", "happy", {"happy": 1.0})])))
    gold = pd.DataFrame({"track_id": ["T1"], "v_gold": [0.5], "e_gold": [0.5]})
    meta = tmp_path / "meta.csv"
    pd.DataFrame({"track_id": ["T1"], "ten_bai": ["hey jude"],
                  "nghe_si": ["THE BEATLES"]}).to_csv(meta, index=False)
    out = noi_gold(loi, gold, meta)
    assert len(out) == 1 and out.nhom_loi.iloc[0] == "vui"


def test_noi_gold_bai_thieu_thi_de_trong(tmp_path):
    """Bài không có lời (nhạc không lời) phải ra NaN chứ không bị loại khỏi bảng."""
    loi = doc_nhan_loi(_ghi(tmp_path, _phieu([
        ("A", "X", "ok", "happy", {"happy": 1.0})])))
    gold = pd.DataFrame({"track_id": ["T1", "T2"], "v_gold": [0.5, 0.6],
                         "e_gold": [0.5, 0.6]})
    meta = tmp_path / "meta.csv"
    pd.DataFrame({"track_id": ["T1", "T2"], "ten_bai": ["A", "B"],
                  "nghe_si": ["X", "Y"]}).to_csv(meta, index=False)
    out = noi_gold(loi, gold, meta)
    assert len(out) == 2
    assert out.nhom_loi.isna().sum() == 1
