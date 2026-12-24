"""Test cho module phân xử ba cấu hình bằng nhãn gold."""
import numpy as np
import pandas as pd
import pytest

from src.mood.cham_cau_hinh_gold import CAU_HINH, _rho, cham, so_cap, toa_do

TAM = {"vui": (0.8, 0.7), "buon": (0.2, 0.6), "thu_gian": (0.4, 0.3),
       "nang_dong": (0.7, 0.9), "cang_thang": (0.3, 0.8)}


def _bang(n=40, seed=0):
    """Bảng giả: hai cấu hình gán nhãn, gold là tọa độ tâm nhóm cộng nhiễu."""
    rng = np.random.default_rng(seed)
    nhom = rng.choice(list(TAM), n)
    v = np.array([TAM[g][0] for g in nhom]) + rng.normal(0, 0.05, n)
    e = np.array([TAM[g][1] for g in nhom]) + rng.normal(0, 0.05, n)
    return pd.DataFrame({
        "track_id": [f"T{i:03d}" for i in range(n)],
        "v_gold": v, "e_gold": e,
        "chinh_thuc": nhom, "src_chinh_thuc": "model",
        "conghe": nhom, "src_conghe": "model",
        "ast": nhom, "src_ast": "model",
    })


def test_ba_cau_hinh_duoc_khai_bao_du():
    assert set(CAU_HINH) == {"chinh_thuc", "conghe", "ast"}
    for tep, tam, ten in CAU_HINH.values():
        assert tep.endswith(".parquet") and tam.endswith(".json") and ten


def test_toa_do_quy_dung_tam_nhom():
    s = pd.Series(["vui", "buon", None, "khong_co_nhom"])
    assert toa_do(s, TAM, 0).tolist()[:2] == [0.8, 0.2]
    assert toa_do(s, TAM, 0).isna().tolist()[2:] == [True, True]


def test_toa_do_truc_energy_lay_phan_tu_thu_hai():
    assert toa_do(pd.Series(["nang_dong"]), TAM, 1).iloc[0] == 0.9


def test_cham_ra_du_hai_truc_cho_moi_cau_hinh():
    d = cham(_bang(), {t: TAM for t in CAU_HINH}, chi_model=True)
    assert len(d) == 6
    assert set(d["trục"]) == {"valence", "energy"}


def test_cham_bo_qua_cau_hinh_duoi_10_bai():
    b = _bang(n=8)
    assert cham(b, {t: TAM for t in CAU_HINH}, chi_model=True).empty


def test_ci_bao_quanh_uoc_luong_diem():
    d = cham(_bang(n=60), {t: TAM for t in CAU_HINH}, chi_model=True)
    assert (d.ci_thấp <= d.spearman).all() and (d.spearman <= d.ci_cao).all()


def test_hai_cau_hinh_giong_het_thi_hieu_so_bang_0():
    """Hai cấu hình gán y hệt nhau -> hiệu số rho phải đúng 0, CI kẹp 0."""
    out = so_cap(_bang(), {t: TAM for t in CAU_HINH}, "ast", "chinh_thuc", True)
    assert len(out) == 2
    for r in out:
        assert r["hiệu_rho"] == pytest.approx(0.0, abs=1e-12)
        assert r["loại_được_0"] is False


def test_so_cap_chi_tinh_tren_bai_ca_hai_cung_co_nhan():
    b = _bang()
    b.loc[:5, "ast"] = None
    out = so_cap(b, {t: TAM for t in CAU_HINH}, "ast", "chinh_thuc", True)
    assert all(r["n_chung"] == len(b) - 6 for r in out)


def test_chi_model_loc_dung_bai_nguon_model():
    b = _bang()
    b.loc[:9, ["src_ast", "src_chinh_thuc"]] = "tag"
    out = so_cap(b, {t: TAM for t in CAU_HINH}, "ast", "chinh_thuc", True)
    assert all(r["n_chung"] == len(b) - 10 for r in out)
    rong = so_cap(b, {t: TAM for t in CAU_HINH}, "ast", "chinh_thuc", False)
    assert all(r["n_chung"] == len(b) for r in rong)


def test_loai_duoc_0_dung_khi_ci_nam_mot_phia():
    """Một cấu hình gán đúng, cấu hình kia gán ngẫu nhiên -> phải tách được."""
    b = _bang(n=120, seed=1)
    rng = np.random.default_rng(7)
    b["chinh_thuc"] = rng.choice(list(TAM), len(b))
    out = so_cap(b, {t: TAM for t in CAU_HINH}, "ast", "chinh_thuc", True)
    assert all(r["hiệu_rho"] > 0 for r in out)
    assert any(r["loại_được_0"] for r in out)


def test_rho_doi_dau_khi_dao_thu_tu():
    x = np.array([1.0, 2, 3, 4, 5])
    assert _rho(x, x) == pytest.approx(1.0)
    assert _rho(x, x[::-1]) == pytest.approx(-1.0)
