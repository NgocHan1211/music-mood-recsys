"""Test cho cách 2 người gán + 1 người phán quyết.

Tập trung vào hai chỗ dễ sai lệch kết quả:
  - với 2 người, mọi bất đồng đều hoà phiếu -> nếu bỏ qua phán quyết thì gold chỉ
    còn bài dễ và tỷ lệ khớp với máy bị thổi lên;
  - file phán quyết không được bị đếm thành người gán thứ ba (kappa sai).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.mood import score_agreement as sa


def _wide(**cols) -> pd.DataFrame:
    d = pd.DataFrame(cols)
    d.index = [f"m{i:03d}" for i in range(len(d))]
    d.index.name = "item_id"
    return d


def _voted(wide: pd.DataFrame) -> pd.DataFrame:
    v = wide.apply(sa.majority_vote, axis=1, result_type="expand")
    v.columns = ["mood_chot", "so_phieu", "tranh_chap"]
    return wide.join(v)


# --- chốt nhãn với đúng 2 người ------------------------------------------- #

def test_hai_nguoi_trung_nhau_thi_chot_duoc():
    g = _voted(_wide(nhu=["vui", "buon"], han=["vui", "buon"]))
    assert list(g.mood_chot) == ["vui", "buon"]
    assert not g.tranh_chap.any()


def test_hai_nguoi_bat_dong_thi_luon_hoa_phieu():
    """Chỗ này là lý do phải có người phán quyết: 2 người không bao giờ có đa số."""
    g = _voted(_wide(nhu=["vui"], han=["buon"]))
    assert list(g.mood_chot) == [""]
    assert bool(g.tranh_chap.iloc[0])


def test_ba_nguoi_van_chot_bang_da_so():
    g = _voted(_wide(nhu=["vui"], han=["vui"], thy=["buon"]))
    assert g.mood_chot.iloc[0] == "vui" and not g.tranh_chap.iloc[0]


# --- áp phán quyết --------------------------------------------------------- #

def test_phan_quyet_chi_dien_bai_bat_dong(tmp_path):
    g = _voted(_wide(nhu=["vui", "buon"], han=["vui", "cang_thang"]))
    pq = tmp_path / "phan_quyet.csv"
    # phán quyết cho CẢ hai bài, kể cả bài đã đồng thuận
    pd.DataFrame({"item_id": ["m000", "m001"],
                  "mood_chinh": ["thu_gian", "buon"]}).to_csv(pq, index=False)
    out, n = sa.apply_adjudication(g, pq)
    assert n == 1                                   # chỉ bài bất đồng được điền
    assert out.loc["m000", "mood_chot"] == "vui"    # đồng thuận KHÔNG bị ghi đè
    assert out.loc["m000", "nguon_chot"] == "dong_thuan"
    assert out.loc["m001", "mood_chot"] == "buon"
    assert out.loc["m001", "nguon_chot"] == "phan_quyet"


def test_khong_co_file_phan_quyet_thi_khong_vo(tmp_path):
    g = _voted(_wide(nhu=["vui"], han=["buon"]))
    out, n = sa.apply_adjudication(g, tmp_path / "chua_co.csv")
    assert n == 0 and out.mood_chot.iloc[0] == "" and out.nguon_chot.iloc[0] == ""


def test_phan_quyet_ma_nhom_sai_thi_bao_loi(tmp_path):
    g = _voted(_wide(nhu=["vui"], han=["buon"]))
    pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["m000"], "mood_chinh": ["happy"]}).to_csv(pq, index=False)
    with pytest.raises(ValueError, match="mã nhóm sai"):
        sa.apply_adjudication(g, pq)


def test_phan_quyet_thieu_cot_thi_bao_loi(tmp_path):
    g = _voted(_wide(nhu=["vui"], han=["buon"]))
    pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["m000"]}).to_csv(pq, index=False)
    with pytest.raises(ValueError, match="mood_chinh"):
        sa.apply_adjudication(g, pq)


def test_phan_quyet_de_trong_thi_bai_do_khong_vao_gold(tmp_path):
    g = _voted(_wide(nhu=["vui"], han=["buon"]))
    pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["m000"], "mood_chinh": [""]}).to_csv(pq, index=False)
    out, n = sa.apply_adjudication(g, pq)
    assert n == 0 and out.mood_chot.iloc[0] == ""


# --- xuất danh sách tranh chấp -------------------------------------------- #

def test_xuat_tranh_chap_chi_lay_bai_bat_dong_va_khong_lo_nhan_may(tmp_path, monkeypatch):
    blind = tmp_path / "blind.csv"
    pd.DataFrame({"item_id": ["m000", "m001"],
                  "link_nghe_30s": ["u0", "u1"], "link_spotify": ["s0", "s1"],
                  "ten_bai": ["A", "B"], "nghe_si": ["X", "Y"],
                  "mood_chinh": ["", ""]}).to_csv(blind, index=False)
    monkeypatch.setattr(sa, "BLIND_CSV", blind)

    g = _voted(_wide(nhu=["vui", "buon"], han=["vui", "cang_thang"]))
    out = tmp_path / "pq.csv"
    n = sa.export_conflicts(g, ["nhu", "han"], out)
    d = pd.read_csv(out, dtype=str)

    assert n == 1 and list(d.item_id) == ["m001"]
    assert d.mood_chinh.isna().all() or (d.mood_chinh.fillna("") == "").all()
    # không được mang theo bất cứ cột nhãn máy nào
    assert not {"mood_label", "mood_pred", "mood_source", "confidence"} & set(d.columns)
    # phải có đủ ngữ cảnh để nghe và quyết định
    assert {"link_nghe_30s", "ten_bai", "nghe_si", "nhu", "han"} <= set(d.columns)


# --- đọc file gán nhãn ----------------------------------------------------- #

def _viet_nhan(d: Path, ten: str, nhan: list[str]) -> None:
    pd.DataFrame({"item_id": [f"m{i:03d}" for i in range(len(nhan))],
                  "mood_chinh": nhan}).to_csv(d / f"nhan_{ten}.csv", index=False)


def test_bo_nguoi_chua_gan_bai_nao(tmp_path, monkeypatch):
    """File của người phán quyết rỗng — giữ lại thì dropna() xoá sạch mọi bài."""
    monkeypatch.setattr(sa, "ANNOTATION_DIR", tmp_path)
    _viet_nhan(tmp_path, "nhu", ["vui", "buon"])
    _viet_nhan(tmp_path, "han", ["vui", "cang_thang"])
    _viet_nhan(tmp_path, "thy", ["", ""])
    wide = sa.read_annotations(None)
    assert list(wide.columns) == ["han", "nhu"]
    assert len(wide.dropna()) == 2


def test_duoi_hai_nguoi_co_nhan_thi_bao_loi(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "ANNOTATION_DIR", tmp_path)
    _viet_nhan(tmp_path, "nhu", ["vui", "buon"])
    _viet_nhan(tmp_path, "han", ["", ""])
    with pytest.raises(FileNotFoundError, match="ít nhất 2 người"):
        sa.read_annotations(None)


def test_file_phan_quyet_khong_bi_dem_thanh_nguoi_gan(tmp_path, monkeypatch):
    """`phan_quyet.csv` nằm ngoài mẫu nhan_*.csv nên không được lọt vào danh sách người gán."""
    monkeypatch.setattr(sa, "ANNOTATION_DIR", tmp_path)
    _viet_nhan(tmp_path, "nhu", ["vui", "buon"])
    _viet_nhan(tmp_path, "han", ["vui", "cang_thang"])
    pd.DataFrame({"item_id": ["m001"], "mood_chinh": ["buon"]}).to_csv(
        tmp_path / "phan_quyet.csv", index=False)
    wide = sa.read_annotations(None)
    assert list(wide.columns) == ["han", "nhu"]


# --- kappa với đúng 2 người ----------------------------------------------- #

def test_voi_hai_nguoi_fleiss_bang_scott_pi_khong_bang_cohen():
    """Phải gọi đúng tên: công thức Fleiss cho 2 người ra Scott's pi, khác Cohen."""
    a = pd.Series(["vui"] * 7 + ["buon"] * 3)
    b = pd.Series(["vui"] * 5 + ["buon"] * 5)
    wide = pd.DataFrame({"a": a, "b": b})
    counts = np.zeros((len(wide), len(sa.LABELS)), dtype=int)
    for j, lab in enumerate(sa.LABELS):
        counts[:, j] = (wide == lab).sum(axis=1).to_numpy()
    fleiss = sa.fleiss_kappa(counts)

    # Scott's pi tính độc lập: biên GỘP của cả hai người
    po = float((a == b).mean())
    pooled = pd.concat([a, b]).value_counts(normalize=True)
    pe = float((pooled ** 2).sum())
    scott = (po - pe) / (1 - pe)

    assert fleiss == pytest.approx(scott, abs=1e-9)
    assert sa.cohen_kappa(a, b) != pytest.approx(fleiss, abs=1e-6)
