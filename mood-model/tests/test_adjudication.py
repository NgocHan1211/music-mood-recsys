"""Test cho cách 2 người gán + 1 người phán quyết.

Tập trung vào hai chỗ dễ sai lệch kết quả:
  - với 2 người, mọi bất đồng đều hoà phiếu -> nếu bỏ qua phán quyết thì gold chỉ
    còn bài dễ và tỷ lệ khớp với máy bị thổi lên;
  - file phán quyết không được bị đếm thành người gán thứ ba (kappa sai).
"""
from __future__ import annotations

import pathlib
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


# --- phán quyết phải chọn GIỮA HAI nhãn đã bỏ ----------------------------- #

def test_phan_quyet_ma_thu_ba_thi_khong_vao_gold(tmp_path):
    """Ba phiếu chia 1–1–1 thì không có đa số — đây là lý do đổi luật (mục 36.6)."""
    g = _voted(_wide(nhu=["vui"], han=["buon"]))
    pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["m000"], "mood_chinh": ["thu_gian"]}).to_csv(pq, index=False)
    out, n = sa.apply_adjudication(g, pq, ["nhu", "han"])
    assert n == 0
    assert out.loc["m000", "mood_chot"] == ""           # KHÔNG vào gold
    assert out.loc["m000", "nguon_chot"] == "phan_quyet_khac"
    assert out.loc["m000", "phan_quyet_khac"] == "thu_gian"   # nhưng không mất nhãn


def test_phan_quyet_trung_mot_trong_hai_thi_co_da_so_that(tmp_path):
    g = _voted(_wide(nhu=["vui", "vui"], han=["buon", "cang_thang"]))
    pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["m000", "m001"],
                  "mood_chinh": ["buon", "vui"]}).to_csv(pq, index=False)
    out, n = sa.apply_adjudication(g, pq, ["nhu", "han"])
    assert n == 2
    assert list(out.mood_chot) == ["buon", "vui"]
    assert (out.nguon_chot == "phan_quyet").all()


def test_suy_ra_nguoi_gan_khi_khong_truyen_raters(tmp_path):
    """Không truyền `raters` thì phải suy đúng, không được coi cột phụ là người gán."""
    g = _voted(_wide(nhu=["vui"], han=["buon"]))
    pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["m000"], "mood_chinh": ["buon"]}).to_csv(pq, index=False)
    out, n = sa.apply_adjudication(g, pq)
    assert n == 1 and out.loc["m000", "mood_chot"] == "buon"


# --- xuất danh sách cho người phán quyết ---------------------------------- #

def _blind(tmp_path, n: int) -> pathlib.Path:
    b = tmp_path / "blind.csv"
    pd.DataFrame({"item_id": [f"m{i:03d}" for i in range(n)],
                  "link_nghe_30s": [f"u{i}" for i in range(n)],
                  "link_spotify": [f"s{i}" for i in range(n)],
                  "ten_bai": [f"B{i}" for i in range(n)],
                  "nghe_si": [f"N{i}" for i in range(n)]}).to_csv(b, index=False)
    return b


def test_xuat_tranh_chap_chi_lay_bai_bat_dong_va_khong_lo_nhan_may(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "BLIND_CSV", _blind(tmp_path, 2))
    g = _voted(_wide(nhu=["vui", "buon"], han=["vui", "cang_thang"]))
    out = tmp_path / "pq.csv"
    r = sa.export_conflicts(g, ["nhu", "han"], out, key_out=tmp_path / "key.csv")
    d = pd.read_csv(out, dtype=str)

    assert r["n"] == 1 and r["n_tranh_chap"] == 1 and list(d.item_id) == ["m001"]
    assert (d.mood_chinh.fillna("") == "").all()
    # không được mang theo bất cứ cột nhãn máy nào
    assert not {"mood_label", "mood_pred", "mood_source", "confidence"} & set(d.columns)
    # phải có đủ ngữ cảnh để nghe và quyết định
    assert {"link_nghe_30s", "ten_bai", "nghe_si", "lua_chon_1", "lua_chon_2"} <= set(d.columns)
    # hai phương án đúng là hai nhãn hai người đã bỏ
    assert {d.lua_chon_1[0], d.lua_chon_2[0]} == {"buon", "cang_thang"}


def test_xuat_khong_lo_ten_nguoi_gan(tmp_path, monkeypatch):
    """Biết cột nào của ai thì người phán quyết có thể nghiêng về một người hệ thống."""
    monkeypatch.setattr(sa, "BLIND_CSV", _blind(tmp_path, 2))
    g = _voted(_wide(nhu=["vui", "buon"], han=["vui", "cang_thang"]))
    out = tmp_path / "pq.csv"
    sa.export_conflicts(g, ["nhu", "han"], out, key_out=tmp_path / "key.csv")
    cols = set(pd.read_csv(out, dtype=str).columns)
    assert not {"nhu", "han"} & cols


def test_bai_chung_tron_vao_va_khong_phan_biet_duoc(tmp_path, monkeypatch):
    n = 40
    monkeypatch.setattr(sa, "BLIND_CSV", _blind(tmp_path, n))
    # 20 bài đồng thuận + 20 bài tranh chấp
    nhu = ["vui", "buon", "thu_gian", "nang_dong"] * 5 + ["vui"] * 20
    han = ["vui", "buon", "thu_gian", "nang_dong"] * 5 + ["buon"] * 20
    g = _voted(_wide(nhu=nhu, han=han))
    out, key = tmp_path / "pq.csv", tmp_path / "key.csv"
    r = sa.export_conflicts(g, ["nhu", "han"], out, n_chung=8, key_out=key)
    d = pd.read_csv(out, dtype=str); k = pd.read_csv(key, dtype=str)

    assert r["n_tranh_chap"] == 20 and r["n_bai_chung"] == 8 and r["n"] == 28
    # bài chứng KHÔNG được đánh dấu trong file người phán quyết điền
    assert not {"loai", "dap_an_chung"} & set(d.columns)
    # mọi dòng đều có đúng hai phương án khác nhau -> nhìn vào không biết dòng nào là chứng
    assert (d.lua_chon_1 != d.lua_chon_2).all()
    assert d.lua_chon_1.notna().all() and d.lua_chon_2.notna().all()
    # khoá ghi đúng loại và đáp án
    chung = k[k.loai == "bai_chung"]
    assert len(chung) == 8 and chung.dap_an_chung.notna().all()
    assert (k[k.loai == "tranh_chap"].dap_an_chung.fillna("") == "").all()
    # đáp án đồng thuận luôn là một trong hai phương án của bài chứng đó
    assert all(r.dap_an_chung in {r.lua_chon_1, r.lua_chon_2} for _, r in chung.iterrows())


def test_bai_chung_chia_deu_theo_nhan_dong_thuan(tmp_path, monkeypatch):
    """Dồn hết bài chứng vào một nhóm thì chỉ đo được người phán quyết trên nhóm đó."""
    n = 40
    monkeypatch.setattr(sa, "BLIND_CSV", _blind(tmp_path, n))
    nhu = ["vui"] * 10 + ["buon"] * 10 + ["thu_gian"] * 10 + ["vui"] * 10
    han = ["vui"] * 10 + ["buon"] * 10 + ["thu_gian"] * 10 + ["buon"] * 10
    g = _voted(_wide(nhu=nhu, han=han))
    key = tmp_path / "key.csv"
    sa.export_conflicts(g, ["nhu", "han"], tmp_path / "pq.csv", n_chung=9, key_out=key)
    chung = pd.read_csv(key, dtype=str).query("loai == 'bai_chung'")
    assert chung.dap_an_chung.nunique() == 3, chung.dap_an_chung.value_counts().to_dict()


def test_thu_tu_hai_phuong_an_duoc_dao(tmp_path, monkeypatch):
    """Nếu không đảo, đáp án bài chứng luôn ở cột 1 và lộ ngay."""
    n = 60
    monkeypatch.setattr(sa, "BLIND_CSV", _blind(tmp_path, n))
    g = _voted(_wide(nhu=["vui"] * n, han=["buon"] * n))
    out = tmp_path / "pq.csv"
    sa.export_conflicts(g, ["nhu", "han"], out, key_out=tmp_path / "key.csv")
    d = pd.read_csv(out, dtype=str)
    assert d.lua_chon_1.nunique() == 2, "cột 1 luôn một nhãn -> chưa đảo thứ tự"


def test_nhan_gan_nhat_trung_cac_o_nham_lan_that():
    """Nhiễu phải hợp lý: hai nhóm gần nhất đúng là các ô nhầm lẫn lớn ở mục 36.2."""
    cfg = {"manual_centroids": {"vui": [0.80, 0.75], "buon": [0.20, 0.30],
                                "thu_gian": [0.60, 0.30], "nang_dong": [0.60, 0.90],
                                "cang_thang": [0.25, 0.85]}}
    assert sa.nhan_gan_nhat("vui", cfg, 1) == ["nang_dong"]
    assert sa.nhan_gan_nhat("buon", cfg, 1) == ["thu_gian"]
    assert sa.nhan_gan_nhat("cang_thang", cfg, 1) == ["nang_dong"]
    assert "vui" in sa.nhan_gan_nhat("nang_dong", cfg, 2)
    # khong_ro không có toạ độ -> trả về cả 5 nhóm có tên
    assert set(sa.nhan_gan_nhat("khong_ro", cfg)) == set(sa.GROUPS)


# --- chấm chính người phán quyết ------------------------------------------ #

def test_score_controls_dem_dung(tmp_path):
    key = tmp_path / "key.csv"; pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["a", "b", "c", "d"],
                  "loai": ["bai_chung"] * 3 + ["tranh_chap"],
                  "dap_an_chung": ["vui", "buon", "vui", ""],
                  "lua_chon_1": ["vui", "buon", "vui", "vui"],
                  "lua_chon_2": ["nang_dong"] * 4}).to_csv(key, index=False)
    pd.DataFrame({"item_id": ["a", "b", "c", "d"],
                  "mood_chinh": ["vui", "nang_dong", "vui", "vui"]}).to_csv(pq, index=False)
    r = sa.score_controls(pq, key)
    assert r["n"] == 3 and r["n_dung"] == 2
    assert r["ty_le"] == pytest.approx(2 / 3)
    lo, hi = r["ktc"]
    assert 0.0 <= lo < r["ty_le"] < hi <= 1.0      # Wilson không vượt [0, 1]
    assert r["chua_tra_loi"] == 0


def test_score_controls_bo_bai_chung_chua_phan_quyet(tmp_path):
    key = tmp_path / "key.csv"; pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["a", "b"], "loai": ["bai_chung"] * 2,
                  "dap_an_chung": ["vui", "buon"],
                  "lua_chon_1": ["vui", "buon"],
                  "lua_chon_2": ["nang_dong", "thu_gian"]}).to_csv(key, index=False)
    pd.DataFrame({"item_id": ["a", "b"], "mood_chinh": ["vui", ""]}).to_csv(pq, index=False)
    r = sa.score_controls(pq, key)
    assert r["n"] == 1 and r["n_dung"] == 1 and r["chua_tra_loi"] == 1


def test_score_controls_khong_co_bai_chung_thi_tra_none(tmp_path):
    key = tmp_path / "key.csv"; pq = tmp_path / "pq.csv"
    pd.DataFrame({"item_id": ["a"], "loai": ["tranh_chap"], "dap_an_chung": [""],
                  "lua_chon_1": ["vui"], "lua_chon_2": ["buon"]}).to_csv(key, index=False)
    pd.DataFrame({"item_id": ["a"], "mood_chinh": ["vui"]}).to_csv(pq, index=False)
    assert sa.score_controls(pq, key) is None
    assert sa.score_controls(tmp_path / "chua_co.csv", key) is None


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
