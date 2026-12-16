"""Test cho bài neo ẩn trộn vào phiếu gán nhãn v2.

Neo ẩn chỉ đo được nếu thỏa ba điều, nên test bám đúng ba điều đó:
  1. Phủ hai đầu mỗi trục — chỗ mỏng nhất của bản hiệu chuẩn.
  2. Người gán không phân biệt được bài neo với bài thật.
  3. Neo rải đều khắp phiếu, vì mục đích là bắt trôi hiệu chuẩn giữa chừng.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mood.build_label_set_v2 import (
    ANSWER_COLS_V2,
    BASE_COLS,
    TRUC,
    _phieu_trong,
    _rai_deu,
    chon_neo,
    tron_neo,
)


def _cal(n: int = 20, seed: int = 0) -> pd.DataFrame:
    """Bản hiệu chuẩn giả, trải đủ mức 1–5 trên cả hai trục."""
    rng = np.random.default_rng(seed)
    v = [1, 5, 3, 3] + list(rng.integers(1, 6, n - 4))
    e = [5, 4, 1, 3] + list(rng.integers(1, 6, n - 4))
    return pd.DataFrame(
        {
            "item_id": [f"C{i:03d}" for i in range(1, n + 1)],
            "link_nghe_30s": [f"http://nghe/{i}" for i in range(n)],
            "link_spotify": [f"http://sp/{i}" for i in range(n)],
            "ten_bai": [f"bai {i}" for i in range(n)],
            "nghe_si": [f"nghe si {i}" for i in range(n)],
            "valence": v[:n],
            "energy": e[:n],
            "lyrics_chorus": list(rng.integers(1, 6, n)),
        }
    )


def _blind(n: int = 180) -> pd.DataFrame:
    d = pd.DataFrame(
        {
            "item_id": [f"M{i:03d}" for i in range(1, n + 1)],
            "link_nghe_30s": [f"http://m/{i}" for i in range(n)],
            "link_spotify": [f"http://msp/{i}" for i in range(n)],
            "ten_bai": [f"bai chinh {i}" for i in range(n)],
            "nghe_si": [f"nghe si chinh {i}" for i in range(n)],
        }
    )
    for c in ANSWER_COLS_V2:
        d[c] = ""
    return d


# --- 1. Phủ hai đầu mỗi trục ------------------------------------------------


def test_neo_luon_phu_hai_dau_cua_ca_hai_truc():
    """Mức 1 và 5 mỗi trục chỉ tựa vào một bài; bốc ngẫu nhiên là mất."""
    cal = _cal()
    neo = chon_neo(cal, n=12, seed=2026)
    for truc in ("valence", "energy"):
        assert neo[truc].min() == cal[truc].min(), f"mất đầu dưới của {truc}"
        assert neo[truc].max() == cal[truc].max(), f"mất đầu trên của {truc}"


def test_neo_phu_hai_dau_voi_moi_seed():
    """Điều kiện thật sự cần: không phải ăn may một seed."""
    cal = _cal()
    for seed in range(25):
        neo = chon_neo(cal, n=12, seed=seed)
        for truc in ("valence", "energy"):
            assert neo[truc].min() == cal[truc].min()
            assert neo[truc].max() == cal[truc].max()


def test_n_qua_nho_thi_bao_loi_thay_vi_bo_am_tham():
    with pytest.raises(ValueError, match="hai đầu hai trục"):
        chon_neo(_cal(), n=3, seed=2026)


def test_ban_hieu_chuan_chua_cham_du_thi_bao_loi():
    cal = _cal(n=8)
    with pytest.raises(ValueError, match="chỉ có 8 bài"):
        chon_neo(cal, n=12, seed=2026)


def test_bo_qua_dong_chua_cham():
    """Dòng thiếu điểm không được tính là bài neo dùng được."""
    cal = _cal()
    cal.loc[cal.index[4:], "energy"] = np.nan
    with pytest.raises(ValueError, match="chỉ có 4 bài"):
        chon_neo(cal, n=12, seed=2026)


def test_thieu_cot_truc_thi_bao_loi():
    cal = _cal().drop(columns=["energy"])
    with pytest.raises(ValueError, match="thiếu cột energy"):
        chon_neo(cal, n=12, seed=2026)


# --- 2. Không phân biệt được neo với bài thật -------------------------------


def test_phieu_khong_lo_bai_nao_la_neo():
    """Phiếu giao cho người gán chỉ được có cột của phiếu, không cột phân loại."""
    phieu, _ = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu", "han"], seed=2026)
    for d in phieu.values():
        assert list(d.columns) == BASE_COLS + ANSWER_COLS_V2
        assert "loai" not in d.columns and "ma_goc" not in d.columns


def test_ma_moi_khong_suy_ra_duoc_goc():
    """Mã B### đánh lại hết; giữ C0xx trong phiếu là lộ ngay."""
    phieu, _ = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu"], seed=2026)
    ma = phieu["nhu"].item_id
    assert ma.str.fullmatch(r"B\d{3}").all()
    assert set(ma) == {f"B{i:03d}" for i in range(1, 193)}


def test_dap_an_neo_khong_nam_trong_phieu():
    phieu, key = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu"], seed=2026)
    for truc in TRUC:
        assert f"{truc}_chot" not in phieu["nhu"].columns
        # và ô chấm phải trống hết
        assert (phieu["nhu"][truc] == "").all()
    assert (key.loai == "neo").sum() == 12


def test_key_chi_ghi_dap_an_cho_bai_neo():
    _, key = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu"], seed=2026)
    neo = key[key.loai == "neo"]
    chinh = key[key.loai == "chinh"]
    for truc in TRUC:
        assert (neo[f"{truc}_chot"] != "").all()
        assert (chinh[f"{truc}_chot"] == "").all()
    # thang 1–5 dạng số nguyên, không phải "3.0"
    assert neo.valence_chot.str.fullmatch(r"[1-5]").all()


def test_ba_phieu_cung_ma_nhung_khac_thu_tu():
    """Cùng mã để chấm chéo được; khác thứ tự để không đối chiếu theo số dòng."""
    phieu, _ = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu", "han", "thy"], seed=2026)
    tap_ma = {frozenset(d.item_id) for d in phieu.values()}
    thu_tu = {tuple(d.item_id) for d in phieu.values()}
    assert len(tap_ma) == 1, "ba phiếu phải cùng tập mã"
    assert len(thu_tu) == 3, "ba phiếu phải khác thứ tự dòng"


def test_so_dong_dung_va_khong_lap():
    phieu, key = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu", "han"], seed=2026)
    for d in phieu.values():
        assert len(d) == 192
        assert d.item_id.is_unique
    assert len(key) == 192
    assert (key.loai == "chinh").sum() == 180


def test_giu_nguyen_180_bai_goc():
    """Không được đánh rơi hay đổi bài nào của tập chính."""
    blind = _blind()
    _, key = tron_neo(blind, chon_neo(_cal(), 12, 2026), ["nhu"], seed=2026)
    assert set(key.ma_goc[key.loai == "chinh"]) == set(blind.item_id)


# --- 3. Neo rải đều khắp phiếu ----------------------------------------------


def test_moi_khoi_dung_mot_bai_neo():
    """12 neo trên 192 dòng -> mỗi khối 16 dòng đúng 1 bài."""
    rng = np.random.default_rng(0)
    chinh = [f"M{i:03d}" for i in range(180)]
    neo = [f"N{i:02d}" for i in range(12)]
    thu_tu = _rai_deu(chinh, neo, rng)
    assert len(thu_tu) == 192
    vi_tri = [i for i, m in enumerate(thu_tu) if m in set(neo)]
    for i, v in enumerate(vi_tri):
        assert i * 16 <= v < (i + 1) * 16, f"bài neo thứ {i} rơi ra ngoài khối"


def test_khoang_trong_bi_chan_tren():
    """Điều kiện thật sự cần: xáo thuần từng cho khoảng trống 75 dòng."""
    ma_neo_set = None
    for seed in range(20):
        rng = np.random.default_rng(seed)
        chinh = [f"M{i:03d}" for i in range(180)]
        neo = [f"N{i:02d}" for i in range(12)]
        ma_neo_set = set(neo)
        thu_tu = _rai_deu(chinh, neo, rng)
        pos = [i for i, m in enumerate(thu_tu) if m in ma_neo_set]
        gaps = [pos[0]] + [b - a for a, b in zip(pos, pos[1:])] + [len(thu_tu) - 1 - pos[-1]]
        assert max(gaps) <= 31, f"seed {seed}: khoảng trống {max(gaps)} dòng"


def test_neo_chia_deu_ba_phan_phieu():
    phieu, key = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu", "han", "thy"], seed=2026)
    ma_neo = set(key.item_id[key.loai == "neo"])
    for who, d in phieu.items():
        pos = [i + 1 for i in d.index[d.item_id.isin(ma_neo)]]
        ba_phan = [sum(1 for x in pos if lo < x <= hi) for lo, hi in ((0, 64), (64, 128), (128, 192))]
        assert ba_phan == [4, 4, 4], f"{who}: {ba_phan}"


def test_cung_seed_thi_lap_lai_duoc():
    a, ka = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu"], seed=2026)
    b, kb = tron_neo(_blind(), chon_neo(_cal(), 12, 2026), ["nhu"], seed=2026)
    pd.testing.assert_frame_equal(a["nhu"], b["nhu"])
    pd.testing.assert_frame_equal(ka, kb)


def test_doi_seed_thi_doi_bo_neo():
    _, k1 = tron_neo(_blind(), chon_neo(_cal(), 12, 1), ["nhu"], seed=1)
    _, k2 = tron_neo(_blind(), chon_neo(_cal(), 12, 7), ["nhu"], seed=7)
    assert set(k1.ma_goc[k1.loai == "neo"]) != set(k2.ma_goc[k2.loai == "neo"])


# --- Chống ghi đè phiếu đã chấm ---------------------------------------------


def test_phieu_trong_nhan_ra_phieu_da_cham(tmp_path):
    d = _blind(5)
    p = tmp_path / "trong.csv"
    d.to_csv(p, index=False)
    assert _phieu_trong(p)

    d.loc[0, "valence"] = "4"
    q = tmp_path / "da_cham.csv"
    d.to_csv(q, index=False)
    assert not _phieu_trong(q), "phiếu đã có đáp án mà vẫn coi là trống -> sẽ bị ghi đè"
