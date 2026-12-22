"""Test cho phiếu chấm lại riêng trục valence (vòng 3).

Trọng tâm là **ba thứ phiếu này phải khác vòng 2**, vì nếu thiếu bất kỳ cái nào
thì phiếu lặp lại đúng lỗi đã làm hỏng trục valence vòng 2:

  1. mã mới + thứ tự mới, để người chấm không tra ngược được điểm cũ của mình
  2. thang mốc đủ 5 mức
  3. không mang theo điểm cũ của ai
"""
from __future__ import annotations

import csv

import pytest

from src.mood.xuat_phieu_valence_v3 import (
    COT_PHIEU,
    chon_moc,
    doc_phieu_nguon,
    ghi_key,
    ghi_phieu,
    tron_va_danh_ma,
)

COT_V2 = ["item_id", "link_nghe_30s", "link_spotify", "ten_bai", "nghe_si",
          "valence", "energy", "lyrics_chorus", "chorus_trich", "nghe_duoc",
          "ghi_chu"]


def _viet_phieu_v2(duong_dan, n=12):
    """Phiếu vòng 2 giả, CÓ điểm — để kiểm rằng điểm không chạy sang phiếu mới."""
    with duong_dan.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COT_V2)
        w.writeheader()
        for i in range(1, n + 1):
            w.writerow({
                "item_id": f"B{i:03d}",
                "link_nghe_30s": f"https://vi.du/{i}.mp3",
                "link_spotify": f"https://open.spotify.com/track/x{i}",
                "ten_bai": f"Khuc so {i}", "nghe_si": f"Nghe si {i}",
                "valence": "3", "energy": "4", "lyrics_chorus": "2",
                "chorus_trich": "loi cu", "nghe_duoc": "1", "ghi_chu": "ghi chu cu",
            })
    return duong_dan


def _viet_hieu_chuan(duong_dan, cac_muc=(1, 2, 3, 4, 5)):
    with duong_dan.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COT_V2)
        w.writeheader()
        for i, m in enumerate(cac_muc, 1):
            w.writerow({
                "item_id": f"C{i:03d}",
                "link_nghe_30s": f"https://vi.du/moc{m}.mp3",
                "link_spotify": "", "ten_bai": f"Moc muc {m}",
                "nghe_si": f"Ca si {m}", "valence": str(m), "energy": "3",
                "lyrics_chorus": "3", "chorus_trich": "", "nghe_duoc": "1",
                "ghi_chu": "",
            })
    return duong_dan


# --------------------------------------------------------------------------
# Không mang điểm cũ sang
# --------------------------------------------------------------------------

def test_doc_phieu_nguon_bo_het_diem(tmp_path):
    bai = doc_phieu_nguon(_viet_phieu_v2(tmp_path / "nhan_thy_v2.csv"))
    for b in bai:
        assert set(b) == {"ma_v2", "link_nghe_30s", "link_spotify",
                          "ten_bai", "nghe_si"}
        assert "valence" not in b and "energy" not in b


def test_phieu_xuat_ra_moi_o_diem_deu_trong(tmp_path):
    bai = tron_va_danh_ma(doc_phieu_nguon(_viet_phieu_v2(tmp_path / "v2.csv")))
    ra = tmp_path / "v3.csv"
    ghi_phieu(bai, ra)
    rows = list(csv.DictReader(ra.open(encoding="utf-8-sig")))
    assert [r["valence"] for r in rows] == [""] * len(rows)
    assert [r["nghe_duoc"] for r in rows] == [""] * len(rows)
    assert [r["ghi_chu"] for r in rows] == [""] * len(rows)


def test_phieu_khong_co_cot_hai_truc_kia(tmp_path):
    bai = tron_va_danh_ma(doc_phieu_nguon(_viet_phieu_v2(tmp_path / "v2.csv")))
    ra = tmp_path / "v3.csv"
    ghi_phieu(bai, ra)
    hdr = next(csv.reader(ra.open(encoding="utf-8-sig")))
    assert hdr == COT_PHIEU
    assert "energy" not in hdr and "lyrics_chorus" not in hdr


# --------------------------------------------------------------------------
# Mã mới, thứ tự mới
# --------------------------------------------------------------------------

def test_ma_moi_lien_tuc_va_khong_con_ma_cu(tmp_path):
    bai = tron_va_danh_ma(doc_phieu_nguon(_viet_phieu_v2(tmp_path / "v2.csv", 20)))
    assert [b["item_id"] for b in bai] == [f"V{i:03d}" for i in range(1, 21)]


def test_thu_tu_phai_khac_vong_2(tmp_path):
    """Giữ nguyên thứ tự là mời người chấm neo lại vào trí nhớ vòng trước."""
    goc = doc_phieu_nguon(_viet_phieu_v2(tmp_path / "v2.csv", 60))
    truoc = [b["ma_v2"] for b in goc]
    sau = [b["ma_v2"] for b in tron_va_danh_ma(list(goc))]
    assert sau != truoc


def test_cung_seed_thi_tai_lap_duoc(tmp_path):
    goc = doc_phieu_nguon(_viet_phieu_v2(tmp_path / "v2.csv", 30))
    a = [b["ma_v2"] for b in tron_va_danh_ma(list(goc), seed=7)]
    b2 = [b["ma_v2"] for b in tron_va_danh_ma(list(goc), seed=7)]
    assert a == b2
    assert a != [b["ma_v2"] for b in tron_va_danh_ma(list(goc), seed=8)]


def test_phieu_khong_lo_ma_goc(tmp_path):
    """Mã `B###` lọt vào phiếu là người chấm tra được điểm cũ của mình."""
    bai = tron_va_danh_ma(doc_phieu_nguon(_viet_phieu_v2(tmp_path / "v2.csv")))
    ra = tmp_path / "v3.csv"
    ghi_phieu(bai, ra)
    assert "B0" not in ra.read_text(encoding="utf-8")


def test_key_noi_lai_duoc_1_1(tmp_path):
    goc = doc_phieu_nguon(_viet_phieu_v2(tmp_path / "v2.csv", 25))
    bai = tron_va_danh_ma(goc)
    ra = tmp_path / "key.csv"
    ghi_key(bai, ra)
    rows = list(csv.DictReader(ra.open(encoding="utf-8-sig")))
    assert len(rows) == 25
    assert len({r["ma_v3"] for r in rows}) == 25
    assert {r["ma_v2"] for r in rows} == {f"B{i:03d}" for i in range(1, 26)}


# --------------------------------------------------------------------------
# Thang mốc
# --------------------------------------------------------------------------

def test_thang_moc_du_nam_muc_theo_thu_tu(tmp_path):
    moc = chon_moc(_viet_hieu_chuan(tmp_path / "hc.csv"))
    assert [m["muc"] for m in moc] == [1, 2, 3, 4, 5]
    assert all(m["url"] for m in moc)


def test_thieu_moc_thi_bao_loi_chu_khong_dung_phieu_thieu(tmp_path):
    """Phiếu thiếu mốc hai đầu thang chính là lỗi đã làm hỏng vòng 2."""
    with pytest.raises(SystemExit, match="thiếu mốc"):
        chon_moc(_viet_hieu_chuan(tmp_path / "hc.csv", cac_muc=(2, 3, 4)))


def test_moc_bo_qua_bai_khong_co_link_nghe(tmp_path):
    p = tmp_path / "hc.csv"
    _viet_hieu_chuan(p)
    rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
    rows[0]["link_nghe_30s"] = ""          # mức 1 hỏng link
    rows.append({**rows[0], "item_id": "C099",
                 "link_nghe_30s": "https://vi.du/thay.mp3",
                 "ten_bai": "Ban thay the"})
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COT_V2)
        w.writeheader()
        w.writerows(rows)
    moc = chon_moc(p)
    assert [m["muc"] for m in moc] == [1, 2, 3, 4, 5]
    assert moc[0]["ten_bai"] == "Ban thay the"
