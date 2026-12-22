"""Kiểm bộ xuất danh mục demo: tọa độ phải là nhãn gold v2 và không lọt nhãn máy."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from demo import export_catalogue as xuat

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "mood-model" / "annotation" / "mood_gold_v2.csv"
BLIND = ROOT / "mood-model" / "annotation" / "mood_gold_blind.csv"

can_du_lieu = pytest.mark.skipif(
    not (GOLD.exists() and BLIND.exists()),
    reason="thiếu annotation/mood_gold_v2.csv hoặc mood_gold_blind.csv",
)


@pytest.fixture
def tam():
    return xuat.doc_tam_nhom()[0]


def _doc_gold():
    with GOLD.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _viet(thu_muc, gold_rows, blind_rows):
    """Dựng cặp CSV tối thiểu trong thư mục tạm."""
    with (thu_muc / "mood_gold_v2.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gold_rows[0]))
        w.writeheader()
        w.writerows(gold_rows)
    with (thu_muc / "mood_gold_blind.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(blind_rows[0]))
        w.writeheader()
        w.writerows(blind_rows)


def _gold_mau(**doi):
    row = {"item_id": "B001", "ma_goc": "M001", "track_id": "TR001",
           "ten_bai": "Bài thử", "nghe_si": "Nghệ sĩ thử",
           "v_gold": "0.5", "e_gold": "0.75"}
    row.update(doi)
    return row


def _blind_mau(**doi):
    row = {"item_id": "M001", "link_nghe_30s": "https://p.scdn.co/x",
           "link_spotify": "https://open.spotify.com/track/x",
           "ten_bai": "Bài thử", "nghe_si": "Nghệ sĩ thử"}
    row.update(doi)
    return row


# --- xác suất nhóm -----------------------------------------------------------

def test_xac_suat_khop_ban_numpy(tam):
    """Nghịch đảo 2x2 viết tay phải khớp `np.linalg.inv`, không chỉ gần đúng."""
    for valence, energy in [(0.0, 0.0), (0.5, 0.5), (0.3, 0.9), (1.0, 1.0), (0.12, 0.67)]:
        mat_do = []
        for g in xuat.GROUPS:
            mean, cov = tam[g]
            d = np.array([valence, energy]) - np.array(mean)
            inv = np.linalg.inv(np.array(cov))
            mat_do.append(float(np.exp(-0.5 * d @ inv @ d) / np.sqrt(np.linalg.det(cov))))
        mong_doi = [m / sum(mat_do) for m in mat_do]
        thuc = xuat.xac_suat_nhom(valence, energy, tam)
        assert thuc == pytest.approx(mong_doi, abs=1e-12)


def test_xac_suat_tong_bang_mot(tam):
    for valence, energy in [(0.0, 1.0), (0.4, 0.4), (0.9, 0.2)]:
        assert sum(xuat.xac_suat_nhom(valence, energy, tam)) == pytest.approx(1.0)


def test_tam_nhom_co_xac_suat_cao_nhat(tam):
    """Đứng đúng tâm một nhóm thì nhóm đó phải thắng — chốt thứ tự nhóm không lệch."""
    for i, g in enumerate(xuat.GROUPS):
        mean = tam[g][0]
        p = xuat.xac_suat_nhom(mean[0], mean[1], tam)
        assert p.index(max(p)) == i, f"tại tâm {g} lại thắng nhóm khác"


def test_hiep_phuong_sai_suy_bien_thi_bao_loi():
    hong = {g: ([0.5, 0.5], [[0.0, 0.0], [0.0, 0.0]]) for g in xuat.GROUPS}
    with pytest.raises(ValueError, match="không khả nghịch"):
        xuat.xac_suat_nhom(0.5, 0.5, hong)


def test_khong_co_file_tam_thi_dung_hang_so_lam_tron(tmp_path):
    tam, nguon = xuat.doc_tam_nhom(tmp_path / "khong-ton-tai.json")
    assert "làm tròn" in nguon
    assert set(tam) == set(xuat.GROUPS)


# --- dựng danh mục -----------------------------------------------------------

def test_toa_do_lay_tu_gold(tmp_path, monkeypatch, tam):
    monkeypatch.setattr(xuat, "ANNOTATION", tmp_path)
    _viet(tmp_path, [_gold_mau(v_gold="0.25", e_gold="0.875")], [_blind_mau()])
    tracks, bo_qua = xuat.dung_danh_muc(tam)
    assert bo_qua == []
    assert (tracks[0]["v"], tracks[0]["e"]) == (0.25, 0.875)


def test_bo_qua_bai_thieu_toa_do(tmp_path, monkeypatch, tam):
    monkeypatch.setattr(xuat, "ANNOTATION", tmp_path)
    _viet(tmp_path, [_gold_mau(v_gold=""), _gold_mau(item_id="B002", e_gold="")],
          [_blind_mau()])
    tracks, bo_qua = xuat.dung_danh_muc(tam)
    assert tracks == []
    assert [ma for ma, _ in bo_qua] == ["B001", "B002"]
    assert all("thiếu" in ly_do for _, ly_do in bo_qua)


def test_bo_qua_bai_khong_co_link(tmp_path, monkeypatch, tam):
    monkeypatch.setattr(xuat, "ANNOTATION", tmp_path)
    _viet(tmp_path, [_gold_mau(ma_goc="M999")], [_blind_mau()])
    tracks, bo_qua = xuat.dung_danh_muc(tam)
    assert tracks == []
    assert "M999" in bo_qua[0][1]


def test_link_ghep_theo_ma_goc(tmp_path, monkeypatch, tam):
    """Gold dùng mã B###, link dùng mã M### — phải ghép qua cột `ma_goc`."""
    monkeypatch.setattr(xuat, "ANNOTATION", tmp_path)
    _viet(tmp_path,
          [_gold_mau(item_id="B042", ma_goc="M007")],
          [_blind_mau(item_id="M001", link_nghe_30s="https://sai"),
           _blind_mau(item_id="M007", link_nghe_30s="https://dung")])
    tracks, _ = xuat.dung_danh_muc(tam)
    assert tracks[0]["preview"] == "https://dung"


# --- file sinh ra ------------------------------------------------------------

def test_file_sinh_ra_co_canh_bao_va_phan_tich_duoc(tmp_path, tam):
    dich = tmp_path / "catalogue.js"
    tracks = [{"id": "TR1", "title": "A", "artist": "B", "preview": "p",
               "spotify": "s", "v": 0.5, "e": 0.5, "mood": "vui",
               "p": [0.2] * 5}]
    xuat.ghi_file(tracks, "nguồn thử", dich)
    noi_dung = dich.read_text(encoding="utf-8")
    assert "không gửi cho người đang gán nhãn" in noi_dung
    meta = json.loads(noi_dung.split("musicCatalogueMeta = ", 1)[1].split(";\n", 1)[0])
    assert meta["so_bai"] == 1 and meta["nhan"] == "người nghe chấm"
    rows = json.loads(noi_dung.split("musicCatalogue = ", 1)[1].strip().rstrip(";"))
    assert rows == tracks


# --- dữ liệu thật ------------------------------------------------------------

@can_du_lieu
def test_danh_muc_that_khop_tung_o_gold(tam):
    tracks, bo_qua = xuat.dung_danh_muc(tam)
    gold = {r["track_id"]: r for r in _doc_gold() if r["v_gold"] and r["e_gold"]}
    assert bo_qua == []
    assert len(tracks) == len(gold)
    for t in tracks:
        assert t["v"] == pytest.approx(float(gold[t["id"]]["v_gold"]))
        assert t["e"] == pytest.approx(float(gold[t["id"]]["e_gold"]))


@can_du_lieu
def test_khong_lot_nhan_may(tam):
    """Nhãn máy, confidence và tag không được có mặt — người gán nhãn đọc được file này."""
    tracks, _ = xuat.dung_danh_muc(tam)
    cho_phep = {"id", "title", "artist", "preview", "spotify", "v", "e", "mood", "p"}
    for t in tracks:
        assert set(t) == cho_phep
    van_ban = json.dumps(tracks, ensure_ascii=False)
    for cam in ("confidence", "tags", "mood_pred", "label_status", "mood_confidence"):
        assert cam not in van_ban


@can_du_lieu
def test_mood_la_argmax_cua_p(tam):
    tracks, _ = xuat.dung_danh_muc(tam)
    for t in tracks:
        assert t["mood"] == xuat.GROUPS[t["p"].index(max(t["p"]))]
        assert sum(t["p"]) == pytest.approx(1.0, abs=1e-5)
