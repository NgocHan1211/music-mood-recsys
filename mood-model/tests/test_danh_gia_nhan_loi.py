"""Kiểm bước soi bảng cảm xúc từ lời bài hát."""

import json

import pandas as pd
import pytest

from src.mood.danh_gia_nhan_loi import (
    DINH, NEN, do_tu_khoa_ten_bai, doc_bang, doc_tam_nhom, noi_track_id,
    tach_diem, thong_ke_nguon, thu_tu_nhom, trung_binh_theo_nhom,
)

LA = ["happy", "sad", "relaxed", "energetic", "tense"]


def _diem(**kw) -> str:
    d = {k: 0.2 for k in LA}
    d.update(kw)
    return json.dumps(d)


def _du_phong(dinh: str) -> str:
    d = {k: NEN for k in LA}
    d[dinh] = DINH
    return json.dumps(d)


def _bang(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


# --- đọc và kiểm cột ---------------------------------------------------------

def test_thieu_cot_thi_bao_loi(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"title": ["a"], "artist": ["b"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="thiếu cột"):
        doc_bang(p)


def test_doc_bang_bo_bom(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("\ufefftitle,artist,top_mood,mood_scores,confidence\n"
                 f'a,b,happy,"{_diem().replace(chr(34), chr(34) * 2)}",0.8\n',
                 encoding="utf-8")
    assert "title" in doc_bang(p).columns


# --- tách điểm và nhận diện dòng dự phòng -------------------------------------

def test_nhan_dien_dong_du_phong():
    d = tach_diem(_bang([
        {"title": "a", "artist": "x", "top_mood": "relaxed",
         "mood_scores": _du_phong("relaxed"), "confidence": 0.3},
        {"title": "b", "artist": "y", "top_mood": "happy",
         "mood_scores": _diem(happy=0.9), "confidence": 0.8},
    ]))
    assert d.du_phong.tolist() == [True, False]


def test_du_phong_khong_phu_thuoc_nhom_nao_nong():
    """Một-nóng ở nhóm nào cũng là dự phòng, không riêng `relaxed`."""
    d = tach_diem(_bang([
        {"title": t, "artist": "x", "top_mood": m, "mood_scores": _du_phong(m),
         "confidence": 0.3}
        for t, m in zip("abcde", LA)
    ]))
    assert d.du_phong.all()


def test_bung_dung_nam_cot_xac_suat():
    d = tach_diem(_bang([{"title": "a", "artist": "x", "top_mood": "sad",
                          "mood_scores": _diem(sad=0.9), "confidence": 0.5}]))
    assert d.p_buon.iloc[0] == 0.9
    assert d.nhom_llm.iloc[0] == "buon"


def test_thieu_nhom_trong_mood_scores_thi_bao_loi():
    xau = json.dumps({"happy": 0.5, "sad": 0.5})
    with pytest.raises(ValueError, match="thiếu nhóm"):
        tach_diem(_bang([{"title": "a", "artist": "x", "top_mood": "happy",
                          "mood_scores": xau, "confidence": 0.5}]))


def test_ghi_lai_khi_top_mood_lech_argmax():
    d = tach_diem(_bang([{"title": "a", "artist": "x", "top_mood": "sad",
                          "mood_scores": _diem(happy=0.9), "confidence": 0.5}]))
    assert d.nhom_llm.iloc[0] == "buon"
    assert d.nhom_argmax.iloc[0] == "vui"


# --- nối track_id ------------------------------------------------------------

def _music_info(tmp_path, rows):
    p = tmp_path / "mi.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_noi_track_id_bo_qua_hoa_thuong_va_khoang_trang(tmp_path):
    mi = _music_info(tmp_path, [{"name": "Bài Một", "artist": "Ca Sĩ",
                                 "track_id": "TR1", "valence": 0.5, "energy": 0.6}])
    d = tach_diem(_bang([{"title": " bài một ", "artist": "CA SĨ", "top_mood": "happy",
                          "mood_scores": _diem(happy=0.9), "confidence": 0.8}]))
    assert noi_track_id(d, mi).track_id_that.iloc[0] == "TR1"


def test_music_info_trung_khoa_thi_bao_loi(tmp_path):
    mi = _music_info(tmp_path, [
        {"name": "a", "artist": "x", "track_id": "TR1", "valence": 0.5, "energy": 0.5},
        {"name": "A", "artist": "X", "track_id": "TR2", "valence": 0.5, "energy": 0.5},
    ])
    d = tach_diem(_bang([{"title": "a", "artist": "x", "top_mood": "happy",
                          "mood_scores": _diem(happy=0.9), "confidence": 0.8}]))
    with pytest.raises(ValueError, match="trùng"):
        noi_track_id(d, mi)


# --- thống kê ----------------------------------------------------------------

def test_thong_ke_tach_ba_loai():
    d = tach_diem(_bang([
        {"title": "a", "artist": "x", "top_mood": "relaxed",
         "mood_scores": _du_phong("relaxed"), "confidence": 0.3},
        {"title": "b", "artist": "y", "top_mood": "sad",
         "mood_scores": _du_phong("sad"), "confidence": 0.3},
        {"title": "c", "artist": "z", "top_mood": "happy",
         "mood_scores": _diem(happy=0.9), "confidence": 0.9},
    ])).assign(themes=[None, None, "x | y"], language=["unknown", "unknown", "English"])
    tk = thong_ke_nguon(d).set_index("loai")
    assert set(tk.index) == {"du_phong_thu_gian", "du_phong_khac", "doc_loi_that"}
    assert tk.loc["doc_loi_that", "co_themes"] == 1
    assert tk.loc["du_phong_thu_gian", "co_language"] == 0


def test_do_tu_khoa_so_voi_nhom_nen():
    """Nhóm `buon` toàn tên chứa từ khoá, nhóm nền không có -> gấp vô hạn lần."""
    rows = [{"title": "Sad Song", "artist": f"a{i}", "top_mood": "sad",
             "mood_scores": _du_phong("sad"), "confidence": 0.3} for i in range(3)]
    rows += [{"title": "Quiet Morning", "artist": f"b{i}", "top_mood": "relaxed",
              "mood_scores": _du_phong("relaxed"), "confidence": 0.3} for i in range(3)]
    r = do_tu_khoa_ten_bai(tach_diem(_bang(rows))).set_index("nhom")
    assert r.loc["buon", "ten_co_tu_khoa"] == 1.0
    assert r.loc["buon", "nhom_nen_thu_gian"] == 0.0


def test_trung_binh_chi_tinh_phan_doc_loi_that():
    d = tach_diem(_bang([
        {"title": "a", "artist": "x", "top_mood": "happy",
         "mood_scores": _diem(happy=0.9), "confidence": 0.9},
        {"title": "b", "artist": "y", "top_mood": "happy",
         "mood_scores": _du_phong("happy"), "confidence": 0.3},
    ])).assign(valence=[0.8, 0.1], energy=[0.8, 0.1])
    tb = trung_binh_theo_nhom(d).set_index("nhom_llm")
    assert tb.loc["vui", "n"] == 1
    assert tb.loc["vui", "valence_tb"] == 0.8


# --- thứ tự nhóm --------------------------------------------------------------

def test_thu_tu_nhom_dung_chieu_thi_bang_mot():
    tam = {"buon": (0.1, 0.3), "thu_gian": (0.4, 0.2),
           "vui": (0.7, 0.6), "nang_dong": (0.6, 0.9), "cang_thang": (0.3, 0.8)}
    nhom = list(tam)
    d = tach_diem(_bang([
        {"title": g, "artist": g, "top_mood": en, "mood_scores": _diem(**{en: 0.9}),
         "confidence": 0.9}
        for g, en in zip(nhom, ["sad", "relaxed", "happy", "energetic", "tense"])
    ])).assign(valence=[tam[g][0] for g in nhom], energy=[tam[g][1] for g in nhom])
    r = thu_tu_nhom(d, tam).set_index("truc")
    assert r.loc["valence", "spearman_nhom"] == 1.0
    assert r.loc["energy", "spearman_nhom"] == 1.0


def test_doc_tam_nhom_doc_duoc_ca_hai_dang(tmp_path):
    goi = {"vui": {"mean": [0.6, 0.6]}, "buon": {"mean": [0.3, 0.3]}}
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"centroids": goi}), encoding="utf-8")
    b = tmp_path / "b.json"
    b.write_text(json.dumps(goi), encoding="utf-8")
    assert doc_tam_nhom(a) == doc_tam_nhom(b) == {"vui": (0.6, 0.6), "buon": (0.3, 0.3)}
