"""Kiểm bộ gợi ý của demo: mặc định chạy bằng nhãn gold, API không lộ nhãn máy."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "mood-model" / "annotation" / "mood_gold_v2.csv"
PROFILES = ROOT / "mood-model" / "data" / "processed" / "track_mood.parquet"

pytestmark = pytest.mark.skipif(not GOLD.exists(), reason="thiếu mood_gold_v2.csv")


@pytest.fixture(scope="module")
def bo_goi_y():
    from demo.backend.model import Recommender
    return Recommender()


def test_mac_dinh_la_nhan_gold(bo_goi_y):
    assert "gold" in bo_goi_y.mood_source


def test_moi_bai_co_vector_xac_suat_day_du(bo_goi_y):
    assert bo_goi_y.probabilities.shape == (len(bo_goi_y.ids), 5)
    assert bo_goi_y.probabilities.sum(axis=1) == pytest.approx(1.0, abs=1e-5)


def test_public_track_khong_lo_them_gi(bo_goi_y):
    track = bo_goi_y.public_track(bo_goi_y.tracks[0])
    assert set(track) == {"id", "title", "artist", "preview", "spotify", "mood"}


def test_goi_y_tra_dung_so_bai_va_giam_dan(bo_goi_y):
    out = bo_goi_y.recommend(0.7, 0.6, 0.5, {})
    diem = [t["mood_score"] for t in out["tracks"]]
    assert len(out["tracks"]) == 12
    assert diem == sorted(diem, reverse=True)
    assert out["personalized"] is False


def test_khong_co_lich_su_thi_alpha_bi_bo_qua(bo_goi_y):
    """Tài khoản mới kéo alpha tới đâu cũng phải ra cùng danh sách."""
    a = bo_goi_y.recommend(0.5, 0.5, 0.0, {})
    b = bo_goi_y.recommend(0.5, 0.5, 1.0, {})
    assert [t["id"] for t in a["tracks"]] == [t["id"] for t in b["tracks"]]


def test_co_lich_su_thi_alpha_doi_thu_tu(bo_goi_y):
    counts = {i: 3 for i in bo_goi_y.ids[:4]}
    a = bo_goi_y.recommend(0.5, 0.5, 0.0, counts)
    b = bo_goi_y.recommend(0.5, 0.5, 1.0, counts)
    assert a["personalized"] is True
    assert [t["id"] for t in a["tracks"]] != [t["id"] for t in b["tracks"]]


def test_nhan_nhom_tra_ve_la_tieng_viet(bo_goi_y):
    out = bo_goi_y.recommend(0.653, 0.643, 0.0, {})
    assert out["target"] == "Vui"


@pytest.mark.skipif(not PROFILES.exists(), reason="thiếu track_mood.parquet")
def test_doi_sang_ho_so_may_thi_toa_do_khac_han():
    from demo.backend.model import Recommender
    gold = Recommender()
    may = Recommender(None, PROFILES, None)
    assert "Spotify" in may.mood_source
    assert len(may.tracks) == len(gold.tracks)
    # Cùng tập bài, nhưng tọa độ khác nguồn thì phải ra thứ hạng khác.
    assert ([t["id"] for t in may.recommend(0.8, 0.8, 0.0, {})["tracks"]]
            != [t["id"] for t in gold.recommend(0.8, 0.8, 0.0, {})["tracks"]])


# --- hành trình cảm xúc (T7) -------------------------------------------------

def _cung(bo_goi_y, dau="buon", cuoi="vui"):
    diem = {p["id"]: (p["v"], p["e"]) for p in bo_goi_y.presets}
    return diem[dau], diem[cuoi]


def test_hanh_trinh_du_so_buoc(bo_goi_y):
    dau, cuoi = _cung(bo_goi_y)
    for steps in (2, 5, 12):
        assert len(bo_goi_y.journey(dau, cuoi, steps)["steps"]) == steps


def test_hanh_trinh_gom_ca_hai_dau_mut(bo_goi_y):
    dau, cuoi = _cung(bo_goi_y)
    buoc = bo_goi_y.journey(dau, cuoi, 6)["steps"]
    assert (buoc[0]["target_v"], buoc[0]["target_e"]) == (round(dau[0], 4), round(dau[1], 4))
    assert (buoc[-1]["target_v"], buoc[-1]["target_e"]) == (round(cuoi[0], 4), round(cuoi[1], 4))


def test_hanh_trinh_noi_suy_deu(bo_goi_y):
    dau, cuoi = _cung(bo_goi_y)
    buoc = bo_goi_y.journey(dau, cuoi, 5)["steps"]
    buoc_nhay = [b["target_v"] for b in buoc]
    hieu = [b - a for a, b in zip(buoc_nhay, buoc_nhay[1:])]
    # `target_v` làm tròn 4 chữ số nên hai bước liền nhau lệch nhau tới 1e-4; so bằng
    # đúng là sai, phải so trong sai số làm tròn.
    assert max(hieu) - min(hieu) < 2e-4, f"bước không đều: {hieu}"


def test_hanh_trinh_khong_trung_bai(bo_goi_y):
    dau, cuoi = _cung(bo_goi_y)
    ids = [b["id"] for b in bo_goi_y.journey(dau, cuoi, 12)["steps"]]
    assert len(set(ids)) == 12


def test_hanh_trinh_khong_lo_toa_do_bai(bo_goi_y):
    """`target_v`/`target_e` là điểm mục tiêu, suy từ tâm nhóm đã công khai.

    Tọa độ thật của bài là `v_gold`/`e_gold` — đáp án vòng gán nhãn — nên tuyệt đối
    không được nằm trong thứ trả về.
    """
    dau, cuoi = _cung(bo_goi_y)
    cho_phep = {"step", "target_v", "target_e", "mood_score",
                "id", "title", "artist", "preview", "spotify", "mood"}
    for b in bo_goi_y.journey(dau, cuoi, 4)["steps"]:
        assert set(b) == cho_phep
        assert "v" not in b and "e" not in b


def test_so_buoc_ngoai_khoang_thi_bao_loi(bo_goi_y):
    dau, cuoi = _cung(bo_goi_y)
    for steps in (1, 0, -3, len(bo_goi_y.ids) + 1):
        with pytest.raises(ValueError, match="steps phải"):
            bo_goi_y.journey(dau, cuoi, steps)


def test_cung_mot_cho_van_ra_cac_bai_khac_nhau(bo_goi_y):
    """Đầu và cuối trùng nhau: mọi bước cùng một mục tiêu nhưng không được lặp bài."""
    dau, _ = _cung(bo_goi_y)
    buoc = bo_goi_y.journey(dau, dau, 5)["steps"]
    assert len({(b["target_v"], b["target_e"]) for b in buoc}) == 1
    assert len({b["id"] for b in buoc}) == 5


def test_diem_mood_tho_khop_recommend(bo_goi_y):
    """`mood_scores` phải là đúng thứ `recommend` chuẩn hóa, không phải công thức khác."""
    import numpy as np
    from demo.backend.model import normalize
    tho = bo_goi_y.mood_scores(0.42, 0.68)
    out = bo_goi_y.recommend(0.42, 0.68, 0.0, {})
    chuan = normalize(tho)
    bang = {bo_goi_y.ids[i]: round(float(chuan[i]), 4) for i in range(len(bo_goi_y.ids))}
    for t in out["tracks"]:
        assert t["mood_score"] == bang[t["id"]]
    assert np.all((tho >= 0) & (tho <= 1))


def test_hanh_trinh_di_dung_huong(bo_goi_y):
    """buồn -> vui: nhóm của bài đầu và bài cuối phải phản ánh hai đầu cung."""
    dau, cuoi = _cung(bo_goi_y, "buon", "vui")
    buoc = bo_goi_y.journey(dau, cuoi, 8)["steps"]
    assert buoc[0]["mood"] == "buon"
    assert buoc[-1]["mood"] == "vui"
