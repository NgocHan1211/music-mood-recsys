"""Test cho bước chấm phiếu v2.

α và ICC tự cài (môi trường không có `krippendorff`/`pingouin`/`statsmodels`) nên
phải đối chiếu với số tính tay, không chỉ kiểm tính chất.

Phần cốt lõi là **phục hồi được lệch và trôi đã cài sẵn**: dựng người chấm giả với
độ lệch biết trước rồi xem module có tìm ra đúng không.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mood.build_label_set_v2 import ANSWER_COLS_V2, BASE_COLS, TRUC
from src.mood.score_neo_v2 import (
    NGUONG_LECH,
    cham_dong_thuan,
    cohen_kappa_quadratic,
    cham_neo,
    chuan_hoa_z,
    doc_phieu,
    do_troi,
    do_troi_180,
    holm,
    icc,
    krippendorff_alpha_interval,
)

# Lệch hằng số đúng 1 bậc: A = [1,2,3,4], B = A + 1
LECH_HANG_SO = np.array([[1.0, 2], [2, 3], [3, 4], [4, 5]])


# --- Thước đo: đối chiếu số tính tay ----------------------------------------


def test_alpha_khop_so_tinh_tay():
    """D_o = 1, D_e = 192/56 -> α = 1 − 56/192 = 0,70833."""
    assert krippendorff_alpha_interval(LECH_HANG_SO) == pytest.approx(0.708333, abs=1e-6)


def test_icc_khop_so_tinh_tay():
    r = icc(LECH_HANG_SO)
    assert r["icc1"] == pytest.approx(0.769231, abs=1e-6)
    assert r["icck"] == pytest.approx(0.869565, abs=1e-6)


def test_dong_thuan_tuyet_doi_thi_bang_1():
    m = np.array([[1.0, 1], [2, 2], [3, 3], [4, 4]])
    assert krippendorff_alpha_interval(m) == pytest.approx(1.0)
    assert icc(m)["icc1"] == pytest.approx(1.0)


def test_cham_ngau_nhien_thi_alpha_quanh_0():
    rng = np.random.default_rng(0)
    m = rng.integers(1, 6, (400, 3)).astype(float)
    assert abs(krippendorff_alpha_interval(m)) < 0.1


def test_icc_dung_dong_thuan_tuyet_doi_chu_khong_phai_nhat_quan():
    """Điều kiện thật sự cần: xếp hạng giống hệt mà lệch hằng số VẪN phải bị trừ.

    Đó đúng là lệch hiệu chuẩn đang truy — dùng ICC nhất quán là bỏ sót nó.
    """
    assert icc(LECH_HANG_SO)["icc1"] < 0.99


def test_chuan_hoa_z_tru_sach_lech_hang_so():
    """Lý do chính chuyển sang thang số: lệch trừ được khỏi điểm, không trừ được khỏi tên nhóm."""
    assert krippendorff_alpha_interval(chuan_hoa_z(LECH_HANG_SO)) == pytest.approx(1.0)


def test_alpha_chiu_duoc_o_trong():
    m = np.array([[1.0, 1], [2, np.nan], [3, 3], [4, 4]])
    assert not np.isnan(krippendorff_alpha_interval(m))


def test_bai_mot_nguoi_cham_thi_khong_ghep_cap():
    """Chỉ 1 người chấm thì không có cặp nào -> không tính được, trả NaN."""
    m = np.array([[1.0, np.nan], [2, np.nan]])
    assert np.isnan(krippendorff_alpha_interval(m))


def test_moi_nguoi_cham_cung_mot_diem_thi_tra_nan():
    """Không có biến thiên để giải thích — trả NaN thay vì chia cho 0."""
    m = np.full((5, 3), 3.0)
    assert np.isnan(krippendorff_alpha_interval(m))


# --- Holm -------------------------------------------------------------------


def test_holm_theo_dinh_nghia():
    p = np.array([0.01, 0.04, 0.03])
    # sắp xếp: 0,01(×3)=0,03 | 0,03(×2)=0,06 | 0,04(×1)=0,04 -> đơn điệu hoá = 0,06
    r = holm(p)
    assert r[0] == pytest.approx(0.03)
    assert r[2] == pytest.approx(0.06)
    assert r[1] == pytest.approx(0.06)


def test_holm_khong_vuot_qua_1():
    assert (holm(np.array([0.5, 0.6, 0.7])) <= 1.0).all()


def test_holm_bo_qua_nan():
    r = holm(np.array([0.01, np.nan, 0.02]))
    assert np.isnan(r[1]) and not np.isnan(r[0])


# --- Dựng phiếu giả ---------------------------------------------------------


def _bo_phieu(tmp_path, n_chinh=180, n_neo=12, lech_energy=0.0, troi_energy=0.0, seed=42):
    """Dựng key + 3 phiếu giả, cài sẵn lệch/trôi energy cho riêng 'han'."""
    rng = np.random.default_rng(seed)
    ma = [f"B{i:03d}" for i in range(1, n_chinh + n_neo + 1)]
    la_neo = set(rng.choice(ma, n_neo, replace=False))

    that = {m: {t: int(rng.integers(1, 6)) for t in TRUC} for m in ma}
    key = pd.DataFrame({
        "item_id": ma,
        "loai": ["neo" if m in la_neo else "chinh" for m in ma],
        "ma_goc": [f"X{i:03d}" for i in range(len(ma))],
    })
    for t in TRUC:
        key[f"{t}_chot"] = [str(that[m][t]) if m in la_neo else "" for m in ma]
    kp = tmp_path / "key.csv"
    key.to_csv(kp, index=False)

    for who in ("nhu", "han", "thy"):
        thu_tu = list(rng.permutation(ma))
        d = pd.DataFrame({"item_id": thu_tu})
        for c in BASE_COLS[1:]:
            d[c] = "x"
        for c in ANSWER_COLS_V2:
            d[c] = ""
        for i, m in enumerate(thu_tu):
            for t in TRUC:
                v = that[m][t] + rng.normal(0, 0.3)
                if t == "energy" and who == "han":
                    v += lech_energy + troi_energy * (i / (len(thu_tu) - 1))
                d.loc[i, t] = str(int(np.clip(round(v), 1, 5)))
        d.to_csv(tmp_path / f"nhan_{who}_v2.csv", index=False)
    return kp, pd.read_csv(kp, dtype=str)


# --- Đọc phiếu --------------------------------------------------------------


def test_thieu_phieu_thi_bao_ro_ten_nguoi(tmp_path):
    _bo_phieu(tmp_path)
    with pytest.raises(FileNotFoundError, match="phiếu của khong_co"):
        doc_phieu(["khong_co"], tmp_path)


def test_diem_ngoai_thang_thi_bao_loi(tmp_path):
    _bo_phieu(tmp_path)
    p = tmp_path / "nhan_nhu_v2.csv"
    d = pd.read_csv(p, dtype=str)
    d.loc[0, "energy"] = "7"
    d.to_csv(p, index=False)
    with pytest.raises(ValueError, match="ngoài thang 1–5"):
        doc_phieu(["nhu"], tmp_path)


def test_thieu_cot_truc_thi_bao_loi(tmp_path):
    _bo_phieu(tmp_path)
    p = tmp_path / "nhan_nhu_v2.csv"
    pd.read_csv(p, dtype=str).drop(columns=["energy"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="thiếu cột energy"):
        doc_phieu(["nhu"], tmp_path)


# --- Phục hồi lệch đã cài sẵn -----------------------------------------------


def test_tim_ra_lech_da_cai_san(tmp_path):
    """Cài +1,2 bậc energy cho han -> bắt được, có dấu đúng, cờ dang_ke bật."""
    kp, key = _bo_phieu(tmp_path, lech_energy=1.2)
    tom_tat, _ = cham_neo(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    r = tom_tat[(tom_tat.nguoi == "han") & (tom_tat.truc == "energy")].iloc[0]
    assert r.lech_tb > NGUONG_LECH
    assert r.ktc_duoi > 0, "KTC phải nằm hẳn về phía dương"
    assert bool(r.dang_ke)


def test_lech_do_duoc_la_chan_duoi_cua_lech_that(tmp_path):
    """Trần/sàn thang cắt bớt: đo ra luôn NHỎ HƠN mức cài sẵn, không bao giờ lớn hơn.

    Đây là giới hạn phải biết khi đọc báo cáo, không phải lỗi: bộ neo cố ý phủ cả
    thang nên luôn có bài nằm ở biên, mà đáp án 5 thì chấm cao hơn vẫn ra 5.
    """
    for cai in (0.8, 1.2, 1.6):
        kp, key = _bo_phieu(tmp_path, lech_energy=cai)
        tom_tat, _ = cham_neo(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
        r = tom_tat[(tom_tat.nguoi == "han") & (tom_tat.truc == "energy")].iloc[0]
        assert 0 < r.lech_tb < cai, f"cài {cai}, đo {r.lech_tb}"
        assert r.n_het_tran + r.n_het_san > 0, "phải có bài neo nằm biên"


def test_khong_bao_dong_gia_khi_khong_cai_lech(tmp_path):
    kp, key = _bo_phieu(tmp_path, lech_energy=0.0)
    tom_tat, _ = cham_neo(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    assert not tom_tat.dang_ke.any(), "không cài lệch mà vẫn báo lệch"


def test_lech_nho_khong_bi_coi_la_dang_ke(tmp_path):
    """Lệch 0,2 bậc có thể có ý nghĩa thống kê nhưng không có nghĩa thực tiễn."""
    kp, key = _bo_phieu(tmp_path, lech_energy=0.2, seed=7)
    tom_tat, _ = cham_neo(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    r = tom_tat[(tom_tat.nguoi == "han") & (tom_tat.truc == "energy")].iloc[0]
    assert abs(r.lech_tb) < NGUONG_LECH
    assert not bool(r.dang_ke)


def test_phieu_khong_khop_key_thi_bao_loi(tmp_path):
    kp, key = _bo_phieu(tmp_path)
    p = tmp_path / "nhan_nhu_v2.csv"
    d = pd.read_csv(p, dtype=str)
    ma_neo = key.item_id[key.loai == "neo"].iloc[0]
    d = d[d.item_id != ma_neo]
    d.to_csv(p, index=False)
    with pytest.raises(ValueError, match="thiếu 1 bài neo"):
        cham_neo(doc_phieu(["nhu"], tmp_path), key)


def test_bai_neo_thieu_dap_an_mot_truc_thi_bo_truc_do(tmp_path):
    """Bài không lời không có đáp án lyrics_chorus -> n_neo trục đó giảm, không hỏng."""
    kp, key = _bo_phieu(tmp_path)
    key.loc[key.loai == "neo", "lyrics_chorus_chot"] = \
        [""] + list(key.lyrics_chorus_chot[key.loai == "neo"])[1:]
    tom_tat, _ = cham_neo(doc_phieu(["nhu"], tmp_path), key)
    n_lyr = tom_tat[tom_tat.truc == "lyrics_chorus"].n_neo.iloc[0]
    n_ene = tom_tat[tom_tat.truc == "energy"].n_neo.iloc[0]
    assert n_lyr == n_ene - 1


# --- Phục hồi trôi đã cài sẵn -----------------------------------------------


def test_tim_ra_troi_tren_180_bai(tmp_path):
    """Cài trôi +1,5 bậc energy -> dốc dương, rõ sau hiệu chỉnh Holm."""
    kp, key = _bo_phieu(tmp_path, troi_energy=1.5)
    troi = do_troi_180(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    r = troi[(troi.nguoi == "han") & (troi.truc == "energy")].iloc[0]
    assert r.doc_moi_100_bai > 0.3
    assert r.p_holm < 0.01


def test_khong_cai_troi_thi_khong_bao_troi(tmp_path):
    kp, key = _bo_phieu(tmp_path, troi_energy=0.0)
    troi = do_troi_180(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    assert (troi.p_holm > 0.05).all(), "không cài trôi mà vẫn báo trôi"


def test_lech_hang_so_khong_bi_nham_thanh_troi(tmp_path):
    """Lệch đều suốt buổi KHÁC với trôi tăng dần — không được lẫn hai thứ."""
    kp, key = _bo_phieu(tmp_path, lech_energy=0.8, troi_energy=0.0)
    troi = do_troi_180(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    r = troi[(troi.nguoi == "han") & (troi.truc == "energy")].iloc[0]
    assert r.p_holm > 0.05, "lệch hằng số bị báo thành trôi"


def test_troi_tren_bai_neo_co_cot_holm(tmp_path):
    kp, key = _bo_phieu(tmp_path, troi_energy=1.5)
    troi = do_troi(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    assert "p_holm" in troi.columns
    assert len(troi) == 9


# --- Đồng thuận -------------------------------------------------------------


def test_dong_thuan_chi_tinh_tren_bai_that(tmp_path):
    """Bài neo không phải bài đánh giá — tính cả vào là thổi phồng đồng thuận."""
    kp, key = _bo_phieu(tmp_path)
    tong, cap = cham_dong_thuan(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    assert (tong.n_bai == 180).all()
    assert len(tong) == len(TRUC)
    assert len(cap) == len(TRUC) * 3  # 3 cặp từ 3 người


def test_chuan_hoa_z_keo_dong_thuan_len_khi_co_lech(tmp_path):
    """Có lệch hiệu chuẩn thì chuẩn hoá z phải cải thiện; đó là cả luận điểm của v2."""
    kp, key = _bo_phieu(tmp_path, lech_energy=0.8)
    tong, _ = cham_dong_thuan(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    r = tong[tong.truc == "energy"].iloc[0]
    assert r.alpha_sau_chuan_z > r.alpha


def test_chenh_co_dau_chi_dung_ai_cao_hon(tmp_path):
    kp, key = _bo_phieu(tmp_path, lech_energy=0.8)
    _, cap = cham_dong_thuan(doc_phieu(["nhu", "han", "thy"], tmp_path), key)
    r = cap[(cap.truc == "energy") & (cap.cap == "han - nhu")].iloc[0]
    assert r.chenh_tb_co_dau > 0, "han chấm cao hơn mà dấu lại âm"


# --- κ có trọng số bậc hai --------------------------------------------------


def test_kappa_w_khop_so_tinh_tay():
    """K=3, a=[1,1,2,3], b=[1,2,2,3] -> Σw·O = 0,0625; Σw·E = 0,3125; κw = 0,8.

    Tính tay: w_ij = (i−j)²/4. Chỉ ô (1,2) có trọng số khác 0 trong O, góp
    1/4 · 1/4 = 0,0625. Biên pa = [0,50; 0,25; 0,25], pb = [0,25; 0,50; 0,25]
    cho Σw·E = 0,3125. κw = 1 − 0,0625/0,3125 = 0,8.
    """
    a = np.array([1.0, 1, 2, 3])
    b = np.array([1.0, 2, 2, 3])
    assert cohen_kappa_quadratic(a, b, thang=(1, 3)) == pytest.approx(0.8)


def test_kappa_w_khop_hoan_toan_la_1():
    x = np.array([1.0, 2, 3, 4, 5, 3, 1])
    assert cohen_kappa_quadratic(x, x) == pytest.approx(1.0)


def test_kappa_w_phat_lech_2_bac_nang_hon_han_lech_1_bac():
    """Đây là lý do dùng trọng số bậc hai thay vì tuyến tính."""
    goc = np.array([1.0, 2, 3, 4, 5] * 6)
    mot_bac = np.clip(goc + np.resize([1.0, -1], len(goc)), 1, 5)
    hai_bac = np.clip(goc + np.resize([2.0, -2], len(goc)), 1, 5)
    k1 = cohen_kappa_quadratic(goc, mot_bac)
    k2 = cohen_kappa_quadratic(goc, hai_bac)
    assert k1 > k2
    # phạt theo bình phương: hụt của lệch 2 bậc phải hơn gấp đôi hụt của 1 bậc
    assert (1 - k2) > 2 * (1 - k1)


def test_kappa_w_mot_nguoi_cham_hang_so_thi_kappa_ve_0():
    """Người chấm cùng một mức cho mọi bài không mang thông tin -> quan sát
    trùng khít kỳ vọng, κ = 0 đúng nghĩa. Quan trọng vì Thy chấm 150/192 bài
    ở mức 3 trên trục valence (RESULTS mục 41.1) — κ valence thấp một phần vì
    lý do này, không phải vì hai người đọc bài khác nhau.
    """
    a = np.array([3.0] * 8)
    b = np.array([1.0, 2, 3, 4, 5, 1, 2, 3])
    assert cohen_kappa_quadratic(a, b) == pytest.approx(0.0)


def test_kappa_w_ca_hai_hang_so_cung_muc_thi_khong_xac_dinh():
    """0/0 -> NaN, không được chia 0."""
    assert np.isnan(cohen_kappa_quadratic(np.full(8, 3.0), np.full(8, 3.0)))


def test_kappa_w_khong_doi_khi_noi_thang():
    """Hệ số (K−1)² triệt tiêu giữa tử và mẫu, mức không ai chấm có biên 0.

    Nên κw chỉ phụ thuộc bảng chéo thật, không phụ thuộc bề rộng thang khai
    báo. Khoá lại để sau này không ai "sửa" hàm theo trực giác ngược.
    """
    a = np.array([1.0, 1, 2, 2, 1, 2])
    b = np.array([1.0, 2, 2, 1, 1, 2])
    goc = cohen_kappa_quadratic(a, b, thang=(1, 2))
    for tran in (3, 5, 7):
        assert cohen_kappa_quadratic(a, b, thang=(1, tran)) == pytest.approx(goc)


def test_kappa_w_bo_qua_o_thieu():
    a = np.array([1.0, 2, 3, np.nan, 5])
    b = np.array([1.0, 2, 3, 4, np.nan])
    assert cohen_kappa_quadratic(a, b) == pytest.approx(1.0)
