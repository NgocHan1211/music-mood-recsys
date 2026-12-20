"""Chấm phiếu gán nhãn v2: bài neo ẩn, trôi hiệu chuẩn, và mức đồng thuận.

Vòng 1 chỉ đo được đúng/sai trên nhãn rời, mà bài chứng ép chọn 1 trong 2 còn có
sàn đoán mò 50%. Thang 1–5 không có sàn đó, nên module này đo được những thứ
vòng 1 không đo nổi:

  1. **Độ lệch CÓ DẤU** từng người so với bản hiệu chuẩn đã chốt, trên 12 bài neo
     ẩn — biết luôn người đó chấm *cao hơn* hay *thấp hơn* thước chung bao nhiêu.
  2. **Trôi giữa chừng**: neo rải đều mỗi khối 16 dòng nên hồi quy được độ lệch
     theo vị trí dòng. Dốc dương = càng về cuối càng chấm cao.
  3. **Đồng thuận trên 180 bài thật**: Krippendorff's α (interval) và ICC, thay
     cho Cohen's κ. Báo cả **trước và sau chuẩn hoá z theo từng người** — đây là
     lý do chính để chuyển sang thang số: lệch hiệu chuẩn trừ được khỏi điểm số,
     nhưng không trừ được khỏi tên nhóm (mục 36.8).

Không có thư viện `krippendorff`/`pingouin`/`statsmodels` trong môi trường nên α
và ICC tự cài bằng numpy, có test đối chiếu với ví dụ tính tay.

Chạy:
    python -m src.mood.score_neo_v2
    python -m src.mood.score_neo_v2 --labellers han,thy
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .build_label_set import ANNOTATION_DIR, MOOD_ROOT
from .build_label_set_v2 import NEO_KEY, TRUC, V2_DIR
from .config import PROCESSED_DIR

# Thang chấm 1–5 trên cả ba trục
THANG = (1, 5)

# Ngưỡng coi là lệch đáng kể về mặt thực tiễn, không chỉ về thống kê.
# 0,5 bậc là nửa khoảng giữa hai mức liền nhau — dưới mức đó thì hai người
# về cơ bản đang chọn cùng một mức và chỉ làm tròn khác nhau.
NGUONG_LECH = 0.5


# --- Thước đo đồng thuận cho dữ liệu thang số -------------------------------


def krippendorff_alpha_interval(m: np.ndarray) -> float:
    """Krippendorff's α cho thang khoảng. `m` là ma trận (bài × người), NaN = thiếu.

    α = 1 − D_o/D_e. Khác ICC ở chỗ α chịu được ô trống và không giả định
    người chấm là mẫu ngẫu nhiên từ một tổng thể người chấm.
    """
    don_vi = [h[~np.isnan(h)] for h in np.asarray(m, dtype=float)]
    don_vi = [h for h in don_vi if len(h) >= 2]  # bài 1 người chấm không ghép cặp được
    if not don_vi:
        return float("nan")

    n = sum(len(h) for h in don_vi)
    if n < 2:
        return float("nan")

    # D_o: bất đồng quan sát được, trong từng bài
    tu = 0.0
    for h in don_vi:
        m_u = len(h)
        tu += (2 * m_u * np.sum(h**2) - 2 * np.sum(h) ** 2) / (m_u - 1)
    d_o = tu / n

    # D_e: bất đồng kỳ vọng nếu điểm được rải ngẫu nhiên
    gop = np.concatenate(don_vi)
    d_e = (2 * n * np.sum(gop**2) - 2 * np.sum(gop) ** 2) / (n * (n - 1))
    if d_e == 0:
        # Mọi người chấm cùng một điểm cho mọi bài: không có biến thiên để giải thích
        return float("nan")
    return 1.0 - d_o / d_e


def cohen_kappa_quadratic(
    a: np.ndarray, b: np.ndarray, thang: tuple[int, int] = THANG
) -> float:
    """Cohen's κ có trọng số bậc hai, w_ij = (i−j)² / (K−1)².

    Hướng dẫn mục 5 lớp 2 gọi đây là **chỉ số chính cho 2 người chấm**: phạt rất
    nhẹ khi lệch 1 bậc (1/16) nhưng tăng theo bình phương khi lệch xa, nên nó
    phân biệt được "hai người làm tròn khác nhau" với "hai người đọc bài khác
    hẳn nhau" — thứ mà κ không trọng số gộp chung làm một.

    `thang` chỉ dùng để dựng bảng chéo và chặn điểm ngoài thang; nó **không**
    đổi giá trị κ. Hệ số (K−1)² triệt tiêu giữa tử và mẫu, còn mức không ai
    chấm thì biên bằng 0 nên không góp gì vào Σw·E. Nới thang 1–5 thành 1–7
    cho ra đúng một con số — có test khoá tính chất này.

    Cảnh báo khi đọc: nếu một người gần như chỉ chấm một mức, κ kéo về 0 **kể
    cả khi hai người hay trùng nhau**, vì người đó không mang thông tin gì để
    đối chiếu. Ca này phải đọc kèm phân bố điểm, không đọc κ một mình.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return float("nan")

    muc = np.arange(thang[0], thang[1] + 1)
    k = len(muc)
    chi = {v: i for i, v in enumerate(muc)}

    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[chi[int(x)], chi[int(y)]] += 1
    o /= o.sum()

    pa = o.sum(axis=1)
    pb = o.sum(axis=0)
    e = np.outer(pa, pb)

    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = (i - j) ** 2 / (k - 1) ** 2

    mau = float((w * e).sum())
    if mau == 0:
        # Chỉ xảy ra khi CẢ HAI người chấm đúng một mức và là cùng một mức:
        # tử lẫn mẫu đều 0 -> 0/0, κ không xác định. Một người hằng số thôi thì
        # mẫu vẫn khác 0 và κ ra 0, đó là câu trả lời đúng (xem docstring).
        return float("nan")
    return 1.0 - float((w * o).sum()) / mau


def icc(m: np.ndarray) -> dict[str, float]:
    """ICC hai chiều ngẫu nhiên, mức **đồng thuận tuyệt đối** (ICC(2,1) và ICC(2,k)).

    Dùng đồng thuận tuyệt đối chứ không phải nhất quán: hai người xếp hạng giống
    hệt nhau nhưng một người luôn cộng thêm 1 bậc thì **vẫn phải bị trừ điểm** —
    đó đúng là lệch hiệu chuẩn mà ta đang truy.
    """
    x = np.asarray(m, dtype=float)
    x = x[~np.isnan(x).any(axis=1)]  # ICC cần bảng đầy đủ
    n, k = x.shape
    if n < 2 or k < 2:
        return {"icc1": float("nan"), "icck": float("nan"), "n": float(n)}

    tb = x.mean()
    tb_bai = x.mean(axis=1)
    tb_nguoi = x.mean(axis=0)

    ss_bai = k * np.sum((tb_bai - tb) ** 2)
    ss_nguoi = n * np.sum((tb_nguoi - tb) ** 2)
    ss_du = np.sum((x - tb_bai[:, None] - tb_nguoi[None, :] + tb) ** 2)

    ms_bai = ss_bai / (n - 1)
    ms_nguoi = ss_nguoi / (k - 1)
    ms_du = ss_du / ((n - 1) * (k - 1)) if (n - 1) * (k - 1) else np.nan

    mau1 = ms_bai + (k - 1) * ms_du + k * (ms_nguoi - ms_du) / n
    mauk = ms_bai + (ms_nguoi - ms_du) / n
    return {
        "icc1": float((ms_bai - ms_du) / mau1) if mau1 else float("nan"),
        "icck": float((ms_bai - ms_du) / mauk) if mauk else float("nan"),
        "n": float(n),
    }


def holm(p: np.ndarray) -> np.ndarray:
    """Hiệu chỉnh Holm–Bonferroni cho nhiều phép kiểm cùng lúc.

    Bảng trôi có 3 người × 3 trục = 9 phép kiểm. Ở mức 0,05 thì trung bình cứ
    20 phép kiểm có 1 cái kêu oan, nên 9 phép kiểm gần như chắc chắn sẽ có một
    `p` quanh 0,04 không mang ý nghĩa gì. Holm chặt hơn Bonferroni mà vẫn giữ
    được sai lầm loại I toàn cục, nên dùng Holm.
    """
    p = np.asarray(p, dtype=float)
    ra = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return ra
    gt = p[ok]
    thu_tu = np.argsort(gt)
    m = len(gt)
    dieu_chinh = np.empty(m)
    chay = 0.0
    for i, idx in enumerate(thu_tu):
        chay = max(chay, (m - i) * gt[idx])
        dieu_chinh[idx] = min(1.0, chay)
    ra[ok] = dieu_chinh
    return ra


def chuan_hoa_z(m: np.ndarray) -> np.ndarray:
    """Chuẩn hoá z theo **từng người** (từng cột), bỏ lệch hiệu chuẩn khỏi điểm.

    Đây là thao tác vòng 1 không làm được: trừ trung bình của một người khỏi
    điểm của chính họ thì hết lệch, nhưng không có phép nào tương ứng cho tên nhóm.
    """
    x = np.asarray(m, dtype=float).copy()
    for j in range(x.shape[1]):
        cot = x[:, j]
        ok = ~np.isnan(cot)
        if ok.sum() < 2:
            continue
        sd = cot[ok].std(ddof=1)
        if sd == 0:
            x[ok, j] = 0.0
        else:
            x[ok, j] = (cot[ok] - cot[ok].mean()) / sd
    return x


# --- Đọc phiếu --------------------------------------------------------------


def doc_phieu(labellers: list[str], v2_dir: Path = V2_DIR) -> dict[str, pd.DataFrame]:
    """Đọc phiếu từng người, báo lỗi rõ nếu thiếu hoặc chấm sai thang."""
    ra: dict[str, pd.DataFrame] = {}
    for who in labellers:
        p = v2_dir / f"nhan_{who}_v2.csv"
        if not p.exists():
            raise FileNotFoundError(f"Không thấy phiếu của {who}: {p}")
        d = pd.read_csv(p, dtype=str)
        d.columns = [c.lstrip("﻿") for c in d.columns]
        if "item_id" not in d.columns:
            raise ValueError(f"Phiếu của {who} thiếu cột item_id")
        for truc in TRUC:
            if truc not in d.columns:
                raise ValueError(f"Phiếu của {who} thiếu cột {truc}")
            v = pd.to_numeric(d[truc], errors="coerce")
            xau = v.notna() & (~v.isin(range(THANG[0], THANG[1] + 1)))
            if xau.any():
                ma = ", ".join(d.item_id[xau].head(5))
                raise ValueError(
                    f"Phiếu của {who}: {int(xau.sum())} ô ngoài thang {THANG[0]}–{THANG[1]} "
                    f"ở trục {truc} (ví dụ {ma})"
                )
            d[truc] = v
        ra[who] = d.set_index("item_id")
    return ra


def tien_do(phieu: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bảng tiến độ: mỗi người đã chấm bao nhiêu ô trên từng trục."""
    hang = []
    for who, d in phieu.items():
        r = {"nguoi": who, "so_bai": len(d)}
        for truc in TRUC:
            r[f"{truc}_da_cham"] = int(d[truc].notna().sum())
        hang.append(r)
    return pd.DataFrame(hang)


# --- 1. Độ lệch có dấu trên bài neo -----------------------------------------


def cham_neo(
    phieu: dict[str, pd.DataFrame], key: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Độ lệch có dấu từng người × từng trục so với bản hiệu chuẩn đã chốt.

    Trả về (bảng tóm tắt, bảng chi tiết từng bài neo).
    """
    neo = key[key.loai == "neo"].set_index("item_id")
    if neo.empty:
        raise ValueError("Key không có bài neo nào")

    tom_tat, chi_tiet = [], []
    for who, d in phieu.items():
        thieu = [m for m in neo.index if m not in d.index]
        if thieu:
            raise ValueError(
                f"Phiếu của {who} thiếu {len(thieu)} bài neo (ví dụ {', '.join(thieu[:3])}) "
                f"— phiếu không khớp key, có thể đã sinh lại phiếu sau khi nộp"
            )
        for truc in TRUC:
            chot = pd.to_numeric(neo[f"{truc}_chot"], errors="coerce")
            cham = d.loc[neo.index, truc]
            ok = chot.notna() & cham.notna()
            lech = (cham[ok] - chot[ok]).to_numpy(dtype=float)

            for ma, l in zip(neo.index[ok], lech):
                chi_tiet.append(
                    {"nguoi": who, "truc": truc, "item_id": ma,
                     "chot": float(chot[ma]), "cham": float(cham[ma]), "lech": float(l)}
                )

            # Bài neo mà đáp án đã nằm ở biên thì KHÔNG ghi nhận được lệch về
            # phía đó: đáp án 5 thì chấm cao hơn kiểu gì cũng ra 5. Vì bộ neo cố
            # ý phủ cả thang nên luôn có một phần nằm biên, và `lech_tb` do đó là
            # ước lượng **chặn dưới** của độ lệch thật.
            r = {
                "nguoi": who,
                "truc": truc,
                "n_neo": int(ok.sum()),
                "n_het_tran": int((chot[ok] == THANG[1]).sum()),
                "n_het_san": int((chot[ok] == THANG[0]).sum()),
            }
            if len(lech) >= 2:
                sd = lech.std(ddof=1)
                se = sd / np.sqrt(len(lech))
                t = stats.t.ppf(0.975, len(lech) - 1)
                r |= {
                    "lech_tb": float(lech.mean()),
                    "sd": float(sd),
                    "ktc_duoi": float(lech.mean() - t * se),
                    "ktc_tren": float(lech.mean() + t * se),
                    "lech_tuyet_doi_tb": float(np.abs(lech).mean()),
                    "dung_y_het": int((lech == 0).sum()),
                }
                # Lệch đáng kể: KTC không chứa 0 VÀ độ lớn vượt nửa bậc.
                # Chỉ "p < 0,05" thì một lệch 0,1 bậc cũng kêu, mà 0,1 bậc
                # không có nghĩa thực tiễn nào trên thang 5 mức.
                r["co_y_nghia"] = bool(r["ktc_duoi"] > 0 or r["ktc_tren"] < 0)
                r["dang_ke"] = bool(r["co_y_nghia"] and abs(r["lech_tb"]) >= NGUONG_LECH)
            else:
                r |= {k: float("nan") for k in
                      ("lech_tb", "sd", "ktc_duoi", "ktc_tren", "lech_tuyet_doi_tb")}
                r |= {"dung_y_het": 0, "co_y_nghia": False, "dang_ke": False}
            tom_tat.append(r)
    return pd.DataFrame(tom_tat), pd.DataFrame(chi_tiet)


# --- 2. Trôi hiệu chuẩn trong buổi chấm -------------------------------------


def do_troi(phieu: dict[str, pd.DataFrame], key: pd.DataFrame) -> pd.DataFrame:
    """Hồi quy độ lệch theo vị trí dòng: dốc dương = càng về cuối càng chấm cao.

    Chỉ làm được vì neo rải đều mỗi khối 16 dòng. Với 12 điểm thì lực thống kê
    yếu, nên cột `dốc_moi_100_bai` để đọc độ lớn, đừng chỉ nhìn p.
    """
    neo = key[key.loai == "neo"].set_index("item_id")
    hang = []
    for who, d in phieu.items():
        # Vị trí dòng theo đúng thứ tự phiếu của người đó
        vi_tri = {ma: i + 1 for i, ma in enumerate(d.index)}
        for truc in TRUC:
            chot = pd.to_numeric(neo[f"{truc}_chot"], errors="coerce")
            cham = d.loc[neo.index, truc]
            ok = chot.notna() & cham.notna()
            x = np.array([vi_tri[m] for m in neo.index[ok]], dtype=float)
            y = (cham[ok] - chot[ok]).to_numpy(dtype=float)
            r = {"nguoi": who, "truc": truc, "n_neo": int(ok.sum())}
            if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                lr = stats.linregress(x, y)
                r |= {
                    "doc_moi_100_bai": float(lr.slope * 100),
                    "p": float(lr.pvalue),
                    "r2": float(lr.rvalue**2),
                }
            else:
                r |= {"doc_moi_100_bai": float("nan"), "p": float("nan"), "r2": float("nan")}
            hang.append(r)
    d = pd.DataFrame(hang)
    if not d.empty:
        d["p_holm"] = holm(d["p"].to_numpy())
    return d


def do_troi_180(phieu: dict[str, pd.DataFrame], key: pd.DataFrame) -> pd.DataFrame:
    """Trôi đo trên **180 bài thật**, so với trung bình những người còn lại.

    Vì sao cần thêm cách này: trên bài neo, **trần thang chặn mất trôi**. Kiểm
    bằng dữ liệu giả cài sẵn trôi +1,5 bậc energy — `do_troi()` chỉ đo được
    +0,11/100 bài (p = 0,70), vì 6/12 bài neo có đáp án energy >= 4 nên trôi lên
    chỉ đi được 0–1 bậc là đụng trần 5, độ lệch buộc phải bằng 0.

    Ở đây mốc so là trung bình những người khác chứ không phải đáp án cố định,
    nên n = 180 thay vì 12 và trần ít cắn hơn. Đánh đổi: chỉ đo được trôi
    **tương đối** — nếu cả nhóm cùng trôi một hướng thì triệt tiêu, và đó đúng
    là phần mà bài neo (có mốc tuyệt đối) bắt được còn cách này thì không.
    Hai cách bù nhau, phải đọc cùng nhau.
    """
    ma_chinh = key.item_id[key.loai == "chinh"].tolist()
    nguoi = sorted(phieu)
    if len(nguoi) < 2:
        return pd.DataFrame()

    hang = []
    for who, d in phieu.items():
        vi_tri = {ma: i + 1 for i, ma in enumerate(d.index)}
        khac = [w for w in nguoi if w != who]
        for truc in TRUC:
            minh = d.reindex(ma_chinh)[truc].to_numpy(dtype=float)
            nen = np.nanmean(
                np.column_stack([phieu[w].reindex(ma_chinh)[truc].to_numpy(dtype=float)
                                 for w in khac]),
                axis=1,
            )
            x = np.array([vi_tri[m] for m in ma_chinh], dtype=float)
            ok = ~np.isnan(minh) & ~np.isnan(nen)
            r = {"nguoi": who, "truc": truc, "n_bai": int(ok.sum())}
            if ok.sum() >= 3 and np.ptp(x[ok]) > 0:
                lr = stats.linregress(x[ok], (minh - nen)[ok])
                r |= {
                    "doc_moi_100_bai": float(lr.slope * 100),
                    "p": float(lr.pvalue),
                    "r2": float(lr.rvalue**2),
                }
            else:
                r |= {"doc_moi_100_bai": float("nan"), "p": float("nan"),
                      "r2": float("nan")}
            hang.append(r)
    d = pd.DataFrame(hang)
    if not d.empty:
        d["p_holm"] = holm(d["p"].to_numpy())
    return d


# --- 3. Đồng thuận trên 180 bài thật ----------------------------------------


def cham_dong_thuan(
    phieu: dict[str, pd.DataFrame], key: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """α và ICC trên **180 bài thật** (bỏ bài neo — neo không phải bài đánh giá).

    Báo cả trước và sau chuẩn hoá z theo từng người.
    """
    ma_chinh = key.item_id[key.loai == "chinh"].tolist()
    nguoi = sorted(phieu)
    tong, cap = [], []

    for truc in TRUC:
        m = np.column_stack([phieu[w].reindex(ma_chinh)[truc].to_numpy(dtype=float)
                             for w in nguoi])
        day_du = (~np.isnan(m)).all(axis=1)
        r = {
            "truc": truc,
            "n_bai": len(ma_chinh),
            "n_bai_du_nguoi": int(day_du.sum()),
            "alpha": krippendorff_alpha_interval(m),
            "alpha_sau_chuan_z": krippendorff_alpha_interval(chuan_hoa_z(m)),
        }
        ic = icc(m)
        icz = icc(chuan_hoa_z(m))
        r |= {
            "icc1": ic["icc1"], "icck": ic["icck"],
            "icc1_sau_chuan_z": icz["icc1"], "icck_sau_chuan_z": icz["icck"],
        }
        tong.append(r)

        # Từng cặp: chênh trung bình có dấu cho biết ai cao hơn ai
        for a, b in itertools.combinations(range(len(nguoi)), 2):
            va, vb = m[:, a], m[:, b]
            ok = ~np.isnan(va) & ~np.isnan(vb)
            if ok.sum() < 2:
                continue
            hieu = va[ok] - vb[ok]
            cap.append({
                "truc": truc,
                "cap": f"{nguoi[a]} - {nguoi[b]}",
                "n": int(ok.sum()),
                "chenh_tb_co_dau": float(hieu.mean()),
                "chenh_tuyet_doi_tb": float(np.abs(hieu).mean()),
                "trung_khop_y_het_pct": float((hieu == 0).mean() * 100),
                "lech_tu_2_bac_tro_len_pct": float((np.abs(hieu) >= 2).mean() * 100),
                "kappa_w": cohen_kappa_quadratic(va[ok], vb[ok]),
                "spearman": float(stats.spearmanr(va[ok], vb[ok]).statistic),
            })
    return pd.DataFrame(tong), pd.DataFrame(cap)


# --- Báo cáo ----------------------------------------------------------------


def _in_bang(d: pd.DataFrame, cot: list[str] | None = None) -> None:
    if d.empty:
        print("  (không có dòng nào)")
        return
    print(d[cot].to_string(index=False) if cot else d.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chấm phiếu v2: bài neo ẩn, trôi hiệu chuẩn, mức đồng thuận."
    )
    parser.add_argument("--labellers", default="nhu,han,thy")
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR)
    parser.add_argument("--key", type=Path, default=NEO_KEY)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="nơi ghi bảng kết quả (đổi khi chạy thử để không ghi bẩn data/processed)",
    )
    parser.add_argument(
        "--cho-phep-thieu",
        action="store_true",
        help="chấm cả khi có người chưa nộp đủ (mặc định dừng)",
    )
    args = parser.parse_args()

    labellers = [s.strip() for s in args.labellers.split(",") if s.strip()]
    if not args.key.exists():
        raise FileNotFoundError(
            f"Không thấy {args.key}. Chạy `build_label_set_v2 --neo N` trước."
        )
    key = pd.read_csv(args.key, dtype=str)
    phieu = doc_phieu(labellers, args.v2_dir)

    print("=" * 72)
    print("TIẾN ĐỘ")
    print("=" * 72)
    td = tien_do(phieu)
    _in_bang(td)

    can = len(key)
    chua_xong = [
        r.nguoi for r in td.itertuples()
        if r.valence_da_cham < can or r.energy_da_cham < can
    ]
    if chua_xong and not args.cho_phep_thieu:
        print(f"\n[DỪNG] chưa nộp đủ: {', '.join(chua_xong)}.")
        print("Chấm sớm là tự nhìn kết quả giữa chừng rồi chấm tiếp — thêm `--cho-phep-thieu`")
        print("nếu thật sự chỉ muốn xem tiến độ.")
        return

    print()
    print("=" * 72)
    print("1. ĐỘ LỆCH CÓ DẤU TRÊN BÀI NEO (so với bản hiệu chuẩn đã chốt)")
    print("=" * 72)
    tom_tat, chi_tiet = cham_neo(phieu, key)
    _in_bang(tom_tat, ["nguoi", "truc", "n_neo", "n_het_tran", "n_het_san",
                       "lech_tb", "sd", "ktc_duoi", "ktc_tren", "dung_y_het", "dang_ke"])
    print()
    print(f"`dang_ke` = KTC 95% không chứa 0 VÀ |lệch| >= {NGUONG_LECH} bậc.")
    print("`lech_tb` là CHẶN DƯỚI của độ lệch thật: bài neo có đáp án ở biên thang")
    print("(n_het_tran / n_het_san) không ghi nhận được lệch về phía đó. Kiểm bằng dữ")
    print("liệu giả: cài +0,80 bậc, đo ra +0,42 đến +0,67 tuỳ bộ neo rơi vào đâu.")
    dk = tom_tat[tom_tat.dang_ke]
    if dk.empty:
        print("-> Không ai lệch đáng kể khỏi thước chung. Buổi hiệu chuẩn giữ được.")
    else:
        print("-> Lệch đáng kể, cần hiệu chỉnh trước khi gộp thành nhãn chốt:")
        for r in dk.itertuples():
            huong = "CAO hơn" if r.lech_tb > 0 else "THẤP hơn"
            print(f"   {r.nguoi} chấm {huong} thước chung {abs(r.lech_tb):.2f} bậc "
                  f"ở trục {r.truc} (KTC [{r.ktc_duoi:+.2f}; {r.ktc_tren:+.2f}])")

    print()
    print("=" * 72)
    print("2. TRÔI HIỆU CHUẨN TRONG BUỔI CHẤM")
    print("=" * 72)
    troi = do_troi(phieu, key)
    print("\n(a) Trên 12 bài neo — mốc tuyệt đối, nhưng TRẦN THANG chặn bớt trôi:")
    _in_bang(troi)
    troi180 = do_troi_180(phieu, key)
    print()
    print("(b) Trên 180 bài thật, so với trung bình người khác — n lớn hơn 15 lần,")
    print("    nhưng chỉ bắt được trôi TƯƠNG ĐỐI (cả nhóm cùng trôi thì triệt tiêu):")
    _in_bang(troi180)
    print()
    print("Dốc tính trên 100 bài. Hai cách bù nhau, phải đọc cùng nhau.")
    print("Đọc `p_holm` (đã hiệu chỉnh 9 phép kiểm), không đọc `p` thô.")

    print()
    print("=" * 72)
    print("3. ĐỒNG THUẬN TRÊN 180 BÀI THẬT")
    print("=" * 72)
    tong, cap = cham_dong_thuan(phieu, key)
    _in_bang(tong, ["truc", "n_bai_du_nguoi", "alpha", "alpha_sau_chuan_z",
                    "icc1", "icck", "icc1_sau_chuan_z"])
    print()
    print("Từng cặp (`chenh_tb_co_dau` > 0 nghĩa là người đứng trước chấm cao hơn):")
    _in_bang(cap, ["truc", "cap", "n", "kappa_w", "chenh_tb_co_dau", "chenh_tuyet_doi_tb",
                   "trung_khop_y_het_pct", "lech_tu_2_bac_tro_len_pct", "spearman"])

    print()
    print("So với vòng 1 để đối chiếu: Cohen's κ = 0,1819 trên nhãn 6 nhóm rời;")
    print("κ riêng từng trục nhị phân là 0,414 (năng lượng) và 0,354 (sắc thái).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ra = {
        "neo_v2_lech.csv": tom_tat,
        "neo_v2_lech_chi_tiet.csv": chi_tiet,
        "neo_v2_troi.csv": troi,
        "neo_v2_troi_180.csv": do_troi_180(phieu, key),
        "agreement_v2.csv": tong,
        "agreement_v2_tung_cap.csv": cap,
    }
    print()
    for ten, d in ra.items():
        d.to_csv(args.out_dir / ten, index=False)
        print(f"Đã ghi: {args.out_dir / ten} ({len(d)} dòng)")


if __name__ == "__main__":
    main()
