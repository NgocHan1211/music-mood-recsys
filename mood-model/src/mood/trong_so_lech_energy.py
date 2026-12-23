"""Ước lượng lại độ lệch của hai trục **có trọng số theo catalogue**, kèm khoảng tin cậy.

Hai câu hỏi, cùng một bộ dữ liệu:

**Mục 9 — lệch +0,1 của trục energy có thật ở quy mô catalogue không?**
Cả bốn hệ nhãn máy đều đọc energy cao hơn người chấm 0,084–0,114 (RESULTS mục 51.4).
Nếu đó là lệch gốc giữa thang Spotify và tai người thì nó ảnh hưởng cả 50.683 bài và
sửa được bằng một phép dịch. Nhưng **180 bài này không đại diện catalogue**: chúng được
lấy phân tầng đều 12 bài mỗi ô `label_status` × `mood_pred` (3 × 5 = 15 ô), trong khi
catalogue thật lệch hẳn. Nên con số lệch đang bị chính thiết kế mẫu làm méo.

Chữa bằng **hậu phân tầng**: mỗi bài mẫu nhận trọng số

    w = (tỷ lệ ô đó trong hồ bài) / (tỷ lệ ô đó trong mẫu)

Phép này hợp lệ vì trong mỗi ô, 12 bài được lấy ngẫu nhiên đơn giản — không có chệch
nào bên trong ô để trọng số phải chữa.

**Mục 10 — khoảng tin cậy.** Bootstrap **phân tầng**: lấy lại có hoàn mừu *trong từng
ô*, giữ nguyên 12 bài mỗi ô. Lấy lại trên cả 180 bài một cục là sai thiết kế — nó cho
phép cỡ ô xê dịch, trong khi cỡ ô là thứ người lấy mẫu đã cố định.

Giới hạn mà trọng số **không** chữa được, phải ghi kèm mọi con số ở đây: hồ bài gốc đã
lọc bỏ bài không có link nghe thử và bài không có tên, và `label_status = suspect` bị
loại khỏi `STATUSES`. Nên kết quả là "không chệch theo `label_status` × `mood_pred`
**trong phần catalogue có preview**", không phải không chệch tuyệt đối.

Chạy:
    python -m src.mood.trong_so_lech_energy
    python -m src.mood.trong_so_lech_energy --n-boot 10000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

from .build_label_set import ANNOTATION_DIR, STATUSES, load_pool
from .compare_gold_systems import TRUC, co_nhan, doc_gold, doc_tam_nhom
from .compare_label_systems import SYSTEMS, load_table
from .config import GROUPS, PROCESSED_DIR, SEED

O = ["label_status", "mood_pred"]
RA = PROCESSED_DIR / "lech_co_trong_so.csv"
N_BOOT = 5000


def ty_le_o(bang: pd.DataFrame) -> pd.Series:
    """Tỷ lệ từng ô `label_status` × `mood_pred`, trên đủ 15 ô kể cả ô rỗng."""
    day_du = pd.MultiIndex.from_product([STATUSES, GROUPS], names=O)
    return (bang.groupby(O).size().reindex(day_du, fill_value=0) / len(bang))


def dung_trong_so(mau: pd.DataFrame, ho_bai: pd.DataFrame) -> pd.Series:
    """Trọng số hậu phân tầng cho từng bài mẫu, chuẩn hoá về trung bình 1.

    Ô nào có trong mẫu mà không có trong hồ bài thì trọng số 0 — nhưng đó là
    chuyện không thể xảy ra nếu mẫu lấy từ chính hồ bài đó, nên báo lỗi thay vì
    âm thầm bỏ bài.
    """
    p_ho, p_mau = ty_le_o(ho_bai), ty_le_o(mau)
    xau = (p_mau > 0) & (p_ho == 0)
    if xau.any():
        raise ValueError(f"{int(xau.sum())} ô có trong mẫu nhưng không có trong hồ bài: "
                         f"{list(p_mau.index[xau])[:3]}")
    ti = (p_ho / p_mau.replace(0, np.nan)).fillna(0.0)
    w = pd.MultiIndex.from_frame(mau[O]).map(ti).to_numpy(dtype=float)
    return pd.Series(w / w.mean(), index=mau.index)


def _lech(suy: np.ndarray, that: np.ndarray, w: np.ndarray) -> float:
    """Lệch trung bình có trọng số: hệ đọc cao hơn người bao nhiêu."""
    return float(np.average(suy - that, weights=w))


def _o_cua(mau: pd.DataFrame) -> np.ndarray:
    """Mã ô dạng số, để bootstrap lấy lại trong từng ô."""
    return pd.MultiIndex.from_frame(mau[O]).codes[0] * len(GROUPS) + \
        pd.MultiIndex.from_frame(mau[O]).codes[1]


def bootstrap_trong_o(
    ham, mau: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
) -> tuple[float, float]:
    """Khoảng tin cậy 95% bằng bootstrap phân tầng (percentile).

    `ham` nhận một mảng chỉ số dòng và trả về một con số. Lấy lại **trong từng ô**,
    giữ nguyên cỡ ô — đúng thiết kế mẫu phân tầng.
    """
    o = _o_cua(mau)
    nhom = [np.flatnonzero(o == k) for k in np.unique(o)]
    rng = np.random.default_rng(seed)
    ra = []
    for _ in range(n_boot):
        chon = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in nhom])
        try:
            v = ham(chon)
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(v):
            ra.append(v)
    if len(ra) < n_boot // 10:
        return float("nan"), float("nan")
    return tuple(float(x) for x in np.percentile(ra, [2.5, 97.5]))


def cham_mot_he(
    bang: pd.DataFrame, he: str, tam: dict, w: pd.Series, n_boot: int = N_BOOT,
) -> list[dict]:
    """Lệch và Spearman của một hệ, cả thô lẫn có trọng số, kèm CI 95%."""
    ok = co_nhan(bang[he])
    hang = []
    for i, (truc, cot_gold) in enumerate(TRUC.items()):
        phu = ok & bang[cot_gold].notna()
        con = bang[phu].reset_index(drop=True)
        if len(con) < 10:
            hang.append({"hệ": SYSTEMS[he][0], "trục": truc, "n": len(con)})
            continue
        suy = con[he].map(lambda g: tam[g][i]).to_numpy(dtype=float)
        that = con[cot_gold].to_numpy(dtype=float)
        ww = w[phu].to_numpy(dtype=float)
        # Trọng số chuẩn hoá lại trên tập con: hệ nào cũng chỉ phủ một phần bài
        ww = ww / ww.mean()

        tho = _lech(suy, that, np.ones_like(ww))
        co_ts = _lech(suy, that, ww)
        rho = float(spearmanr(suy, that).statistic)
        ci_tho = bootstrap_trong_o(
            lambda c: _lech(suy[c], that[c], np.ones(len(c))), con, n_boot)
        ci_ts = bootstrap_trong_o(lambda c: _lech(suy[c], that[c], ww[c]), con, n_boot)
        ci_rho = bootstrap_trong_o(
            lambda c: spearmanr(suy[c], that[c]).statistic, con, n_boot)
        hang.append({
            "hệ": SYSTEMS[he][0], "trục": truc, "n": len(con),
            "lệch_thô": round(tho, 4),
            "lệch_thô_ci": f"[{ci_tho[0]:+.3f}; {ci_tho[1]:+.3f}]",
            "lệch_trọng_số": round(co_ts, 4),
            "lệch_ts_ci": f"[{ci_ts[0]:+.3f}; {ci_ts[1]:+.3f}]",
            "spearman": round(rho, 4),
            "spearman_ci": f"[{ci_rho[0]:+.3f}; {ci_rho[1]:+.3f}]",
        })
    return hang


def cham_spotify(bang: pd.DataFrame, w: pd.Series, n_boot: int = N_BOOT) -> list[dict]:
    """Đặc trưng Spotify thô so với gold — không qua nhóm nào, nên sạch nhất.

    Bốn hệ nhãn máy đều phải đi qua bước "quy nhóm về tâm", mà tâm lại tính từ
    chính đặc trưng Spotify. Dòng này đo thẳng nguồn, nên nó mới trả lời được
    lệch đến từ thang Spotify hay từ cách chia nhóm.
    """
    hang = []
    for truc, cot_gold in TRUC.items():
        phu = bang[truc].notna() & bang[cot_gold].notna()
        con = bang[phu].reset_index(drop=True)
        if len(con) < 10:
            continue
        suy = con[truc].to_numpy(dtype=float)
        that = con[cot_gold].to_numpy(dtype=float)
        ww = w[phu].to_numpy(dtype=float)
        ww = ww / ww.mean()
        ci_tho = bootstrap_trong_o(
            lambda c: _lech(suy[c], that[c], np.ones(len(c))), con, n_boot)
        ci_ts = bootstrap_trong_o(lambda c: _lech(suy[c], that[c], ww[c]), con, n_boot)
        ci_rho = bootstrap_trong_o(
            lambda c: spearmanr(suy[c], that[c]).statistic, con, n_boot)
        hang.append({
            "hệ": "Spotify thô (không qua nhóm)", "trục": truc, "n": len(con),
            "lệch_thô": round(_lech(suy, that, np.ones_like(ww)), 4),
            "lệch_thô_ci": f"[{ci_tho[0]:+.3f}; {ci_tho[1]:+.3f}]",
            "lệch_trọng_số": round(_lech(suy, that, ww), 4),
            "lệch_ts_ci": f"[{ci_ts[0]:+.3f}; {ci_ts[1]:+.3f}]",
            "spearman": round(float(spearmanr(suy, that).statistic), 4),
            "spearman_ci": f"[{ci_rho[0]:+.3f}; {ci_rho[1]:+.3f}]",
        })
    return hang


def lech_co_deu_khong(
    bang: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
) -> pd.DataFrame:
    """Lệch là một phép DỊCH ĐỀU hay là chuyện NÉN DÃI? Câu này quyết định có sửa hay không.

    Dịch đều thì **không cần sửa gì cả**: `mood_score` so một điểm mục tiêu với tọa
    độ từng bài trong cùng một không gian, nên dịch cả tâm nhóm lẫn tọa độ bài đi
    cùng một lượng thì mọi khoảng cách giữ nguyên và thứ tự xếp hạng không đổi. Lệch
    phụ thuộc mức thì khác hẳn — nó bóp méo khoảng cách và **có** đổi thứ hạng.

    Dùng Bland–Altman: hồi quy hiệu số theo **trung bình hai thước**, không theo gold.
    Hồi quy theo gold là sai lầm kinh điển: gold có sai số đo, nên nó tự sinh ra dốc
    âm giả (hồi quy về trung bình) dù hai thước chỉ lệch nhau một hằng số. Cột
    `dốc_theo_gold` để riêng cho thấy mức phóng đại đó.

    Bland–Altman **chỉ bớt chứ không xoá hẳn** thiên lệch ấy: một nửa nhiễu của gold
    vẫn nằm trong trung bình hai thước. Có test dựng sẵn ca lệch đều để khoá tính
    chất này. Điều may mắn là thiên lệch còn lại luôn đẩy dốc về phía ÂM, nên kết
    luận "dịch đều" (dốc ≈ 0) và "phụ thuộc mức theo chiều dương" đều an toàn —
    thiên lệch chống lại chúng chứ không tạo ra chúng.
    """
    rng = np.random.default_rng(seed)
    hang = []
    for truc, cot_gold in TRUC.items():
        ok = bang[truc].notna() & bang[cot_gold].notna()
        s_ = bang.loc[ok, truc].to_numpy(dtype=float)
        g_ = bang.loc[ok, cot_gold].to_numpy(dtype=float)
        d, m = s_ - g_, (s_ + g_) / 2
        lr = linregress(m, d)
        boot = []
        for _ in range(n_boot):
            i = rng.integers(0, len(m), len(m))
            if np.ptp(m[i]) > 0:
                boot.append(linregress(m[i], d[i]).slope)
        lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
        hang.append({
            "trục": truc, "n": int(ok.sum()),
            "dốc_bland_altman": round(float(lr.slope), 4),
            "ci_95": f"[{lo:+.3f}; {hi:+.3f}]",
            "p": float(lr.pvalue),
            "dốc_theo_gold": round(float(linregress(g_, d).slope), 4),
            "sd_may/sd_gold": round(float(s_.std(ddof=1) / g_.std(ddof=1)), 3),
            "kết_luận": "dịch đều" if lo <= 0 <= hi else "phụ thuộc mức",
        })
    return pd.DataFrame(hang)


def lech_so_voi_moc(
    phieu: dict[str, pd.DataFrame], key_neo: pd.DataFrame, truc: str,
) -> dict[str, float]:
    """Nhãn gold lệch bao nhiêu so với MỐC hiệu chuẩn, trên 12 bài neo.

    Cần số này để biết phần lệch nào thuộc về thang Spotify và phần nào thuộc về
    chuyện cả nhóm trôi khỏi mốc đã chốt. Quy về thang [0, 1] bằng cách chia 4.
    """
    neo = key_neo[key_neo.loai == "neo"].set_index("item_id")
    chot = pd.to_numeric(neo[f"{truc}_chot"], errors="coerce")
    tb = sum(p[truc].reindex(neo.index) for p in phieu.values()) / len(phieu)
    ok = chot.notna() & tb.notna()
    h = (tb[ok] - chot[ok]).to_numpy(dtype=float)
    return {"trục": truc, "n_neo": int(ok.sum()),
            "gold_trừ_mốc_bậc": round(float(h.mean()), 4),
            "gold_trừ_mốc_thang01": round(float(h.mean() / 4), 4)}


def so_cap_he(
    bang: pd.DataFrame, a: str, b: str, tam: dict, n_boot: int = N_BOOT,
) -> list[dict]:
    """Bootstrap HIỆU SỐ Spearman giữa hai hệ, trên bài **cả hai cùng gán nhãn**.

    Vì sao phải làm riêng: nhìn hai khoảng tin cậy có chồng nhau hay không là cách
    so sai. Hai CI chồng nhau vẫn có thể ứng với hiệu số khác 0 rõ rệt, vì hai hệ
    chấm trên **cùng một bộ bài** nên sai số của chúng tương quan với nhau. Chỉ có
    bootstrap thẳng hiệu số mới trả lời được "hệ nào hơn".

    Trả về CI của ρ(a) − ρ(b). CI không chứa 0 thì mới kết luận được hệ nào hơn.
    """
    ok = co_nhan(bang[a]) & co_nhan(bang[b])
    hang = []
    for i, (truc, cot_gold) in enumerate(TRUC.items()):
        phu = ok & bang[cot_gold].notna()
        con = bang[phu].reset_index(drop=True)
        if len(con) < 10:
            hang.append({"cặp": f"{SYSTEMS[a][0]} − {SYSTEMS[b][0]}", "trục": truc,
                         "n_chung": len(con)})
            continue
        sa = con[a].map(lambda g: tam[g][i]).to_numpy(dtype=float)
        sb = con[b].map(lambda g: tam[g][i]).to_numpy(dtype=float)
        that = con[cot_gold].to_numpy(dtype=float)
        hieu = (float(spearmanr(sa, that).statistic)
                - float(spearmanr(sb, that).statistic))
        ci = bootstrap_trong_o(
            lambda c: (spearmanr(sa[c], that[c]).statistic
                       - spearmanr(sb[c], that[c]).statistic), con, n_boot)
        hang.append({
            "cặp": f"{SYSTEMS[a][0]} − {SYSTEMS[b][0]}", "trục": truc,
            "n_chung": len(con), "hiệu_rho": round(hieu, 4),
            "ci_95": f"[{ci[0]:+.3f}; {ci[1]:+.3f}]",
            "kết_luận": ("a hơn" if ci[0] > 0 else "b hơn" if ci[1] < 0 else "chưa kết luận"),
        })
    return hang


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, default=ANNOTATION_DIR / "mood_gold_v2.csv")
    ap.add_argument("--tracks-file", type=Path,
                    default=ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv")
    ap.add_argument("--train-csv", type=Path,
                    default=Path(__file__).resolve().parents[3] / "data" / "train.csv")
    ap.add_argument("--centroids", type=Path,
                    default=PROCESSED_DIR / "mood_centroids.json")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", type=Path, default=RA)
    a = ap.parse_args()

    tam = doc_tam_nhom(a.centroids)
    bang = load_table(a.tracks_file).merge(doc_gold(a.gold), on="track_id", how="inner")
    # `load_table` bỏ hai cột đặc trưng Spotify; nối lại để đo thẳng nguồn.
    tho = pd.read_csv(a.tracks_file, usecols=["track_id", "valence", "energy"])
    bang = bang.merge(tho, on="track_id", how="left")
    ho_bai = load_pool(a.train_csv)
    w = dung_trong_so(bang, ho_bai)

    print("=" * 84)
    print("1. HỒ BÀI THẬT LỆCH TỚI ĐÂU SO VỚI MẪU")
    print("=" * 84)
    so = pd.DataFrame({
        "ty_le_ho_bai": ty_le_o(ho_bai).round(4),
        "ty_le_mau": ty_le_o(bang).round(4),
    })
    so["trong_so"] = (so.ty_le_ho_bai / so.ty_le_mau).round(3)
    print(so.to_string())
    print(f"\nHồ bài: {len(ho_bai)} bài · mẫu: {len(bang)} bài")
    print(f"Trọng số: nhỏ nhất {w.min():.3f} · lớn nhất {w.max():.3f}"
          f" · chênh {w.max() / w.min():.1f} lần")
    # Cỡ mẫu hữu hiệu: trọng số càng lệch thì càng mất lực thống kê
    neff = w.sum() ** 2 / (w ** 2).sum()
    print(f"Cỡ mẫu hữu hiệu sau gán trọng số: {neff:.1f}/{len(bang)} bài "
          f"({neff / len(bang):.0%})")

    print("\n" + "=" * 84)
    print(f"2. LỆCH VÀ SPEARMAN — thô so với có trọng số, CI 95% ({a.n_boot} lần bootstrap)")
    print("=" * 84)
    cot = [c for c in SYSTEMS if c in bang]
    ket = pd.DataFrame(
        cham_spotify(bang, w, a.n_boot)
        + [r for c in cot for r in cham_mot_he(bang, c, tam, w, a.n_boot)])
    for truc in TRUC:
        print(f"\n  Trục {truc}:")
        print(ket[ket["trục"] == truc].drop(columns="trục")
              .to_string(index=False, na_rep="—"))

    print("\n" + "=" * 84)
    print("3. HIỆU SỐ SPEARMAN GIỮA HAI HỆ — trên bài cả hai cùng gán nhãn")
    print("=" * 84)
    print("   (nhìn hai CI chồng nhau là cách so SAI; phải bootstrap thẳng hiệu số)")
    cap = [("llm_ten_tag", "mood_pred_model"), ("llm_ten", "mood_pred_model"),
           ("llm_ten_tag", "llm_ten"), ("mood_pred_model", "mood_label")]
    sosanh = pd.DataFrame([r for x, y in cap if x in bang and y in bang
                           for r in so_cap_he(bang, x, y, tam, a.n_boot)])
    for truc in TRUC:
        print(f"\n  Trục {truc}:")
        print(sosanh[sosanh["trục"] == truc].drop(columns="trục")
              .to_string(index=False, na_rep="—"))

    print("\n" + "=" * 84)
    print("4. LỆCH LÀ DỊCH ĐỀU HAY NÉN DÃI — câu quyết định có sửa tâm nhóm không")
    print("=" * 84)
    deu = lech_co_deu_khong(bang, a.n_boot)
    print(deu.to_string(index=False))

    print("\n   Nhãn gold lệch bao nhiêu so với MỐC hiệu chuẩn (12 bài neo):")
    try:
        from .build_label_set_v2 import NEO_KEY, V2_DIR
        from .score_neo_v2 import doc_phieu
        ph = doc_phieu(["thy", "han"], V2_DIR)
        kn = pd.read_csv(NEO_KEY)
        print(pd.DataFrame([lech_so_voi_moc(ph, kn, t) for t in TRUC])
              .to_string(index=False))
    except (FileNotFoundError, ValueError) as e:
        print(f"   (bỏ qua: {e})")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    ket.to_csv(a.out, index=False)
    sosanh.to_csv(a.out.with_name("hieu_rho_cap_he.csv"), index=False)
    deu.to_csv(a.out.with_name("lech_co_deu_khong.csv"), index=False)
    print(f"\nĐã ghi {a.out}")


if __name__ == "__main__":
    main()
