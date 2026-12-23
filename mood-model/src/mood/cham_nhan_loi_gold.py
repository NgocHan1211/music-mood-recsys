"""Chấm nhãn cảm xúc từ lời bài hát bằng nhãn gold 180 bài.

Hân chạy lại riêng 180 bài gold (`gold_lyrics_sentiment_full_rerun.csv`, 23/12) nên
lần đầu tiên nhánh lời có nhãn người để đối chiếu. Trước đó chỉ 6/180 bài có lời đọc
thật (RESULTS mục 49.4, 54.3) nên không chấm được gì.

Hai cách quy nhãn lời về tọa độ, báo cáo cả hai:

- **cứng**: `top_mood` -> tâm nhóm, giống hệt cách chấm T2/T4/L1 ở
  `compare_gold_systems.py`. So được trực tiếp với các hệ kia.
- **mềm**: kỳ vọng Sum_m p_m * mu_m trên phân phối đã chuẩn hóa. Dùng nhiều thông tin
  hơn, nhưng không so thẳng với các hệ chỉ có nhãn cứng được.

Khoảng tin cậy lấy bằng bootstrap phân vị 5.000 lần như mục 52; so hai hệ thì
bootstrap thẳng **hiệu số** rho trên bài chung, không nhìn hai CI có chồng nhau không
(lý do ở mục 52.5).

Chạy:
    python -m src.mood.cham_nhan_loi_gold
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

from .config import GROUPS, PROCESSED_DIR
from .compare_gold_systems import (ANNOTATION_DIR, MOOD_ROOT, TRUC, doc_gold,
                                   doc_tam_nhom)

VAO = MOOD_ROOT / "data" / "external" / "gold_lyrics_sentiment_full_rerun.csv"
RA = PROCESSED_DIR / "nhan_loi_cham_gold.csv"

# Tên nhóm trong file của Hân -> mã nhóm dùng trong module này.
VE_MA = {"happy": "vui", "sad": "buon", "relaxed": "thu_gian",
         "energetic": "nang_dong", "tense": "cang_thang"}

N_BOOT = 5000
SEED = 42


def _khoa(ten: pd.Series, nghe_si: pd.Series) -> pd.Series:
    """Khóa nối (tên bài, nghệ sĩ) đã chuẩn hóa. File của Hân không có track_id."""
    return ten.str.lower().str.strip() + "\t" + nghe_si.str.lower().str.strip()


def doc_nhan_loi(duong_dan: Path) -> pd.DataFrame:
    """Đọc phiếu lời, tách `mood_scores` thành 5 cột xác suất đã chuẩn hóa."""
    d = pd.read_csv(duong_dan, encoding="utf-8-sig")
    thieu = {"title", "artist", "top_mood", "mood_scores", "method"} - set(d.columns)
    if thieu:
        raise ValueError(f"Thiếu cột: {sorted(thieu)}")

    # Dòng `status = error` không có điểm dùng được; giữ lại để đếm chứ không chấm.
    d["loi"] = d.get("status", pd.Series("ok", index=d.index)).ne("ok")

    diem = []
    for s in d.mood_scores.fillna("{}"):
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            raw = {}
        diem.append({VE_MA[k]: float(v) for k, v in raw.items() if k in VE_MA})
    bang = pd.DataFrame(diem, index=d.index).reindex(columns=GROUPS).fillna(0.0)

    # Vector của Hân KHÔNG tổng bằng 1 (mỗi trục chấm độc lập 0..1) nên phải chuẩn hóa
    # trước khi dùng làm trọng số kỳ vọng.
    tong = bang.sum(axis=1).replace(0.0, np.nan)
    chuan = bang.div(tong, axis=0)

    d["nhom_loi"] = d.top_mood.map(VE_MA)
    d["khoa"] = _khoa(d.title, d.artist)
    return pd.concat([d, chuan.add_prefix("p_")], axis=1)


def noi_gold(loi: pd.DataFrame, gold: pd.DataFrame, meta: Path) -> pd.DataFrame:
    """Nối phiếu lời vào nhãn gold qua (tên bài, nghệ sĩ) -> `track_id`."""
    m = pd.read_csv(meta, dtype=str)
    cot_ten = "ten_bai" if "ten_bai" in m.columns else "name"
    cot_ns = "nghe_si" if "nghe_si" in m.columns else "artist"
    m = m[["track_id", cot_ten, cot_ns]].rename(
        columns={cot_ten: "ten_bai", cot_ns: "nghe_si"})
    m["khoa"] = _khoa(m.ten_bai, m.nghe_si)

    g = gold.merge(m[["track_id", "khoa"]], on="track_id", how="left")
    return g.merge(loi, on="khoa", how="left", suffixes=("", "_loi"))


def toa_do(bang: pd.DataFrame, tam: dict, cach: str, truc_i: int) -> pd.Series:
    """Tọa độ mà nhánh lời suy ra cho một trục, theo cách `cung` hoặc `mem`."""
    if cach == "cung":
        return bang.nhom_loi.map(lambda g: tam[g][truc_i] if g in tam else np.nan)
    w = bang[[f"p_{g}" for g in GROUPS]].to_numpy(dtype=float)
    muc = np.array([tam[g][truc_i] for g in GROUPS], dtype=float)
    return pd.Series(w @ muc, index=bang.index)


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 10:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def boot_rho(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT,
             seed: int = SEED) -> tuple[float, float]:
    """CI 95% phân vị cho rho, lấy lại theo cặp (giữ nguyên ghép đôi bài-nhãn)."""
    if len(x) < 10:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        xb, yb = x[idx], y[idx]
        # Mẫu lấy lại có thể suy biến (mọi giá trị bằng nhau) -> spearmanr trả nan.
        out[b] = spearmanr(xb, yb).statistic if xb.std() > 0 and yb.std() > 0 else np.nan
    return tuple(np.nanpercentile(out, [2.5, 97.5]))


def cham(bang: pd.DataFrame, tam: dict, cach: str) -> list[dict]:
    """Bảng rho / MAE / lệch trung bình của nhánh lời trên hai trục."""
    rows = []
    for i, (truc, cot_gold) in enumerate(TRUC.items()):
        suy = toa_do(bang, tam, cach, i)
        phu = suy.notna() & bang[cot_gold].notna() & ~bang.loi.fillna(True)
        x = suy[phu].to_numpy(dtype=float)
        y = bang.loc[phu, cot_gold].to_numpy(dtype=float)
        lo, hi = boot_rho(x, y)
        rows.append({
            "cách": cach, "trục": truc, "n": int(phu.sum()),
            "spearman": _rho(x, y), "ci_thấp": lo, "ci_cao": hi,
            "p": float(spearmanr(x, y).pvalue) if len(x) >= 10 else np.nan,
            "mae": float(np.abs(x - y).mean()) if len(x) else np.nan,
            "lệch_tb": float((x - y).mean()) if len(x) else np.nan,
        })
    return rows


def theo_nhom(bang: pd.DataFrame, tam: dict) -> pd.DataFrame:
    """Trung bình tọa độ gold của các bài mà nhánh lời xếp vào từng nhóm."""
    ok = bang.nhom_loi.notna() & ~bang.loi.fillna(True)
    rows = []
    for nhom, g in bang[ok].groupby(bang.loc[ok, "nhom_loi"]):
        if nhom not in tam:
            continue
        rows.append({"nhóm": nhom, "n": len(g),
                     "tâm_valence": round(tam[nhom][0], 3),
                     "gold_valence": round(float(g.v_gold.mean()), 3),
                     "tâm_energy": round(tam[nhom][1], 3),
                     "gold_energy": round(float(g.e_gold.mean()), 3)})
    return pd.DataFrame(rows).sort_values("gold_energy")


def thu_tu_nhom(bang: pd.DataFrame, tam: dict) -> list[dict]:
    """Nhánh lời có xếp đúng THỨ TỰ năm nhóm trên thang gold không."""
    tb = theo_nhom(bang, tam)
    out = []
    for truc in TRUC:
        rho = (float(spearmanr(tb[f"tâm_{truc}"], tb[f"gold_{truc}"]).statistic)
               if len(tb) >= 3 else np.nan)
        out.append({"trục": truc, "số_nhóm": len(tb), "spearman_nhóm": rho})
    return out


def tach_nhom(bang: pd.DataFrame) -> list[dict]:
    """Nhánh lời có tách được các nhóm trên thang gold không (Kruskal-Wallis)."""
    ok = bang.nhom_loi.notna() & ~bang.loi.fillna(True)
    out = []
    for truc, cot_gold in TRUC.items():
        cum = [g[cot_gold].to_numpy(dtype=float)
               for _, g in bang[ok].groupby(bang.loc[ok, "nhom_loi"]) if len(g) >= 2]
        if len(cum) < 2:
            out.append({"trục": truc, "số_nhóm": len(cum), "kruskal_H": np.nan,
                        "p": np.nan})
            continue
        H, p = kruskal(*cum)
        out.append({"trục": truc, "số_nhóm": len(cum), "kruskal_H": float(H),
                    "p": float(p)})
    return out


def so_voi_he(bang: pd.DataFrame, tam: dict, he: pd.Series, ten_he: str,
              cach: str = "cung") -> list[dict]:
    """Bootstrap thẳng HIỆU SỐ rho giữa nhánh lời và một hệ nhãn khác.

    Chỉ tính trên bài cả hai hệ cùng gán nhãn, và lấy lại cùng một chỉ số cho cả hai
    hệ trong mỗi vòng bootstrap — sai số của hai hệ tương quan nên không được so bằng
    cách nhìn hai CI có chồng nhau không (mục 52.5).
    """
    rng = np.random.default_rng(SEED)
    out = []
    for i, (truc, cot_gold) in enumerate(TRUC.items()):
        a = toa_do(bang, tam, cach, i)
        b = he.map(lambda g: tam[g][i] if g in tam else np.nan)
        phu = (a.notna() & b.notna() & bang[cot_gold].notna()
               & ~bang.loi.fillna(True))
        n = int(phu.sum())
        if n < 10:
            out.append({"so_với": ten_he, "trục": truc, "n_chung": n,
                        "hiệu_rho": np.nan, "ci_thấp": np.nan, "ci_cao": np.nan})
            continue
        av = a[phu].to_numpy(dtype=float)
        bv = b[phu].to_numpy(dtype=float)
        gv = bang.loc[phu, cot_gold].to_numpy(dtype=float)
        hieu = np.empty(N_BOOT)
        for t in range(N_BOOT):
            idx = rng.integers(0, n, n)
            g2 = gv[idx]
            if g2.std() == 0:
                hieu[t] = np.nan
                continue
            r1 = spearmanr(av[idx], g2).statistic if av[idx].std() > 0 else np.nan
            r2 = spearmanr(bv[idx], g2).statistic if bv[idx].std() > 0 else np.nan
            hieu[t] = r1 - r2
        lo, hi = np.nanpercentile(hieu, [2.5, 97.5])
        out.append({"so_với": ten_he, "trục": truc, "n_chung": n,
                    "hiệu_rho": _rho(av, gv) - _rho(bv, gv),
                    "ci_thấp": float(lo), "ci_cao": float(hi)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vao", type=Path, default=VAO)
    ap.add_argument("--gold", type=Path, default=ANNOTATION_DIR / "mood_gold_v2.csv")
    ap.add_argument("--meta", type=Path, default=ANNOTATION_DIR / "mood_gold_v2.csv")
    ap.add_argument("--key", type=Path,
                    default=ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv")
    ap.add_argument("--centroids", type=Path,
                    default=PROCESSED_DIR / "mood_centroids.json")
    ap.add_argument("--ra", type=Path, default=RA)
    a = ap.parse_args()

    tam = doc_tam_nhom(a.centroids)
    loi = doc_nhan_loi(a.vao)
    gold = doc_gold(a.gold)
    bang = noi_gold(loi, gold, a.meta)

    # `mood_label` (T2 bảng tag) và `mood_pred` (T4 mô hình âm thanh) nằm ở key gỡ mù,
    # không nằm trong file gold.
    if a.key.exists():
        key = pd.read_csv(a.key, dtype=str)
        cot = [c for c in ("track_id", "mood_label", "mood_pred") if c in key.columns]
        bang = bang.merge(key[cot], on="track_id", how="left")

    co = bang.nhom_loi.notna()
    print(f"Phiếu lời: {len(loi)} dòng, {int(loi.loi.sum())} dòng lỗi, "
          f"method = {sorted(loi.method.unique())}")
    print(f"Nối vào gold: {int(co.sum())}/{len(gold)} bài có nhãn lời, "
          f"{int((co & ~bang.loi.fillna(True)).sum())} bài chấm được")

    print("\n=== 1. Nhánh lời chấm tọa độ người nghe tốt tới đâu ===")
    cham_rows = cham(bang, tam, "cung") + cham(bang, tam, "mem")
    print(pd.DataFrame(cham_rows).round(4).to_string(index=False))

    print("\n=== 2. Trung bình gold theo nhóm lời ===")
    print(theo_nhom(bang, tam).to_string(index=False))
    print("\nThứ tự nhóm:")
    print(pd.DataFrame(thu_tu_nhom(bang, tam)).round(4).to_string(index=False))
    print("\nTách nhóm (Kruskal-Wallis):")
    print(pd.DataFrame(tach_nhom(bang)).round(6).to_string(index=False))

    print("\n=== 3. So với các hệ nhãn máy khác (bootstrap hiệu số) ===")
    rows: list[dict] = []
    for cot, ten in (("mood_pred", "T4 mô hình âm thanh"),
                     ("mood_label", "T2 bảng tag")):
        if cot in bang.columns:
            rows += so_voi_he(bang, tam, bang[cot].astype("object"), ten)
    if rows:
        print(pd.DataFrame(rows).round(4).to_string(index=False))
    else:
        print("(không có cột hệ khác trong bảng gold — bỏ qua)")

    a.ra.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cham_rows).to_csv(a.ra, index=False)
    print(f"\nĐã ghi: {a.ra}")


if __name__ == "__main__":
    main()
