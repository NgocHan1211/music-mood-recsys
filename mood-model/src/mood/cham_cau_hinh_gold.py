"""Phân xử ba cấu hình bộ phân loại tâm trạng bằng 180 bài nhãn người (gold v3).

Vì sao cần module này: mục 35.7 kết lại bằng "thứ phân xử được là 180 bài người gán,
đang chờ hai người gán xong". Hai người gán xong từ mục 51, nhưng phép so thì chưa ai
chạy — `compare_gold_systems.py` chỉ chấm T2/T4/L1, không có bản `conghe` và `ast`.
Module này làm nốt việc đó.

Vì sao gold phân xử được còn A2 thì không (mục 35.6): trong A2, `mood_pred` vừa là thứ
bị chấm vừa là thứ định nghĩa bài kiểm tra, nên đổi mô hình là đổi đề (18.001 -> 15.800
cặp). Ở đây đáp án là tọa độ người chấm, **cố định** với cả ba cấu hình, chỉ thay nhãn
máy. Đề bài không xê dịch.

Chấm trên tập nào: ba cấu hình chỉ khác nhau ở bài `mood_source = model`; bài
`mood_source = tag` lấy 70% nhãn tag nên cả ba ra y hệt nhau (kiểm: 0/60 bài khác).
Gộp 60 bài giống nhau vào chỉ làm loãng hiệu số, nên tập chính là **120 bài model**.
Bản đủ 180 bài vẫn in ra để đối chiếu.

Hai cách quy nhãn về tọa độ, báo cáo cả hai:

- **tâm riêng**: nhãn -> tâm nhóm của chính cấu hình đó (`mood_centroids_*.json`).
  Đây là thứ cấu hình thật sự xuất ra khi chạy sản xuất.
- **tâm chung**: nhãn -> tâm nhóm của cấu hình chính thức, dùng cho cả ba. Cô lập
  chất lượng bộ phân loại khỏi chênh lệch do tâm nhóm được ước lượng lại.

So hai cấu hình thì bootstrap thẳng **hiệu số** rho trên bài chung, không nhìn hai CI
có chồng nhau không (lý do ở mục 52.5).

Chạy:
    python -m src.mood.cham_cau_hinh_gold
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .compare_gold_systems import (ANNOTATION_DIR, MOOD_ROOT, TRUC, doc_gold,
                                   doc_tam_nhom)
from .config import PROCESSED_DIR

# Mã cấu hình -> (tệp hồ sơ, tệp tâm nhóm, tên đọc được).
CAU_HINH = {
    "chinh_thuc": ("track_mood.parquet", "mood_centroids.json",
                   "Chính thức (12 Spotify)"),
    "conghe": ("track_mood_conghe.parquet", "mood_centroids_conghe.json",
               "Spotify + đồng-nghe"),
    "ast": ("track_mood_ast.parquet", "mood_centroids_ast.json",
            "AST + đồng-nghe"),
}
N_BOOT = 5000
SEED = 42


def doc_ho_so(ten: str) -> pd.DataFrame:
    """Hồ sơ tâm trạng của một cấu hình: track_id, nhãn, nguồn nhãn."""
    tep, _, _ = CAU_HINH[ten]
    d = pd.read_parquet(PROCESSED_DIR / tep)
    return d[["track_id", "mood_pred", "mood_source"]].rename(
        columns={"mood_pred": ten, "mood_source": f"src_{ten}"})


def noi_bang(gold: pd.DataFrame) -> pd.DataFrame:
    """Ghép nhãn của cả ba cấu hình vào bảng gold."""
    bang = gold.copy()
    for ten in CAU_HINH:
        bang = bang.merge(doc_ho_so(ten), on="track_id", how="left")
    return bang


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def toa_do(nhan: pd.Series, tam: dict, i: int) -> pd.Series:
    """Quy nhãn nhóm về tọa độ trục thứ `i` bằng tâm nhóm `tam`."""
    return nhan.map(lambda g: tam[g][i] if isinstance(g, str) and g in tam else np.nan)


def cham(bang: pd.DataFrame, tams: dict, chi_model: bool) -> pd.DataFrame:
    """Mỗi cấu hình đoán tọa độ người chấm tốt tới đâu (kèm CI bootstrap)."""
    rng = np.random.default_rng(SEED)
    rows = []
    for ten, (_, _, nhan_doc) in CAU_HINH.items():
        for i, (truc, cot_gold) in enumerate(TRUC.items()):
            suy = toa_do(bang[ten], tams[ten], i)
            phu = suy.notna() & bang[cot_gold].notna()
            if chi_model:
                phu &= bang[f"src_{ten}"].eq("model")
            n = int(phu.sum())
            if n < 10:
                continue
            a = suy[phu].to_numpy(dtype=float)
            g = bang.loc[phu, cot_gold].to_numpy(dtype=float)
            boot = np.empty(N_BOOT)
            for t in range(N_BOOT):
                idx = rng.integers(0, n, n)
                boot[t] = (_rho(a[idx], g[idx])
                           if a[idx].std() > 0 and g[idx].std() > 0 else np.nan)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append({"cấu_hình": nhan_doc, "trục": truc, "n": n,
                         "spearman": _rho(a, g), "ci_thấp": float(lo),
                         "ci_cao": float(hi),
                         "mae": float(np.abs(a - g).mean()),
                         "lệch_tb": float((a - g).mean())})
    return pd.DataFrame(rows)


def so_cap(bang: pd.DataFrame, tams: dict, A: str, B: str,
           chi_model: bool) -> list[dict]:
    """Bootstrap thẳng HIỆU SỐ rho giữa hai cấu hình trên bài chung.

    Lấy lại cùng một chỉ số cho cả hai cấu hình trong mỗi vòng: sai số của hai bên
    tương quan mạnh (cùng bài, cùng đáp án) nên phải so theo cặp.
    """
    rng = np.random.default_rng(SEED)
    out = []
    for i, (truc, cot_gold) in enumerate(TRUC.items()):
        a = toa_do(bang[A], tams[A], i)
        b = toa_do(bang[B], tams[B], i)
        phu = a.notna() & b.notna() & bang[cot_gold].notna()
        if chi_model:
            phu &= bang[f"src_{A}"].eq("model") & bang[f"src_{B}"].eq("model")
        n = int(phu.sum())
        if n < 10:
            continue
        av, bv = a[phu].to_numpy(float), b[phu].to_numpy(float)
        gv = bang.loc[phu, cot_gold].to_numpy(float)
        hieu = np.empty(N_BOOT)
        for t in range(N_BOOT):
            idx = rng.integers(0, n, n)
            g2 = gv[idx]
            if g2.std() == 0 or av[idx].std() == 0 or bv[idx].std() == 0:
                hieu[t] = np.nan
                continue
            hieu[t] = _rho(av[idx], g2) - _rho(bv[idx], g2)
        lo, hi = np.nanpercentile(hieu, [2.5, 97.5])
        out.append({"A": CAU_HINH[A][2], "B": CAU_HINH[B][2], "trục": truc,
                    "n_chung": n, "hiệu_rho": _rho(av, gv) - _rho(bv, gv),
                    "ci_thấp": float(lo), "ci_cao": float(hi),
                    "loại_được_0": bool(lo * hi > 0)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, default=ANNOTATION_DIR / "mood_gold_v2.csv")
    ap.add_argument("--ra", type=Path,
                    default=PROCESSED_DIR / "cham_cau_hinh_gold.csv")
    a = ap.parse_args()

    gold = doc_gold(a.gold)
    bang = noi_bang(gold)
    print(f"Gold: {len(gold)} bài. Phủ nhãn: " + ", ".join(
        f"{t}={int(bang[t].notna().sum())}" for t in CAU_HINH))
    khac = int((bang.chinh_thuc != bang.ast).sum())
    print(f"Chính thức khác AST ở {khac} bài; trong đó source=model: "
          f"{int(((bang.chinh_thuc != bang.ast) & bang.src_ast.eq('model')).sum())}")

    rieng = {t: doc_tam_nhom(PROCESSED_DIR / CAU_HINH[t][1]) for t in CAU_HINH}
    chung = {t: doc_tam_nhom(PROCESSED_DIR / "mood_centroids.json") for t in CAU_HINH}

    gom = []
    for nhan_tam, tams in (("tâm riêng", rieng), ("tâm chung", chung)):
        for nhan_tap, chi_model in (("120 bài model", True), ("180 bài", False)):
            print(f"\n=== Chấm từng cấu hình — {nhan_tam}, {nhan_tap} ===")
            d = cham(bang, tams, chi_model)
            print(d.round(4).to_string(index=False))

            print(f"--- Bootstrap hiệu số ρ — {nhan_tam}, {nhan_tap} ---")
            rows = []
            for A, B in (("ast", "chinh_thuc"), ("conghe", "chinh_thuc"),
                         ("ast", "conghe")):
                rows += so_cap(bang, tams, A, B, chi_model)
            dd = pd.DataFrame(rows)
            print(dd.round(4).to_string(index=False))
            dd.insert(0, "tập", nhan_tap)
            dd.insert(0, "tâm", nhan_tam)
            gom.append(dd)

    ra = pd.concat(gom, ignore_index=True)
    ra.to_csv(a.ra, index=False, encoding="utf-8")
    print(f"\nĐã ghi {a.ra}")


if __name__ == "__main__":
    main()
