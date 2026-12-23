"""Chấm vòng 3 — trục valence chấm lại — và dựng lại gold valence.

Vòng 2 trục valence hỏng vì Thy dồn 150/192 bài về mức 3 (κw 0,348, mục 41.5).
Vòng 3 phát lại đúng 192 bài đó cho Thy với mã `V###`, thứ tự mới (seed 43),
thang mốc nghe được và KHÔNG hiện lời (`xuat_phieu_valence_v3.py`). Hân không
chấm lại, nên gold valence mới = Thy vòng 3 + Hân vòng 2.

Script này trả lời bốn câu, theo thứ tự:

1. **Phiếu mới có hết dồn mức 3 không?** So phân bố điểm v3 với v2 trên cùng
   192 bài, kèm entropy và tỷ lệ mức 3.
2. **Thang mốc có kéo Thy về đúng chuẩn chung không?** 12 bài neo có điểm chốt
   từ buổi hiệu chuẩn -> đo sai số và độ chệch của v3 so với v2 trên cùng 12 bài.
   Thêm hồi quy trôi theo vị trí dòng.
3. **Hai người có đồng thuận hơn không?** κw, tỷ lệ trong ±1, MAE và Spearman
   giữa Thy_v3 và Hân_v2 trên 180 bài chính, đặt cạnh Thy_v2 và Hân_v2.
4. **Gold valence mới ra sao?** Áp đúng luật chốt của `xuat_phan_quyet_v2.xep_loai`
   (khớp -> giữ; lệch 1 -> trung bình; lệch >= 2 -> phải phán quyết), rồi so
   với gold valence cũ.

Script này **không tự ghi đè** `mood_gold_v2.csv`. Nó xuất bảng mới ra
`data/processed/` để đọc trước; chốt vào gold là việc của bước sau, khi các ô
lệch >= 2 bậc đã có phán quyết.

Chạy:
    python -m src.mood.gop_valence_v3
    python -m src.mood.gop_valence_v3 --phieu annotation/v2/valence_v3_thy.csv
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .build_label_set import ANNOTATION_DIR
from .build_label_set_v2 import NEO_KEY, V2_DIR
from .config import PROCESSED_DIR
from .score_neo_v2 import (chuan_hoa_z, cohen_kappa_quadratic, doc_phieu, icc,
                           krippendorff_alpha_interval)
from .xuat_phan_quyet_v2 import xep_loai

TRUC = "valence"
THANG = (1, 5)
PHIEU_V3 = V2_DIR / "valence_v3_thy.csv"
KEY_V3 = V2_DIR / "VALENCE_V3_KEY_KHONG_MO_THY.csv"
GOLD_CU = ANNOTATION_DIR / "mood_gold_v2.csv"
RA_O = PROCESSED_DIR / "valence_v3_tung_o.csv"
RA_TONG = PROCESSED_DIR / "valence_v3_tong_ket.csv"
RA_GOLD = PROCESSED_DIR / "mood_gold_v3_tam.csv"
KEY_PQ_V3 = V2_DIR / "PHAN_QUYET_V3_KEY_KHONG_MO.csv"

# Người phán quyết phải đạt ngần này tỷ lệ "trong ±1" trên bài chứng thì
# điểm của họ mới dùng được (hướng dẫn mục 5 lớp 2, giống vòng 2).
NGUONG_TIN_CAY = 0.80


def doc_phieu_v3(duong_dan: Path = PHIEU_V3) -> pd.DataFrame:
    """Phiếu vòng 3, giữ nguyên thứ tự dòng để đo trôi được.

    `nghe_duoc = 0` nghĩa là không nghe được bài -> coi như chưa chấm, giống
    luật của `xuat_phan_quyet_v2.doc_o`.
    """
    d = pd.read_csv(duong_dan, dtype=str)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    for cot in ("item_id", TRUC):
        if cot not in d.columns:
            raise ValueError(f"Phiếu vòng 3 thiếu cột {cot}")
    v = pd.to_numeric(d[TRUC], errors="coerce")
    xau = v.notna() & ~v.isin(range(THANG[0], THANG[1] + 1))
    if xau.any():
        ma = ", ".join(d.item_id[xau].head(5))
        raise ValueError(f"Phiếu vòng 3: {int(xau.sum())} ô ngoài thang 1–5 ({ma})")
    khong_nghe = (d.get("nghe_duoc", pd.Series("", index=d.index))
                  .fillna("").str.strip() == "0")
    d[TRUC] = v.where(~khong_nghe)
    d["vi_tri"] = np.arange(1, len(d) + 1)
    return d.set_index("item_id")[[TRUC, "vi_tri"]]


def go_mu(phieu: pd.DataFrame, duong_dan_key: Path = KEY_V3) -> pd.DataFrame:
    """Đổi mã `V###` về `B###` của vòng 2 để so được với phiếu Hân."""
    key = pd.read_csv(duong_dan_key, dtype=str)
    key.columns = [c.lstrip("\ufeff") for c in key.columns]
    ve = dict(zip(key.ma_v3, key.ma_v2))
    thieu = sorted(set(phieu.index) - set(ve))
    if thieu:
        raise ValueError(f"{len(thieu)} mã vòng 3 không có trong key: {thieu[:5]}")
    ra = phieu.copy()
    ra.index = [ve[m] for m in phieu.index]
    ra.index.name = "item_id"
    return ra


def phan_bo(diem: pd.Series) -> dict[str, float]:
    """Phân bố điểm 1–5 kèm hai số đo độ dàn trải.

    `ty_le_muc_3` là con số hỏng của vòng 2 (78%). `entropy` tính theo cơ số 2
    trên 5 mức, tối đa log2(5) = 2,322 khi năm mức đều nhau.
    """
    d = diem.dropna()
    dem = d.value_counts().reindex(range(THANG[0], THANG[1] + 1), fill_value=0)
    p = dem.to_numpy(dtype=float) / max(len(d), 1)
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    ra = {f"muc_{k}": int(v) for k, v in dem.items()}
    ra |= {
        "n": int(len(d)),
        "ty_le_muc_3": round(float(dem.get(3, 0)) / max(len(d), 1), 4),
        "sd": round(float(d.std(ddof=1)), 4) if len(d) > 1 else float("nan"),
        "entropy": round(ent, 4),
    }
    return ra


def cham_neo(diem: pd.Series, key: pd.DataFrame) -> dict[str, float]:
    """So điểm trên 12 bài neo với điểm chốt của buổi hiệu chuẩn.

    Neo là thước duy nhất đo được "chấm có đúng chuẩn chung không" mà không cần
    người thứ hai, vì điểm chốt đã có trước và nằm ngoài 180 bài đánh giá.
    """
    neo = key[key.loai == "neo"].set_index("item_id")
    chot = pd.to_numeric(neo[f"{TRUC}_chot"], errors="coerce")
    cham = diem.reindex(neo.index)
    ok = chot.notna() & cham.notna()
    if ok.sum() < 2:
        return {"n_neo": int(ok.sum())}
    a, b = cham[ok].to_numpy(float), chot[ok].to_numpy(float)
    hieu = a - b
    return {
        "n_neo": int(ok.sum()),
        "trong_1": round(float((np.abs(hieu) <= 1).mean()), 4),
        "khop": round(float((hieu == 0).mean()), 4),
        "mae": round(float(np.abs(hieu).mean()), 4),
        "lech_tb": round(float(hieu.mean()), 4),
        "kw": round(cohen_kappa_quadratic(a, b), 4),
    }


def do_troi(diem: pd.Series, vi_tri: pd.Series, key: pd.DataFrame) -> dict[str, float]:
    """Hồi quy (điểm − chốt) theo vị trí dòng trên 12 bài neo.

    Dốc dương = càng về cuối phiếu càng chấm cao. 12 điểm thì lực yếu, đọc độ
    lớn của dốc chứ đừng chỉ nhìn p.
    """
    neo = key[key.loai == "neo"].set_index("item_id")
    chot = pd.to_numeric(neo[f"{TRUC}_chot"], errors="coerce")
    cham = diem.reindex(neo.index)
    vt = vi_tri.reindex(neo.index)
    ok = chot.notna() & cham.notna() & vt.notna()
    x = vt[ok].to_numpy(float)
    y = (cham[ok] - chot[ok]).to_numpy(float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n_neo": int(ok.sum()), "doc_moi_100_bai": float("nan"), "p": float("nan")}
    lr = stats.linregress(x, y)
    return {
        "n_neo": int(ok.sum()),
        "doc_moi_100_bai": round(float(lr.slope * 100), 4),
        "p": round(float(lr.pvalue), 4),
        "r2": round(float(lr.rvalue**2), 4),
    }


def dong_thuan(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Đồng thuận hai người trên các bài cả hai cùng chấm."""
    ok = a.notna() & b.notna()
    x, y = a[ok].to_numpy(float), b[ok].to_numpy(float)
    if len(x) < 3:
        return {"n": int(len(x))}
    hieu = x - y
    ra = {
        "n": int(len(x)),
        "trong_1": round(float((np.abs(hieu) <= 1).mean()), 4),
        "khop": round(float((hieu == 0).mean()), 4),
        "mae": round(float(np.abs(hieu).mean()), 4),
        "lech_tb": round(float(hieu.mean()), 4),
        "kw": round(cohen_kappa_quadratic(x, y), 4),
    }
    # Spearman vô nghĩa khi một bên gần như hằng số; báo NaN thay vì số rác.
    if np.ptp(x) > 0 and np.ptp(y) > 0:
        r = stats.spearmanr(x, y)
        ra |= {"spearman": round(float(r.statistic), 4), "p_spearman": round(float(r.pvalue), 6)}
    else:
        ra |= {"spearman": float("nan"), "p_spearman": float("nan")}
    return ra


def do_tin_cay(a: pd.Series, b: pd.Series, ma: list[str]) -> dict[str, float]:
    """α, ICC và κw trên cùng một tập bài — ma trận (bài × người).

    Đọc kèm `alpha` với `alpha_sau_chuan_z`: chênh lệch giữa hai số CHÍNH LÀ
    phần bất đồng do hai người dùng thang khác nhau (một người chấm co về giữa).
    Hai số sát nhau nghĩa là thang đã khớp, phần còn lại là bất đồng thật
    trên từng bài — thứ mà thang mốc không chữa được.
    """
    m = np.column_stack([a.reindex(ma).to_numpy(float), b.reindex(ma).to_numpy(float)])
    m = m[(~np.isnan(m)).all(axis=1)]
    if len(m) < 3:
        return {"n": len(m)}
    ic = icc(m)
    return {
        "n": len(m),
        "kw": round(cohen_kappa_quadratic(m[:, 0], m[:, 1]), 4),
        "alpha": round(krippendorff_alpha_interval(m), 4),
        "alpha_sau_chuan_z": round(krippendorff_alpha_interval(chuan_hoa_z(m)), 4),
        "icc_2_1": round(ic["icc1"], 4),
        "icc_2_k": round(ic["icck"], 4),
    }


def chot_tung_o(thy: pd.Series, han: pd.Series, ma_chinh: list[str]) -> pd.DataFrame:
    """Áp luật chốt của vòng 2 lên cặp (Thy_v3, Hân_v2), mỗi dòng một bài."""
    hang = []
    for ma in ma_chinh:
        # Ép về `float` của Python TRƯỚC khi đưa vào `xep_loai`. `doc_phieu`
        # trả về `np.int64`, mà `statistics.mean([np.int64(3), np.int64(4)])`
        # ra `np.int64(3)` chứ không phải 3,5 — nó chuyển kết quả về lại kiểu
        # đầu vào. Lỗi này cắt cụt mọi ô "trong khoảng ±1" mà không báo gì.
        diem = {w: float(v) for w, v in (("thy", thy.get(ma)), ("han", han.get(ma)))
                if v is not None and not pd.isna(v)}
        loai, gold, cach = xep_loai(list(diem.values()))
        hang.append({
            "item_id": ma,
            "thy_v3": diem.get("thy", np.nan),
            "han_v2": diem.get("han", np.nan),
            "phan_loai": loai,
            "cach_chot": cach,
            # `np.int64` KHÔNG phải `int` của Python, nên không dùng isinstance
            # ở đây được: điểm đọc từ phiếu ra int64 và sẽ bị loại oan.
            "valence_gold_moi": np.nan if (gold is None or isinstance(gold, str)) else float(gold),
        })
    return pd.DataFrame(hang)


def doc_phan_quyet(duong_dan: Path, key: Path = KEY_PQ_V3) -> pd.DataFrame:
    """Phiếu phán quyết đã chấm, gỡ mù `Q###` -> `B###`, kèm loại từng bài."""
    d = doc_phieu_v3(duong_dan)
    k = pd.read_csv(key)
    k.columns = [c.lstrip("\ufeff") for c in k.columns]
    thieu = sorted(set(d.index) - set(k.ma_pq))
    if thieu:
        raise ValueError(f"{len(thieu)} mã phán quyết không có trong key: {thieu[:5]}")
    ra = k.merge(d.reset_index().rename(columns={"item_id": "ma_pq"}),
                 on="ma_pq", how="left")
    return ra.rename(columns={TRUC: "diem_pq"})


def cham_nguoi_phan_quyet(pq: pd.DataFrame) -> pd.DataFrame:
    """Hai thước cho người phán quyết, trên hai loại bài chứng khác nhau.

    * `neo`: so với `valence_chot` của buổi hiệu chuẩn — mốc TUYỆT ĐỐI, nhưng
      Như cũng dự buổi đó nên đây là "còn giữ đúng thang đã thống nhất không".
    * `chung_dong_thuan`: so với gold của chính vòng này, ở những bài hai người
      chấm khớp hoàn toàn — độc lập với Như.

    Dưới `NGUONG_TIN_CAY` thì điểm phán quyết không dùng để chốt gold được.
    """
    hang = []
    for loai, cot in (("neo", "valence_chot_hieu_chuan"),
                      ("chung_dong_thuan", "gold_tam")):
        d = pq[pq.loai.eq(loai)]
        ok = d.diem_pq.notna() & d[cot].notna()
        if ok.sum() < 2:
            hang.append({"loai": loai, "n": int(ok.sum())})
            continue
        hieu = (d.diem_pq[ok] - d[cot][ok]).to_numpy(float)
        hang.append({
            "loai": loai, "n": int(ok.sum()),
            "trong_1": round(float((np.abs(hieu) <= 1).mean()), 4),
            "khop": round(float((hieu == 0).mean()), 4),
            "mae": round(float(np.abs(hieu).mean()), 4),
            "lech_tb": round(float(hieu.mean()), 4),
            "dat_nguong": bool((np.abs(hieu) <= 1).mean() >= NGUONG_TIN_CAY),
        })
    return pd.DataFrame(hang)


def chot_bang_phan_quyet(o: pd.DataFrame, pq: pd.DataFrame) -> pd.DataFrame:
    """Chốt các ô tranh chấp bằng TRUNG VỊ ba điểm, đúng luật vòng 2.

    Trung vị chứ không trung bình: với ba số, trung vị là điểm của người ở giữa,
    nên nó không bị một điểm lệch xa kéo đi. Ô nào người phán quyết bỏ trống thì
    để nguyên `tranh_chap` chứ không ép số.
    """
    diem = dict(zip(pq.item_id, pq.diem_pq))
    ra = o.copy()
    for i, r in ra.iterrows():
        if r.phan_loai != "tranh_chap":
            continue
        d = diem.get(r.item_id)
        if d is None or pd.isna(d):
            continue
        ra.loc[i, "valence_gold_moi"] = float(
            statistics.median([float(r.thy_v3), float(r.han_v2), float(d)]))
        ra.loc[i, "phan_loai"] = "chot"
        ra.loc[i, "cach_chot"] = "phán quyết, gold = trung vị 3 người"
    return ra


def ghi_gold(kem: pd.DataFrame, gold_cu: Path, ra: Path) -> int:
    """Ghi bảng gold với cột valence thay mới. Trả về số bài có valence."""
    cu = pd.read_csv(gold_cu)
    m = cu.merge(kem[["item_id", "valence_gold_moi", "cach_chot"]],
                 on="item_id", how="left")
    m["valence_gold"] = m.valence_gold_moi
    m["v_gold"] = (m.valence_gold_moi - 1) / 4
    m["nguon_valence"] = m.cach_chot.map({
        "khớp hoàn toàn": "khop_v3",
        "trong khoảng ±1, gold = trung bình": "trong_khoang_v3",
        "phán quyết, gold = trung vị 3 người": "phan_quyet_v3",
    }).fillna("chua_chot_v3")
    m = m.drop(columns=["valence_gold_moi", "cach_chot"])
    ra.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(ra, index=False)
    return int(m.v_gold.notna().sum())


def doi_gold(o: pd.DataFrame, gold_cu: Path = GOLD_CU) -> pd.DataFrame:
    """Nối gold mới với gold cũ qua `item_id` để đo mức thay đổi."""
    cu = pd.read_csv(gold_cu)
    cot_ma = "item_id" if "item_id" in cu.columns else cu.columns[0]
    giu = [c for c in ("valence_gold", "v_gold", "nguon_valence") if c in cu.columns]
    return o.merge(cu[[cot_ma, *giu]].rename(columns={cot_ma: "item_id"}),
                   on="item_id", how="left")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phieu", type=Path, default=PHIEU_V3)
    ap.add_argument("--key", type=Path, default=KEY_V3)
    ap.add_argument("--neo-key", type=Path, default=NEO_KEY)
    ap.add_argument("--phan-quyet", type=Path, default=None,
                    help="phiếu phán quyết đã chấm (mã Q###)")
    ap.add_argument("--key-phan-quyet", type=Path, default=KEY_PQ_V3)
    ap.add_argument("--gold-cu", type=Path, default=GOLD_CU)
    a = ap.parse_args()

    v3 = go_mu(doc_phieu_v3(a.phieu), a.key)
    key = pd.read_csv(a.neo_key)
    v2 = doc_phieu(["thy", "han"], V2_DIR)
    thy_v2, han_v2 = v2["thy"][TRUC], v2["han"][TRUC]
    # Vị trí dòng vòng 2 của Thy, để so trôi cùng thước với vòng 3
    vt_v2 = pd.Series(np.arange(1, len(v2["thy"]) + 1), index=v2["thy"].index)

    ma_chinh = key.loc[key.loai == "chinh", "item_id"].tolist()

    print("=" * 78)
    print("1. PHÂN BỐ ĐIỂM — vòng 3 có hết dồn mức 3 không (cả 192 bài)")
    pb = pd.DataFrame([
        {"phieu": "thy_v2", **phan_bo(thy_v2)},
        {"phieu": "thy_v3", **phan_bo(v3[TRUC])},
        {"phieu": "han_v2", **phan_bo(han_v2)},
    ])
    print(pb.to_string(index=False))

    print("\n" + "=" * 78)
    print("2. BÀI NEO — 12 bài có điểm chốt sẵn từ buổi hiệu chuẩn")
    neo = pd.DataFrame([
        {"phieu": "thy_v2", **cham_neo(thy_v2, key)},
        {"phieu": "thy_v3", **cham_neo(v3[TRUC], key)},
        {"phieu": "han_v2", **cham_neo(han_v2, key)},
    ])
    print(neo.to_string(index=False))
    print("\n   Trôi theo vị trí dòng:")
    troi = pd.DataFrame([
        {"phieu": "thy_v2", **do_troi(thy_v2, vt_v2, key)},
        {"phieu": "thy_v3", **do_troi(v3[TRUC], v3["vi_tri"], key)},
    ])
    print(troi.to_string(index=False))

    print("\n" + "=" * 78)
    print(f"3. ĐỒNG THUẬN HAI NGƯỜI — {len(ma_chinh)} bài chính")
    dt = pd.DataFrame([
        {"cap": "thy_v2 × han_v2", **dong_thuan(thy_v2.reindex(ma_chinh), han_v2.reindex(ma_chinh))},
        {"cap": "thy_v3 × han_v2", **dong_thuan(v3[TRUC].reindex(ma_chinh), han_v2.reindex(ma_chinh))},
        {"cap": "thy_v2 × thy_v3", **dong_thuan(thy_v2.reindex(ma_chinh), v3[TRUC].reindex(ma_chinh))},
    ])
    print(dt.to_string(index=False))
    print("\n   Độ tin cậy đầy đủ (so với trục energy vốn đã đạt):")
    tc = pd.DataFrame([
        {"bo": "valence thy_v2 × han_v2", **do_tin_cay(thy_v2, han_v2, ma_chinh)},
        {"bo": "valence thy_v3 × han_v2", **do_tin_cay(v3[TRUC], han_v2, ma_chinh)},
        {"bo": "energy  thy_v2 × han_v2",
         **do_tin_cay(v2["thy"]["energy"], v2["han"]["energy"], ma_chinh)},
    ])
    print(tc.to_string(index=False))

    print("\n" + "=" * 78)
    print("4. GOLD VALENCE MỚI — áp luật chốt vòng 2 lên (thy_v3, han_v2)")
    o = chot_tung_o(v3[TRUC], han_v2, ma_chinh)
    print(o.phan_loai.value_counts().to_string())
    print("\n   Cách chốt:")
    print(o.cach_chot.value_counts().to_string())

    if a.phan_quyet:
        pq = doc_phan_quyet(a.phan_quyet, a.key_phan_quyet)
        print("\n" + "=" * 78)
        print("5. NGƯỜI PHÁN QUYẾT CÓ ĐÁNG TIN KHÔNG")
        cham = cham_nguoi_phan_quyet(pq)
        print(cham.to_string(index=False))
        if "dat_nguong" in cham and not cham.dat_nguong.fillna(False).all():
            print(f"\n   [CẢNH BÁO] Có loại bài chứng dưới ngưỡng "
                  f"{NGUONG_TIN_CAY:.0%} trong ±1. Điểm phán quyết vẫn được áp\n"
                  f"   bên dưới, nhưng phải ghi cờ này vào báo cáo.")
        chua = int(pq.loai.eq("tranh_chap").sum()
                   - (pq.loai.eq("tranh_chap") & pq.diem_pq.notna()).sum())
        if chua:
            print(f"\n   [CHÚ Ý] {chua} ô tranh chấp chưa chấm, để nguyên chưa chốt")
        o = chot_bang_phan_quyet(o, pq)
        print("\n   Sau phán quyết:")
        print(o.phan_loai.value_counts().to_string())

    kem = doi_gold(o)
    if "valence_gold" in kem.columns:
        ok = kem.valence_gold_moi.notna() & kem.valence_gold.notna()
        hieu = (kem.valence_gold_moi[ok] - kem.valence_gold[ok]).to_numpy(float)
        print(f"\n   So gold cũ trên {int(ok.sum())} bài chốt được cả hai vòng:")
        print(f"     MAE {np.abs(hieu).mean():.4f} | lệch trung bình {hieu.mean():+.4f} "
              f"| đổi điểm {int((hieu != 0).sum())} bài")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    n_gold = ghi_gold(o, a.gold_cu, RA_GOLD)
    print(f"\nGold valence: {n_gold}/{len(o)} bài đã chốt -> {RA_GOLD}")
    if n_gold < len(o):
        print("   Chưa đủ 180 bài nên KHÔNG ghi đè annotation/mood_gold_v2.csv.")
    kem.to_csv(RA_O, index=False)
    pd.concat([
        pb.assign(bang="phan_bo"), neo.assign(bang="neo"),
        troi.assign(bang="troi"), dt.assign(bang="dong_thuan"),
        tc.assign(bang="do_tin_cay"),
    ], ignore_index=True).to_csv(RA_TONG, index=False)
    print(f"\nĐã ghi {RA_O}")
    print(f"Đã ghi {RA_TONG}")


if __name__ == "__main__":
    main()
