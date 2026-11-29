"""Chấm bộ nhãn do người gán: mức đồng thuận, nhãn chốt, và so với các cách gán nhãn máy.

Hỗ trợ hai cách tổ chức:
  a) 3 người gán độc lập  -> nhãn chốt = đa số phiếu (≥2/3).
  b) 2 người gán + 1 người phán quyết -> hai người trùng thì chốt luôn; bất đồng
     thì lấy phán quyết trong `annotation/phan_quyet.csv`.

Ở cách (b), mọi chỗ bất đồng đều là hoà phiếu nên KHÔNG có đa số. Nếu bỏ qua phán
quyết thì tập gold chỉ còn những bài hai người vốn đã đồng ý — tức tập dễ nhất — và
mọi tỷ lệ khớp với máy sẽ bị thổi lên. Vì vậy bảng kết quả tách riêng hai nguồn chốt.

Kappa luôn tính trên nhãn GỐC của những người gán, TRƯỚC khi phán quyết. Sau phán
quyết thì nhãn chốt không còn độc lập với người gán nữa, kappa sẽ vô nghĩa.
Với đúng 2 người, Fleiss' kappa suy biến thành Scott's pi (biên gộp), hơi khác
Cohen's kappa (biên riêng từng người) — chương trình gọi tên đúng theo số người.

Xem `docs/huong_dan_gan_nhan_mood.md`.

Sinh ra:
  annotation/phan_quyet.csv           -> danh sách bài tranh chấp (với --xuat-tranh-chap)
  annotation/mood_gold.csv            -> nhãn chốt + nguồn chốt + cờ tranh chấp
  annotation/agreement_report.csv     -> bảng số để dán vào báo cáo

Chạy:
    python -m src.mood.score_agreement --xuat-tranh-chap   # sau khi 2 người gán xong
    python -m src.mood.score_agreement                      # sau khi đã phán quyết
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .config import GROUPS, PROCESSED_DIR

MOOD_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_DIR = MOOD_ROOT / "annotation"
LABELS = GROUPS + ["khong_ro"]
KEY_CSV = ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv"
BLIND_CSV = ANNOTATION_DIR / "mood_gold_blind.csv"
# Đặt NGOÀI mẫu nhan_*.csv: nếu trùng mẫu đó, người phán quyết sẽ bị đếm thành
# người gán thứ ba và kappa bị tính sai.
PHAN_QUYET_CSV = ANNOTATION_DIR / "phan_quyet.csv"


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa. `counts[i, j]` = số người gán bài i vào nhóm j.

    Cần mọi bài có cùng số người gán (bài thiếu nhãn phải loại trước khi gọi).
    """
    n_items, _ = counts.shape
    n_raters = int(counts[0].sum())
    if n_raters < 2:
        raise ValueError("cần ít nhất 2 người gán")
    if not (counts.sum(axis=1) == n_raters).all():
        raise ValueError("số người gán không đều giữa các bài")
    p_item = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = p_item.mean()
    p_cat = counts.sum(axis=0) / (n_items * n_raters)
    p_exp = (p_cat ** 2).sum()
    return float((p_bar - p_exp) / (1 - p_exp)) if p_exp < 1 else float("nan")


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa cho hai người gán, trên các bài cả hai đều có nhãn."""
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    if not len(a):
        return float("nan")
    cats = sorted(set(a) | set(b))
    obs = float((a.to_numpy() == b.to_numpy()).mean())
    exp = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((obs - exp) / (1 - exp)) if exp < 1 else float("nan")


def read_annotations(who: list[str] | None) -> pd.DataFrame:
    """Đọc các file nhan_*.csv thành bảng rộng: item_id × người gán."""
    files = sorted(ANNOTATION_DIR.glob("nhan_*.csv"))
    if who:
        files = [f for f in files if f.stem.replace("nhan_", "") in who]
    if len(files) < 2:
        raise FileNotFoundError(
            f"Chỉ thấy {len(files)} file nhan_*.csv trong {ANNOTATION_DIR}. "
            "Cần ít nhất 2 người gán để đo đồng thuận.")
    wide = None
    for f in files:
        name = f.stem.replace("nhan_", "")
        d = pd.read_csv(f, dtype=str)
        if "item_id" not in d or "mood_chinh" not in d:
            raise ValueError(f"{f.name} thiếu cột item_id hoặc mood_chinh")
        d["mood_chinh"] = d.mood_chinh.fillna("").str.strip().str.lower()
        bad = set(d.mood_chinh.unique()) - set(LABELS) - {""}
        if bad:
            raise ValueError(
                f"{f.name} có mã nhóm sai: {sorted(bad)}. Hợp lệ: {LABELS}")
        col = d[["item_id", "mood_chinh"]].rename(columns={"mood_chinh": name})
        col[name] = col[name].replace("", np.nan)
        wide = col if wide is None else wide.merge(col, on="item_id", how="outer")
        print(f"  {f.name}: {col[name].notna().sum()}/{len(col)} bài đã gán")
    wide = wide.set_index("item_id").sort_index()
    # Ở cách 2 người gán + 1 người phán quyết, file của người phán quyết rỗng hoàn
    # toàn. Giữ lại thì `dropna()` phía sau xoá sạch mọi bài, nên bỏ ra kèm thông báo.
    empty = [c for c in wide.columns if wide[c].notna().sum() == 0]
    if empty:
        print(f"  [bỏ] chưa gán bài nào: {', '.join(empty)}")
        wide = wide.drop(columns=empty)
    if wide.shape[1] < 2:
        raise FileNotFoundError(
            f"Chỉ còn {wide.shape[1]} người có nhãn. Cần ít nhất 2 người để đo đồng thuận.")
    return wide


def majority_vote(row: pd.Series) -> tuple[str, int, bool]:
    """Nhãn chốt = nhóm được từ 2 phiếu trở lên. Không ai quá bán -> tranh chấp."""
    votes = row.dropna()
    if votes.empty:
        return ("", 0, False)
    tally = votes.value_counts()
    top, n_top = tally.index[0], int(tally.iloc[0])
    tied = (tally == n_top).sum() > 1
    if n_top >= 2 and not tied:
        return (str(top), n_top, False)
    return ("", n_top, True)


def export_conflicts(gold: pd.DataFrame, raters: list[str], out: Path) -> int:
    """Xuất danh sách bài tranh chấp cho người phán quyết.

    KHÔNG kèm nhãn máy: người phán quyết cũng phải quyết định mù, nếu không thì gold
    bị kéo về phía mô hình và mọi tỷ lệ khớp sau đó mất ý nghĩa. Lấy tên bài và link
    nghe từ file mù, không mở `KEY_KHONG_MO_TRUOC_KHI_GAN.csv`.
    """
    blind = pd.read_csv(BLIND_CSV, dtype=str)
    ctx = ["item_id", "link_nghe_30s", "link_spotify", "ten_bai", "nghe_si"]
    con = gold[gold["tranh_chap"]].reset_index()[["item_id"] + raters]
    out_df = con.merge(blind[ctx], on="item_id", how="left")
    out_df["mood_chinh"] = ""        # người phán quyết điền vào cột này
    out_df["ghi_chu"] = ""
    out_df[ctx + raters + ["mood_chinh", "ghi_chu"]].to_csv(out, index=False)
    return len(out_df)


def apply_adjudication(gold: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, int]:
    """Điền nhãn chốt cho các bài tranh chấp bằng phán quyết của người thứ ba."""
    gold["nguon_chot"] = np.where(gold["mood_chot"].ne(""), "dong_thuan", "")
    if not path.exists():
        return gold, 0
    pq = pd.read_csv(path, dtype=str)
    for c in ("item_id", "mood_chinh"):
        if c not in pq:
            raise ValueError(f"{path.name} thiếu cột {c}")
    pq["mood_chinh"] = pq.mood_chinh.fillna("").str.strip().str.lower()
    bad = set(pq.mood_chinh.unique()) - set(LABELS) - {""}
    if bad:
        raise ValueError(f"{path.name} có mã nhóm sai: {sorted(bad)}. Hợp lệ: {LABELS}")
    verdict = dict(zip(pq.item_id, pq.mood_chinh))
    n = 0
    for iid in gold.index[gold.mood_chot.eq("")]:
        lab = verdict.get(iid, "")
        if lab:
            gold.loc[iid, "mood_chot"] = lab
            gold.loc[iid, "nguon_chot"] = "phan_quyet"
            n += 1
    return gold, n


def compare(gold: pd.DataFrame, col: str, label: str) -> dict:
    """Tỷ lệ khớp giữa nhãn chốt và một cách gán nhãn máy."""
    ok = gold[gold.mood_chot.ne("") & gold[col].notna() & gold[col].ne("")]
    if not len(ok):
        return {"cach_gan_nhan": label, "n": 0, "khop_pct": np.nan}
    out = {"cach_gan_nhan": label, "n": len(ok),
           "khop_pct": 100 * float((ok.mood_chot == ok[col]).mean())}
    for status, g in ok.groupby("label_status"):
        out[f"khop_{status}"] = 100 * float((g.mood_chot == g[col]).mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chấm bộ nhãn người gán: Fleiss' kappa, nhãn chốt, so với nhãn máy.")
    parser.add_argument("--labellers", default="",
                        help="chỉ dùng các người này (phân tách bằng dấu phẩy); rỗng = tất cả")
    parser.add_argument("--xuat-tranh-chap", action="store_true",
                        help="xuất danh sách bài tranh chấp cho người phán quyết rồi dừng")
    parser.add_argument("--phan-quyet", type=Path, default=PHAN_QUYET_CSV,
                        help="file phán quyết của người thứ ba")
    args = parser.parse_args()
    who = [s.strip() for s in args.labellers.split(",") if s.strip()]

    print("Đọc file gán nhãn:")
    wide = read_annotations(who)
    raters = list(wide.columns)

    # --- đồng thuận ---------------------------------------------------------
    full = wide.dropna()
    print(f"\n{len(full)}/{len(wide)} bài có đủ nhãn của cả {len(raters)} người "
          "(chỉ các bài này vào Fleiss' kappa)")
    if len(full) < 10:
        raise SystemExit("Quá ít bài có đủ nhãn — chưa chấm được.")
    counts = np.zeros((len(full), len(LABELS)), dtype=int)
    for j, lab in enumerate(LABELS):
        counts[:, j] = (full == lab).sum(axis=1).to_numpy()
    kappa = fleiss_kappa(counts)
    exact = float((full.nunique(axis=1) == 1).mean())
    # Với đúng 2 người, công thức Fleiss suy biến thành Scott's pi, không phải Fleiss.
    kappa_ten = "scott_pi" if len(raters) == 2 else "fleiss_kappa"
    nhan_kappa = ("Scott's pi (= Fleiss cho 2 người)" if len(raters) == 2
                  else "Fleiss' kappa")
    print(f"\n-- Mức đồng thuận (trên nhãn gốc, TRƯỚC phán quyết) --")
    print(f"  {nhan_kappa + ':':<34}{kappa:.4f}")
    print(f"  Cả {len(raters)} người trùng nhau: {100 * exact:.1f}% số bài")
    print("  Cohen's kappa từng cặp:")
    pairs = []
    for a, b in itertools.combinations(raters, 2):
        k = cohen_kappa(wide[a], wide[b])
        pairs.append({"cap": f"{a}–{b}", "cohen_kappa": k})
        print(f"    {a:<6} – {b:<6} {k:.4f}")

    # --- nhãn chốt ----------------------------------------------------------
    voted = wide.apply(majority_vote, axis=1, result_type="expand")
    voted.columns = ["mood_chot", "so_phieu", "tranh_chap"]
    gold = wide.join(voted)
    n_tranh_chap = int(gold.tranh_chap.sum())

    if args.xuat_tranh_chap:
        n = export_conflicts(gold, raters, args.phan_quyet)
        print(f"\n-- Xuất tranh chấp --")
        print(f"  {n} bài bất đồng -> {args.phan_quyet.relative_to(MOOD_ROOT)}")
        print(f"  Người phán quyết điền cột `mood_chinh` (một trong {LABELS}),")
        print(f"  nghe bằng `link_nghe_30s`, KHÔNG xem nhãn máy. Xong thì chạy lại")
        print(f"  `python -m src.mood.score_agreement` không kèm cờ này.")
        return

    gold, n_pq = apply_adjudication(gold, args.phan_quyet)
    n_chot = int(gold.mood_chot.ne("").sum())
    n_dong_thuan = int(gold.nguon_chot.eq("dong_thuan").sum())
    print(f"\n-- Nhãn chốt --")
    print(f"  Chốt được:            {n_chot}/{len(gold)}")
    print(f"    do đồng thuận:      {n_dong_thuan}")
    print(f"    do phán quyết:      {n_pq}")
    print(f"  Bất đồng:             {n_tranh_chap}")
    if n_pq < n_tranh_chap:
        print(f"  [!] còn {n_tranh_chap - n_pq} bài bất đồng CHƯA có phán quyết — "
              f"chưa vào gold. Chạy với --xuat-tranh-chap để lấy danh sách.")
    print("  Phân bố nhãn chốt:")
    for lab, n in gold[gold.mood_chot.ne("")].mood_chot.value_counts().items():
        print(f"    {lab:<12} {n}")

    # --- so với nhãn máy ----------------------------------------------------
    if not KEY_CSV.exists():
        raise SystemExit(f"\nKhông thấy {KEY_CSV.name} — không so được với nhãn máy.")
    key = pd.read_csv(KEY_CSV, dtype={"item_id": str, "track_id": str})
    gold = gold.reset_index().merge(key, on="item_id", how="left")

    # `mood_pred` là bản sao của `mood_label` ở bài có mood_source == "tag" (26.752 bài),
    # nên so cả cột sẽ nhân đôi dòng T2. Chỉ tính T4 ở chỗ mô hình thật sự đoán.
    if "mood_source" in gold:
        gold["mood_pred_model"] = gold["mood_pred"].where(gold["mood_source"].eq("model"))
    else:
        gold["mood_pred_model"] = gold["mood_pred"]
        print("  [!] thiếu cột mood_source — dòng T4 có thể lẫn nhãn tag")
    rows = [compare(gold, "mood_label", "nhãn tag T2"),
            compare(gold, "mood_pred_model", "T4 mô hình thật đoán")]
    for path, label in [
        # Hai file "gold" chạy trên đúng 180 bài này -> n đầy đủ. Ba file dưới là các
        # lần chạy L1 cũ trên bài khác, chỉ trùng vài bài nên n rất nhỏ.
        ("llm_labels_openai_compat_gpt-oss-120b_llm_ten_gold.csv",
         "LLM trên đúng 180 bài (tên + nghệ sĩ)"),
        ("llm_labels_openai_compat_gpt-oss-120b_llm_ten_tag_gold.csv",
         "LLM trên đúng 180 bài (tên + nghệ sĩ + tag)"),
        ("llm_labels_openai_compat_gpt-oss-120b_llm_ten_calib.csv", "LLM (tên + nghệ sĩ)"),
        ("llm_labels_openai_compat_gpt-oss-120b_llm_ten_tag_calib.csv", "LLM (tên + nghệ sĩ + tag)"),
        ("llm_labels_openai_compat_gpt-oss-120b_llm_ten_expand.csv", "LLM (mở rộng, tên + nghệ sĩ)"),
    ]:
        p = PROCESSED_DIR / path
        if not p.exists():
            continue
        llm = pd.read_csv(p, dtype=str)[["track_id", "llm_nhom"]]
        merged = gold.merge(llm, on="track_id", how="left")
        rows.append(compare(merged, "llm_nhom", label))

    report = pd.DataFrame(rows)
    print(f"\n-- Khớp với nhãn chốt của người (%) --")
    print(report.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\n  Ngẫu nhiên = 20% (5 nhóm). Mẫu cân bằng theo thiết kế, "
          "không phải phân bố thật của catalogue.")

    # Bài phải phán quyết là bài KHÓ theo định nghĩa: hai người gán còn không đồng ý.
    # Tách ra để thấy máy kém đi bao nhiêu ở đó, thay vì gộp thành một con số duy nhất.
    if gold["nguon_chot"].eq("phan_quyet").any():
        print("\n-- T4 khớp nhãn chốt, tách theo nguồn chốt --")
        for src, g in gold[gold.mood_chot.ne("")].groupby("nguon_chot"):
            ok = g[g.mood_pred_model.notna() & g.mood_pred_model.ne("")]
            if len(ok):
                pct = 100 * float((ok.mood_chot == ok.mood_pred_model).mean())
                print(f"  {src:<12} n={len(ok):3d} | khớp {pct:.1f}%")
        print("  Chênh giữa hai dòng = phần dễ bị thổi lên nếu bỏ bài bất đồng ra ngoài.")

    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["item_id"] + raters + ["mood_chot", "nguon_chot", "so_phieu", "tranh_chap",
                                   "label_status", "mood_label", "mood_pred",
                                   "mood_source", "track_id", "name", "artist"]
    gold[[c for c in cols if c in gold.columns]].to_csv(
        ANNOTATION_DIR / "mood_gold.csv", index=False)
    meta = pd.DataFrame([{"chi_so": kappa_ten, "gia_tri": kappa},
                         {"chi_so": "so_nguoi_gan", "gia_tri": len(raters)},
                         {"chi_so": "trung_hoan_toan_pct", "gia_tri": 100 * exact},
                         {"chi_so": "n_bai_du_nhan", "gia_tri": len(full)},
                         {"chi_so": "n_chot_duoc", "gia_tri": n_chot},
                         {"chi_so": "n_chot_dong_thuan", "gia_tri": n_dong_thuan},
                         {"chi_so": "n_chot_phan_quyet", "gia_tri": n_pq},
                         {"chi_so": "n_tranh_chap", "gia_tri": n_tranh_chap}]
                        + [{"chi_so": f"cohen_{p['cap']}", "gia_tri": p["cohen_kappa"]}
                           for p in pairs])
    pd.concat([meta, pd.DataFrame([{}]), report], ignore_index=True).to_csv(
        ANNOTATION_DIR / "agreement_report.csv", index=False)
    print(f"\nĐã ghi: annotation/mood_gold.csv · annotation/agreement_report.csv")


if __name__ == "__main__":
    main()
