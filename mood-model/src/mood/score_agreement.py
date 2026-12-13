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

Ở cách (b), người phán quyết **chọn giữa đúng hai nhãn hai người đã bỏ**, không chọn
tự do trong 6 mã. Chọn tự do thì có thể ra mã thứ ba, ba phiếu chia 1–1–1 và "nhãn
chốt" thành phiếu của một người duy nhất — xem RESULTS.md mục 36.6.

Và vì chính người phán quyết cũng có thể lệch, danh sách xuất ra **trộn lẫn bài
chứng**: các bài hai người vốn đã đồng thuận, không đánh dấu. Tỷ lệ người phán quyết
khớp đồng thuận trên bài chứng là thước đo độ tin của người đó — có số thay vì phải tin.

Sinh ra:
  annotation/phan_quyet.csv           -> bài tranh chấp + bài chứng (với --xuat-tranh-chap)
  annotation/PHAN_QUYET_KEY_KHONG_MO.csv -> bài nào là bài chứng (KHÔNG mở trước khi xong)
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

from .config import GROUPS, PROCESSED_DIR, SEED, load_config

MOOD_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_DIR = MOOD_ROOT / "annotation"
LABELS = GROUPS + ["khong_ro"]
KEY_CSV = ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv"
BLIND_CSV = ANNOTATION_DIR / "mood_gold_blind.csv"
# Đặt NGOÀI mẫu nhan_*.csv: nếu trùng mẫu đó, người phán quyết sẽ bị đếm thành
# người gán thứ ba và kappa bị tính sai.
PHAN_QUYET_CSV = ANNOTATION_DIR / "phan_quyet.csv"
# Ghi lại bài nào là bài chứng và đáp án đồng thuận của nó. Người phán quyết KHÔNG
# được mở trước khi phán quyết xong, nếu không bài chứng mất tác dụng đo.
PHAN_QUYET_KEY_CSV = ANNOTATION_DIR / "PHAN_QUYET_KEY_KHONG_MO.csv"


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


def nhan_gan_nhat(g: str, cfg: dict, k: int = 2) -> list[str]:
    """`k` nhóm có tâm tự đặt gần `g` nhất, dùng làm phương án nhiễu cho bài chứng.

    Nhiễu phải NGHE RA ĐƯỢC LÀ HỢP LÝ, nếu không người phán quyết nhận ra ngay đâu là
    bài chứng. Hai nhóm gần nhất theo khoảng cách (valence, energy) trùng đúng các ô
    nhầm lẫn lớn nhất mà hai người gán thật đã tạo ra (mục 36.2): `vui`↔`nang_dong`,
    `buon`↔`thu_gian`, `nang_dong`↔`cang_thang`.

    `khong_ro` không có toạ độ nên trả về cả 5 nhóm có tên.
    """
    mc = cfg["manual_centroids"]
    if g not in mc:
        return list(GROUPS)
    x, y = mc[g]
    d = sorted((((x - mc[h][0]) ** 2 + (y - mc[h][1]) ** 2) ** 0.5, h)
               for h in GROUPS if h != g)
    return [h for _, h in d[:k]]


def export_conflicts(gold: pd.DataFrame, raters: list[str], out: Path,
                     n_chung: int = 0, seed: int = SEED,
                     key_out: Path | None = None) -> dict:
    """Xuất bài cho người phán quyết: bài tranh chấp + bài chứng, trộn lẫn, ẩn danh.

    Ba điều khác bản đầu, mỗi điều chặn một đường làm sai lệch kết quả:

    1. **Hai phương án ẩn danh** `lua_chon_1` / `lua_chon_2` thay vì hai cột tên người.
       Người phán quyết chọn GIỮA HAI phương án đó, nên mọi bài chốt được đều có đa số
       2/3 thật. Bản cũ cho chọn tự do trong 6 mã, nên có thể ra mã thứ ba và "nhãn
       chốt" thành phiếu của một người. Thứ tự hai cột đảo ngẫu nhiên: biết cột nào của
       ai thì người phán quyết có thể nghiêng về một người một cách hệ thống.

    2. **Bài chứng** (`n_chung` bài) lấy từ các bài HAI NGƯỜI ĐÃ ĐỒNG THUẬN, trộn lẫn
       không đánh dấu. Chúng đo chính người phán quyết: nếu người đó cũng lệch thì
       "nhãn chốt" của 125 bài tranh chấp không đáng tin, và bài chứng cho biết điều đó
       bằng một con số thay vì phải tin.

    3. Bài chứng lấy **chia đều theo nhãn đồng thuận** để không dồn vào một nhóm.

    Giới hạn đã biết: bài chứng là bài DỄ theo định nghĩa (hai người vốn đã đồng ý),
    nên tỷ lệ khớp trên chúng là CHẶN TRÊN của độ tin trên 125 bài khó. Sai ở bài dễ
    là bằng chứng chắc; đúng ở bài dễ là điều kiện cần, không phải điều kiện đủ.

    KHÔNG kèm nhãn máy: người phán quyết cũng phải quyết định mù, nếu không thì gold
    bị kéo về phía mô hình và mọi tỷ lệ khớp sau đó mất ý nghĩa. Lấy tên bài và link
    nghe từ file mù, không mở `KEY_KHONG_MO_TRUOC_KHI_GAN.csv`.
    """
    blind = pd.read_csv(BLIND_CSV, dtype=str)
    ctx = ["item_id", "link_nghe_30s", "link_spotify", "ten_bai", "nghe_si"]
    rng = np.random.default_rng(seed)
    rows = []

    con = gold[gold["tranh_chap"]].reset_index()
    for _, r in con.iterrows():
        opts = [r[c] for c in raters if isinstance(r[c], str) and r[c]]
        rows.append({"item_id": r["item_id"], "loai": "tranh_chap",
                     "dap_an_chung": "", "opts": sorted(set(opts))})

    n_chung_thuc = 0
    if n_chung:
        ok = gold[~gold["tranh_chap"] & gold["mood_chot"].ne("")].reset_index()
        # Lấy lần lượt một bài mỗi nhãn, vòng quanh cho tới đủ: dồn hết vào một nhóm
        # thì bài chứng chỉ đo được người phán quyết trên đúng nhóm đó. Vòng quanh cho
        # phủ đều hơn là chia theo tỷ lệ, vì nhóm ít bài vẫn được đại diện.
        theo_nhan = {lab: list(g.index) for lab, g
                     in ok.sample(frac=1.0, random_state=seed).groupby("mood_chot")}
        chon: list[int] = []
        while len(chon) < n_chung and any(theo_nhan.values()):
            for lab in sorted(theo_nhan):
                if theo_nhan[lab] and len(chon) < n_chung:
                    chon.append(theo_nhan[lab].pop())
        pick = ok.loc[chon]
        cfg = load_config()
        for _, r in pick.iterrows():
            gan = nhan_gan_nhat(r["mood_chot"], cfg)
            nhieu = str(rng.choice(gan))
            rows.append({"item_id": r["item_id"], "loai": "bai_chung",
                         "dap_an_chung": r["mood_chot"],
                         "opts": [r["mood_chot"], nhieu]})
        n_chung_thuc = len(pick)

    d = pd.DataFrame(rows)
    # Đảo thứ tự hai phương án trong từng dòng, rồi trộn thứ tự dòng: cả hai việc đều
    # để người phán quyết không suy ra được dòng nào là bài chứng.
    o1, o2 = [], []
    for opts in d["opts"]:
        o = list(opts)
        if len(o) < 2:
            o = o + [""]
        if rng.random() < 0.5:
            o = o[::-1]
        o1.append(o[0]); o2.append(o[1])
    d["lua_chon_1"], d["lua_chon_2"] = o1, o2
    d = (d.drop(columns=["opts"]).sample(frac=1.0, random_state=seed)
          .reset_index(drop=True))

    out_df = d.merge(blind[ctx], on="item_id", how="left")
    out_df["mood_chinh"] = ""        # người phán quyết điền vào cột này
    out_df["ghi_chu"] = ""
    out_df[ctx + ["lua_chon_1", "lua_chon_2", "mood_chinh", "ghi_chu"]].to_csv(
        out, index=False)
    key = key_out or PHAN_QUYET_KEY_CSV
    d[["item_id", "loai", "dap_an_chung", "lua_chon_1", "lua_chon_2"]].to_csv(
        key, index=False)
    return {"n": len(out_df), "n_tranh_chap": len(con), "n_bai_chung": n_chung_thuc,
            "key": key}


def score_controls(pq: Path, key: Path) -> dict | None:
    """Chấm chính người phán quyết trên các bài chứng đã trộn vào.

    Trả về None nếu chưa có bài chứng hoặc chưa phán quyết bài nào trong số đó.
    Khoảng tin cậy Wilson, vì n nhỏ (~25) thì công thức chuẩn cho khoảng vượt [0, 1].
    """
    if not (pq.exists() and key.exists()):
        return None
    k = pd.read_csv(key, dtype=str)
    k = k[k["loai"].eq("bai_chung")]
    if not len(k):
        return None
    v = pd.read_csv(pq, dtype=str)[["item_id", "mood_chinh"]]
    v["mood_chinh"] = v.mood_chinh.fillna("").str.strip().str.lower()
    m = k.merge(v, on="item_id", how="left")
    m = m[m["mood_chinh"].notna() & m["mood_chinh"].ne("")]
    if not len(m):
        return None
    n = len(m)
    hit = int((m["mood_chinh"] == m["dap_an_chung"]).sum())
    p = hit / n
    # Wilson, z = 1,96
    z2 = 1.96 ** 2
    den = 1 + z2 / n
    mid = (p + z2 / (2 * n)) / den
    half = 1.96 * ((p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5) / den
    return {"n": n, "n_tra_loi": n, "n_dung": hit, "ty_le": p,
            "ktc": (max(0.0, mid - half), min(1.0, mid + half)),
            "chua_tra_loi": len(k) - n}


def apply_adjudication(gold: pd.DataFrame, path: Path,
                       raters: list[str] | None = None) -> tuple[pd.DataFrame, int]:
    """Điền nhãn chốt cho các bài tranh chấp bằng phán quyết của người thứ ba.

    Phán quyết chỉ được tính khi nó **trùng một trong hai nhãn người gán đã bỏ**. Khi
    đó bài đó có đa số 2/3 thật. Nếu người phán quyết chọn mã thứ ba thì ba phiếu chia
    1–1–1, không có đa số, nên bài đó **không vào gold**: ghi `nguon_chot` =
    `phan_quyet_khac` và giữ lại nhãn ở cột cùng tên để không mất dữ liệu.

    Bản đầu nhận mọi mã hợp lệ, nên "nhãn chốt" của bài mã-thứ-ba thực chất là phiếu
    của một người duy nhất — đúng chỗ mà mục 36.6 chỉ ra là không đủ làm đáp án.
    """
    gold["nguon_chot"] = np.where(gold["mood_chot"].ne(""), "dong_thuan", "")
    if raters is None:
        bo = {"mood_chot", "so_phieu", "tranh_chap", "nguon_chot", "phan_quyet_khac"}
        raters = [c for c in gold.columns if c not in bo]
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
    gold["phan_quyet_khac"] = ""
    n = 0
    for iid in gold.index[gold.mood_chot.eq("")]:
        lab = verdict.get(iid, "")
        if not lab:
            continue
        opts = {v for v in gold.loc[iid, raters] if isinstance(v, str) and v}
        if lab in opts:
            gold.loc[iid, "mood_chot"] = lab
            gold.loc[iid, "nguon_chot"] = "phan_quyet"
            n += 1
        else:
            gold.loc[iid, "nguon_chot"] = "phan_quyet_khac"
            gold.loc[iid, "phan_quyet_khac"] = lab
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
    parser.add_argument("--bo-qua-chot-bai-chung", action="store_true",
                        help="chạy phần so với nhãn máy dù bài chứng chưa phán quyết xong "
                             "(mặc định: chặn, xem RESULTS.md mục 36.7)")
    parser.add_argument("--bai-chung", type=int, default=25,
                        help="số bài ĐÃ ĐỒNG THUẬN trộn vào làm bài chứng, để đo chính "
                             "người phán quyết (0 = không trộn)")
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
        r = export_conflicts(gold, raters, args.phan_quyet, n_chung=args.bai_chung)
        print(f"\n-- Xuất cho người phán quyết --")
        print(f"  {r['n']} bài -> {args.phan_quyet}")
        print(f"    tranh chấp:  {r['n_tranh_chap']}")
        print(f"    bài chứng:   {r['n_bai_chung']}  (hai người đã đồng thuận, trộn lẫn "
              f"không đánh dấu)")
        print(f"  Khoá bài chứng -> {r['key']}")
        print(f"\n  Người phán quyết điền cột `mood_chinh`, **chọn một trong hai** mã ở")
        print(f"  `lua_chon_1` / `lua_chon_2`, nghe bằng `link_nghe_30s`.")
        print(f"  Chọn mã thứ ba thì ba phiếu chia 1–1–1, bài đó KHÔNG vào gold —")
        print(f"  chỉ làm vậy khi cả hai phương án đều sai, và ghi lý do vào `ghi_chu`.")
        print(f"  KHÔNG xem nhãn máy, KHÔNG mở file khoá bài chứng.")
        print(f"  Xong thì chạy `python -m src.mood.score_agreement` không kèm cờ này.")
        return

    ctrl = score_controls(args.phan_quyet, PHAN_QUYET_KEY_CSV)
    if ctrl:
        lo, hi = ctrl["ktc"]
        print(f"\n-- Độ tin của NGƯỜI PHÁN QUYẾT (bài chứng) --")
        print(f"  Khớp đồng thuận của hai người: {ctrl['n_dung']}/{ctrl['n']} = "
              f"{100 * ctrl['ty_le']:.1f}%  KTC 95% Wilson [{100*lo:.1f}%; {100*hi:.1f}%]")
        if ctrl["chua_tra_loi"]:
            print(f"  [!] còn {ctrl['chua_tra_loi']} bài chứng chưa phán quyết")
        if ctrl["ty_le"] >= 0.85:
            print("  => Người phán quyết KHỚP với hai người gán trên bài dễ. Đây là điều")
            print("     kiện CẦN để tin phán quyết ở bài khó, không phải điều kiện đủ.")
        else:
            print("  => DƯỚI 85%: người phán quyết cũng lệch so với hai người gán, ngay ở")
            print("     bài hai người vốn đã đồng ý. Nhãn chốt của các bài tranh chấp vì")
            print("     vậy KHÔNG đủ tin để làm đáp án ở mức 5 nhóm (xem mục 36.6).")
        print("  Lưu ý: bài chứng là bài DỄ theo định nghĩa, nên tỷ lệ này là CHẶN TRÊN.")

    gold, n_pq = apply_adjudication(gold, args.phan_quyet, raters)
    n_chot = int(gold.mood_chot.ne("").sum())
    n_dong_thuan = int(gold.nguon_chot.eq("dong_thuan").sum())
    print(f"\n-- Nhãn chốt --")
    print(f"  Chốt được:            {n_chot}/{len(gold)}")
    print(f"    do đồng thuận:      {n_dong_thuan}")
    print(f"    do phán quyết:      {n_pq}")
    n_khac = int(gold.get("nguon_chot", pd.Series(dtype=str)).eq("phan_quyet_khac").sum())
    if n_khac:
        print(f"    mã thứ ba (1–1–1): {n_khac} bài — KHÔNG vào gold (không có đa số)")
    print(f"  Bất đồng:             {n_tranh_chap}")
    if n_pq + n_khac < n_tranh_chap:
        print(f"  [!] còn {n_tranh_chap - n_pq - n_khac} bài bất đồng CHƯA có phán quyết — "
              f"chưa vào gold. Chạy với --xuat-tranh-chap để lấy danh sách.")
    print("  Phân bố nhãn chốt:")
    for lab, n in gold[gold.mood_chot.ne("")].mood_chot.value_counts().items():
        print(f"    {lab:<12} {n}")

    # --- chốt: chưa phán quyết xong thì KHÔNG mở nhãn máy -------------------
    # Người phán quyết cũng là người đọc kết quả. Mở nhãn máy khi còn bài chưa quyết là
    # mở đúng đường mà thiết kế gán mù dựng lên để chặn. Chặn ở đây vì đây là chỗ duy
    # nhất chương trình đọc KEY_KHONG_MO_TRUOC_KHI_GAN.csv.
    chua = (ctrl["chua_tra_loi"] if ctrl else
            (len(pd.read_csv(PHAN_QUYET_KEY_CSV, dtype=str).query("loai == 'bai_chung'"))
             if PHAN_QUYET_KEY_CSV.exists() else 0))
    if chua and not args.bo_qua_chot_bai_chung:
        print(f"\n[DỪNG] còn {chua} bài chứng chưa phán quyết — chưa mở nhãn máy.")
        print("  Bài chứng là thước đo độ tin của chính người phán quyết. Xem tỷ lệ khớp")
        print("  của máy trước khi quyết xong là mở đường cho nhãn máy ảnh hưởng tới gold,")
        print("  đúng cái mà thiết kế gán mù dựng lên để chặn (RESULTS.md mục 36.7).")
        print(f"  Điền hết `mood_chinh` trong {PHAN_QUYET_CSV.name} rồi chạy lại.")
        print("  Thật sự cần chạy trước: thêm cờ `--bo-qua-chot-bai-chung`.")
        return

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
    cols = ["item_id"] + raters + ["mood_chot", "nguon_chot", "phan_quyet_khac",
                                   "so_phieu", "tranh_chap",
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
                         {"chi_so": "n_tranh_chap", "gia_tri": n_tranh_chap},
                         {"chi_so": "n_phan_quyet_khac", "gia_tri": n_khac}]
                        + ([{"chi_so": "bai_chung_n", "gia_tri": ctrl["n"]},
                            {"chi_so": "bai_chung_dung", "gia_tri": ctrl["n_dung"]},
                            {"chi_so": "bai_chung_ty_le_pct", "gia_tri": 100 * ctrl["ty_le"]}]
                           if ctrl else [])
                        + [{"chi_so": f"cohen_{p['cap']}", "gia_tri": p["cohen_kappa"]}
                           for p in pairs])
    pd.concat([meta, pd.DataFrame([{}]), report], ignore_index=True).to_csv(
        ANNOTATION_DIR / "agreement_report.csv", index=False)
    print(f"\nĐã ghi: annotation/mood_gold.csv · annotation/agreement_report.csv")


if __name__ == "__main__":
    main()
