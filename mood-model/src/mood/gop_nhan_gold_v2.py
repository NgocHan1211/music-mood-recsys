"""Gộp phiếu v2 + phán quyết thành nhãn gold, và đo độ tin của người phán quyết.

Đầu vào: hai phiếu đã chấm, phiếu phán quyết mù đã điền, và hai key để gỡ mù
(`PHAN_QUYET_V2_KEY_KHONG_MO.csv` cho `P###` -> `B###`,
`NEO_KEY_KHONG_MO.csv` cho `B###` -> `M###`, rồi
`KEY_KHONG_MO_TRUOC_KHI_GAN.csv` cho `M###` -> `track_id`).

Luật chốt (hướng dẫn mục 5 lớp 1, phần mở rộng ghi ở `decisions.md` 20/12):

  * ô đã chốt sẵn                -> giữ nguyên điểm gold tạm
  * ô lệch >= 2 bậc, 3 điểm số   -> trung vị 3 người
  * ô một bên `NA` một bên số    -> đa số 2/3 về *chuyện có lời hay không*:
                                    >= 2 phiếu `NA` -> gold `NA`;
                                    ngược lại -> trung bình các điểm số
  * người phán quyết cho `NA` ở ô vốn lệch >= 2 bậc giữa hai số -> bỏ `NA` ra,
    hai số còn lại vẫn cách nhau >= 2 bậc nên **chưa chốt được**, đánh cờ
    `chua_chot` thay vì ép một con số

Chỉ **180 bài chính** vào tập gold. 12 bài neo đã có điểm chốt từ buổi hiệu chuẩn
và không phải bài đánh giá (mục 38), nên để ngoài.

Chạy:
    python -m src.mood.gop_nhan_gold_v2
    python -m src.mood.gop_nhan_gold_v2 --phan-quyet annotation/v2/nhan_phanquyet_v2.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from .build_label_set import ANNOTATION_DIR
from .build_label_set_v2 import NEO_KEY, TRUC, V2_DIR
from .score_neo_v2 import cohen_kappa_quadratic
from .xuat_phan_quyet_v2 import KEY_PQ, doc_o, doc_phieu_tho, phan_loai_o

KEY_VONG_1 = ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv"
PHAN_QUYET_MAC_DINH = V2_DIR / "nhan_phanquyet_v2.csv"
GOLD = ANNOTATION_DIR / "mood_gold_v2.csv"

# Ngưỡng "trong ±1" mà người phán quyết phải đạt trên 22 bài chứng thì điểm
# của họ mới dùng được (hướng dẫn mục 5 lớp 2).
NGUONG_TIN_CAY = 0.80

# Nguồn chốt mà giá trị gold đến từ CON SỐ 1–5 của người phán quyết.
# `na_da_so` không nằm đây: nó là phán đoán *có lời hay không*, và trên bài
# chứng phán đoán `NA` đúng 8/8 trong khi thang 1–5 mới là chỗ trượt (mục 43.2).
NGUON_THEO_SO_PHAN_QUYET = frozenset({"phan_quyet_trung_vi", "da_so_co_loi",
                                      "da_so_co_loi_lech"})

# Tên nguồn chốt, ghi vào cột `nguon_<trục>` để đọc báo cáo truy được.
# Khoá phải khớp ĐÚNG chuỗi `cach_chot` của `xep_loai`, dấu tiếng Việt và tất.
NGUON = {
    "khớp hoàn toàn": "khop",
    "trong khoảng ±1, gold = trung bình": "trong_khoang",
    "cả nhóm đều NA": "na_dong_thuan",
}


def _ten_nguon(cach: str) -> str:
    if cach in NGUON:
        return NGUON[cach]
    if cach.startswith("đa số trong ±1"):
        return "trung_vi_3_nguoi"
    return "chot_khac"


def chot_o_tranh_chap(
    diem_hai: list[float | str], diem_pq: float | str | None
) -> tuple[float | str | None, str]:
    """Chốt một ô tranh chấp. Trả về (gold, nguồn)."""
    if diem_pq is None:
        return None, "chua_phan_quyet"

    tat_ca = diem_hai + [diem_pq]
    so = [v for v in tat_ca if isinstance(v, float)]
    n_na = len(tat_ca) - len(so)

    # Tranh chấp về chuyện bài có lời dùng được hay không: đa số 2/3 quyết
    if n_na:
        if n_na >= 2:
            return "NA", "na_da_so"
        # Chỉ 1 phiếu `NA` -> đa số nói là CÓ lời, bỏ `NA` ra
        if len(so) == 2 and abs(so[0] - so[1]) >= 3:
            # Cách nhau >= 3 bậc thì vẫn bỏ ngỏ: trung bình của 1 và 5 là 3,
            # một con số KHÔNG AI trong ba người chấm và cách mỗi phiếu 2 bậc.
            return None, "chua_chot"
        if len(so) == 2 and abs(so[0] - so[1]) == 2:
            # Lệch đúng 2 bậc: người phán quyết đã tiêu lá phiếu của mình vào
            # chuyện "có lời hay không" nên không còn ai gỡ thế kẹt, nhưng
            # trung bình chỉ cách mỗi phiếu 1 bậc — chấp nhận được. Trước
            # 23/12 cả nhánh này cũng để `chua_chot` rồi quyết tay; đổi vì
            # quyết tay 4 ô trong khi 176 ô kia ra từ một thủ tục cố định thì
            # phá mất tính nhất quán của bộ gold, mà trục `lyrics_chorus`
            # không nuôi `v_gold`/`e_gold` nên độ chính xác từng ô không đổi
            # kết luận nào (RESULTS mục 56).
            return statistics.mean(so), "da_so_co_loi_lech"
        return statistics.mean(so), "da_so_co_loi"

    return statistics.median(so), "phan_quyet_trung_vi"


def gop(
    phieu: dict[str, dict],
    pq: dict,
    key_pq: pd.DataFrame,
    o: pd.DataFrame,
) -> pd.DataFrame:
    """Bảng dài đã chốt: mỗi dòng một ô, kèm điểm gold và nguồn chốt."""
    ve = dict(zip(key_pq.ma_pq, key_pq.item_id))  # P### -> B###
    # Điểm người phán quyết, quy về mã gốc
    diem_pq: dict[tuple[str, str], float | str | None] = {}
    for ma_pq, hang in pq.items():
        ma = ve.get(ma_pq)
        if ma is None:
            continue
        for truc in TRUC:
            diem_pq[(ma, truc)] = doc_o(hang, truc)

    nguoi = sorted(phieu)
    hang = []
    for _, r in o.iterrows():
        kh = (r.item_id, r.truc)
        dpq = diem_pq.get(kh)
        d = {w: doc_o(phieu[w][r.item_id], r.truc) for w in nguoi
             if r.item_id in phieu[w]}

        if r.phan_loai == "chot":
            gold, nguon = r.diem_gold_tam, _ten_nguon(r.cach_chot)
        elif r.phan_loai in ("tranh_chap", "tranh_chap_na"):
            gold, nguon = chot_o_tranh_chap(
                [v for v in d.values() if v is not None], dpq
            )
        else:
            gold, nguon = None, "thieu_nguoi_cham"

        hang.append({
            "item_id": r.item_id,
            "truc": r.truc,
            **{f"diem_{w}": d.get(w) for w in nguoi},
            "diem_phan_quyet": dpq,
            "phan_loai": r.phan_loai,
            "gold": gold,
            "nguon": nguon,
        })
    return pd.DataFrame(hang)


def do_tin_nguoi_phan_quyet(
    dai: pd.DataFrame, key_pq: pd.DataFrame
) -> pd.DataFrame:
    """Độ tin trên **bài chứng**: người phán quyết có nhất quán với thước chung?

    Bài chứng là bài hai người đã đồng thuận, nên nhãn gold ở đó chốt xong từ
    trước khi phán quyết. So điểm người phán quyết với nhãn gold đó.

    Không tính κ ở đây: nhãn gold của ô lệch 1 bậc là trung bình nên có giá trị
    `x,5`, không xếp vào bảng chéo 5×5 được. Báo lệch có dấu + đồng thuận ±1.
    """
    chung = set(key_pq.item_id[key_pq.loai == "chung"])
    ra = []
    for truc in TRUC:
        d = dai[(dai.truc == truc) & dai.item_id.isin(chung)]
        g = pd.to_numeric(d.gold, errors="coerce")
        p = pd.to_numeric(d.diem_phan_quyet, errors="coerce")
        ok = g.notna() & p.notna()
        if ok.sum() < 2:
            ra.append({"truc": truc, "n_bai_chung": int(ok.sum())})
            continue
        hieu = (p[ok] - g[ok]).to_numpy()
        ra.append({
            "truc": truc,
            "n_bai_chung": int(ok.sum()),
            "lech_tb_co_dau": float(hieu.mean()),
            "lech_tuyet_doi_tb": float(np.abs(hieu).mean()),
            "trong_khoang_1_pct": float((np.abs(hieu) <= 1).mean() * 100),
            "lech_tu_2_bac_pct": float((np.abs(hieu) >= 2).mean() * 100),
        })
    return pd.DataFrame(ra)


def do_tin_tren_bai_tranh_chap(dai: pd.DataFrame, nguoi: list[str]) -> pd.DataFrame:
    """κw của người phán quyết với từng người chấm, trên các ô đã phán quyết.

    Ở đây điểm hai bên đều là số nguyên nên κ tính được. Nếu người phán quyết
    nghiêng hẳn về một người thì thấy ngay ở đây.
    """
    d = dai[dai.nguon.isin(NGUON_THEO_SO_PHAN_QUYET)]
    ra = []
    for truc in TRUC:
        t = d[d.truc == truc]
        r = {"truc": truc, "n_o_da_phan_quyet": len(t)}
        p = pd.to_numeric(t.diem_phan_quyet, errors="coerce")
        for w in nguoi:
            v = pd.to_numeric(t[f"diem_{w}"], errors="coerce")
            ok = p.notna() & v.notna()
            r[f"kappa_w_voi_{w}"] = (
                cohen_kappa_quadratic(p[ok].to_numpy(), v[ok].to_numpy())
                if ok.sum() >= 2 else float("nan")
            )
            r[f"lech_tb_voi_{w}"] = (
                float((p[ok] - v[ok]).mean()) if ok.sum() else float("nan")
            )
        ra.append(r)
    return pd.DataFrame(ra)


def truc_phan_quyet_kem(tin_cay: pd.DataFrame) -> set[str]:
    """Trục mà người phán quyết KHÔNG đạt ngưỡng ±1 trên bài chứng.

    Tính từ số đo thật chứ không gõ cứng tên trục: người phán quyết khác, hoặc
    vòng gán nhãn khác, sẽ trượt ở trục khác.
    """
    if tin_cay.empty or "trong_khoang_1_pct" not in tin_cay:
        return set()
    # Phải tách `NaN` ra TRƯỚC khi so sánh: `NaN < 80` cho `False`, nên trục
    # không đủ bài chứng để đo sẽ lọt qua như thể đã đạt. Không đo được thì
    # phải nghi ngờ, không được cho qua.
    pct = pd.to_numeric(tin_cay["trong_khoang_1_pct"], errors="coerce")
    kem = pct.isna() | (pct < NGUONG_TIN_CAY * 100)
    return set(tin_cay.loc[kem, "truc"])


def dung_bang_gold(dai: pd.DataFrame, phieu: dict[str, dict],
                   truc_kem: set[str] | None = None) -> pd.DataFrame:
    """Bảng rộng cho 180 bài chính, kèm `track_id` và toạ độ [0, 1].

    `truc_kem`: các trục mà người phán quyết trượt ngưỡng trên bài chứng. Ô nào
    lấy giá trị từ con số của họ trên trục đó thì cột `tin_cay_<trục>` ghi
    `thap`, để ai dùng nhãn gold biết đường lọc ra.
    """
    truc_kem = truc_kem or set()
    neo = pd.read_csv(NEO_KEY, dtype=str).set_index("item_id")
    k1 = pd.read_csv(KEY_VONG_1, dtype=str).set_index("item_id")
    chinh = neo.index[neo.loai == "chinh"]

    rong = dai.pivot(index="item_id", columns="truc", values="gold")
    nguon = dai.pivot(index="item_id", columns="truc", values="nguon")
    bang = pd.DataFrame(index=chinh)
    bang["ma_goc"] = neo.ma_goc.reindex(chinh)
    bang["track_id"] = k1.track_id.reindex(bang.ma_goc).values

    mot_phieu = next(iter(phieu.values()))
    bang["ten_bai"] = [mot_phieu[i]["ten_bai"] for i in chinh]
    bang["nghe_si"] = [mot_phieu[i]["nghe_si"] for i in chinh]

    for truc in TRUC:
        bang[f"{truc}_gold"] = rong[truc].reindex(chinh)
        bang[f"nguon_{truc}"] = nguon[truc].reindex(chinh)
        if truc in truc_kem:
            tu_so_pq = bang[f"nguon_{truc}"].isin(NGUON_THEO_SO_PHAN_QUYET)
            bang[f"tin_cay_{truc}"] = np.where(tu_so_pq, "thap", "cao")

    # Quy đổi sang hệ mô hình: v = (v̄ − 1)/4 (hướng dẫn mục 5, phần quy đổi)
    for truc, cot in (("valence", "v_gold"), ("energy", "e_gold")):
        bang[cot] = (pd.to_numeric(bang[f"{truc}_gold"], errors="coerce") - 1) / 4

    return bang.reset_index()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Gộp phiếu v2 + phán quyết thành nhãn gold."
    )
    p.add_argument("--labellers", default="han,thy")
    p.add_argument("--v2-dir", type=Path, default=V2_DIR)
    p.add_argument("--phan-quyet", type=Path, default=PHAN_QUYET_MAC_DINH)
    p.add_argument("--key-pq", type=Path, default=KEY_PQ)
    p.add_argument("--out", type=Path, default=GOLD)
    args = p.parse_args()

    ten = [s.strip() for s in args.labellers.split(",") if s.strip()]
    phieu = doc_phieu_tho(ten, args.v2_dir)

    if not args.phan_quyet.exists():
        raise SystemExit(
            f"Không thấy phiếu phán quyết đã điền: {args.phan_quyet}\n"
            "Mở `annotation/v2/phan_quyet_v2.html`, gõ tên `phanquyet` vào ô\n"
            "\"tên bạn\", chấm xong thì bấm Lưu — trang tải về đúng tên file này.\n"
            "GÕ `nhu` LÀ GHI ĐÈ PHIẾU GÁN NHÃN CỦA CHÍNH MÌNH."
        )
    with args.phan_quyet.open(encoding="utf-8-sig", newline="") as f:
        pq = {r["item_id"]: r for r in csv.DictReader(f)}

    key_pq = pd.read_csv(args.key_pq, dtype=str)
    thieu_pq = [m for m in key_pq.ma_pq if m not in pq]
    if thieu_pq:
        raise SystemExit(
            f"Phiếu phán quyết thiếu {len(thieu_pq)} mã so với key "
            f"(ví dụ {', '.join(thieu_pq[:5])}). Có phải nhầm file không?"
        )

    ma_bai = sorted(set(phieu[ten[0]]))
    o = phan_loai_o(phieu, ma_bai)
    dai = gop(phieu, pq, key_pq, o)

    print("=" * 72)
    print("NGUỒN CHỐT TỪNG Ô")
    print("=" * 72)
    print(pd.crosstab(dai.truc, dai.nguon).to_string())

    chua = dai[dai.gold.isna()]
    if not chua.empty:
        cot = ["item_id", "truc"] + [f"diem_{w}" for w in sorted(phieu)] + [
            "diem_phan_quyet", "nguon"]
        print(f"\n[CHÚ Ý] {len(chua)} ô chưa chốt được — phải quyết tay:")
        print(chua[cot].to_string(index=False))
        print(
            "\n`chua_chot`: đúng MỘT phiếu cho `NA` nên đa số 2/3 nói là CÓ lời —\n"
            "không lấy `NA` làm gold được. Nhưng hai phiếu cho số còn lại vẫn cách\n"
            "nhau >= 2 bậc, mà lá phiếu thứ ba đã tiêu vào chuyện 'có lời hay không'\n"
            "nên không còn ai gỡ thế kẹt. Xảy ra theo hai kiểu:\n"
            "  - người phán quyết cho `NA`, hai người chấm lệch nhau >= 2 bậc\n"
            "  - một người chấm cho `NA`, người kia và người phán quyết lệch >= 2 bậc\n"
            "Cách xử: mở lại bài đó, xem có chorus dùng được không rồi điền thẳng\n"
            f"vào cột `lyrics_chorus_gold` của {args.out.name}."
        )

    print("\n" + "=" * 72)
    print("ĐỘ TIN NGƯỜI PHÁN QUYẾT — trên 22 bài chứng (so với nhãn gold đã chốt)")
    print("=" * 72)
    tin_cay = do_tin_nguoi_phan_quyet(dai, key_pq)
    print(tin_cay.to_string(index=False))
    print("\nTrên các ô đã phán quyết, κw với từng người chấm:")
    print(do_tin_tren_bai_tranh_chap(dai, sorted(phieu)).to_string(index=False))

    truc_kem = truc_phan_quyet_kem(tin_cay)
    bang = dung_bang_gold(dai, phieu, truc_kem)
    if truc_kem:
        print(
            f"\n[CỜ ĐỘ TIN] Người phán quyết không đạt ngưỡng "
            f"{NGUONG_TIN_CAY:.0%} trong ±1 trên bài chứng ở trục: "
            f"{', '.join(sorted(truc_kem))}.\n"
            "Ô nào lấy giá trị từ con số của họ trên trục đó được đánh "
            "`thap` ở cột `tin_cay_<trục>`.\n"
            "Phán đoán `NA` (có lời hay không) KHÔNG bị gắn cờ — xem mục 43.2."
        )
        for truc in sorted(truc_kem):
            dem = bang[f"tin_cay_{truc}"].value_counts()
            print(f"  {truc}: thấp {dem.get('thap', 0)} / cao {dem.get('cao', 0)}")
    print("\n" + "=" * 72)
    print(f"NHÃN GOLD — {len(bang)} bài chính")
    print("=" * 72)
    for truc in TRUC:
        g = pd.to_numeric(bang[f"{truc}_gold"], errors="coerce")
        na = (bang[f"{truc}_gold"].astype(str).str.upper() == "NA").sum()
        print(f"{truc:14s} n={g.notna().sum():3d} (NA={na:2d}, trống={int(g.isna().sum() - na):2d}) "
              f"TB={g.mean():.2f} SD={g.std():.2f} "
              f"[{g.min():.1f}; {g.max():.1f}]")
    print(f"{'v_gold':14s} TB={bang.v_gold.mean():.3f} SD={bang.v_gold.std():.3f}")
    print(f"{'e_gold':14s} TB={bang.e_gold.mean():.3f} SD={bang.e_gold.std():.3f}")
    print(f"track_id thiếu: {int(bang.track_id.isna().sum())}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bang.to_csv(args.out, index=False)
    dai.to_csv(args.out.with_name("mood_gold_v2_tung_o.csv"), index=False)
    print(f"\nĐã ghi: {args.out}")
    print(f"Đã ghi: {args.out.with_name('mood_gold_v2_tung_o.csv')}")


if __name__ == "__main__":
    main()
