"""Xuất phiếu phán quyết v2: các ô bị tranh chấp, trộn ẩn bài chứng.

Sau khi các người chấm nộp phiếu, mỗi ô (bài × trục) rơi vào một trong các loại
theo luật ở `docs/huong_dan_gan_nhan_v2.md` mục 5 lớp 1:

  * lệch 0 bậc            -> chốt luôn, gold = điểm chung
  * lệch 1 bậc            -> chốt luôn, gold = trung bình (thang 1-5 có thứ tự,
                             chênh 1 bậc là đồng thuận theo khoảng)
  * lệch >= 2 bậc         -> TRANH CHẤP, cần người thứ ba chấm mù
  * một bên `NA` một bên số (chỉ trục lời) -> TRANH CHẤP tính khả dụng
  * dưới 2 người chấm     -> thiếu, không so được

Phiếu phán quyết in ra **đánh mã mới `P001`…, trộn thứ tự, bỏ hết điểm cũ và tên
người chấm** nên người phán quyết không bị neo theo ai. Trộn thêm ~22 **bài
chứng** lấy từ các bài cả nhóm đã đồng thuận, để đo chính người phán quyết có
nhất quán với thước chung không.

Vì sao mỗi dòng đều chấm đủ **cả ba trục**, kể cả khi chỉ một trục bị tranh
chấp: nếu chỉ liệt kê đúng trục đang tranh chấp thì bài chứng (đồng thuận cả ba
trục) lộ ngay ra vì nó là dòng duy nhất phải chấm đủ ba — mất tác dụng làm bài
chứng. Điểm thừa ở các trục không tranh chấp bị bỏ qua lúc gộp nhãn, chỉ dùng
để đối chiếu.

Chạy:
    python -m src.mood.xuat_phan_quyet_v2
    python -m src.mood.xuat_phan_quyet_v2 --labellers han,thy --n-chung 22
"""
from __future__ import annotations

import argparse
import csv
import itertools
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from .build_label_set_v2 import TRUC, V2_DIR
from .config import PROCESSED_DIR

SEED = 42

# Lệch >= 2 bậc thì hai người đang ở hai vùng khác nhau của thang, không phải
# làm tròn khác nhau -> đưa sang phán quyết.
NGUONG_TRANH_CHAP = 2

# Số bài chứng trộn ẩn. Hướng dẫn mục 4 bước 3 ghi ~20-25; lấy 22 cho giữa khoảng.
N_CHUNG = 22

# Cột của phiếu phán quyết — trùng hệt phiếu gán nhãn để dùng lại được bộ sinh
# HTML trong `make_label_tool_v2`.
COT_PHIEU = [
    "item_id",
    "link_nghe_30s",
    "link_spotify",
    "ten_bai",
    "nghe_si",
    "valence",
    "energy",
    "lyrics_chorus",
    "chorus_trich",
    "nghe_duoc",
    "ghi_chu",
]

COT_META = ["link_nghe_30s", "link_spotify", "ten_bai", "nghe_si"]

PHIEU_PQ = V2_DIR / "phan_quyet_v2.csv"
KEY_PQ = V2_DIR / "PHAN_QUYET_V2_KEY_KHONG_MO.csv"
HTML_PQ = V2_DIR / "phan_quyet_v2.html"


# --- Đọc phiếu, giữ `NA` khác với ô trống -----------------------------------


def doc_phieu_tho(labellers: list[str], v2_dir: Path = V2_DIR) -> dict[str, dict]:
    """Đọc phiếu từng người thành dict item_id -> hàng, giữ nguyên chuỗi.

    Khác `score_neo_v2.doc_phieu` ở chỗ **không** ép sang số: ở trục lời, `NA`
    (không có lời hợp lệ) là một phán đoán thật, còn ô trống là chưa chấm. Ép
    `pd.to_numeric` thì cả hai thành NaN và ta mất hẳn loại tranh chấp
    "một bên NA một bên số".
    """
    ra: dict[str, dict] = {}
    for who in labellers:
        p = v2_dir / f"nhan_{who}_v2.csv"
        if not p.exists():
            raise FileNotFoundError(f"Không thấy phiếu của {who}: {p}")
        with p.open(encoding="utf-8-sig", newline="") as f:
            hang = list(csv.DictReader(f))
        if not hang or "item_id" not in hang[0]:
            raise ValueError(f"Phiếu của {who} thiếu cột item_id")
        for truc in TRUC:
            if truc not in hang[0]:
                raise ValueError(f"Phiếu của {who} thiếu cột {truc}")
        ra[who] = {r["item_id"]: r for r in hang}
    return ra


def doc_o(hang: dict, truc: str) -> float | str | None:
    """Giá trị một ô: số 1-5, chuỗi `"NA"`, hoặc None nếu chưa chấm.

    `nghe_duoc = 0` nghĩa là người chấm không nghe được bài -> coi như chưa chấm
    trên mọi trục, kể cả khi lỡ có điểm sót lại trong ô.
    """
    if (hang.get("nghe_duoc") or "").strip() == "0":
        return None
    v = (hang.get(truc) or "").strip()
    if not v:
        return None
    if v.upper() == "NA":
        if truc != "lyrics_chorus":
            raise ValueError(f"`NA` chỉ hợp lệ ở trục lyrics_chorus, gặp ở {truc}")
        return "NA"
    try:
        n = float(v)
    except ValueError as e:
        raise ValueError(f"Ô {truc} không đọc được: {v!r}") from e
    if n not in (1, 2, 3, 4, 5):
        raise ValueError(f"Ô {truc} ngoài thang 1-5: {v!r}")
    return n


# --- Phân loại từng ô -------------------------------------------------------


def xep_loai(gia_tri: list[float | str]) -> tuple[str, float | str | None, str]:
    """Xếp loại một ô từ danh sách điểm của những người ĐÃ chấm ô đó.

    Trả về (phan_loai, diem_gold, cach_chot). `diem_gold` là None khi còn tranh
    chấp, là chuỗi `"NA"` khi cả nhóm cùng cho là không có lời hợp lệ.
    """
    if len(gia_tri) < 2:
        return "thieu", None, "dưới 2 người chấm"

    so = [g for g in gia_tri if g != "NA"]
    co_na = len(so) < len(gia_tri)

    if co_na and so:
        return "tranh_chap_na", None, "một bên NA một bên số"
    if not so:
        return "chot", "NA", "cả nhóm đều NA"

    do_lech = max(so) - min(so)

    if len(so) == 2:
        if do_lech == 0:
            return "chot", so[0], "khớp hoàn toàn"
        if do_lech == 1:
            return "chot", statistics.mean(so), "trong khoảng ±1, gold = trung bình"
        return "tranh_chap", None, f"lệch {do_lech:.0f} bậc"

    # Từ 3 người trở lên: hướng dẫn chốt bằng trung vị khi có đa số 2/3 nằm
    # trong ±1. Không cặp nào trong ±1 (ví dụ 1-3-5) thì trung vị không đại
    # diện cho ai cả -> vẫn phải phán quyết.
    co_cap_gan = any(abs(a - b) <= 1 for a, b in itertools.combinations(so, 2))
    if not co_cap_gan:
        return "tranh_chap", None, f"{len(so)} người, không cặp nào trong ±1"
    if do_lech == 0:
        return "chot", so[0], "khớp hoàn toàn"
    return "chot", statistics.median(so), f"đa số trong ±1, gold = trung vị (lệch {do_lech:.0f})"


def phan_loai_o(
    phieu: dict[str, dict], ma_bai: list[str]
) -> pd.DataFrame:
    """Bảng dài: mỗi dòng là một ô (bài × trục) kèm phân loại và điểm gold tạm."""
    hang = []
    for ma in ma_bai:
        for truc in TRUC:
            diem = {}
            for who, bang in phieu.items():
                r = bang.get(ma)
                if r is None:
                    continue
                v = doc_o(r, truc)
                if v is not None:
                    diem[who] = v
            loai, gold, cach = xep_loai(list(diem.values()))
            so = [v for v in diem.values() if v != "NA"]
            hang.append(
                {
                    "item_id": ma,
                    "truc": truc,
                    "n_nguoi_cham": len(diem),
                    "cac_diem": "|".join(
                        f"{w}={v if v == 'NA' else int(v)}" for w, v in sorted(diem.items())
                    ),
                    "do_lech": (max(so) - min(so)) if len(so) >= 2 else np.nan,
                    "phan_loai": loai,
                    "cach_chot": cach,
                    "diem_gold_tam": gold,
                }
            )
    return pd.DataFrame(hang)


def thong_ke_dong_thuan(o: pd.DataFrame) -> pd.DataFrame:
    """Tỷ lệ đồng thuận theo khoảng ±1 từng trục, trên các ô so sánh được."""
    hang = []
    for truc in TRUC:
        d = o[o.truc == truc]
        so_sanh_duoc = d[d.phan_loai != "thieu"]
        n = len(so_sanh_duoc)
        trong_khoang = int((so_sanh_duoc.phan_loai == "chot").sum())
        hang.append(
            {
                "truc": truc,
                "n_o": len(d),
                "n_so_sanh_duoc": n,
                "n_thieu": int((d.phan_loai == "thieu").sum()),
                "n_khop_0_bac": int((so_sanh_duoc.do_lech == 0).sum()),
                "n_lech_1_bac": int((so_sanh_duoc.do_lech == 1).sum()),
                "n_tranh_chap": int((so_sanh_duoc.phan_loai == "tranh_chap").sum()),
                "n_tranh_chap_na": int((so_sanh_duoc.phan_loai == "tranh_chap_na").sum()),
                "ty_le_trong_khoang_1": (trong_khoang / n) if n else np.nan,
            }
        )
    return pd.DataFrame(hang)


# --- Dựng phiếu phán quyết --------------------------------------------------


def chon_bai_chung(
    o: pd.DataFrame, bai_tranh_chap: set[str], n: int = N_CHUNG, seed: int = SEED
) -> list[str]:
    """Chọn bài chứng: đồng thuận ở CẢ BA trục, không nằm trong nhóm tranh chấp.

    Đòi đồng thuận cả ba trục vì phiếu phán quyết bắt chấm đủ ba trục; bài chứng
    mà còn một trục chưa ngã ngũ thì không dùng làm mốc đối chiếu được.
    """
    du = (
        o.groupby("item_id")
        .apply(lambda g: bool((g.phan_loai == "chot").all()), include_groups=False)
    )
    ung_vien = sorted(set(du[du].index) - bai_tranh_chap)
    if len(ung_vien) <= n:
        return ung_vien
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ung_vien, size=n, replace=False).tolist())


def dung_phieu(
    o: pd.DataFrame,
    phieu: dict[str, dict],
    n_chung: int = N_CHUNG,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (phiếu phán quyết mù, key không mở).

    Phiếu mù: mã `P001`… trộn ngẫu nhiên, chỉ còn link + tên bài + nghệ sĩ, ba
    trục để trống. Không có `item_id` gốc, không có điểm cũ, không có tên người
    chấm.
    """
    tranh_chap = o[o.phan_loai.isin(["tranh_chap", "tranh_chap_na"])]
    bai_tranh_chap = set(tranh_chap.item_id)
    bai_chung = chon_bai_chung(o, bai_tranh_chap, n=n_chung, seed=seed)

    chon = sorted(bai_tranh_chap) + list(bai_chung)
    rng = np.random.default_rng(seed)
    thu_tu = rng.permutation(len(chon))
    xep = [chon[i] for i in thu_tu]

    # Lấy metadata từ phiếu đầu tiên có bài đó (ba phiếu đã kiểm là trùng nhau)
    def meta(ma: str) -> dict:
        for bang in phieu.values():
            if ma in bang:
                return bang[ma]
        raise KeyError(ma)

    hang_phieu, hang_key = [], []
    for i, ma in enumerate(xep, start=1):
        ma_pq = f"P{i:03d}"
        m = meta(ma)
        hang_phieu.append(
            {
                "item_id": ma_pq,
                **{c: m[c] for c in COT_META},
                "valence": "",
                "energy": "",
                "lyrics_chorus": "",
                "chorus_trich": "",
                "nghe_duoc": "",
                "ghi_chu": "",
            }
        )
        loai_bai = "tranh_chap" if ma in bai_tranh_chap else "chung"
        d = o[o.item_id == ma].set_index("truc")
        hang_key.append(
            {
                "ma_pq": ma_pq,
                "item_id": ma,
                "loai": loai_bai,
                "truc_tranh_chap": ",".join(
                    t for t in TRUC
                    if d.loc[t, "phan_loai"] in ("tranh_chap", "tranh_chap_na")
                ),
                **{f"{t}_cac_diem": d.loc[t, "cac_diem"] for t in TRUC},
                **{f"{t}_gold_tam": d.loc[t, "diem_gold_tam"] for t in TRUC},
            }
        )

    return pd.DataFrame(hang_phieu, columns=COT_PHIEU), pd.DataFrame(hang_key)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Xuất phiếu phán quyết v2 cho các ô lệch >= 2 bậc, trộn ẩn bài chứng."
    )
    parser.add_argument("--labellers", default="", help="mặc định: mọi phiếu đã có điểm")
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR)
    parser.add_argument("--n-chung", type=int, default=N_CHUNG)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="nơi ghi phiếu + key (mặc định: thư mục v2)")
    parser.add_argument("--bang-dir", type=Path, default=PROCESSED_DIR,
                        help="nơi ghi bảng thống kê")
    parser.add_argument("--khong-html", action="store_true",
                        help="chỉ ghi CSV, bỏ qua trang HTML")
    args = parser.parse_args()

    # Ai đã thật sự chấm? Phiếu trống không đưa vào so sánh được.
    if args.labellers.strip():
        ten = [s.strip() for s in args.labellers.split(",") if s.strip()]
    else:
        # Phiếu phán quyết đã điền cũng tên `nhan_*_v2.csv` (trang HTML đặt tên
        # theo ô "tên bạn") nhưng mã của nó là `P###`, không phải `B###`. Nhận
        # nhầm nó là một người chấm thì mọi mã lệch nhau hết.
        ten = []
        for p in sorted(args.v2_dir.glob("nhan_*_v2.csv")):
            with p.open(encoding="utf-8-sig", newline="") as f:
                dau = next(csv.DictReader(f), None)
            if dau and str(dau.get("item_id", "")).startswith("P"):
                print(f"  bỏ qua {p.name}: mã `P###`, đây là phiếu phán quyết")
                continue
            ten.append(p.stem.removeprefix("nhan_").removesuffix("_v2"))

    tat_ca = doc_phieu_tho(ten, args.v2_dir)
    co_diem, trong = {}, []
    for who, bang in tat_ca.items():
        n = sum(1 for r in bang.values() for t in TRUC if doc_o(r, t) is not None)
        if n:
            co_diem[who] = bang
            print(f"  {who}: {n} ô đã chấm")
        else:
            trong.append(who)
            print(f"  {who}: PHIẾU TRỐNG, không đưa vào so sánh")

    if len(co_diem) < 2:
        raise SystemExit(
            f"\nChỉ có {len(co_diem)} phiếu có điểm ({', '.join(co_diem) or 'không ai'})."
            f" Phiếu trống: {', '.join(trong) or 'không'}.\n"
            "Phán quyết là so điểm giữa các người chấm, cần ÍT NHẤT 2 phiếu đã chấm.\n"
            "Không xuất file để tránh tạo ra một phiếu phán quyết rỗng nghĩa."
        )

    ma_bai = sorted(set(itertools.chain.from_iterable(b.keys() for b in co_diem.values())))
    o = phan_loai_o(co_diem, ma_bai)
    tk = thong_ke_dong_thuan(o)

    print("\n" + "=" * 72)
    print("ĐỒNG THUẬN THEO KHOẢNG ±1 (trước phán quyết)")
    print("=" * 72)
    print(tk.to_string(index=False))
    print("\nNgưỡng đọc: >= 80% tốt · 70-79% chấp nhận được · < 70% hai người")
    print("vẫn đang dùng thước đo khác nhau (hướng dẫn mục 5 lớp 1).")

    # Ô "thiếu" không phải tranh chấp nên không vào phiếu phán quyết, nhưng cũng
    # không chốt được nhãn gold -> phải báo riêng, không để lẫn vào thống kê.
    thieu = o[o.phan_loai == "thieu"]
    if not thieu.empty:
        bai = sorted(set(thieu.item_id))
        print(
            f"\n[CHÚ Ý] {len(thieu)} ô dưới 2 người chấm, trên {len(bai)} bài "
            f"({', '.join(bai[:8])}{'...' if len(bai) > 8 else ''}).\n"
            "        Không vào phiếu phán quyết (không có gì để xử) nhưng cũng chưa\n"
            "        chốt được nhãn gold. Cần người còn thiếu chấm bù."
        )

    phieu_pq, key_pq = dung_phieu(o, co_diem, n_chung=args.n_chung, seed=SEED)

    out = args.out_dir or args.v2_dir
    out.mkdir(parents=True, exist_ok=True)
    args.bang_dir.mkdir(parents=True, exist_ok=True)

    p_phieu = out / PHIEU_PQ.name
    p_key = out / KEY_PQ.name
    phieu_pq.to_csv(p_phieu, index=False)
    key_pq.to_csv(p_key, index=False)
    o.to_csv(args.bang_dir / "tranh_chap_v2.csv", index=False)
    tk.to_csv(args.bang_dir / "dong_thuan_v2_truoc_phan_quyet.csv", index=False)

    n_tc = int((key_pq.loai == "tranh_chap").sum())
    n_chung_that = int((key_pq.loai == "chung").sum())
    print("\n" + "=" * 72)
    print("PHIẾU PHÁN QUYẾT")
    print("=" * 72)
    print(f"{len(phieu_pq)} bài = {n_tc} bài có ô tranh chấp + {n_chung_that} bài chứng trộn ẩn")
    print(f"Tổng ô tranh chấp: {int((o.phan_loai.isin(['tranh_chap','tranh_chap_na'])).sum())}")
    print(f"Đã ghi: {p_phieu}")
    print(f"Đã ghi: {p_key}  <-- KHÔNG MỞ trước khi phán quyết xong")

    if not args.khong_html:
        from .make_label_tool_v2 import KHO_LOI, build_html, load_lyrics, load_tracks

        kho = load_lyrics(KHO_LOI)
        if not kho:
            print(f"[CẢNH BÁO] Chưa có {KHO_LOI} — trang sẽ không có lời sẵn.")
        tracks = load_tracks(p_phieu, kho)
        html = build_html(tracks, title="Phán quyết v2 — chấm mù", mode="main")
        p_html = out / HTML_PQ.name
        p_html.write_text(html, encoding="utf-8")
        print(
            f"Đã ghi: {p_html} ({len(html) / 1024:.0f} KB, "
            f"có lời {sum(1 for t in tracks if t['loi'])})"
        )


if __name__ == "__main__":
    main()
