"""Xuất phiếu chấm lại RIÊNG trục valence (vòng 3).

Lý do: vòng 2 trục valence không đạt (κw 0,348, gold SD 0,64) vì Thy chấm
150/192 bài ở mức 3 — 78%. Hai trục kia dùng được nên không chấm lại
(RESULTS mục 41.5, 43.8). Đây là phương án (a) trong TASKS.

Ba điều phiếu này phải làm khác vòng 2, nếu không sẽ lặp lại đúng lỗi cũ:

1. **Mã mới và thứ tự mới.** Người chấm đang giữ `nhan_thy_v2.csv` có mã
   `B###` kèm điểm cũ của chính mình. Dùng lại `B###` là mời họ tra lại điểm
   cũ rồi neo vào đó. Phiếu này đánh mã `V001`–`V192`, trộn bằng seed khác,
   và key gỡ mù để riêng.
2. **Thang mốc nghe được cho cả 5 mức**, mở sẵn trong trang. Nguyên nhân dồn
   về mức 3 là không có điểm tựa cho hai đầu thang. Mốc lấy từ buổi hiệu chuẩn
   20 bài — điểm cả ba người đã thống nhất, và 20 bài đó nằm NGOÀI 192 bài chấm.
3. **Giấu lời bài hát.** Hướng dẫn mục 3: valence chấm CHỈ bằng tai. Vòng này
   không chấm trục lời nữa nên không còn lý do gì hiện lời.

Giữ nguyên cả 192 bài (180 chính + 12 neo ẩn) để đo được trôi hiệu chuẩn và
so thẳng với vòng 2 trên cùng tập bài.

Chạy:
    python -m src.mood.xuat_phieu_valence_v3 --nguoi thy
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .build_label_set_v2 import V2_DIR
from .make_label_tool_v2 import KHO_LOI, build_html, load_lyrics, load_tracks

SEED = 43  # khác seed 42 của vòng 2: phải ra thứ tự khác
TIEN_TO = "V"

COT_PHIEU = ["item_id", "link_nghe_30s", "link_spotify", "ten_bai", "nghe_si",
             "valence", "nghe_duoc", "ghi_chu"]
# Cột của phiếu nguồn mà phiếu mới chép sang — KHÔNG có cột điểm nào.
COT_CHEP = ["link_nghe_30s", "link_spotify", "ten_bai", "nghe_si"]

HIEU_CHUAN = V2_DIR / "hieu_chuan_ban_v2.csv"


def doc_phieu_nguon(duong_dan: Path) -> list[dict]:
    """Đọc phiếu v2 lấy MỖI metadata. Điểm của người chấm bị bỏ hẳn."""
    with duong_dan.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{duong_dan} rỗng.")
    return [{"ma_v2": r["item_id"], **{c: r[c] for c in COT_CHEP}} for r in rows]


def chon_moc(duong_dan: Path) -> list[dict]:
    """Mỗi mức valence một bài mốc, lấy từ bản chốt của buổi hiệu chuẩn.

    Chọn bài đầu tiên của mỗi mức theo thứ tự file để kết quả tái lập được.
    Thiếu mức nào thì báo rõ — phiếu không có đủ 5 mốc là phiếu hỏng.
    """
    with duong_dan.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    theo_muc: dict[int, dict] = {}
    for r in rows:
        v = (r.get("valence") or "").strip()
        if not v or not r.get("link_nghe_30s"):
            continue
        muc = int(float(v))
        theo_muc.setdefault(muc, {
            "muc": muc,
            "ten_bai": r["ten_bai"],
            "nghe_si": r["nghe_si"],
            "url": r["link_nghe_30s"],
        })
    thieu = [m for m in range(1, 6) if m not in theo_muc]
    if thieu:
        raise SystemExit(
            f"Bộ hiệu chuẩn thiếu mốc cho mức {thieu} — không dựng được thang "
            f"mốc đủ 5 bậc, mà đó chính là thứ phiếu này sinh ra để chữa."
        )
    return [theo_muc[m] for m in range(1, 6)]


def tron_va_danh_ma(bai: list[dict], seed: int = SEED) -> list[dict]:
    """Trộn lại thứ tự rồi đánh mã `V###` mới."""
    tron = list(bai)
    random.Random(seed).shuffle(tron)
    for i, b in enumerate(tron, 1):
        b["item_id"] = f"{TIEN_TO}{i:03d}"
    return tron


def ghi_phieu(bai: list[dict], ra: Path) -> None:
    with ra.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COT_PHIEU)
        w.writeheader()
        for b in bai:
            w.writerow({c: b.get(c, "") for c in COT_PHIEU})


def ghi_key(bai: list[dict], ra: Path) -> None:
    """Key gỡ mù `V###` -> `B###`. Người chấm KHÔNG được mở."""
    with ra.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ma_v3", "ma_v2", "ten_bai", "nghe_si"])
        w.writeheader()
        for b in bai:
            w.writerow({"ma_v3": b["item_id"], "ma_v2": b["ma_v2"],
                        "ten_bai": b["ten_bai"], "nghe_si": b["nghe_si"]})


def main() -> None:
    p = argparse.ArgumentParser(description="Xuất phiếu chấm lại riêng trục valence.")
    p.add_argument("--nguoi", default="thy", help="tên người chấm lại")
    p.add_argument("--v2-dir", type=Path, default=V2_DIR)
    p.add_argument("--kho-loi", type=Path, default=KHO_LOI)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    nguon = args.v2_dir / f"nhan_{args.nguoi}_v2.csv"
    if not nguon.exists():
        raise SystemExit(f"Không thấy phiếu vòng 2 của {args.nguoi}: {nguon}")

    bai = tron_va_danh_ma(doc_phieu_nguon(nguon), args.seed)
    moc = chon_moc(HIEU_CHUAN)

    phieu = args.v2_dir / f"valence_v3_{args.nguoi}.csv"
    key = args.v2_dir / f"VALENCE_V3_KEY_KHONG_MO_{args.nguoi.upper()}.csv"
    html = args.v2_dir / f"gan_nhan_v3_valence_{args.nguoi}.html"

    ghi_phieu(bai, phieu)
    ghi_key(bai, key)

    tracks = load_tracks(phieu, load_lyrics(args.kho_loi))
    # Lời vẫn nằm trong kho nhưng KHÔNG nhúng vào trang: chế độ `valence_only`
    # gỡ hẳn khối lời, nhúng vào chỉ tổ phình file và tạo đường rò.
    for t in tracks:
        t["loi"] = t["chorus"] = t["cach_chorus"] = ""
        t["khong_loi"] = False
    noi_dung = build_html(
        tracks,
        title=f"Chấm lại trục Valence (vòng 3) — phiếu của {args.nguoi}",
        mode="valence_only",
    ).replace("/*__MOC__*/[]", json.dumps(moc, ensure_ascii=False))
    html.write_text(noi_dung, encoding="utf-8")

    print(f"Đã ghi: {phieu.relative_to(args.v2_dir.parents[1])} ({len(bai)} bài)")
    print(f"Đã ghi: {key.relative_to(args.v2_dir.parents[1])}  <- KHÔNG MỞ")
    print(f"Đã ghi: {html.relative_to(args.v2_dir.parents[1])} "
          f"({len(noi_dung) / 1024:.0f} KB)")
    print("\nThang mốc dựng từ buổi hiệu chuẩn:")
    for m in moc:
        print(f"  mức {m['muc']}: {m['ten_bai'][:38]:38s} | {m['nghe_si']}")
    print(f"\nNgười chấm gõ `{args.nguoi}` vào ô \"tên bạn\"; trang tải về "
          f"`nhan_{args.nguoi}_v3_valence.csv`.")


if __name__ == "__main__":
    main()
