"""Tải lời bài hát cho cả catalogue, không chỉ 192 bài trong phiếu gán nhãn.

Dùng lại nguyên phần tải và rút chorus của `fetch_lyrics.py`; chỗ duy nhất khác
là danh sách bài đầu vào. `fetch_lyrics.danh_sach_bai()` chỉ đọc tên bài từ các
phiếu trong `annotation/v2/`, nên không dùng cho việc này được.

Hai tập chọn được:
  --tap catalogue  22.557 bài của bộ chia chính thức (mặc định)
  --tap day_du     50.683 bài của `Music_Info.csv`

Đo thật: ~0,9 giây/bài (0,35 s nghỉ bắt buộc + ~0,55 s mạng), tức khoảng
5,6 giờ cho catalogue và 12,7 giờ cho tập đầy đủ. Dừng giữa chừng thì chạy
lại, các bài đã có trong cache được bỏ qua.

BẢN QUYỀN: file kết quả là lời đầy đủ của hàng chục nghìn bài (~30–70 MB).
`data/` đã bị .gitignore chặn — đừng chép ra ngoài rồi commit. Theo TASKS.md
mục VI-b, chỉ đặc trưng rút ra từ lời mới được vào repo, không phải lời.

lrclib.net là API cộng đồng miễn phí, không cần khóa. Đừng hạ `NGHI` của
`fetch_lyrics.py` xuống dưới 0,35 s và đừng chạy song song nhiều luồng.

Chạy:
    python -m src.mood.fetch_lyrics_catalogue --gioi-han 20   # thử trước
    python -m src.mood.fetch_lyrics_catalogue                 # chạy thật
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .fetch_lyrics import MOOD_ROOT, tai_mot_bai

CACHE = MOOD_ROOT / "data" / "external" / "loi_bai_hat_catalogue.json"
MOC_GHI = 500  # ghi đĩa mỗi ngần này bài


def danh_sach_bai(tap: str) -> list[tuple[str, str]]:
    """Gom (tên bài, nghệ sĩ) không trùng của tập đã chọn."""
    if tap == "catalogue":
        from .audio_features import catalogue_tracks
        d = catalogue_tracks()[["name", "artist"]]
    elif tap == "day_du":
        from .io import load_tracks
        d = load_tracks(sample=False)[["name", "artist"]]
    else:
        raise SystemExit(f"--tap chỉ nhận `catalogue` hoặc `day_du`, không phải {tap!r}")
    return list(d.drop_duplicates().itertuples(index=False, name=None))


def main() -> None:
    p = argparse.ArgumentParser(description="Tải lời bài hát cho cả catalogue.")
    p.add_argument("--tap", default="catalogue", choices=["catalogue", "day_du"])
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--gioi-han", type=int, default=0,
                   help="chỉ tải N bài đầu còn thiếu (để thử trước khi chạy thật)")
    p.add_argument("--moc-ghi", type=int, default=MOC_GHI,
                   help="ghi đĩa sau mỗi ngần này bài")
    args = p.parse_args()

    kho: dict[str, dict] = {}
    if args.cache.exists():
        kho = json.loads(args.cache.read_text(encoding="utf-8"))

    bai = danh_sach_bai(args.tap)
    can = [b for b in bai if f"{b[0]}\t{b[1]}" not in kho]
    if args.gioi_han:
        can = can[:args.gioi_han]
    uoc = len(can) * 0.9 / 3600
    print(f"[bắt đầu] tập `{args.tap}`: {len(bai)} bài không trùng | "
          f"đã có {len(kho)} | cần tải {len(can)} (~{uoc:.1f} giờ)")

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, (ten, nghe_si) in enumerate(can, 1):
        kho[f"{ten}\t{nghe_si}"] = tai_mot_bai(ten, nghe_si)
        if i % args.moc_ghi == 0 or i == len(can):
            args.cache.write_text(
                json.dumps(kho, ensure_ascii=False), encoding="utf-8")
            troi = time.time() - t0
            con = troi / i * (len(can) - i) / 3600
            print(f"  {i}/{len(can)} — đã lưu | còn ~{con:.1f} giờ")

    co = sum(1 for v in kho.values() if v["co"])
    kl = sum(1 for v in kho.values() if v["khong_loi"])
    ch = sum(1 for v in kho.values() if v["chorus"])
    print(f"[xong] {len(kho)} bài | có lời {co} ({100 * co / max(len(kho), 1):.1f}%) | "
          f"không lời/không thấy {kl} | rút được chorus {ch}")
    print(f"[ghi] {args.cache}")


if __name__ == "__main__":
    main()
