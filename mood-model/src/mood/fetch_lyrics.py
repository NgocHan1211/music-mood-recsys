"""Tải lời bài hát về máy để nhúng thẳng vào phiếu gán nhãn v2.

Lý do: trục `lyrics_chorus` bắt người chấm phải đọc lời điệp khúc. Trước đây
phiếu HTML chỉ có nút mở Google, mỗi bài mất 20–40 giây bấm ra bấm vào — với
192 bài là hơn một tiếng chỉ để tra lời, và tệ hơn là trang Google hiện cả
thể loại lẫn nhãn mood, tức là **rò rỉ đúng thứ quy tắc 2 của hướng dẫn cấm xem**.

Nguồn: lrclib.net — API công khai, không cần khóa, không gửi gì ngoài tên bài
và tên nghệ sĩ. Có cờ `instrumental` nên biết chắc bài nào không lời thay vì
để người chấm đoán.

Kết quả ghi vào `data/external/loi_bai_hat.json` (thư mục này bị .gitignore
chặn, nên lời bài hát KHÔNG vào repo). `make_label_tool_v2.py` đọc file đó rồi
nhúng vào HTML.

Chạy:
    python -m src.mood.fetch_lyrics                  # 192 bài chính + 20 bài hiệu chuẩn
    python -m src.mood.fetch_lyrics --chi-thieu      # chỉ tải bài còn thiếu
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

MOOD_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = MOOD_ROOT / "annotation" / "v2"
CACHE = MOOD_ROOT / "data" / "external" / "loi_bai_hat.json"

API = "https://lrclib.net/api"
UA = "music-mood-recsys-annotation/1.0 (nghien cuu hoc thuat, khong thuong mai)"
NGHI = 0.35  # giây giữa hai lượt gọi, để không nện vào API miễn phí

# Hậu tố phát hành dính vào tên bài làm tra cứu chính xác trượt.
HAU_TO = re.compile(
    r"\s*[-–(\[]\s*(remaster(ed)?|re-?master|live|mono|stereo|single|album|radio|"
    r"deluxe|bonus|explicit|clean|version|edit|mix|remix|feat\.?|ft\.?|with)\b.*$",
    re.IGNORECASE,
)
# Khối dài hơn ngần này không còn là điệp khúc mà là cả một đoạn: phân vị 90 của
# độ dài khối rút được là 8 dòng, chỉ 4/132 bài vượt 12. Vượt trần thì rơi xuống
# nấc cửa sổ trượt, trả về cụm 2-4 dòng lặp nhiều nhất.
TRAN_KHOI = 12

NHAN_DOAN = re.compile(r"^\s*[\[(]\s*(chorus|hook|refrain|verse|bridge|intro|outro|pre-?chorus)"
                       r"[^\])]*[\])]\s*$", re.IGNORECASE)


def _chuan(s: str) -> str:
    """Hạ chuẩn một dòng lời để so trùng: bỏ dấu câu, gộp khoảng trắng."""
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tach_chorus(loi: str) -> tuple[str, str]:
    """Rút đoạn điệp khúc ra khỏi lời đầy đủ.

    Trả về (đoạn chorus, cách tìm ra). Cách tìm ra được hiện lên phiếu để người
    chấm biết tin đoạn này tới đâu — máy đoán sai thì còn có lời đầy đủ ngay dưới.
    """
    dong = [d.rstrip() for d in loi.replace("\r\n", "\n").split("\n")]

    # 1) Có nhãn [Chorus] sẵn thì lấy khối ngay sau nhãn.
    for i, d in enumerate(dong):
        m = NHAN_DOAN.match(d)
        if m and m.group(1).lower() in {"chorus", "hook", "refrain"}:
            khoi = []
            for d2 in dong[i + 1:]:
                if not d2.strip() or NHAN_DOAN.match(d2):
                    break
                khoi.append(d2)
            if 2 <= len(khoi) <= TRAN_KHOI:
                return "\n".join(khoi), "nhãn [Chorus] có sẵn trong lời"

    sach = [d for d in dong if not NHAN_DOAN.match(d)]

    # 2) Khối cách nhau bằng dòng trống, khối nào lặp lại nhiều nhất là chorus.
    khoi: list[list[str]] = []
    cur: list[str] = []
    for d in sach:
        if d.strip():
            cur.append(d)
        elif cur:
            khoi.append(cur)
            cur = []
    if cur:
        khoi.append(cur)

    if len(khoi) >= 2:
        # So trùng NGUYÊN KHỐI thì hỏng khi các lần lặp của điệp khúc xuống dòng
        # khác nhau: mỗi biến thể đếm được ít, thua một khổ phụ lặp y hệt. Ví dụ
        # thật: "Free Your Mind" (En Vogue) — hook lặp 9 lần nhưng cách cũ trả về
        # một khổ chỉ lặp 2 lần. Nên chấm điểm khối theo độ lặp của TỪNG DÒNG.
        tan = Counter(_chuan(d) for d in sach if d.strip())
        ung_vien = [k for k in khoi if 2 <= len(k) <= TRAN_KHOI]
        if ung_vien:
            def diem(k: list[str]) -> tuple[float, int]:
                f = [tan[_chuan(d)] for d in k]
                return (sum(f) / len(f), len(k))

            tot = max(ung_vien, key=diem)
            tb, _ = diem(tot)
            if tb >= 2:
                # Số lần lặp báo ra = độ lặp của dòng tiêu biểu nhất trong khối.
                n = max(tan[_chuan(d)] for d in tot)
                return "\n".join(tot), f"khối lặp lại {n} lần"

    # 3) Không có khối rõ: trượt cửa sổ dòng, tìm cụm dòng lặp nhiều nhất.
    co_chu = [d for d in sach if d.strip()]
    for w in (4, 3, 2):
        if len(co_chu) < w * 2:
            continue
        dem = Counter(
            "\n".join(_chuan(d) for d in co_chu[i:i + w])
            for i in range(len(co_chu) - w + 1)
        )
        khoa, n = dem.most_common(1)[0]
        if n >= 2:
            for i in range(len(co_chu) - w + 1):
                if "\n".join(_chuan(d) for d in co_chu[i:i + w]) == khoa:
                    return "\n".join(co_chu[i:i + w]), f"cụm {w} dòng lặp lại {n} lần"

    return "", "không tìm thấy đoạn lặp — tự đọc lời đầy đủ"


def _goi(duong_dan: str, tham_so: dict) -> dict | list | None:
    url = f"{API}/{duong_dan}?" + urllib.parse.urlencode(tham_so)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    except (urllib.error.URLError, TimeoutError):
        return None


def tai_mot_bai(ten: str, nghe_si: str) -> dict:
    """Thử tra chính xác, trượt thì tra mờ, vẫn trượt thì bỏ tên bài đã cắt hậu tố."""
    ten_sach = HAU_TO.sub("", ten).strip() or ten
    for t, cach in ((ten, "khớp chính xác"), (ten_sach, "khớp sau khi cắt hậu tố")):
        d = _goi("get", {"track_name": t, "artist_name": nghe_si})
        time.sleep(NGHI)
        if isinstance(d, dict):
            return {**_rut(d), "cach_tim": cach}

    kq = _goi("search", {"track_name": ten_sach, "artist_name": nghe_si})
    time.sleep(NGHI)
    if isinstance(kq, list) and kq:
        muc_tieu = _chuan(nghe_si)
        for d in kq:
            if _chuan(d.get("artistName", "")) == muc_tieu and (
                d.get("plainLyrics") or d.get("instrumental")
            ):
                return {**_rut(d), "cach_tim": "tra mờ, trùng tên nghệ sĩ"}

    return {"co": False, "khong_loi": False, "loi": "", "chorus": "",
            "cach_chorus": "", "cach_tim": "không tìm thấy trên lrclib"}


def _rut(d: dict) -> dict:
    loi = (d.get("plainLyrics") or "").strip()
    khong_loi = bool(d.get("instrumental")) or not loi
    chorus, cach = tach_chorus(loi) if loi else ("", "")
    return {
        "co": bool(loi),
        "khong_loi": khong_loi,
        "loi": loi,
        "chorus": chorus,
        "cach_chorus": cach,
        "album": d.get("albumName") or "",
    }


def danh_sach_bai(v2_dir: Path) -> list[tuple[str, str]]:
    """Gom (tên bài, nghệ sĩ) không trùng từ mọi phiếu v2 + bộ hiệu chuẩn."""
    thay: dict[tuple[str, str], None] = {}
    for f in sorted(v2_dir.glob("nhan_*_v2.csv")) + [v2_dir / "hieu_chuan_20_bai.csv"]:
        if not f.exists():
            continue
        with f.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                thay[(r["ten_bai"], r["nghe_si"])] = None
    return list(thay)


def main() -> None:
    p = argparse.ArgumentParser(description="Tải lời bài hát cho phiếu gán nhãn v2.")
    p.add_argument("--v2-dir", type=Path, default=V2_DIR)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--chi-thieu", action="store_true",
                   help="chỉ tải bài chưa có trong cache")
    p.add_argument("--gioi-han", type=int, default=0, help="chỉ tải N bài đầu (để thử)")
    p.add_argument("--tinh-lai", action="store_true",
                   help="rút lại đoạn chorus từ lời đã có trong cache, không gọi mạng "
                        "(dùng khi sửa `tach_chorus`)")
    args = p.parse_args()

    kho: dict[str, dict] = {}
    if args.cache.exists():
        kho = json.loads(args.cache.read_text(encoding="utf-8"))

    if args.tinh_lai:
        if not kho:
            raise SystemExit(f"Chưa có {args.cache} để tính lại.")
        doi = 0
        for v in kho.values():
            if not v.get("loi"):
                continue
            ch, cach = tach_chorus(v["loi"])
            if (ch, cach) != (v.get("chorus"), v.get("cach_chorus")):
                doi += 1
            v["chorus"], v["cach_chorus"] = ch, cach
        args.cache.write_text(
            json.dumps(kho, ensure_ascii=False, indent=1), encoding="utf-8")
        co = sum(1 for v in kho.values() if v["co"])
        print(f"[tính lại] {doi} bài đổi đoạn chorus | rút được "
              f"{sum(1 for v in kho.values() if v['chorus'])}/{co} bài có lời")
        print(f"[ghi] {args.cache}")
        return

    bai = danh_sach_bai(args.v2_dir)
    can = [b for b in bai if not (args.chi_thieu and f"{b[0]}\t{b[1]}" in kho)]
    if args.gioi_han:
        can = can[:args.gioi_han]
    print(f"[bắt đầu] {len(bai)} bài không trùng, cần tải {len(can)}")

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    for i, (ten, nghe_si) in enumerate(can, 1):
        kho[f"{ten}\t{nghe_si}"] = tai_mot_bai(ten, nghe_si)
        if i % 20 == 0 or i == len(can):
            args.cache.write_text(
                json.dumps(kho, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {i}/{len(can)} — đã lưu")

    co = sum(1 for v in kho.values() if v["co"])
    kl = sum(1 for v in kho.values() if v["khong_loi"])
    ch = sum(1 for v in kho.values() if v["chorus"])
    print(f"[xong] {len(kho)} bài | có lời {co} | không lời/không thấy {kl} | "
          f"rút được chorus {ch}")
    print(f"[ghi] {args.cache}")


if __name__ == "__main__":
    main()
