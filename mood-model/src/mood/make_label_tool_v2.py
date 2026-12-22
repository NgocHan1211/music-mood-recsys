"""Sinh trang HTML gán nhãn tâm trạng v2 (thang 1–5 theo 3 trục: Valence, Energy, Lời Chorus).

Sinh file HTML tĩnh trong `annotation/v2/`:
  - `gan_nhan_v2_<ten>.html` (phiếu riêng từng người, dựng từ `nhan_<ten>_v2.csv`)
  - `hieu_chuan_20_bai.html` (20 bài hiệu chuẩn C001–C020, ngoài 180 bài chính)

Từ khi trộn neo ẩn, ba người có **cùng tập mã nhưng khác thứ tự dòng**, nên không
còn một trang dùng chung được nữa — mỗi người một trang theo đúng phiếu của mình.

Chạy:
    python -m src.mood.make_label_tool_v2
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

MOOD_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = MOOD_ROOT / "annotation" / "v2"
TEMPLATE = Path(__file__).parent / "label_tool_v2_template.html"
KHO_LOI = MOOD_ROOT / "data" / "external" / "loi_bai_hat.json"


def load_lyrics(path: Path) -> dict[str, dict]:
    """Đọc kho lời đã tải sẵn (`src.mood.fetch_lyrics`). Không có thì trả rỗng."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_tracks(csv_path: Path, kho: dict[str, dict] | None = None) -> list[dict]:
    kho = kho or {}
    with csv_path.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        l = kho.get(f"{r['ten_bai']}\t{r['nghe_si']}", {})
        out.append(
            {
                "id": r["item_id"],
                "url": r["link_nghe_30s"],
                "sp": r["link_spotify"],
                "name": r["ten_bai"],
                "artist": r["nghe_si"],
                # Lời nhúng thẳng vào trang để khỏi phải bấm ra Google từng bài.
                "loi": l.get("loi", ""),
                "chorus": l.get("chorus", ""),
                "cach_chorus": l.get("cach_chorus", ""),
                "khong_loi": bool(l.get("khong_loi", False)),
                "cach_tim": l.get("cach_tim", "chưa tải kho lời"),
            }
        )
    return out


def build_html(tracks: list[dict], title: str, mode: str) -> str:
    tpl = TEMPLATE.read_text(encoding="utf-8")
    return (
        tpl.replace("/*__TITLE__*/", title)
        .replace("/*__TRACKS__*/null", json.dumps(tracks, ensure_ascii=False))
        .replace('/*__MODE__*/"main"', json.dumps(mode))
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinh trang HTML gán nhãn v2 (3 trục thang 1–5) cho 180 bài chính & 20 bài hiệu chuẩn."
    )
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR)
    parser.add_argument("--kho-loi", type=Path, default=KHO_LOI,
                        help="kho lời đã tải bằng `python -m src.mood.fetch_lyrics`")
    parser.add_argument(
        "--labellers",
        default="nhu,han,thy",
        help="tên người gán nhãn, phân tách bằng dấu phẩy",
    )
    args = parser.parse_args()

    kho = load_lyrics(args.kho_loi)
    if kho:
        print(f"Kho lời: {len(kho)} bài từ {args.kho_loi.name}")
    else:
        print(
            f"[CẢNH BÁO] Chưa có {args.kho_loi} — trang sẽ không có lời sẵn.\n"
            "           Chạy `python -m src.mood.fetch_lyrics` trước."
        )

    jobs = [
        (
            args.v2_dir / "hieu_chuan_20_bai.csv",
            args.v2_dir / "hieu_chuan_20_bai.html",
            "Hiệu chuẩn 20 bài — Gán nhãn v2",
            "calibration",
        ),
    ]
    for who in (s.strip() for s in args.labellers.split(",")):
        if not who:
            continue
        jobs.append(
            (
                args.v2_dir / f"nhan_{who}_v2.csv",
                args.v2_dir / f"gan_nhan_v2_{who}.html",
                f"Gán nhãn tâm trạng v2 — phiếu của {who}",
                "main",
            )
        )

    for csv_path, out_path, title, mode in jobs:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Không thấy {csv_path}. Chạy `python -m src.mood.build_label_set_v2` trước."
            )
        tracks = load_tracks(csv_path, kho)
        html = build_html(tracks, title=title, mode=mode)
        out_path.write_text(html, encoding="utf-8")
        co_loi = sum(1 for t in tracks if t["loi"])
        co_chorus = sum(1 for t in tracks if t["chorus"])
        # `relative_to` ném ValueError khi `--v2-dir` nằm ngoài repo, làm hỏng
        # cả lần chạy chỉ vì một dòng in. Ngoài repo thì in đường dẫn đầy đủ.
        try:
            ten = out_path.resolve().relative_to(MOOD_ROOT)
        except ValueError:
            ten = out_path
        print(
            f"Đã ghi: {ten} "
            f"({len(tracks)} bài, {len(html) / 1024:.0f} KB, "
            f"có lời {co_loi}, rút được chorus {co_chorus})"
        )


if __name__ == "__main__":
    main()
