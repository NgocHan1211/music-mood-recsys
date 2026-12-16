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


def load_tracks(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [
        {
            "id": r["item_id"],
            "url": r["link_nghe_30s"],
            "sp": r["link_spotify"],
            "name": r["ten_bai"],
            "artist": r["nghe_si"],
        }
        for r in rows
    ]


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
    parser.add_argument(
        "--labellers",
        default="nhu,han,thy",
        help="tên người gán nhãn, phân tách bằng dấu phẩy",
    )
    args = parser.parse_args()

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
        tracks = load_tracks(csv_path)
        html = build_html(tracks, title=title, mode=mode)
        out_path.write_text(html, encoding="utf-8")
        print(
            f"Đã ghi: {out_path.relative_to(MOOD_ROOT)} "
            f"({len(tracks)} bài, {len(html) / 1024:.0f} KB)"
        )


if __name__ == "__main__":
    main()
