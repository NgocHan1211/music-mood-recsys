"""Sinh bộ file CSV gán nhãn v2 (thang 1–5 theo 3 trục: valence, energy, lyrics_chorus)
và bộ 20 bài hiệu chuẩn nằm NGOÀI 180 bài chính thức.

Giữ nguyên toàn bộ file vòng 1 trong `annotation/`. Mọi file vòng 2 ghi vào
`annotation/v2/` để không ghi đè lịch sử vòng 1.

Sinh ra:
  annotation/v2/mood_gold_blind_v2.csv   -> 180 bài chính thức (M001–M180), che nhãn máy
  annotation/v2/nhan_{nhu,han,thy}_v2.csv -> bản trống cho từng người (không ghi đè nếu đã có)
  annotation/v2/hieu_chuan_20_bai.csv    -> 20 bài hiệu chuẩn (C001–C020), ngoài 180 bài chính

Chạy:
    python -m src.mood.build_label_set_v2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .build_label_set import ANNOTATION_DIR, MOOD_ROOT
from .io import RAW_DIR

V2_DIR = ANNOTATION_DIR / "v2"
V1_BLIND = ANNOTATION_DIR / "mood_gold_blind.csv"
V1_KEY = ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv"

BASE_COLS = ["item_id", "link_nghe_30s", "link_spotify", "ten_bai", "nghe_si"]
ANSWER_COLS_V2 = [
    "valence",
    "energy",
    "lyrics_chorus",
    "chorus_trich",
    "nghe_duoc",
    "ghi_chu",
]


def build_v2_blind(v1_blind_csv: Path) -> pd.DataFrame:
    """Giữ đúng 180 bài M001–M180 từ vòng 1, đổi sang cột chấm điểm v2."""
    df = pd.read_csv(v1_blind_csv, dtype=str)
    out = df[BASE_COLS].copy()
    for col in ANSWER_COLS_V2:
        out[col] = ""
    return out


def build_calibration_set(
    train_csv: Path,
    exclude_track_ids: set[str],
    n_per_region: int = 4,
    seed: int = 2026,
) -> pd.DataFrame:
    """Lấy 20 bài hiệu chuẩn trải đều 5 vùng valence × energy (4 bài/vùng),
    loại hoàn toàn 180 bài chính thức để không ảnh hưởng tập đánh giá."""
    mi_path = RAW_DIR / "Music_Info.csv"
    if not mi_path.exists():
        mi_path = MOOD_ROOT.parent / "Music Info.csv"
    mi = pd.read_csv(mi_path)
    mi.columns = [c.lstrip("\ufeff") for c in mi.columns]

    cat = set(pd.read_csv(train_csv, usecols=["track_id"], dtype=str).track_id.unique())
    pool = mi[
        mi.track_id.isin(cat)
        & ~mi.track_id.isin(exclude_track_ids)
        & mi.spotify_preview_url.notna()
        & mi.name.notna()
        & mi.valence.notna()
        & mi.energy.notna()
    ].reset_index(drop=True)

    # 5 vùng đại diện trên mặt phẳng valence × energy để neo đủ các mức 1–5
    regions = [
        ("low_v_low_e",   (pool.valence <= 0.30) & (pool.energy <= 0.40)),
        ("low_v_high_e",  (pool.valence <= 0.30) & (pool.energy >= 0.75)),
        ("mid_v_mid_e",   (pool.valence.between(0.35, 0.65)) & (pool.energy.between(0.40, 0.70))),
        ("high_v_low_e",  (pool.valence >= 0.65) & (pool.energy <= 0.45)),
        ("high_v_high_e", (pool.valence >= 0.70) & (pool.energy >= 0.75)),
    ]

    picked = []
    used_ids: set[str] = set()
    for name, mask in regions:
        cell = pool[mask & ~pool.track_id.isin(used_ids)]
        if len(cell) < n_per_region:
            raise ValueError(f"Vùng {name} chỉ có {len(cell)} bài, cần {n_per_region}")
        sub = cell.sample(n_per_region, random_state=seed)
        used_ids.update(sub.track_id.tolist())
        picked.append(sub)

    cal = pd.concat(picked, ignore_index=True)
    cal = cal.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)

    out = pd.DataFrame(
        {
            "item_id": [f"C{i:03d}" for i in range(1, len(cal) + 1)],
            "link_nghe_30s": cal.spotify_preview_url,
            "link_spotify": "https://open.spotify.com/track/" + cal.spotify_id.astype(str),
            "ten_bai": cal.name,
            "nghe_si": cal.artist,
        }
    )
    for col in ANSWER_COLS_V2:
        out[col] = ""
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinh bộ file CSV gán nhãn v2 (3 trục thang 1–5) + 20 bài hiệu chuẩn."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=MOOD_ROOT.parent / "data" / "train.csv",
        help="dùng để lấy catalogue chính thức cho 20 bài hiệu chuẩn",
    )
    parser.add_argument(
        "--labellers",
        default="nhu,han,thy",
        help="tên người gán nhãn, phân tách bằng dấu phẩy",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    V2_DIR.mkdir(parents=True, exist_ok=True)
    labellers = [s.strip() for s in args.labellers.split(",") if s.strip()]

    # 1. Bộ 180 bài chính thức v2
    blind_v2 = build_v2_blind(V1_BLIND)
    blind_path = V2_DIR / "mood_gold_blind_v2.csv"
    blind_v2.to_csv(blind_path, index=False)
    print(f"Đã ghi: {blind_path.relative_to(MOOD_ROOT)} ({len(blind_v2)} bài)")

    for who in labellers:
        p = V2_DIR / f"nhan_{who}_v2.csv"
        if p.exists():
            print(f"  (bỏ qua {p.name} — đã có, không ghi đè)")
            continue
        blind_v2.to_csv(p, index=False)
        print(f"Đã ghi: {p.relative_to(MOOD_ROOT)}")

    # 2. Bộ 20 bài hiệu chuẩn (ngoài 180 bài chính thức)
    key_df = pd.read_csv(V1_KEY, usecols=["track_id"], dtype=str)
    exclude_ids = set(key_df["track_id"].dropna().unique())
    cal_df = build_calibration_set(args.train, exclude_ids, n_per_region=4, seed=args.seed)
    cal_path = V2_DIR / "hieu_chuan_20_bai.csv"
    cal_df.to_csv(cal_path, index=False)
    print(
        f"Đã ghi: {cal_path.relative_to(MOOD_ROOT)} ({len(cal_df)} bài, 0 trùng 180 bài chính)"
    )


if __name__ == "__main__":
    main()
