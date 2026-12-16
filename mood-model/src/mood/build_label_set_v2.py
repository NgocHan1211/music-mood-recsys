"""Sinh bộ file CSV gán nhãn v2 (thang 1–5 theo 3 trục: valence, energy, lyrics_chorus)
và bộ 20 bài hiệu chuẩn nằm NGOÀI 180 bài chính thức.

Giữ nguyên toàn bộ file vòng 1 trong `annotation/`. Mọi file vòng 2 ghi vào
`annotation/v2/` để không ghi đè lịch sử vòng 1.

Sinh ra:
  annotation/v2/mood_gold_blind_v2.csv   -> 180 bài chính thức (M001–M180), che nhãn máy
  annotation/v2/nhan_{nhu,han,thy}_v2.csv -> bản trống cho từng người (không ghi đè nếu đã có)
  annotation/v2/hieu_chuan_20_bai.csv    -> 20 bài hiệu chuẩn (C001–C020), ngoài 180 bài chính
  annotation/v2/NEO_KEY_KHONG_MO.csv     -> bài nào là neo ẩn + đáp án đồng thuận

Khi đã có bản hiệu chuẩn chốt của cả nhóm, thêm `--neo N` để trộn N bài neo ẩn
vào phiếu 180 bài. Phiếu được đánh lại mã trung lập B001–B19x nên người gán không
phân biệt được bài neo với bài thật; ba người nhận cùng mã nhưng khác thứ tự dòng.

Chạy:
    python -m src.mood.build_label_set_v2
    python -m src.mood.build_label_set_v2 --neo 12   # trộn neo ẩn
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .build_label_set import ANNOTATION_DIR, MOOD_ROOT
from .config import SEED
from .io import RAW_DIR

V2_DIR = ANNOTATION_DIR / "v2"
V1_BLIND = ANNOTATION_DIR / "mood_gold_blind.csv"
V1_KEY = ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv"
# Ghi bài nào là neo ẩn và đáp án đồng thuận của nó. Người gán KHÔNG được mở
# trước khi nộp phiếu, nếu không neo mất tác dụng đo.
NEO_KEY = V2_DIR / "NEO_KEY_KHONG_MO.csv"

# Ba trục chấm điểm, dùng để lấy đáp án đồng thuận của bài neo
TRUC = ["valence", "energy", "lyrics_chorus"]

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


def chon_neo(cal: pd.DataFrame, n: int = 12, seed: int = SEED) -> pd.DataFrame:
    """Chọn n bài neo từ bản hiệu chuẩn đã chốt, bắt buộc phủ hai đầu mỗi trục.

    Ở bản chốt hiện tại, mức 1 và mức 5 của mỗi trục chỉ tựa vào đúng một bài,
    mà `energy` lại chính là trục lệch hệ thống ở vòng 1 (57:16, p = 1,5e-6).
    Nếu bốc ngẫu nhiên thì rất dễ mất hai đầu — đúng chỗ cần đo nhất. Vì vậy
    hai đầu mỗi trục được ghim trước, phần còn lại mới trải đều các ô.
    """
    d = cal.copy()
    for truc in ("valence", "energy"):
        if truc not in d.columns:
            raise ValueError(f"Bản hiệu chuẩn thiếu cột {truc}")
        d[truc] = pd.to_numeric(d[truc], errors="coerce")
    d = d[d.valence.notna() & d.energy.notna()].reset_index(drop=True)
    if len(d) < n:
        raise ValueError(f"Bản hiệu chuẩn chỉ có {len(d)} bài đã chấm, cần {n}")

    rng = np.random.default_rng(seed)
    bat_buoc: list[int] = []
    # Hai đầu mỗi trục: lấy một bài đại diện cho min và cho max
    for truc in ("valence", "energy"):
        for muc in (d[truc].min(), d[truc].max()):
            ung_vien = [i for i in d.index[d[truc] == muc] if i not in bat_buoc]
            if ung_vien:
                bat_buoc.append(int(rng.choice(ung_vien)))
    if len(bat_buoc) > n:
        raise ValueError(f"Riêng hai đầu hai trục đã cần {len(bat_buoc)} bài, n={n} quá nhỏ")

    # Phần còn lại: vòng tròn qua các ô (valence, energy) để không dồn vào một vùng
    con_lai = {}
    for o, g in d.drop(index=bat_buoc).groupby(["valence", "energy"]):
        con_lai[o] = list(rng.permutation(g.index.to_numpy()))
    chon = list(bat_buoc)
    while len(chon) < n and any(con_lai.values()):
        for o in sorted(con_lai):
            if con_lai[o] and len(chon) < n:
                chon.append(int(con_lai[o].pop()))
    if len(chon) < n:
        raise ValueError(f"Chỉ gom được {len(chon)}/{n} bài neo")
    return d.loc[chon].reset_index(drop=True)


def _rai_deu(ma_chinh: list[str], ma_neo: list[str], rng) -> list[str]:
    """Rải bài neo đều khắp phiếu: chia thành len(ma_neo) khối, mỗi khối đúng 1 bài.

    Xáo ngẫu nhiên thuần thì bài neo dồn cục: thử với 12 neo/192 dòng từng cho ra
    khoảng trống 75 dòng liền không có bài neo nào. Mà neo tồn tại chính là để bắt
    **trôi hiệu chuẩn giữa chừng** — chỗ không có neo là chỗ không đo được.
    Chia khối làm khoảng cách bị chặn trên, đổi lại người gán biết "cứ ~16 bài có
    1 bài neo" cũng không suy ra được bài nào.
    """
    chinh = list(rng.permutation(ma_chinh))
    neo = list(rng.permutation(ma_neo))
    n_khoi = len(neo)
    co_ban, du = divmod(len(chinh), n_khoi)
    ra: list[str] = []
    dau = 0
    for i in range(n_khoi):
        cao = co_ban + (1 if i < du else 0)
        khoi = chinh[dau:dau + cao]
        dau += cao
        khoi.insert(int(rng.integers(0, len(khoi) + 1)), neo[i])
        ra.extend(khoi)
    return ra


def tron_neo(
    blind: pd.DataFrame,
    neo: pd.DataFrame,
    labellers: list[str],
    seed: int = SEED,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Trộn bài neo vào 180 bài và đánh lại mã trung lập B001–B19x.

    Trả về (phiếu từng người, bảng key). Ba người nhận **cùng mã** cho cùng một
    bài — để chấm chéo được theo mã — nhưng **khác thứ tự dòng**, nên không ai
    đối chiếu phiếu với nhau theo số dòng được.
    """
    phan = []
    for df, loai in ((blind, "chinh"), (neo, "neo")):
        g = df[BASE_COLS].copy()
        g["loai"] = loai
        g["ma_goc"] = df["item_id"].to_numpy()
        phan.append(g)
    gop = pd.concat(phan, ignore_index=True)

    # Một lần xáo chung để quyết định mã: vị trí của mã không mang thông tin gì
    gop = gop.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    gop["item_id"] = [f"B{i:03d}" for i in range(1, len(gop) + 1)]

    key = gop[["item_id", "loai", "ma_goc"]].copy()
    dap_an = neo.set_index("item_id")
    for truc in TRUC:
        if truc in dap_an.columns:
            v = pd.to_numeric(key.ma_goc.map(dap_an[truc]), errors="coerce")
            # Giữ dạng số nguyên: thang chấm là 1–5, "3.0" dễ gây nhầm khi đọc tay
            key[f"{truc}_chot"] = [
                "" if l != "neo" or pd.isna(x) else str(int(x))
                for l, x in zip(key.loai, v)
            ]
        else:
            key[f"{truc}_chot"] = ""
    key = key.sort_values("item_id").reset_index(drop=True)

    phieu = gop[BASE_COLS].copy()
    for col in ANSWER_COLS_V2:
        phieu[col] = ""

    theo_ma = phieu.set_index("item_id")
    ma_chinh = gop.item_id[gop.loai == "chinh"].tolist()
    ma_neo = gop.item_id[gop.loai == "neo"].tolist()

    ra: dict[str, pd.DataFrame] = {}
    for who in labellers:
        # Thứ tự riêng từng người; crc32 để seed ổn định giữa các lần chạy
        rng = np.random.default_rng((seed + zlib.crc32(who.encode("utf-8"))) % (2**32))
        thu_tu = _rai_deu(ma_chinh, ma_neo, rng)
        ra[who] = theo_ma.loc[thu_tu].reset_index()[BASE_COLS + ANSWER_COLS_V2]
    return ra, key


def _phieu_trong(path: Path) -> bool:
    """Phiếu chưa có đáp án nào ở ba trục chấm điểm."""
    d = pd.read_csv(path, dtype=str)
    co = [c for c in TRUC if c in d.columns]
    return not co or not d[co].notna().any().any()


def _dung_phieu_co_neo(blind_v2, args, labellers):
    """Đọc bản hiệu chuẩn đã chốt, chọn neo, trộn vào 180 bài."""
    if not args.hieu_chuan.exists():
        raise FileNotFoundError(
            f"Không thấy {args.hieu_chuan}. Cần bản hiệu chuẩn đã chốt của cả nhóm "
            f"mới trộn neo được."
        )
    cal = pd.read_csv(args.hieu_chuan)
    cal.columns = [c.lstrip("\ufeff") for c in cal.columns]
    neo = chon_neo(cal, n=args.neo, seed=args.seed)
    print(f"Chọn {len(neo)} bài neo: " + ", ".join(
        f"{r.item_id}(v{r.valence:.0f},e{r.energy:.0f})" for r in neo.itertuples()))
    return tron_neo(blind_v2, neo, labellers, seed=args.seed)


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
    parser.add_argument(
        "--neo",
        type=int,
        default=0,
        help="số bài neo ẩn trộn vào phiếu 180 bài (0 = không trộn, giữ như cũ)",
    )
    parser.add_argument(
        "--hieu-chuan",
        type=Path,
        default=V2_DIR / "hieu_chuan_ban_v2.csv",
        help="bản hiệu chuẩn đã chốt của cả nhóm, lấy đáp án cho bài neo",
    )
    parser.add_argument(
        "--ghi-de",
        action="store_true",
        help="cho phép ghi đè phiếu đã có đáp án (mặc định từ chối)",
    )
    args = parser.parse_args()

    V2_DIR.mkdir(parents=True, exist_ok=True)
    labellers = [s.strip() for s in args.labellers.split(",") if s.strip()]

    # 1. Bộ 180 bài chính thức v2
    blind_v2 = build_v2_blind(V1_BLIND)
    blind_path = V2_DIR / "mood_gold_blind_v2.csv"
    blind_v2.to_csv(blind_path, index=False)
    print(f"Đã ghi: {blind_path.relative_to(MOOD_ROOT)} ({len(blind_v2)} bài)")

    if args.neo:
        phieu, key = _dung_phieu_co_neo(blind_v2, args, labellers)
    else:
        phieu, key = {who: blind_v2 for who in labellers}, None

    for who in labellers:
        p = V2_DIR / f"nhan_{who}_v2.csv"
        if p.exists() and not _phieu_trong(p):
            if not args.ghi_de:
                print(f"  (BỎ QUA {p.name} — đã có đáp án, cần --ghi-de mới ghi đè)")
                continue
            print(f"  (GHI ĐÈ {p.name} — đã có đáp án, có --ghi-de)")
        phieu[who].to_csv(p, index=False)
        print(f"Đã ghi: {p.relative_to(MOOD_ROOT)} ({len(phieu[who])} bài)")

    if key is not None:
        key.to_csv(NEO_KEY, index=False)
        n_neo = int((key.loai == "neo").sum())
        print(f"Đã ghi: {NEO_KEY.relative_to(MOOD_ROOT)} "
              f"({n_neo} bài neo / {len(key)} bài) — KHÔNG mở trước khi nộp phiếu")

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
