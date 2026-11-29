"""M2 — ghép các phương thức: mô tả Spotify + TÍN HIỆU ÂM THANH + hành vi đồng-nghe.

Trả lời đúng một câu: **thêm tín hiệu âm thanh thật có hơn 12 mô tả mức cao của
Spotify không**, và ghép với hành vi đồng-nghe thì được bao nhiêu.

Mọi nhánh chạy trên CÙNG tập bài (các bài có đặc trưng âm thanh), cùng bộ GBM của T3,
cùng `GroupKFold` theo nghệ sĩ — nên các con số so được với nhau. Không so với số
0,5656 của mục 29.2 vì mẫu khác; nhánh "chỉ Spotify" ở đây là mốc đúng.

Chống rò rỉ ở hai chỗ:
  1. Fold chia theo **nghệ sĩ** (quy ước dự án).
  2. Phiếu đồng-nghe lấy từ toàn bộ 12.245 bài có nhãn, nhưng **loại hết bài của các
     nghệ sĩ đang nằm trong fold kiểm tra** — nếu không, một bài có thể bỏ phiếu cho
     chính bài khác của cùng nghệ sĩ.

Chạy:
    python -m src.mood.multimodal --audio data/processed/audio_features_2000.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

from .config import GROUPS, PROCESSED_DIR, load_config

MOOD_ROOT = Path(__file__).resolve().parents[2]


def colisten_votes(tids: pd.Series, groups: pd.Series, n_splits: int,
                   k: int = 25) -> pd.DataFrame:
    """Phiếu đồng-nghe out-of-fold, pool = toàn bộ bài có nhãn trừ nghệ sĩ của fold test."""
    import json
    from .labeling import LABELS_PARQUET
    from .propagate_mood import load_item_space
    from .io import RAW_DIR
    from .splits import load_part

    emb, idx = load_item_space()
    lab = pd.read_parquet(LABELS_PARQUET)
    mi = pd.read_csv(RAW_DIR / "Music_Info.csv")
    mi.columns = [c.lstrip("﻿") for c in mi.columns]
    cat = set(load_part("train")["track_id"].unique())
    pool = (lab[lab["label_status"] == "labeled"]
            .merge(mi[["track_id", "artist"]], on="track_id"))
    pool = pool[pool["track_id"].isin(cat) & pool["track_id"].isin(idx)].reset_index(drop=True)
    P = emb[pool["track_id"].map(idx).to_numpy().astype(int)]
    PL = np.array([GROUPS.index(g) for g in pool["mood_label"]])
    pool_artist = pool["artist"].to_numpy()

    E = emb[tids.map(idx).to_numpy().astype(int)]
    V = np.zeros((len(tids), len(GROUPS)))
    dummy = np.zeros(len(tids))
    for _, te in GroupKFold(n_splits=n_splits).split(E, dummy, groups=groups):
        ban = set(groups.iloc[te])
        keep = ~np.isin(pool_artist, list(ban))
        Pk, PLk = P[keep], PL[keep]
        S = E[te] @ Pk.T
        kk = min(k, S.shape[1])
        top = np.argpartition(-S, kth=kk - 1, axis=1)[:, :kk]
        for r_i, r in enumerate(te):
            nb = top[r_i]
            w = np.clip(S[r_i, nb], 0, None)
            v = np.bincount(PLk[nb], weights=w, minlength=len(GROUPS))
            V[r] = v / s if (s := v.sum()) > 0 else 1.0 / len(GROUPS)
    return pd.DataFrame(V, columns=[f"conghe_{g}" for g in GROUPS])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="M2 — so các phương thức: Spotify / tín hiệu âm thanh / đồng-nghe.")
    parser.add_argument("--audio", type=Path, required=True,
                        help="parquet sinh bởi src.mood.audio_features")
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "multimodal_compare.csv")
    args = parser.parse_args()

    from .features import training_set
    from .io import load_tracks
    from .labeling import LABELS_PARQUET
    from .splits import load_part
    from .train_classifier import _make_gbm, cross_val_proba, score_table

    cfg = load_config()
    n_splits = int(cfg["classifier"]["n_splits"])
    cat = set(load_part("train")["track_id"].unique())
    df = load_tracks()
    df = df[df["track_id"].isin(cat)].reset_index(drop=True)
    lab = pd.read_parquet(LABELS_PARQUET)
    lab = lab[lab["track_id"].isin(cat)].reset_index(drop=True)

    X_sp, y_all, groups_all, tids_all = training_set(df, lab, cfg)
    audio = pd.read_parquet(args.audio)
    keep = tids_all.isin(set(audio["track_id"])).to_numpy()

    X_sp = X_sp[keep].reset_index(drop=True)
    y = y_all[keep].reset_index(drop=True)
    groups = groups_all[keep].reset_index(drop=True)
    tids = tids_all[keep].reset_index(drop=True)

    X_au = (pd.DataFrame({"track_id": tids}).merge(audio, on="track_id", how="left")
            .drop(columns=["track_id"]).reset_index(drop=True))
    assert len(X_au) == len(X_sp) and not X_au.isna().any().any()

    maj = y.value_counts(normalize=True).max()
    print(f"Tập chung cho mọi nhánh: {len(X_sp):,} bài "
          f"| {X_sp.shape[1]} mô tả Spotify + {X_au.shape[1]} đặc trưng tín hiệu")
    print(f"{n_splits} fold theo nghệ sĩ | mốc đoán nhóm phổ biến nhất {100*maj:.1f}%\n")

    V = colisten_votes(tids, groups, n_splits, args.k)

    arms = [("1. chỉ mô tả Spotify (12)", X_sp),
            ("2. chỉ tín hiệu âm thanh (133)", X_au),
            ("3. Spotify + tín hiệu", pd.concat([X_sp, X_au], axis=1)),
            ("4. Spotify + đồng-nghe", pd.concat([X_sp, V], axis=1)),
            ("5. CẢ BA phương thức", pd.concat([X_sp, X_au, V], axis=1))]

    rows = []
    base = None
    for name, X in arms:
        r = score_table(y, cross_val_proba(_make_gbm(), X, y, groups, n_splits))
        base = r["macro_f1"] if base is None else base
        delta = r["macro_f1"] - base
        print(f"  {name:<34} {X.shape[1]:4d} cột | macro-F1 {r['macro_f1']:.4f} "
              f"| acc {r['accuracy']:.4f} | so nhánh 1 {delta:+.4f}")
        rows.append({"nhanh": name, "so_cot": X.shape[1], "macro_f1": r["macro_f1"],
                     "accuracy": r["accuracy"], "chenh_so_nhanh_1": delta,
                     "n_bai": len(X)})

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nĐã ghi: {args.out.relative_to(MOOD_ROOT)}")


if __name__ == "__main__":
    main()
