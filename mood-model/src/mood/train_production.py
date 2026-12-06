"""T3p — bộ phân loại tâm trạng SẢN XUẤT có thêm hành vi đồng-nghe.

Nhóm quyết 29/11: đưa lịch sử nghe vào bộ phân loại sản xuất. Module này dựng đúng
cấu hình đó và xuất một `track_mood_*.parquet` riêng, **không ghi đè** file chính thức,
để A2 chạy được cả hai và báo cáo cả hai số.

Đặc trưng: 12 mô tả Spotify + 5 cột `conghe_*` (phiếu nhãn từ k láng giềng trong không
gian nhân tố ALS). KHÔNG dùng `tags` (tag là nguồn sinh nhãn -> rò rỉ).

Cờ `--embed` THAY 12 mô tả Spotify bằng embedding âm thanh. Mục 34.5: thêm Spotify vào
`ast` + `conghe_*` làm macro-F1 giảm 0,0018, nên 12 mô tả đó không mang thêm thông tin
nào mà tín hiệu thật chưa có — thay chứ không ghép.

Hai chỗ phải tính phiếu KHÁC NHAU, nếu lẫn là sai:

  huấn luyện  bài có nhãn tự nằm trong pool bỏ phiếu -> phải tính OUT-OF-FOLD theo
              nghệ sĩ. Không chỉ để tránh rò rỉ khi đo: nếu để bài tự bỏ phiếu cho
              chính nó (cosine = 1) thì mô hình học "tin phiếu vô điều kiện", rồi lúc
              dự đoán bài chưa có nhãn lại không có phiếu tự thân -> phân bố đặc trưng
              lệch hẳn giữa lúc học và lúc dùng.

  dự đoán     bài CHƯA có nhãn không nằm trong pool nên không có gì phải loại.
              Bài ĐÃ có nhãn thì loại chính nó (leave-self-out), kẻo phiếu trỏ về
              đúng nhãn của nó và dự đoán thành trùng lặp vô nghĩa.

Chạy:
    python -m src.mood.train_production --tag conghe
    python -m src.mood.train_production --tag ast \
        --embed data/processed/audio_embed_ast_22556.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .config import GROUPS, MODELS_DIR, PROCESSED_DIR, load_config

MOOD_ROOT = Path(__file__).resolve().parents[2]
CONGHE_COLS = [f"conghe_{g}" for g in GROUPS]


def votes_for_prediction(emb: np.ndarray, idx: dict[str, int],
                         target_ids: pd.Series, pool_ids: pd.Series,
                         pool_labels: np.ndarray, k: int) -> pd.DataFrame:
    """Phiếu đồng-nghe cho mọi bài cần dự đoán, loại chính nó khỏi pool."""
    from .propagate_mood import vote

    P = emb[pool_ids.map(idx).to_numpy().astype(int)]
    E = emb[target_ids.map(idx).to_numpy().astype(int)]
    pool_pos = {t: i for i, t in enumerate(pool_ids)}

    V = np.zeros((len(target_ids), len(GROUPS)))
    step = 2000
    for s in range(0, len(E), step):
        e = min(s + step, len(E))
        S = E[s:e] @ P.T
        # leave-self-out: bài đã có nhãn không được tự bỏ phiếu cho chính nó
        for r, tid in enumerate(target_ids.iloc[s:e]):
            j = pool_pos.get(tid)
            if j is not None:
                S[r, j] = -np.inf
        V[s:e] = vote(S, pool_labels, k)
        print(f"    phiếu {e:,}/{len(E):,}")
    return pd.DataFrame(V, columns=CONGHE_COLS)


def main() -> None:
    p = argparse.ArgumentParser(
        description="T3p — bộ phân loại sản xuất có hành vi đồng-nghe.")
    p.add_argument("--tag", default="conghe", help="hậu tố file xuất ra")
    p.add_argument("--k", type=int, default=25, help="số láng giềng bỏ phiếu")
    p.add_argument("--npz", type=Path, default=None, help="artifact ALS")
    p.add_argument("--embed", type=Path, default=None,
                   help="parquet embedding âm thanh; có cờ này thì THAY 12 mô tả Spotify")
    args = p.parse_args()

    from .features import build_features, training_set
    from .io import RAW_DIR, load_tracks
    from .labeling import LABELS_PARQUET, SOFT_COLS
    from .predict import PROB_COLS, blend
    from .propagate_mood import ALS_NPZ, load_item_space, oof_votes
    from .splits import load_part
    from .train_classifier import _make_gbm, cross_val_proba, score_table

    cfg = load_config()
    n_splits = int(cfg["classifier"]["n_splits"])
    emb, idx = load_item_space(args.npz or ALS_NPZ)

    cat = set(load_part("train")["track_id"].unique())
    df = load_tracks()
    df = df[df["track_id"].isin(cat)].reset_index(drop=True)
    lab_all = pd.read_parquet(LABELS_PARQUET)
    lab = lab_all[lab_all["track_id"].isin(cat)].reset_index(drop=True)

    mi = pd.read_csv(RAW_DIR / "Music_Info.csv")
    mi.columns = [c.lstrip("﻿") for c in mi.columns]
    artist = mi.set_index("track_id")["artist"]

    # --- 1. tập huấn luyện: bài có nhãn tag, nằm trong catalogue và có nhân tố ALS ---
    X_sp, y, groups, tids = training_set(df, lab, cfg)
    keep = tids.isin(idx).to_numpy()
    EMB = ecols = None
    if args.embed:
        EMB = pd.read_parquet(args.embed)
        ecols = [c for c in EMB.columns if c != "track_id"]
        keep = keep & tids.isin(set(EMB["track_id"])).to_numpy()
        print(f"Embedding: {len(EMB):,} bài × {len(ecols)} chiều từ {args.embed.name}")
    X_sp, y = X_sp[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    groups = groups[keep].reset_index(drop=True)
    tids = tids[keep].reset_index(drop=True)
    L = np.array([GROUPS.index(g) for g in y])
    E_tr = emb[tids.map(idx).to_numpy().astype(int)]

    if args.embed:
        X_feat = (pd.DataFrame({"track_id": tids}).merge(EMB, on="track_id", how="left")
                  [ecols].reset_index(drop=True))
        assert not X_feat.isna().any().any()
    else:
        X_feat = X_sp

    print(f"Catalogue: {len(df):,} bài | huấn luyện trên {len(tids):,} bài có nhãn tag")
    print(f"ALS: {emb.shape[0]:,} bài có nhân tố | k = {args.k}\n")

    # --- 2. phiếu OOF cho huấn luyện ---
    print("Phiếu đồng-nghe out-of-fold cho tập huấn luyện...")
    V_tr = pd.DataFrame(oof_votes(E_tr, L, groups, n_splits, args.k), columns=CONGHE_COLS)

    X_old = X_sp
    X_new = pd.concat([X_feat, V_tr], axis=1)

    # --- 3. đo trung thực bằng CV, chia fold theo nghệ sĩ ---
    print("\n-- Đo bằng CV (fold theo nghệ sĩ) --")
    rows = []
    arms = [("12 mô tả Spotify (hiện tại)", X_old)]
    if args.embed:
        # Giữ cả nhánh Spotify + đồng-nghe để so ba cấu hình trên CÙNG tập huấn luyện:
        # tập này nhỏ hơn mục 33 (phải có embedding) nên số mục 33 không so chéo được.
        arms.append(("Spotify + đồng-nghe (chính thức mới)",
                     pd.concat([X_sp, V_tr], axis=1)))
        arms.append((f"{args.tag} + đồng-nghe (sản xuất mới)", X_new))
    else:
        arms.append(("Spotify + đồng-nghe (sản xuất mới)", X_new))
    for name, X in arms:
        r = score_table(y, cross_val_proba(_make_gbm(), X, y, groups, n_splits))
        print(f"  {name:<36} {X.shape[1]:3d} cột | macro-F1 {r['macro_f1']:.4f} "
              f"| acc {r['accuracy']:.4f}")
        rows.append({"cau_hinh": name, "so_cot": X.shape[1],
                     "macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                     "n_bai": len(X)})
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / f"production_compare_{args.tag}.csv",
                              index=False)

    # --- 4. huấn luyện mô hình cuối trên toàn bộ bài có nhãn ---
    print("\nHuấn luyện mô hình cuối...")
    model = _make_gbm()
    model.fit(X_new, y)

    # --- 5. phiếu cho MỌI bài trong catalogue, loại chính nó ---
    print(f"\nPhiếu đồng-nghe cho toàn catalogue ({len(df):,} bài)...")
    pred_ids = df["track_id"]
    has_factor = pred_ids.isin(idx).to_numpy()
    if not has_factor.all():
        print(f"  [!] {(~has_factor).sum():,} bài không có nhân tố ALS — "
              f"phiếu để phân bố đều")
    V_all = pd.DataFrame(np.full((len(df), len(GROUPS)), 1.0 / len(GROUPS)),
                         columns=CONGHE_COLS)
    sub = votes_for_prediction(emb, idx, pred_ids[has_factor].reset_index(drop=True),
                               tids, L, args.k)
    V_all.loc[has_factor, CONGHE_COLS] = sub.to_numpy()

    # --- 6. dự đoán + trộn nhãn tag, đúng như predict.py ---
    alpha = float(cfg["predict"]["tag_weight"])
    merged = df.merge(lab_all[["track_id"] + SOFT_COLS + ["label_status"]],
                      on="track_id", how="left")
    if args.embed:
        em = merged[["track_id"]].merge(EMB, on="track_id", how="left")
        miss = em[ecols].isna().any(axis=1).to_numpy()
        if miss.any():
            # Bài không có audio (preview 404): điền trung bình cột -> điểm trung tính
            # trong không gian embedding. Dự đoán của nó dựa vào phiếu đồng-nghe.
            print(f"  [!] {miss.sum():,} bài không có embedding — điền trung bình cột")
            em.loc[miss, ecols] = EMB[ecols].mean().to_numpy()
        X_base = em[ecols].reset_index(drop=True)
    else:
        X_base = build_features(merged, cfg).reset_index(drop=True)
    X_pred = pd.concat([X_base, V_all], axis=1)[list(X_new.columns)]
    proba = model.predict_proba(X_pred)
    proba = proba[:, [list(model.classes_).index(g) for g in GROUPS]]

    tag_soft = merged[SOFT_COLS].to_numpy(dtype=float)
    use_tag = ((merged["label_status"] == "labeled").to_numpy()
               & ~np.isnan(tag_soft).any(axis=1))
    if use_tag.any():
        proba[use_tag] = blend(tag_soft[use_tag], proba[use_tag], alpha)

    out = pd.DataFrame({"track_id": merged["track_id"].to_numpy()})
    for i, g in enumerate(GROUPS):
        out[f"p_{g}"] = proba[:, i]
    out["mood_pred"] = np.array(GROUPS)[proba.argmax(axis=1)]
    out["mood_confidence"] = proba.max(axis=1)
    out["mood_source"] = np.where(use_tag, "tag", "model")
    out["valence"] = merged["valence"].to_numpy()
    out["energy"] = merged["energy"].to_numpy()

    assert len(out) == len(df) and not out["track_id"].duplicated().any()
    assert np.allclose(out[PROB_COLS].sum(axis=1), 1.0)

    print("\n-- mood_pred --")
    vc = out["mood_pred"].value_counts().reindex(GROUPS).fillna(0)
    for g in GROUPS:
        print(f"  {g:<12} {int(vc[g]):>7,} ({vc[g]/len(out)*100:5.2f}%)")
    print(f"\n-- mood_source --\n{out['mood_source'].value_counts().to_string()}")

    out_path = PROCESSED_DIR / f"track_mood_{args.tag}.parquet"
    out.to_parquet(out_path, index=False)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump({"model": model, "features": list(X_new.columns), "groups": GROUPS,
                 "model_name": f"gbm+{args.tag}", "calibration": None,
                 "n_train": len(X_new), "k_conghe": args.k},
                MODELS_DIR / f"mood_classifier_{args.tag}.joblib")
    print(f"\nĐã lưu: {out_path.relative_to(MOOD_ROOT)}")
    print(f"        models/mood_classifier_{args.tag}.joblib")
    print(f"\nFile chính thức track_mood.parquet KHÔNG bị đổi.")


if __name__ == "__main__":
    main()
