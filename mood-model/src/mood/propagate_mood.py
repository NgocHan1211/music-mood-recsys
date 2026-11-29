"""P1 — suy nhãn tâm trạng từ LỊCH SỬ NGHE, qua không gian nhân tố ALS.

Ý tưởng (thầy đề xuất 28/11): suy ngược từ thông tin bài hát + lịch sử nghe. Nếu những
người nghe bài A cũng nghe B, C, D mà B, C, D đã biết là `buon`, thì A có xu hướng `buon`.
Cụ thể: lấy `item_factors` của ALS (đã huấn luyện trên 289.572 user × 22.557 bài), tìm k
bài **đã có nhãn** gần nhất theo cosine, bỏ phiếu có trọng số.

Vì sao đáng làm: đây là **nguồn thông tin thứ tư**, rời hẳn ba nguồn đang dùng —
    T2 dùng TAG · T3/T4 dùng ÂM THANH · L1 dùng TÊN BÀI · P1 dùng HÀNH VI NGHE
và nó phủ được cả 9.888 bài tag bó tay (43,8% catalogue) vì mọi bài trong catalogue đều
có nhân tố ALS.

⚠️ RỦI RO VÒNG LẶP VỚI BỘ GỢI Ý — đọc trước khi dùng cho hệ thống thật. Điểm ghép của
A2 là `α·taste(ALS) + (1−α)·mood`. Nếu `mood` cũng suy từ ALS thì hai số hạng tương quan
với nhau, và kết luận "+24,3% nhờ thêm tâm trạng" một phần là ALS tự chấm chính nó. Hiện
`mood_pred` suy từ ĐẶC TRƯNG ÂM THANH nên A2 còn sạch. Dùng P1 cho nhãn sản xuất thì
**bắt buộc chạy lại A2** và báo cáo cả hai số.

Chạy:
    python -m src.mood.propagate_mood               # so 3 cách, cùng giao thức T3
    python -m src.mood.propagate_mood --fill        # thêm: lan truyền cho bài tag bó tay
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

from .config import GROUPS, PROCESSED_DIR, load_config

MOOD_ROOT = Path(__file__).resolve().parents[2]
ALS_NPZ = PROCESSED_DIR / "taste_als_official_binary8.npz"
DEFAULT_K = 25


def load_item_space(npz: Path = ALS_NPZ) -> tuple[np.ndarray, dict[str, int]]:
    """Nhân tố bài hát đã chuẩn hoá L2 (để tích vô hướng = cosine) + chỉ mục track_id."""
    if not npz.exists():
        raise FileNotFoundError(
            f"Không thấy {npz.name}. Chạy `python -m src.mood.taste` trước để có ALS.")
    z = np.load(npz, allow_pickle=True)
    items = json.loads(str(z["metadata"]))["items"]
    return normalize(z["item_factors"]), {t: i for i, t in enumerate(items)}


def vote(sim: np.ndarray, labels: np.ndarray, k: int = DEFAULT_K) -> np.ndarray:
    """Phân bố phiếu có trọng số từ k láng giềng đã có nhãn.

    `sim` (n_truy_van × n_da_co_nhan) là cosine; `labels` là chỉ số nhóm của cột.
    Trả về (n_truy_van × n_nhóm), mỗi hàng tổng 1. Láng giềng cosine âm bị bỏ.
    """
    k = min(k, sim.shape[1])
    top = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    out = np.zeros((sim.shape[0], len(GROUPS)))
    for r in range(sim.shape[0]):
        nb = top[r]
        w = np.clip(sim[r, nb], 0, None)
        v = np.bincount(labels[nb], weights=w, minlength=len(GROUPS))
        out[r] = v / s if (s := v.sum()) > 0 else 1.0 / len(GROUPS)
    return out


def oof_votes(emb: np.ndarray, labels: np.ndarray, groups: pd.Series,
              n_splits: int, k: int = DEFAULT_K) -> np.ndarray:
    """Phiếu tính OUT-OF-FOLD: fold nào chỉ được nhìn nhãn của các fold khác.

    Bắt buộc phải out-of-fold, nếu không mỗi bài tự bỏ phiếu cho chính nó (cosine = 1)
    và mọi số đo sẽ phình lên một cách vô nghĩa. Fold chia theo nghệ sĩ.
    """
    V = np.zeros((len(emb), len(GROUPS)))
    for tr, te in GroupKFold(n_splits=n_splits).split(emb, labels, groups=groups):
        V[te] = vote(emb[te] @ emb[tr].T, labels[tr], k)
    return V


def _prepare():
    from .io import load_tracks
    from .labeling import LABELS_PARQUET
    from .splits import load_part
    cfg = load_config()
    cat = set(load_part("train")["track_id"].unique())
    df = load_tracks()
    df = df[df["track_id"].isin(cat)].reset_index(drop=True)
    lab = pd.read_parquet(LABELS_PARQUET)
    lab = lab[lab["track_id"].isin(cat)].reset_index(drop=True)
    return cfg, df, lab


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P1 — suy nhãn tâm trạng từ lịch sử nghe (lan truyền qua nhân tố ALS).")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="số láng giềng bỏ phiếu")
    parser.add_argument("--sweep", default="", help="quét nhiều k, ví dụ 5,10,25,50")
    parser.add_argument("--fill", action="store_true",
                        help="lan truyền cho bài tag bó tay và ghi ra CSV")
    parser.add_argument("--npz", type=Path, default=ALS_NPZ)
    args = parser.parse_args()

    from sklearn.metrics import accuracy_score, f1_score
    from .features import training_set
    from .train_classifier import _make_gbm, cross_val_proba, score_table

    cfg, df, lab = _prepare()
    X, y, groups, tids = training_set(df, lab, cfg)
    n_splits = int(cfg["classifier"]["n_splits"])
    emb, idx = load_item_space(args.npz)

    miss = [t for t in tids if t not in idx]
    if miss:
        raise SystemExit(f"{len(miss)} bài không có nhân tố ALS — kiểm lại catalogue.")
    E = emb[tids.map(idx).to_numpy().astype(int)]
    L = np.array([GROUPS.index(g) for g in y])
    maj = y.value_counts(normalize=True).max()

    print(f"Tập huấn luyện: {len(X):,} bài | {X.shape[1]} đặc trưng âm thanh "
          f"| {n_splits} fold theo nghệ sĩ")
    print(f"Mốc đoán nhóm phổ biến nhất: {100*maj:.1f}%\n")

    if args.sweep:
        print("-- Quét k (chỉ lan truyền, không dùng âm thanh) --")
        for k in [int(s) for s in args.sweep.split(",") if s.strip()]:
            p = np.array([GROUPS[i] for i in oof_votes(E, L, groups, n_splits, k).argmax(1)])
            print(f"  k={k:3d}  trùng nhãn tag {100*accuracy_score(y, p):5.1f}%  "
                  f"(hơn mốc {100*(accuracy_score(y, p)-maj):+5.1f} điểm)  "
                  f"macro-F1 {f1_score(y, p, average='macro'):.4f}")
        print()

    V = oof_votes(E, L, groups, n_splits, args.k)

    print(f"-- Ba cách suy nhãn, CÙNG giao thức T3 (k={args.k}) --")
    r1 = score_table(y, cross_val_proba(_make_gbm(), X, y, groups, n_splits))
    print(f"  1. chỉ đặc trưng âm thanh    macro-F1 {r1['macro_f1']:.4f}  acc {r1['accuracy']:.4f}")

    p2 = np.array([GROUPS[i] for i in V.argmax(axis=1)])
    f2, a2 = f1_score(y, p2, average="macro"), accuracy_score(y, p2)
    print(f"  2. chỉ lan truyền đồng-nghe  macro-F1 {f2:.4f}  acc {a2:.4f}")

    Xc = pd.concat([X.reset_index(drop=True),
                    pd.DataFrame(V, columns=[f"conghe_{g}" for g in GROUPS])], axis=1)
    r3 = score_table(y, cross_val_proba(_make_gbm(), Xc, y, groups, n_splits))
    print(f"  3. GHÉP cả hai               macro-F1 {r3['macro_f1']:.4f}  acc {r3['accuracy']:.4f}")
    print(f"\n  ghép hơn chỉ-âm-thanh: {r3['macro_f1']-r1['macro_f1']:+.4f} macro-F1 "
          f"({100*(r3['macro_f1']/r1['macro_f1']-1):+.1f}%)")

    # Khái quát sang bài ít nghe — phần quyết định, vì bài tag bó tay thường ít nghe
    from .splits import load_part
    n_users = load_part("train").groupby("track_id").size()
    chk = pd.DataFrame({"track_id": tids.to_numpy(), "dung": (p2 == y.to_numpy()),
                        "n_users": tids.map(n_users).to_numpy()}).dropna()
    chk["bin"] = pd.qcut(chk["n_users"], 4,
                         labels=["ít nghe nhất (25%)", "25-50%", "50-75%", "nổi nhất (25%)"])
    print("\n-- Lan truyền theo độ phổ biến (bài tag bó tay thường ít nghe) --")
    for b, g in chk.groupby("bin", observed=True):
        print(f"  {str(b):20} n={len(g):5d} | trùng nhãn tag {100*g['dung'].mean():5.1f}%")

    rows = [{"cach": "chỉ âm thanh (T3)", "nguon": "âm thanh", **r1},
            {"cach": f"chỉ lan truyền (k={args.k})", "nguon": "lịch sử nghe",
             "macro_f1": f2, "accuracy": a2, "n_train": len(X)},
            {"cach": "ghép âm thanh + đồng-nghe", "nguon": "âm thanh + lịch sử nghe", **r3}]
    out = PROCESSED_DIR / "propagate_compare.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nĐã ghi: {out.relative_to(MOOD_ROOT)}")

    if args.fill:
        unl = lab[lab["label_status"].isin(["no_emotion_tag", "conflict"])]
        unl = unl[unl["track_id"].isin(idx)].reset_index(drop=True)
        Eu = emb[unl["track_id"].map(idx).to_numpy().astype(int)]
        Vu = vote(Eu @ E.T, L, args.k)
        unl["mood_propagated"] = [GROUPS[i] for i in Vu.argmax(axis=1)]
        unl["do_tin_cay"] = Vu.max(axis=1)
        keep = ["track_id", "label_status", "mood_propagated", "do_tin_cay"]
        p = PROCESSED_DIR / "mood_propagated.csv"
        unl[keep].to_csv(p, index=False)
        print(f"\n-- Lan truyền cho {len(unl):,} bài tag bó tay --")
        print("  phân bố:", unl["mood_propagated"].value_counts(normalize=True).round(3).to_dict())
        print(f"  độ tin cậy trung bình: {unl['do_tin_cay'].mean():.3f}")
        print(f"  Đã ghi: {p.relative_to(MOOD_ROOT)}")
        print("\n  ⚠️ CHƯA dùng file này cho hệ thống: xem cảnh báo vòng lặp ở đầu module.")


if __name__ == "__main__":
    main()
