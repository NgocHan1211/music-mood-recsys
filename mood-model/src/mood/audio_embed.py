"""M3 — embedding từ mô hình âm thanh ĐÃ HUẤN LUYỆN SẴN (mở rộng nhánh multimodal).

Vì sao cần: 133 đặc trưng ở `audio_features.py` là đặc trưng **thủ công** — MFCC,
chroma, contrast. Chúng mô tả phổ tín hiệu nhưng không biết gì về nhạc. Mô hình
pre-trained học từ hàng nghìn giờ audio nên mã hoá được khái niệm mức cao hơn
(nhạc cụ, giọng hát, thể loại, sắc thái), thứ mà MFCC không với tới.

Ba mô hình, đều có class gốc trong transformers (KHÔNG dùng `trust_remote_code`):
    clap      laion/clap-htsat-unfused    tương phản nhạc–văn bản, 512 chiều
    ast       MIT/ast-finetuned-audioset  Audio Spectrogram Transformer, 768 chiều
    wav2vec2  facebook/wav2vec2-base      chuyên tiếng nói — ĐỐI CHỨNG, 768 chiều

MERT-v1-95M (chuyên MIR, sát nhất với bài toán) bị bỏ vì repo của nó đòi
`trust_remote_code=True`, tức tải và thực thi code lạ từ Hub. Xem `docs/decisions.md`.

Mỗi preview 30 giây cắt thành 3 cửa sổ 10 giây, embed từng cửa sổ rồi lấy trung
bình — để phủ đúng lượng thời gian như nhánh librosa, nên hai nhánh so được.

KHÔNG dùng `tags` ở bất kỳ đâu (tag là nguồn sinh nhãn -> rò rỉ).

Thời gian đo thật trên MPS (M-series, 2.000 bài, 3 cửa sổ/bài):
    clap      167 giây     nhẹ nhất
    ast       ~10 phút     transformer trên 1.024x128 patch -> nghẽn GPU, CPU chỉ ~12%
    wav2vec2  ~8 phút

Chạy — NHỚ `-u` khi ghi log ra file, không thì Python đệm stdout 8 KB và không thấy
tiến độ cho tới khi đệm đầy:
    python -m src.mood.audio_embed --model clap --limit 24 --n 24 \
        --audio data/processed/audio_features_2000.parquet     # thử nhanh
    python -u -m src.mood.audio_embed --model all --n 2000 | tee embed.log
    python -m src.mood.audio_embed --stage compare --n 2000    # so với librosa
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR, SEED

warnings.filterwarnings("ignore")

MOOD_ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = MOOD_ROOT / "data" / "audio_previews"

WINDOW_S = 10.0
N_WINDOWS = 3

# ten -> (hf_id, sample_rate, kieu)
MODELS: dict[str, tuple[str, int, str]] = {
    "clap":     ("laion/clap-htsat-unfused", 48000, "clap"),
    "ast":      ("MIT/ast-finetuned-audioset-10-10-0.4593", 16000, "ast"),
    "wav2vec2": ("facebook/wav2vec2-base", 16000, "wav2vec2"),
}


def pick_device() -> str:
    """MPS nếu có (máy Apple Silicon), không thì CPU."""
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_windows(path: Path, sr: int) -> list[np.ndarray] | None:
    """Cắt preview thành N_WINDOWS cửa sổ WINDOW_S giây. None nếu file hỏng/quá ngắn."""
    import librosa
    try:
        y, _ = librosa.load(path, sr=sr, mono=True)
    except Exception:
        return None
    need = int(WINDOW_S * sr)
    if len(y) < sr:                      # dưới 1 giây -> bỏ
        return None
    if len(y) < need:                    # ngắn hơn một cửa sổ -> đệm 0
        y = np.pad(y, (0, need - len(y)))
    # các cửa sổ cách đều nhau, cửa sổ cuối kết thúc đúng ở cuối đoạn
    starts = np.linspace(0, len(y) - need, N_WINDOWS).astype(int)
    return [y[s:s + need] for s in starts]


def _forward(kind: str, model, processor, windows: list[np.ndarray], sr: int, device: str):
    """Embed một lô cửa sổ -> ma trận (số cửa sổ, số chiều)."""
    import torch
    inputs = processor(windows, sampling_rate=sr, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        if kind == "clap":
            # transformers 5 trả về object có pooler_output = vector 512 chiều sau
            # projection; bản cũ trả thẳng tensor. Nhận cả hai.
            out = model.get_audio_features(**inputs)
            out = getattr(out, "pooler_output", out)
        elif kind == "ast":
            out = model(**inputs).pooler_output               # (n, 768)
        else:
            h = model(**inputs).last_hidden_state             # (n, t, 768)
            out = h.mean(dim=1)                               # gộp trung bình theo thời gian
    return out.float().cpu().numpy()


def embed_model(name: str, tids: list[str], batch_windows: int = 12) -> pd.DataFrame:
    """Embedding cho một danh sách bài. Trả về bảng track_id + các chiều."""
    import torch
    from transformers import AutoFeatureExtractor

    hf_id, sr, kind = MODELS[name]
    device = pick_device()
    torch.manual_seed(SEED)

    print(f"  nạp {hf_id} -> {device}")
    # AutoFeatureExtractor, KHÔNG phải AutoProcessor: processor của CLAP là loại kép
    # (text + audio), truyền audio theo vị trí sẽ bị hiểu thành text.
    processor = AutoFeatureExtractor.from_pretrained(hf_id)
    if kind == "clap":
        from transformers import ClapModel
        model = ClapModel.from_pretrained(hf_id)
    elif kind == "ast":
        from transformers import ASTModel
        model = ASTModel.from_pretrained(hf_id)
    else:
        from transformers import Wav2Vec2Model
        model = Wav2Vec2Model.from_pretrained(hf_id)
    model = model.to(device).eval()

    rows, kept, bad = [], [], 0
    buf_w, buf_owner = [], []
    t0 = time.time()

    def flush():
        """Chạy hết lô đang đệm, gom cửa sổ về từng bài."""
        if not buf_w:
            return
        E = _forward(kind, model, processor, buf_w, sr, device)
        for owner, vec in zip(buf_owner, E):
            acc.setdefault(owner, []).append(vec)
        buf_w.clear()
        buf_owner.clear()

    acc: dict[str, list[np.ndarray]] = {}
    for i, tid in enumerate(tids, 1):
        w = load_windows(AUDIO_DIR / f"{tid}.mp3", sr)
        if w is None:
            bad += 1
            continue
        buf_w.extend(w)
        buf_owner.extend([tid] * len(w))
        if len(buf_w) >= batch_windows:
            flush()
        if i % 200 == 0:
            el = time.time() - t0
            print(f"    {i}/{len(tids)} | hỏng {bad} | {el:.0f}s "
                  f"| còn ~{el / i * (len(tids) - i):.0f}s")
    flush()

    for tid in tids:
        if tid in acc:
            kept.append(tid)
            rows.append(np.mean(acc[tid], axis=0))      # trung bình 3 cửa sổ
    dim = len(rows[0])
    out = pd.DataFrame(np.vstack(rows), columns=[f"{name}_{i:03d}" for i in range(dim)])
    out.insert(0, "track_id", kept)
    print(f"  {name}: {len(out):,} bài × {dim} chiều | hỏng {bad} | {time.time()-t0:.0f}s")
    return out


def emb_path(name: str, n: int) -> Path:
    return PROCESSED_DIR / f"audio_embed_{name}_{n}.parquet"


def shard_path(name: str, n: int, i: int) -> Path:
    return PROCESSED_DIR / f"audio_embed_{name}_{n}.lo{i:03d}.parquet"


def stage_embed(names: list[str], n: int, audio: Path, limit: int = 0,
                shard: int = 0) -> None:
    tids = pd.read_parquet(audio)["track_id"].tolist()
    if limit:
        tids = tids[:limit]
    print(f"{len(tids):,} bài lấy từ {audio.name}\n")
    for name in names:
        print(f"[{name}]")
        p = emb_path(name, n)
        if shard:
            # Cắt lô và ghi từng lô: chạy cả catalogue mất hàng giờ, không có điểm
            # lưu thì một lần hỏng là mất sạch. Lô đã có file thì bỏ qua.
            lots = [tids[i:i + shard] for i in range(0, len(tids), shard)]
            parts = []
            for i, lot in enumerate(lots):
                sp = shard_path(name, n, i)
                if sp.exists():
                    print(f"  lô {i + 1}/{len(lots)}: đã có, bỏ qua")
                    parts.append(pd.read_parquet(sp))
                    continue
                print(f"  lô {i + 1}/{len(lots)} ({len(lot)} bài)")
                d = embed_model(name, lot)
                d.to_parquet(sp, index=False)
                parts.append(d)
            df = pd.concat(parts, ignore_index=True)
        else:
            df = embed_model(name, tids)
        df.to_parquet(p, index=False)
        print(f"  -> {p.relative_to(MOOD_ROOT)}  ({len(df):,} bài)\n")


def stage_compare(names: list[str], n: int, audio: Path, out: Path,
                  with_colisten: bool = False, k: int = 25,
                  bo_librosa: bool = False) -> None:
    """So librosa thủ công với embedding pre-trained trên CÙNG tập bài, cùng fold.

    `bo_librosa=True`: bỏ nhánh librosa, mốc so là 12 đặc trưng Spotify. Dùng khi chạy
    cả catalogue — cấu hình sản xuất `ast` + `conghe_*` không cần librosa, mà trích
    librosa cho 22.556 bài tốn ~2 giờ CPU không đổi lấy kết quả nào.
    """
    from .config import load_config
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

    hand = pd.read_parquet(audio)
    embs = {nm: pd.read_parquet(emb_path(nm, n)) for nm in names}

    # tập chung: bài có ĐỦ cả librosa và mọi embedding -> mọi nhánh so được
    common = set(hand["track_id"])
    for e in embs.values():
        common &= set(e["track_id"])
    keep = tids_all.isin(common).to_numpy()

    X_sp = X_sp[keep].reset_index(drop=True)
    y = y_all[keep].reset_index(drop=True)
    groups = groups_all[keep].reset_index(drop=True)
    tids = tids_all[keep].reset_index(drop=True)
    key = pd.DataFrame({"track_id": tids})

    def align(d: pd.DataFrame) -> pd.DataFrame:
        o = key.merge(d, on="track_id", how="left").drop(columns=["track_id"])
        assert len(o) == len(key) and not o.isna().any().any()
        return o.reset_index(drop=True)

    X_hand = None if bo_librosa else align(hand)
    X_emb = {nm: align(e) for nm, e in embs.items()}

    maj = y.value_counts(normalize=True).max()
    print(f"Tập chung cho mọi nhánh: {len(X_sp):,} bài | {n_splits} fold theo nghệ sĩ")
    print(f"mốc đoán nhóm phổ biến nhất {100*maj:.1f}%\n")

    if bo_librosa:
        arms = [("1. chỉ Spotify (12 mô tả)", X_sp)]
        for nm in names:
            arms.append((f"2. {nm} pre-trained", X_emb[nm]))
        for nm in names:
            arms.append((f"3. Spotify + {nm}", pd.concat([X_sp, X_emb[nm]], axis=1)))
    else:
        arms = [("1. librosa thủ công", X_hand)]
        for nm in names:
            arms.append((f"2. {nm} pre-trained", X_emb[nm]))
        for nm in names:
            arms.append((f"3. librosa + {nm}", pd.concat([X_hand, X_emb[nm]], axis=1)))
        arms.append(("4. librosa + mọi embedding",
                     pd.concat([X_hand] + [X_emb[nm] for nm in names], axis=1)))
        arms.append(("5. Spotify + librosa + mọi embedding",
                     pd.concat([X_sp, X_hand] + [X_emb[nm] for nm in names], axis=1)))

    if with_colisten:
        # Ghép với hành vi đồng-nghe: đây là con số cho quyết định đưa lịch sử nghe
        # vào bộ phân loại sản xuất. Phiếu tính out-of-fold, loại nghệ sĩ fold test.
        from .multimodal import colisten_votes
        V = colisten_votes(tids, groups, n_splits, k)
        arms.append(("6. Spotify + đồng-nghe", pd.concat([X_sp, V], axis=1)))
        for nm in names:
            arms.append((f"7. {nm} + đồng-nghe", pd.concat([X_emb[nm], V], axis=1)))
        if bo_librosa:
            arms.append(("8. Spotify + embedding + đồng-nghe",
                         pd.concat([X_sp, V] + [X_emb[nm] for nm in names], axis=1)))
        else:
            arms.append(("8. Spotify + librosa + đồng-nghe",
                         pd.concat([X_sp, X_hand, V], axis=1)))
            arms.append(("9. TẤT CẢ (Spotify + librosa + embedding + đồng-nghe)",
                         pd.concat([X_sp, X_hand, V] + [X_emb[nm] for nm in names], axis=1)))

    rows, base = [], None
    for name, X in arms:
        t0 = time.time()
        r = score_table(y, cross_val_proba(_make_gbm(), X, y, groups, n_splits))
        base = r["macro_f1"] if base is None else base
        delta = r["macro_f1"] - base
        print(f"  {name:<38} {X.shape[1]:4d} cột | macro-F1 {r['macro_f1']:.4f} "
              f"| acc {r['accuracy']:.4f} | so nhánh 1 {delta:+.4f} | {time.time()-t0:.0f}s")
        # Tên cột chênh lệch phải nói đúng mốc nào: bỏ librosa thì mốc là Spotify.
        delta_col = "chenh_so_moc" if bo_librosa else "chenh_so_librosa"
        rows.append({"nhanh": name, "so_cot": X.shape[1], "macro_f1": r["macro_f1"],
                     "accuracy": r["accuracy"], delta_col: delta,
                     "n_bai": len(X)})

    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nĐã ghi: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="M3 — embedding âm thanh pre-trained.")
    p.add_argument("--stage", choices=["embed", "compare", "all"], default="embed")
    p.add_argument("--model", default="all",
                   help="clap | ast | wav2vec2 | all, hoặc danh sách cách nhau bởi dấu phẩy")
    p.add_argument("--n", type=int, default=2000, help="dùng để đặt tên file")
    p.add_argument("--audio", type=Path, default=None,
                   help="parquet librosa (mặc định audio_features_<n>.parquet)")
    p.add_argument("--limit", type=int, default=0,
                   help="chỉ xử lý N bài đầu, để thử và đo thời gian")
    p.add_argument("--dong-nghe", action="store_true",
                   help="thêm các nhánh ghép với phiếu đồng-nghe (P1)")
    p.add_argument("--k", type=int, default=25, help="số láng giềng cho phiếu đồng-nghe")
    p.add_argument("--shard", type=int, default=0,
                   help="số bài mỗi lô ghi đĩa; 0 = ghi một lần ở cuối")
    p.add_argument("--bo-librosa", action="store_true",
                   help="bỏ nhánh librosa, mốc so là 12 đặc trưng Spotify")
    p.add_argument("--out", type=Path, default=PROCESSED_DIR / "audio_embed_compare.csv")
    args = p.parse_args()

    names = list(MODELS) if args.model == "all" else args.model.split(",")
    for nm in names:
        if nm not in MODELS:
            raise SystemExit(f"Không biết mô hình {nm!r}. Có: {list(MODELS)}")
    audio = args.audio or PROCESSED_DIR / f"audio_features_{args.n}.parquet"

    if args.stage in ("embed", "all"):
        stage_embed(names, args.n, audio, args.limit, args.shard)
    if args.stage in ("compare", "all"):
        stage_compare(names, args.n, audio, args.out, args.dong_nghe, args.k,
                      args.bo_librosa)


if __name__ == "__main__":
    main()
