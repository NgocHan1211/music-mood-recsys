"""M1 — đặc trưng từ TÍN HIỆU ÂM THANH THẬT của bài hát (nhánh multimodal).

Vì sao cần: 12 đặc trưng đang dùng cho T3 (`danceability`, `energy`, `valence`…) là
**mô tả mức cao do Spotify tính sẵn**, không phải tín hiệu. Chúng đã bị nén mất phần
âm sắc — thứ phân biệt một bản guitar mộc buồn với một bản synth buồn. Đoạn preview
30 giây của Spotify còn phục vụ được (phủ 100%), nên lấy được tín hiệu thật.

Đặc trưng trích ra (133 chiều), đều là chuẩn trong phân loại nhạc:
    MFCC 20 + delta-MFCC 20   âm sắc và biến thiên âm sắc
    chroma 12                 nội dung hoà âm
    spectral contrast 7       khoảng cách đỉnh–đáy phổ (độ "trong" của tiếng)
    centroid/rolloff/bandwidth/flatness/ZCR/RMS   độ sáng, độ ồn, độ to
    tempo + onset strength    nhịp

Mỗi nhóm lấy cả mean và std qua thời gian: std mang thông tin bài có đổi sắc thái
giữa chừng hay không, thứ mà một con số trung bình che mất.

KHÔNG dùng `tags` ở bất kỳ đâu (tag là nguồn sinh nhãn -> rò rỉ).

Chạy:
    python -m src.mood.audio_features --n 2000          # tải + trích
    python -m src.mood.audio_features --n 2000 --skip-download
"""
from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR, SEED

warnings.filterwarnings("ignore")

MOOD_ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = MOOD_ROOT / "data" / "audio_previews"
SR = 22050


def feature_names() -> list[str]:
    names = []
    for group, n in [("mfcc", 20), ("dmfcc", 20), ("chroma", 12), ("contrast", 7)]:
        names += [f"{group}_mean_{i}" for i in range(n)]
        names += [f"{group}_std_{i}" for i in range(n)]
    for s in ["centroid", "rolloff", "bandwidth", "flatness", "zcr", "rms", "onset"]:
        names += [f"{s}_mean", f"{s}_std"]
    names.append("tempo_est")
    return names


def extract(path: Path) -> np.ndarray | None:
    """133 đặc trưng từ một file mp3. Trả về None nếu file hỏng."""
    import librosa
    try:
        y, sr = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    if y.size < sr:                       # dưới 1 giây -> coi như hỏng
        return None

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    power = S ** 2
    mel_db = librosa.power_to_db(librosa.feature.melspectrogram(S=power, sr=sr))
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=20)

    out: list[float] = []
    for M in [mfcc, librosa.feature.delta(mfcc),
              librosa.feature.chroma_stft(S=S, sr=sr),
              librosa.feature.spectral_contrast(S=S, sr=sr)]:
        out += list(M.mean(axis=1)) + list(M.std(axis=1))
    onset = librosa.onset.onset_strength(S=mel_db, sr=sr)
    for f in [librosa.feature.spectral_centroid(S=S, sr=sr),
              librosa.feature.spectral_rolloff(S=S, sr=sr),
              librosa.feature.spectral_bandwidth(S=S, sr=sr),
              librosa.feature.spectral_flatness(S=S),
              librosa.feature.zero_crossing_rate(y),
              librosa.feature.rms(S=S),
              onset]:
        out += [float(np.mean(f)), float(np.std(f))]
    out.append(float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset, sr=sr))[0]))
    return np.asarray(out, dtype=np.float32)


def _grab(job: tuple[str, str]) -> tuple[str, bool]:
    """Tải một preview. Bỏ qua nếu đã có."""
    import urllib.request
    tid, url = job
    dest = AUDIO_DIR / f"{tid}.mp3"
    if dest.exists() and dest.stat().st_size > 10_000:
        return (tid, True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "music-mood-research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        if len(data) < 10_000:
            return (tid, False)
        dest.write_bytes(data)
        return (tid, True)
    except Exception:
        return (tid, False)


def _extract_one(tid: str) -> tuple[str, np.ndarray | None]:
    return (tid, extract(AUDIO_DIR / f"{tid}.mp3"))


def sample_tracks(n: int, seed: int = SEED) -> pd.DataFrame:
    """Mẫu bài ĐÃ CÓ nhãn tag, trong catalogue chính thức, có link nghe."""
    from .io import RAW_DIR
    from .labeling import LABELS_PARQUET
    from .splits import load_part
    lab = pd.read_parquet(LABELS_PARQUET)
    mi = pd.read_csv(RAW_DIR / "Music_Info.csv")
    mi.columns = [c.lstrip("﻿") for c in mi.columns]
    cat = set(load_part("train")["track_id"].unique())
    d = (lab[lab["label_status"] == "labeled"]
         .merge(mi[["track_id", "name", "artist", "spotify_preview_url"]], on="track_id"))
    d = d[d["track_id"].isin(cat) & d["spotify_preview_url"].notna()].reset_index(drop=True)
    if n and n < len(d):
        rng = np.random.default_rng(seed)
        d = d.iloc[np.sort(rng.choice(len(d), size=n, replace=False))].reset_index(drop=True)
    return d


def catalogue_tracks() -> pd.DataFrame:
    """MỌI bài trong catalogue chính thức có link nghe — KHÔNG đòi có nhãn tag.

    Khác `sample_tracks`: bộ phân loại sản xuất phải dự đoán cho cả catalogue, nên
    đặc trưng âm thanh cũng phải phủ cả catalogue, kể cả bài không có nhãn tag.
    """
    from .io import RAW_DIR
    from .splits import load_part
    mi = pd.read_csv(RAW_DIR / "Music_Info.csv")
    mi.columns = [c.lstrip("\ufeff") for c in mi.columns]
    cat = load_part("train")["track_id"].unique()
    d = (pd.DataFrame({"track_id": cat})
         .merge(mi[["track_id", "name", "artist", "spotify_preview_url"]], on="track_id"))
    return d[d["spotify_preview_url"].notna()].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="M1 — trích đặc trưng từ tín hiệu âm thanh thật của preview 30 giây.")
    parser.add_argument("--n", type=int, default=2000, help="số bài (0 = tất cả bài có nhãn)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--download-workers", type=int, default=16)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--catalogue", action="store_true",
                        help="lấy cả catalogue thay vì mẫu bài có nhãn (cho bản sản xuất)")
    parser.add_argument("--chi-tai", action="store_true",
                        help="chỉ tải mp3, không trích librosa (khi chỉ cần embedding)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    d = catalogue_tracks() if args.catalogue else sample_tracks(args.n)
    out = args.out or PROCESSED_DIR / f"audio_features_{len(d)}.parquet"
    if args.catalogue:
        print(f"Catalogue: {len(d):,} bài có link nghe (không đòi nhãn tag)")
    else:
        print(f"Mẫu: {len(d):,} bài đã có nhãn tag, trong catalogue, có link nghe")

    if not args.skip_download:
        jobs = list(zip(d["track_id"], d["spotify_preview_url"]))
        ok = 0
        with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
            for i, (_, good) in enumerate(pool.map(_grab, jobs), 1):
                ok += good
                if i % 200 == 0 or i == len(jobs):
                    print(f"  tải {i}/{len(jobs)} | thành công {ok}", flush=True)
        print(f"Tải xong: {ok}/{len(jobs)} bài\n")

    have = [t for t in d["track_id"] if (AUDIO_DIR / f"{t}.mp3").exists()]
    if args.chi_tai:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"track_id": have}).to_parquet(out, index=False)
        print(f"Chỉ tải: {len(have):,} bài có mp3 -> {out}")
        return
    print(f"Trích đặc trưng cho {len(have):,} bài ({args.workers} tiến trình)...")
    rows, fails = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (tid, vec) in enumerate(pool.map(_extract_one, have, chunksize=8), 1):
            if vec is None:
                fails += 1
            else:
                rows.append((tid, vec))
            if i % 200 == 0 or i == len(have):
                print(f"  {i}/{len(have)} | hỏng {fails}", flush=True)

    names = feature_names()
    feats = pd.DataFrame([r[1] for r in rows], columns=names)
    feats.insert(0, "track_id", [r[0] for r in rows])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    print(f"\n{len(feats):,} bài × {len(names)} đặc trưng -> {out.relative_to(MOOD_ROOT)}")
    if fails:
        print(f"{fails} file hỏng, đã bỏ qua.")


if __name__ == "__main__":
    main()
