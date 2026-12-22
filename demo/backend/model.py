"""Server-side ALS and mood scoring for the listening demo.

Mặc định danh mục chạy bằng **nhãn gold v2** — tọa độ (valence, energy) do người
nghe chấm, gộp và phán quyết theo hướng dẫn mục 5. Truyền `--mood-profiles` để đổi
sang hồ sơ máy (`track_mood.parquet`), dùng khi muốn đối chiếu người với máy; lưu ý
hai cột `valence`/`energy` trong file đó là đặc trưng gốc của Spotify, không phải
kết quả của mô hình nhóm.
"""

import numpy as np
import pandas as pd

from demo.export_catalogue import CENTROIDS, GROUPS as CODES, doc_tam_nhom, dung_danh_muc
from src.models import ALS
from src.synthetic import make_synthetic

NHAN = {
    "vui": "Vui", "buon": "Buồn", "thu_gian": "Thư giãn",
    "nang_dong": "Năng động", "cang_thang": "Căng thẳng",
}


def sample_catalogue(centroids_path=None):
    """180 bài kèm tọa độ gold v2 và vector xác suất 5 nhóm."""
    tam, _ = doc_tam_nhom(centroids_path or CENTROIDS)
    tracks, _ = dung_danh_muc(tam)
    return tracks


def normalize(scores):
    span = np.ptp(scores)
    return (scores - scores.min()) / span if span else np.zeros_like(scores)


def synthetic_history(ids):
    interactions = make_synthetic(n_users=240, n_items=len(ids))
    interactions["track_id"] = interactions["track_id"].map({
        f"t{i}": track_id for i, track_id in enumerate(ids)
    })
    return interactions


class Recommender:
    def __init__(self, model_path=None, profiles_path=None, centroids_path=None):
        tam, nguon_tam = doc_tam_nhom(centroids_path or CENTROIDS)
        self.tracks, _ = dung_danh_muc(tam)
        self.mood_source = "tọa độ nhãn gold v2 (người nghe chấm)"
        ids = [track["id"] for track in self.tracks]
        if model_path:
            self.als = ALS.load(model_path)
            self.source = "ALS từ artifact huấn luyện"
        else:
            interactions = synthetic_history(ids)
            self.als = ALS(factors=32, weighting="binary", iterations=8).fit(interactions)
            self.source = "ALS huấn luyện trên lịch sử mô phỏng"
        self.track_by_id = {track["id"]: track for track in self.tracks}
        self.ids = sorted(self.track_by_id.keys() & self.als.item_index.keys())
        if not self.ids:
            raise ValueError("Mô hình ALS không có bài nào trùng danh mục demo.")
        if profiles_path:
            # Đổi ngược về số của máy để đối chiếu. Ghi đè cả tọa độ lẫn xác suất,
            # nếu không sẽ thành nửa người nửa máy và không đọc được kết quả.
            profiles = pd.read_parquet(profiles_path).set_index("track_id")
            columns = [f"p_{code}" for code in CODES]
            for track in self.tracks:
                row = profiles.loc[track["id"]]
                track.update(v=float(row.valence), e=float(row.energy),
                             mood=str(row.mood_pred),
                             p=row[columns].to_numpy(dtype=float).tolist())
            self.mood_source = "hồ sơ máy track_mood.parquet (valence/energy gốc Spotify)"
        self.points = np.array([[self.track_by_id[i]["v"], self.track_by_id[i]["e"]] for i in self.ids])
        self.probabilities = np.array([self.track_by_id[i]["p"] for i in self.ids])
        self.means = np.array([tam[code][0] for code in CODES])
        covariances = [tam[code][1] for code in CODES]
        self.inverse = np.linalg.inv(covariances)
        self.scale = np.sqrt(np.linalg.det(covariances))
        self.centroid_source = nguon_tam
        self.presets = [
            {"id": code, "label": NHAN[code], "v": float(v), "e": float(e)}
            for code, (v, e) in zip(CODES, self.means)
        ]
        self.factors = self.als.item_factors[[self.als.item_index[i] for i in self.ids]]

    def slider_weights(self, v, e):
        """Điểm thanh kéo -> trọng số 5 nhóm, giống `api.slider_to_mood`."""
        delta = np.array([v, e]) - self.means
        density = np.exp(-.5 * np.einsum("ni,nij,nj->n", delta, self.inverse, delta)) / self.scale
        return density / density.sum()

    def mood_scores(self, v, e, weights=None):
        """Độ hợp tâm trạng THÔ trong [0, 1], giống `api.mood_scores` (lam = 0,6).

        Chưa chuẩn hóa: `recommend` chuẩn hóa vì còn trộn với điểm gu, còn
        `journey` thì không, đúng như `src/mood/journey.py` làm.
        """
        if weights is None:
            weights = self.slider_weights(v, e)
        target = np.array([v, e])
        proximity = np.exp(-np.sum((self.points - target)**2, axis=1) / (2 * .15**2))
        return .6 * (self.probabilities @ weights) + .4 * proximity

    def journey(self, start, end, steps):
        """Playlist chuyển dần tâm trạng (T7) — cùng thuật toán `src/mood/journey.py`.

        Nội suy tuyến tính start -> end gồm cả hai đầu mút; mỗi điểm lấy bài có
        `mood_score` cao nhất **chưa dùng**. Không trộn điểm gu: bước T7 trong
        module cũng chỉ xếp theo tâm trạng.

        Cố tình KHÔNG trả tọa độ từng bài. Đó là `v_gold`/`e_gold`, tức đáp án của
        vòng gán nhãn đang chạy; chỉ trả điểm mục tiêu, vốn suy được từ tâm nhóm
        mà `/api/session` đã công khai.
        """
        if not 2 <= steps <= len(self.ids):
            raise ValueError(f"steps phải nằm trong 2..{len(self.ids)}")
        used, buoc = set(), []
        for i in range(steps):
            t = i / (steps - 1)
            v = start[0] + (end[0] - start[0]) * t
            e = start[1] + (end[1] - start[1]) * t
            scores = self.mood_scores(v, e)
            for pos in np.argsort(-scores, kind="stable"):
                track_id = self.ids[int(pos)]
                if track_id in used:
                    continue
                used.add(track_id)
                buoc.append({
                    "step": i + 1,
                    "target_v": round(float(v), 4),
                    "target_e": round(float(e), 4),
                    "mood_score": round(float(scores[pos]), 4),
                    **self.public_track(self.track_by_id[track_id]),
                })
                break
        return {"steps": buoc}

    def recommend(self, v, e, alpha, counts):
        weights = self.slider_weights(v, e)
        mood = normalize(self.mood_scores(v, e, weights))
        personalized = bool(counts.keys() & self.als.item_index.keys())
        taste = normalize(self.factors @ self.als.fold_in(counts)) if personalized else np.zeros_like(mood)
        effective_alpha = alpha if personalized else 0
        scores = effective_alpha * taste + (1 - effective_alpha) * mood
        order = np.argsort(-scores, kind="stable")
        return {
            "target": NHAN[CODES[int(np.argmax(weights))]],
            "personalized": personalized,
            "tracks": [
                {**self.public_track(self.track_by_id[self.ids[i]]),
                 "mood_score": round(float(mood[i]), 4), "taste_score": round(float(taste[i]), 4)}
                for i in order[:12]
            ],
        }

    @staticmethod
    def public_track(track):
        return {key: track[key] for key in ("id", "title", "artist", "preview", "spotify", "mood")}
