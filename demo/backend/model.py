"""Server-side ALS and mood scoring for the listening demo."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from demo.export_catalogue import read_csv
from src.models import ALS
from src.synthetic import make_synthetic

GROUPS = [
    ("vui", "Vui", .653, .643, .229, .195, .233),
    ("buon", "Buồn", .310, .589, .222, .265, .322),
    ("thu_gian", "Thư giãn", .402, .478, .249, .237, .430),
    ("nang_dong", "Năng động", .490, .795, .257, .169, .041),
    ("cang_thang", "Căng thẳng", .295, .876, .195, .163, -.004),
]
CODES = [group[0] for group in GROUPS]


def sample_catalogue():
    links = {row["item_id"]: row for row in read_csv("mood_gold_blind.csv")}
    return [{
        "id": row["track_id"], "title": row["name"], "artist": row["artist"],
        "preview": links[row["item_id"]]["link_nghe_30s"],
        "spotify": links[row["item_id"]]["link_spotify"],
        "v": float(row["valence"]), "e": float(row["energy"]),
        "mood": row["mood_pred"], "confidence": float(row["mood_confidence"]),
    } for row in read_csv("KEY_KHONG_MO_TRUOC_KHI_GAN.csv")]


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
        self.tracks = sample_catalogue()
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
            profiles = pd.read_parquet(profiles_path).set_index("track_id")
            columns = [f"p_{code}" for code in CODES]
            for track in self.tracks:
                row = profiles.loc[track["id"]]
                track.update(v=float(row.valence), e=float(row.energy),
                             mood=str(row.mood_pred), probabilities=row[columns].to_numpy(dtype=float))
        self.points = np.array([[self.track_by_id[i]["v"], self.track_by_id[i]["e"]] for i in self.ids])
        self.probabilities = np.array([self.probabilities_for(self.track_by_id[i]) for i in self.ids])
        means, covariances = [], []
        fitted = json.loads(Path(centroids_path).read_text(encoding="utf-8")) if centroids_path else None
        for code, _, v, e, sv, se, rho in GROUPS:
            cov = [[sv**2, rho*sv*se], [rho*sv*se, se**2]]
            group = fitted["centroids"][code] if fitted else {"mean": [v, e], "cov": cov}
            means.append(group["mean"])
            covariances.append(group["cov"])
        self.means = np.array(means)
        self.inverse = np.linalg.inv(covariances)
        self.scale = np.sqrt(np.linalg.det(covariances))
        self.presets = [
            {"id": code, "label": label, "v": float(v), "e": float(e)}
            for (code, label, *_), (v, e) in zip(GROUPS, self.means)
        ]
        self.factors = self.als.item_factors[[self.als.item_index[i] for i in self.ids]]

    @staticmethod
    def probabilities_for(track):
        if "probabilities" in track:
            return track["probabilities"]
        confidence = track["confidence"]
        return [confidence if code == track["mood"] else (1 - confidence) / 4 for code in CODES]

    def recommend(self, v, e, alpha, counts):
        target = np.array([v, e])
        delta = target - self.means
        density = np.exp(-.5 * np.einsum("ni,nij,nj->n", delta, self.inverse, delta)) / self.scale
        weights = density / density.sum()
        proximity = np.exp(-np.sum((self.points - target)**2, axis=1) / (2 * .15**2))
        mood = normalize(.6 * (self.probabilities @ weights) + .4 * proximity)
        personalized = bool(counts.keys() & self.als.item_index.keys())
        taste = normalize(self.factors @ self.als.fold_in(counts)) if personalized else np.zeros_like(mood)
        effective_alpha = alpha if personalized else 0
        scores = effective_alpha * taste + (1 - effective_alpha) * mood
        order = np.argsort(-scores, kind="stable")
        return {
            "target": GROUPS[int(np.argmax(weights))][1],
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
