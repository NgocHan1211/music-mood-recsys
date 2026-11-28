"""Export the checked-in mood sample as a self-contained browser dataset."""

import csv
import json
from pathlib import Path


DEMO = Path(__file__).resolve().parent
ANNOTATION = DEMO.parent / "mood-model" / "annotation"


def read_csv(name):
    with (ANNOTATION / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def main():
    previews = {
        row["item_id"]: row for row in read_csv("mood_gold_blind.csv")
    }
    tracks = []
    for row in read_csv("KEY_KHONG_MO_TRUOC_KHI_GAN.csv"):
        audio = previews[row["item_id"]]
        tracks.append({
            "id": row["track_id"],
            "title": audio["ten_bai"],
            "artist": audio["nghe_si"],
            "preview": audio["link_nghe_30s"],
            "spotify": audio["link_spotify"],
            "v": float(row["valence"]),
            "e": float(row["energy"]),
            "mood": row["mood_pred"],
            "confidence": float(row["mood_confidence"]),
            "tags": [tag.strip() for tag in row["tags"].split(",") if tag.strip()],
        })
    with (DEMO / "catalogue.js").open("w", encoding="utf-8", newline="\n") as output:
        output.write("globalThis.musicCatalogue = [\n")
        output.write(",\n".join(json.dumps(track, ensure_ascii=True) for track in tracks))
        output.write("\n];\n")


if __name__ == "__main__":
    main()
