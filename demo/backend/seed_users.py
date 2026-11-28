"""Add synthetic demo accounts and listening history to the local database."""

import argparse
from pathlib import Path
from random import Random

from .db import connect, initialize, password_hash
from .model import Recommender, sample_catalogue, synthetic_history

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "processed" / "moodwave.sqlite3"
DEMO_PASSWORD = "MoodwaveDemo2026!"


def seed_users(path, count):
    tracks = sample_catalogue()
    initialize(path, [Recommender.public_track(track) for track in tracks])
    histories = synthetic_history([track["id"] for track in tracks])
    generated = histories.groupby("user_id")
    random = Random(42)
    created = plays = 0
    with connect(path) as db:
        for index in range(count):
            email = f"demo{index + 1:02d}@moodwave.test"
            history = generated.get_group(f"u{index}")
            events = [
                (track, f"-{random.randint(5, 6 * 24 * 60)} minutes")
                for track, playcount in history[["track_id", "playcount"]].itertuples(index=False, name=None)
                for _ in range(playcount)
            ]
            insert = db.execute("""
                INSERT INTO users(email, password) VALUES (?, ?) ON CONFLICT(email) DO NOTHING
            """, (email, password_hash(DEMO_PASSWORD)))
            if insert.rowcount == 0:
                continue
            db.executemany("""
                INSERT INTO plays(user_id, track_id, played_at)
                VALUES (?, ?, datetime('now', ?))
            """, ((insert.lastrowid, track, offset) for track, offset in events))
            created += 1
            plays += len(events)
    return created, plays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--users", type=int, default=20, choices=range(1, 241), metavar="1..240")
    args = parser.parse_args()
    users, plays = seed_users(args.db, args.users)
    print(f"Added {users} demo accounts and {plays} listening events.")
    print(f"Login: demo01@moodwave.test / {DEMO_PASSWORD}")


if __name__ == "__main__":
    main()
