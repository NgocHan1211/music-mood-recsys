"""Hai bản cài của cùng một công thức phải cho cùng kết quả.

Công thức tâm trạng tồn tại ba chỗ: `mood-model/src/mood/api.py` (bản chuẩn),
`demo/backend/model.py` (bản máy chủ) và `demo/ranking.js` (bản tĩnh chạy trong
trình duyệt). Hai bản của demo dễ trôi khỏi nhau nhất vì khác ngôn ngữ, nên chốt
lại ở đây. Bỏ qua nếu máy không có `node`.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
CATALOGUE = DEMO / "catalogue.js"

pytestmark = [
    pytest.mark.skipif(shutil.which("node") is None, reason="không có node"),
    pytest.mark.skipif(not CATALOGUE.exists(),
                       reason="chưa chạy demo/export_catalogue.py"),
    pytest.mark.skipif(not (ROOT / "mood-model" / "annotation" / "mood_gold_v2.csv").exists(),
                       reason="thiếu mood_gold_v2.csv"),
]

KICH_BAN = """
require("%s/catalogue.js");
require("%s/ranking.js");
const cat = globalThis.musicCatalogue, R = globalThis.moodRanking;
const g = Object.fromEntries(R.groups.map(x => [x.id, x]));
const ra = {};
// `node -e` không có đường dẫn script trong argv, nên lấy ba tham số cuối.
const [dau, cuoi, steps] = process.argv.slice(-3);
ra.journey = R.journey(cat, g[dau], g[cuoi], Number(steps))
  .map(s => ({ id: s.track.id, score: Number(s.score.toFixed(4)) }));
ra.recommend = R.recommend(cat, { v: 0.8, e: 0.8 }, new Set(), 0.5).map(x => x.track.id);
ra.tam = globalThis.musicCatalogueMeta.tam_nhom ? "that" : "lam_tron";
console.log(JSON.stringify(ra));
"""


@pytest.fixture(scope="module")
def ban_tinh():
    out = subprocess.run(
        ["node", "-e", KICH_BAN % (DEMO, DEMO), "--", "buon", "vui", "8"],
        capture_output=True, text=True, timeout=60, cwd=DEMO,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def ban_may_chu():
    from demo.backend.model import Recommender
    return Recommender()


def test_ban_tinh_dung_tam_nhom_that(ban_tinh):
    assert ban_tinh["tam"] == "that", "catalogue.js chưa nhúng tâm nhóm đã học"


def test_hanh_trinh_hai_ban_chon_cung_bai(ban_tinh, ban_may_chu):
    """Tọa độ gold là bội của 0,125 nên nhiều bài trùng điểm tuyệt đối.

    Cả hai bản phải phá hòa theo `id` tăng dần, nếu không cùng một cung sẽ ra hai
    playlist khác nhau.
    """
    diem = {p["id"]: (p["v"], p["e"]) for p in ban_may_chu.presets}
    py = ban_may_chu.journey(diem["buon"], diem["vui"], 8)["steps"]
    assert [b["id"] for b in py] == [b["id"] for b in ban_tinh["journey"]]


def test_diem_hanh_trinh_hai_ban_khop(ban_tinh, ban_may_chu):
    diem = {p["id"]: (p["v"], p["e"]) for p in ban_may_chu.presets}
    py = ban_may_chu.journey(diem["buon"], diem["vui"], 8)["steps"]
    for a, b in zip(py, ban_tinh["journey"]):
        assert a["mood_score"] == pytest.approx(b["score"], abs=2e-4)


def test_goi_y_hai_ban_cung_thu_tu_dau(ban_tinh, ban_may_chu):
    """Bản tĩnh trả 8 bài, bản máy chủ 12 — 8 bài đầu phải trùng thứ tự."""
    py = [t["id"] for t in ban_may_chu.recommend(0.8, 0.8, 0.0, {})["tracks"]]
    assert py[:len(ban_tinh["recommend"])] == ban_tinh["recommend"]
