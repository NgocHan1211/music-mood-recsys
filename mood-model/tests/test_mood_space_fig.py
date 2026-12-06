"""Hình của mood_space phải đi theo --out, không ghi đè bản chính thức.

Lỗi đã mắc 6/12: `plot_mood_space` ghi ra `reports/figures/mood_space.png` bằng đường
dẫn cố định. Chạy `--out mood_centroids_ast.json` vẫn ghi đè hình của bản chính thức,
không báo gì — phải phục hồi bằng `git checkout`.
"""
from __future__ import annotations

from pathlib import Path

from src.mood.config import FIGURES_DIR
from src.mood.mood_space import fig_path_for


def test_ban_chinh_thuc_giu_ten_cu():
    """Không đổi hành vi mặc định: bản chính thức vẫn ra mood_space.png."""
    assert fig_path_for(Path("data/processed/mood_centroids.json")) \
        == FIGURES_DIR / "mood_space.png"


def test_cau_hinh_khac_ra_hinh_khac():
    assert fig_path_for("data/processed/mood_centroids_ast.json").name \
        == "mood_space_ast.png"
    assert fig_path_for("data/processed/mood_centroids_conghe.json").name \
        == "mood_space_conghe.png"


def test_ten_tuy_y_cung_khong_dung_ten_chinh_thuc():
    """Đây là điều kiện thật sự cần: KHÔNG cấu hình nào khác chiếm tên bản chính thức."""
    for ten in ["thu_nghiem.json", "abc.json", "mood_centroids_x.json",
                "/tmp/mood_centroids_k50.json"]:
        assert fig_path_for(ten).name != "mood_space.png", ten


def test_hinh_nam_trong_thu_muc_figures():
    """Dù --out trỏ đi đâu, hình vẫn vào reports/figures/."""
    assert fig_path_for("/tmp/ngoai/mood_centroids_ast.json").parent == FIGURES_DIR


def test_plot_nhan_duoc_duong_dan_rieng(tmp_path):
    """plot_mood_space tôn trọng out_png truyền vào."""
    import inspect
    from src.mood.mood_space import plot_mood_space
    sig = inspect.signature(plot_mood_space)
    assert "out_png" in sig.parameters
    assert sig.parameters["out_png"].default is None
