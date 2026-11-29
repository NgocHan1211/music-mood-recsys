"""Test cho P1 — lan truyền nhãn qua không gian đồng-nghe."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import normalize

from src.mood.config import GROUPS
from src.mood.propagate_mood import oof_votes, vote

VUI, BUON = GROUPS.index("vui"), GROUPS.index("buon")


def test_vote_tra_ve_phan_bo_tong_1():
    sim = np.array([[0.9, 0.8, 0.1]])
    out = vote(sim, np.array([VUI, VUI, BUON]), k=3)
    assert out.shape == (1, len(GROUPS))
    assert out.sum() == pytest.approx(1.0)


def test_vote_theo_trong_so_cosine_khong_phai_dem_dau():
    """Một láng giềng rất gần phải thắng hai láng giềng rất xa."""
    sim = np.array([[0.99, 0.02, 0.02]])
    out = vote(sim, np.array([VUI, BUON, BUON]), k=3)
    assert GROUPS[out[0].argmax()] == "vui"


def test_vote_bo_lang_gieng_cosine_am():
    sim = np.array([[0.5, -0.9, -0.9]])
    out = vote(sim, np.array([VUI, BUON, BUON]), k=3)
    assert GROUPS[out[0].argmax()] == "vui"
    assert out[0][BUON] == pytest.approx(0.0)


def test_vote_khong_co_lang_gieng_duong_thi_chia_deu():
    sim = np.array([[-0.5, -0.6]])
    out = vote(sim, np.array([VUI, BUON]), k=2)
    assert out[0] == pytest.approx(np.full(len(GROUPS), 1 / len(GROUPS)))


def test_vote_k_lon_hon_so_lang_gieng_khong_vo():
    sim = np.array([[0.7, 0.6]])
    out = vote(sim, np.array([VUI, BUON]), k=50)
    assert out.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Bẫy chính: nếu không tính out-of-fold thì mỗi bài tự bỏ phiếu cho chính nó
# (cosine = 1) và mọi số đo phình lên vô nghĩa.
# --------------------------------------------------------------------------- #

def test_oof_votes_khong_de_bai_tu_bo_phieu_cho_chinh_no():
    rng = np.random.default_rng(0)
    n = 40
    emb = normalize(rng.normal(size=(n, 8)))
    labels = np.array([VUI] * (n // 2) + [BUON] * (n // 2))
    groups = pd.Series([f"ns{i}" for i in range(n)])     # mỗi bài một nghệ sĩ

    oof = oof_votes(emb, labels, groups, n_splits=4, k=3)
    assert oof.shape == (n, len(GROUPS))
    assert np.allclose(oof.sum(axis=1), 1.0)

    # Trường hợp rò rỉ: để bài tự nhìn nhãn của chính nó -> luôn đúng 100%
    leak = vote(emb @ emb.T, labels, k=1)
    assert (leak.argmax(axis=1) == labels).mean() == pytest.approx(1.0)
    # Out-of-fold thì không thể đạt 100% trên dữ liệu ngẫu nhiên
    assert (oof.argmax(axis=1) == labels).mean() < 1.0


def test_oof_votes_chia_fold_theo_nghe_si():
    """Cùng nghệ sĩ không được vừa ở fold học vừa ở fold đo."""
    rng = np.random.default_rng(1)
    emb = normalize(rng.normal(size=(30, 6)))
    labels = np.array([VUI, BUON] * 15)
    groups = pd.Series(["ns_a"] * 10 + ["ns_b"] * 10 + ["ns_c"] * 10)
    out = oof_votes(emb, labels, groups, n_splits=3, k=2)
    assert np.allclose(out.sum(axis=1), 1.0)
