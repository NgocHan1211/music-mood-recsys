"""Test cho M1/M2 — đặc trưng tín hiệu âm thanh và nhánh đa phương thức."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.mood.audio_features import extract, feature_names
from src.mood.config import GROUPS


def test_feature_names_dung_so_chieu():
    """20 MFCC + 20 delta + 12 chroma + 7 contrast, mỗi nhóm mean+std, rồi 7 cặp + tempo."""
    names = feature_names()
    assert len(names) == 2 * (20 + 20 + 12 + 7) + 2 * 7 + 1 == 133
    assert len(set(names)) == len(names), "tên đặc trưng bị trùng"
    assert names[-1] == "tempo_est"


def _wav(tmp_path, hz=440.0, seconds=3.0, sr=22050):
    import soundfile as sf
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    y = 0.3 * np.sin(2 * np.pi * hz * t)
    p = tmp_path / f"tone_{int(hz)}.wav"
    sf.write(p, y, sr)
    return p


def test_extract_tra_ve_dung_so_chieu(tmp_path):
    v = extract(_wav(tmp_path))
    assert v is not None
    assert v.shape == (133,)
    assert np.isfinite(v).all(), "có NaN hoặc inf trong đặc trưng"


def test_extract_phan_biet_hai_am_sac(tmp_path):
    """Hai tần số khác nhau phải cho đặc trưng khác nhau — nếu không là trích hỏng."""
    a = extract(_wav(tmp_path, hz=220.0))
    b = extract(_wav(tmp_path, hz=1760.0))
    assert not np.allclose(a, b)
    i = feature_names().index("centroid_mean")
    assert b[i] > a[i], "âm cao hơn phải có spectral centroid lớn hơn"


def test_extract_file_hong_tra_ve_none(tmp_path):
    p = tmp_path / "hong.mp3"
    p.write_bytes(b"khong phai audio")
    assert extract(p) is None


def test_extract_file_qua_ngan_tra_ve_none(tmp_path):
    assert extract(_wav(tmp_path, seconds=0.3)) is None


# --------------------------------------------------------------------------- #
# Bẫy của nhánh đồng-nghe trong M2: pool láng giềng phải loại hết bài của
# nghệ sĩ đang nằm trong fold kiểm tra.
# --------------------------------------------------------------------------- #

def test_loai_nghe_si_cua_fold_test_khoi_pool():
    pool_artist = np.array(["A", "A", "B", "C", "C", "D"])
    ban = {"A", "C"}
    keep = ~np.isin(pool_artist, list(ban))
    assert list(pool_artist[keep]) == ["B", "D"]


def test_fold_theo_nghe_si_khong_lan_giua_train_va_test():
    groups = pd.Series(["ns1"] * 4 + ["ns2"] * 4 + ["ns3"] * 4)
    X = np.zeros((12, 2))
    y = np.zeros(12)
    for tr, te in GroupKFold(n_splits=3).split(X, y, groups=groups):
        assert not (set(groups.iloc[tr]) & set(groups.iloc[te]))


def test_phieu_dong_nghe_moi_hang_tong_1():
    """Dạng đầu ra mà M2 nối vào ma trận đặc trưng."""
    V = np.array([[0.5, 0.2, 0.3, 0.0, 0.0], [0.0, 0.0, 0.0, 0.4, 0.6]])
    cols = [f"conghe_{g}" for g in GROUPS]
    d = pd.DataFrame(V, columns=cols)
    assert list(d.columns) == cols
    assert d.sum(axis=1).round(6).eq(1.0).all()
