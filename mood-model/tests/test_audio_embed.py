"""Test cho embedding âm thanh pre-trained.

Không nạp mô hình thật (nặng, cần mạng). Kiểm phần logic quanh mô hình — chỗ dễ sai
mà sai thì làm hỏng tính so sánh được giữa các nhánh.
"""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from src.mood import audio_embed as ae


def _viet_mp3_gia(tmp_path, giay: float, sr: int = 44100):
    """Ghi file wav (librosa đọc được) đặt đuôi .mp3 cho đúng quy ước đặt tên."""
    p = tmp_path / "bai.mp3"
    y = np.sin(2 * np.pi * 440 * np.arange(int(giay * sr)) / sr).astype(np.float32)
    sf.write(p, y, sr, format="WAV")
    return p


def test_cat_dung_so_cua_so_va_dung_do_dai(tmp_path):
    p = _viet_mp3_gia(tmp_path, 30.0)
    w = ae.load_windows(p, 16000)
    assert len(w) == ae.N_WINDOWS
    assert all(len(x) == int(ae.WINDOW_S * 16000) for x in w)


def test_cua_so_cuoi_ket_thuc_dung_cuoi_doan(tmp_path):
    """Nếu không thì 10 giây cuối của bài không bao giờ được nhìn tới."""
    sr = 16000
    p = _viet_mp3_gia(tmp_path, 30.0)
    import librosa
    y, _ = librosa.load(p, sr=sr, mono=True)
    w = ae.load_windows(p, sr)
    need = int(ae.WINDOW_S * sr)
    assert np.allclose(w[-1], y[len(y) - need:], atol=1e-5)
    assert np.allclose(w[0], y[:need], atol=1e-5)


def test_cac_cua_so_khac_nhau(tmp_path):
    p = _viet_mp3_gia(tmp_path, 30.0)
    w = ae.load_windows(p, 16000)
    assert not np.allclose(w[0], w[1])


def test_file_ngan_hon_mot_cua_so_thi_dem_khong(tmp_path):
    p = _viet_mp3_gia(tmp_path, 4.0)
    w = ae.load_windows(p, 16000)
    assert len(w) == ae.N_WINDOWS
    assert all(len(x) == int(ae.WINDOW_S * 16000) for x in w)
    assert w[0][-1] == pytest.approx(0.0)        # phần đuôi là số 0 đệm vào


def test_file_duoi_mot_giay_bi_bo(tmp_path):
    p = _viet_mp3_gia(tmp_path, 0.5)
    assert ae.load_windows(p, 16000) is None


def test_file_hong_tra_ve_none(tmp_path):
    p = tmp_path / "hong.mp3"
    p.write_bytes(b"day khong phai audio")
    assert ae.load_windows(p, 16000) is None


def test_moi_mo_hinh_co_du_cau_hinh():
    for ten, (hf_id, sr, kind) in ae.MODELS.items():
        assert hf_id and isinstance(sr, int) and sr > 0
        assert kind in {"clap", "ast", "wav2vec2"}


def test_khong_mo_hinh_nao_can_trust_remote_code():
    """MERT bị loại vì lý do này — test chặn ai đó thêm lại mô hình đòi code lạ."""
    assert "m-a-p/MERT" not in " ".join(v[0] for v in ae.MODELS.values())


def test_ten_file_embedding_tach_theo_mo_hinh_va_co_mau():
    a, b = ae.emb_path("ast", 2000), ae.emb_path("clap", 2000)
    assert a != b and a.name.endswith(".parquet")
    assert ae.emb_path("ast", 2000) != ae.emb_path("ast", 500)


def test_pick_device_tra_ve_thiet_bi_hop_le():
    assert ae.pick_device() in {"mps", "cuda", "cpu"}
