"""Test chặn lỗi đã mắc 30/11: đổi hồ sơ tâm trạng chỉ ở MỘT chỗ.

`--track-mood` ban đầu chỉ truyền cho `load_mood_profiles`, nhưng `mood_scores` và
`user_mood_target` đọc qua cache `_profile_arrays` vốn gọi `load_mood_profiles()`
không tham số. Kết quả: A2 dựng tập ứng viên theo nhãn MỚI mà xếp hạng bằng điểm
nhãn CŨ — lẫn hai cấu hình và không báo lỗi gì.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.mood import api
from src.mood.config import GROUPS

PROB_COLS = [f"p_{g}" for g in GROUPS]


@pytest.fixture(autouse=True)
def _tra_lai_mac_dinh():
    yield
    api.use_profiles(None, None)


def _ho_so(tmp_path, ten: str, nhom_manh: str) -> "object":
    """Hồ sơ 3 bài, dồn hết xác suất vào `nhom_manh`."""
    n = 3
    d = pd.DataFrame({"track_id": [f"T{i}" for i in range(n)]})
    for g in GROUPS:
        d[f"p_{g}"] = 0.9 if g == nhom_manh else 0.1 / (len(GROUPS) - 1)
    d["mood_pred"] = nhom_manh
    d["mood_confidence"] = 0.9
    d["mood_source"] = "model"
    d["valence"] = [0.2, 0.5, 0.8]
    d["energy"] = [0.2, 0.5, 0.8]
    p = tmp_path / f"{ten}.parquet"
    d.to_parquet(p, index=False)
    return p


def test_use_profiles_doi_ca_mood_scores_khong_chi_load(tmp_path):
    """Đây là lỗi đã mắc: điểm xếp hạng phải đổi theo, không chỉ bảng hồ sơ."""
    p_vui = _ho_so(tmp_path, "vui", "vui")
    p_buon = _ho_so(tmp_path, "buon", "buon")

    api.use_profiles(p_vui)
    assert list(api.load_mood_profiles()["mood_pred"]) == ["vui"] * 3
    diem_vui = api.mood_scores(["T0", "T1", "T2"], 0.8, 0.8)

    api.use_profiles(p_buon)
    assert list(api.load_mood_profiles()["mood_pred"]) == ["buon"] * 3
    diem_buon = api.mood_scores(["T0", "T1", "T2"], 0.8, 0.8)

    assert not np.allclose(diem_vui, diem_buon), (
        "mood_scores vẫn dùng hồ sơ cũ — cache _profile_arrays chưa được xoá")


def test_active_profiles_bao_dung_file_dang_dung(tmp_path):
    p = _ho_so(tmp_path, "x", "vui")
    api.use_profiles(p)
    assert api.active_profiles() == p
    api.use_profiles(None)
    assert api.active_profiles().name == "track_mood.parquet"


def test_use_profiles_doi_duoc_tam_nhom(tmp_path):
    """Tâm nhóm học từ mood_pred nên phải đổi cùng hồ sơ, nếu không là lệch cấu hình."""
    goc = api.load_centroids()
    gia = {"centroids": {g: {"mean": [0.11, 0.22], "cov": [[0.01, 0], [0, 0.01]], "n": 10}
                         for g in GROUPS}}
    p = tmp_path / "tam.json"
    p.write_text(json.dumps(gia), encoding="utf-8")
    api.use_profiles(None, p)
    moi = api.load_centroids()
    assert moi["centroids"]["vui"]["mean"] == [0.11, 0.22]
    assert moi != goc


def test_tra_lai_mac_dinh_thi_doc_lai_file_chinh_thuc(tmp_path):
    p = _ho_so(tmp_path, "y", "cang_thang")
    api.use_profiles(p)
    assert len(api.load_mood_profiles()) == 3
    api.use_profiles(None)
    assert len(api.load_mood_profiles()) > 3      # file thật lớn hơn nhiều
