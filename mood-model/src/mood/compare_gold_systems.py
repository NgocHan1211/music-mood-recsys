"""Chấm bốn hệ nhãn máy bằng nhãn gold do người nghe gán (T2 / T4 / L1 × 2).

Vì sao cần module riêng, không gộp vào `compare_label_systems.py`: module kia chỉ đo
**các hệ máy khớp nhau tới đâu**, và chính nó ghi rằng không hệ nào làm trọng tài được:

    "Lệch nhau chỉ khoanh được vùng có vấn đề, KHÔNG nói được hệ nào sai.
     Muốn biết hệ nào sai thì phải có nhãn người."

Thêm nữa, T2 chỉ tồn tại ở bài **có** tag cảm xúc còn T4-mô-hình chỉ tồn tại ở bài
**không** có tag — hai hệ loại trừ nhau theo thiết kế, nên không có tập bài chung để
so. Nhãn gold v2 phủ cả 180 bài nên lần đầu có một thước đo chung cho cả hai.

Cách chấm (cố ý KHÔNG quy gold về nhóm bằng argmax):
    Quy gold về nhóm rồi so nhãn-với-nhãn thì mất gần hết thông tin: tọa độ gold nén
    về giữa thang nên argmax dồn 65/180 bài vào `thu_gian` và chỉ còn 9 bài `buon`,
    60,6% bài đổi nhóm so với nhãn máy (RESULTS mục 45.3). Thay vào đó giữ gold ở dạng
    liên tục làm thước: mỗi hệ dự đoán nhóm m thì quy nhóm đó về **tâm** của nó, rồi
    hỏi tâm ấy đoán tọa độ người chấm tốt tới đâu (Spearman + MAE). Gold được dùng ở
    đúng độ phân giải nó có.

Cảnh báo bắt buộc đọc kèm kết quả: vòng 2 chỉ **trục energy đạt** (κw 0,618); trục
valence KHÔNG đạt (κw 0,348) và đang được chấm lại ở vòng 3. Mọi số trên trục valence
trong báo cáo này chỉ là chỉ báo, không phải kết luận (RESULTS mục 43.8).

Chạy:
    python -m src.mood.compare_gold_systems
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

from .compare_label_systems import SYSTEMS, UNKNOWN, load_table
from .config import GROUPS, PROCESSED_DIR
from .mood_space import group_probabilities

MOOD_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_DIR = MOOD_ROOT / "annotation"
TRUC = {"valence": "v_gold", "energy": "e_gold"}


def doc_gold(duong_dan: Path) -> pd.DataFrame:
    """Nhãn gold v2: `track_id` + tọa độ [0, 1] của hai trục."""
    gold = pd.read_csv(duong_dan, dtype=str)
    thieu = {"track_id", *TRUC.values()} - set(gold.columns)
    if thieu:
        raise ValueError(f"{duong_dan.name} thiếu cột: {sorted(thieu)}")
    for cot in TRUC.values():
        gold[cot] = pd.to_numeric(gold[cot], errors="coerce")
    return gold[["track_id", *TRUC.values()]].dropna()


def doc_tam_nhom(duong_dan: Path) -> dict[str, tuple[float, float]]:
    """Tâm (valence, energy) của từng nhóm, từ `mood_centroids.json`."""
    import json
    fitted = json.loads(Path(duong_dan).read_text(encoding="utf-8"))
    return {g: (float(fitted["centroids"][g]["mean"][0]),
                float(fitted["centroids"][g]["mean"][1])) for g in GROUPS}


def co_nhan(cot: pd.Series) -> pd.Series:
    """Bài mà hệ này thật sự dám gán nhãn (bỏ rỗng và `khong_ro`)."""
    return cot.notna() & cot.ne("") & cot.ne(UNKNOWN)


def cham_mot_he(bang: pd.DataFrame, he: str, tam: dict) -> list[dict]:
    """Tâm nhóm mà hệ `he` dự đoán đoán tọa độ người chấm tốt tới đâu."""
    ok = co_nhan(bang[he])
    rows = []
    for i, (truc, cot_gold) in enumerate(TRUC.items()):
        phu = ok & bang[cot_gold].notna()
        n = int(phu.sum())
        if n < 10:
            rows.append({"hệ": SYSTEMS[he][0], "đầu vào": SYSTEMS[he][1], "trục": truc,
                         "n": n, "spearman": np.nan, "p": np.nan, "mae": np.nan,
                         "lệch_tb": np.nan})
            continue
        suy = bang.loc[phu, he].map(lambda g: tam[g][i]).to_numpy(dtype=float)
        that = bang.loc[phu, cot_gold].to_numpy(dtype=float)
        rho, p = spearmanr(suy, that)
        rows.append({
            "hệ": SYSTEMS[he][0], "đầu vào": SYSTEMS[he][1], "trục": truc, "n": n,
            "spearman": float(rho), "p": float(p),
            "mae": float(np.abs(suy - that).mean()),
            "lệch_tb": float((suy - that).mean()),
        })
    return rows


def tach_nhom(bang: pd.DataFrame, he: str) -> list[dict]:
    """Hệ này có tách được các nhóm trên thang gold không (Kruskal-Wallis)."""
    ok = co_nhan(bang[he])
    rows = []
    for truc, cot_gold in TRUC.items():
        phu = ok & bang[cot_gold].notna()
        cum = [g[cot_gold].to_numpy(dtype=float)
               for _, g in bang[phu].groupby(bang.loc[phu, he]) if len(g) >= 2]
        if len(cum) < 2:
            rows.append({"hệ": SYSTEMS[he][0], "trục": truc, "số_nhóm": len(cum),
                         "kruskal_H": np.nan, "p": np.nan})
            continue
        H, p = kruskal(*cum)
        rows.append({"hệ": SYSTEMS[he][0], "trục": truc, "số_nhóm": len(cum),
                     "kruskal_H": float(H), "p": float(p)})
    return rows


def bang_trung_binh(bang: pd.DataFrame, he: str, tam: dict) -> pd.DataFrame:
    """Trung bình tọa độ gold của các bài mà hệ này xếp vào từng nhóm."""
    ok = co_nhan(bang[he])
    rows = []
    for nhom, g in bang[ok].groupby(bang.loc[ok, he]):
        if nhom not in tam:
            continue
        rows.append({
            "nhóm": nhom, "n": len(g),
            "tâm_valence": round(tam[nhom][0], 3),
            "gold_valence": round(float(g["v_gold"].mean()), 3),
            "tâm_energy": round(tam[nhom][1], 3),
            "gold_energy": round(float(g["e_gold"].mean()), 3),
        })
    return pd.DataFrame(rows).sort_values("gold_energy")


def thu_tu_nhom(bang: pd.DataFrame, he: str, tam: dict) -> list[dict]:
    """Hệ này có xếp đúng THỨ TỰ năm nhóm trên thang gold không.

    Phép đo thô hơn Spearman từng bài nhưng trả lời câu khác và quan trọng hơn: định
    nghĩa năm nhóm có thật không. Nếu tâm nhóm nói `thu_gian` nhẹ hơn `cang_thang` mà
    người nghe cũng chấm đúng chiều đó, thì nhóm là thứ có thật trên tai người, kể cả
    khi từng bài lệch nhiều. ρ = +1 nghĩa là trùng thứ tự hoàn toàn.
    """
    tb = bang_trung_binh(bang, he, tam)
    rows = []
    for truc in TRUC:
        if len(tb) < 3:
            rows.append({"hệ": SYSTEMS[he][0], "trục": truc, "số_nhóm": len(tb),
                         "spearman_nhóm": np.nan})
            continue
        rho = spearmanr(tb[f"tâm_{truc}"], tb[f"gold_{truc}"]).statistic
        rows.append({"hệ": SYSTEMS[he][0], "trục": truc, "số_nhóm": len(tb),
                     "spearman_nhóm": float(rho)})
    return rows


def gold_thanh_nhom(bang: pd.DataFrame, tam_json: Path) -> pd.Series:
    """Nhóm suy từ tọa độ gold bằng argmax — CHỈ để báo kèm, không dùng làm thước.

    Xem docstring đầu file: argmax trên tọa độ nén làm lệch hẳn phân bố.
    """
    import json
    fitted = json.loads(Path(tam_json).read_text(encoding="utf-8"))
    return bang.apply(
        lambda r: max(group_probabilities(r["v_gold"], r["e_gold"], fitted).items(),
                      key=lambda kv: kv[1])[0], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=ANNOTATION_DIR / "mood_gold_v2.csv")
    parser.add_argument("--tracks-file", type=Path,
                        default=ANNOTATION_DIR / "KEY_KHONG_MO_TRUOC_KHI_GAN.csv")
    parser.add_argument("--centroids", type=Path,
                        default=PROCESSED_DIR / "mood_centroids.json")
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "gold_vs_systems.csv")
    args = parser.parse_args()

    tam = doc_tam_nhom(args.centroids)
    gold = doc_gold(args.gold)
    he_thong = load_table(args.tracks_file)
    bang = he_thong.merge(gold, on="track_id", how="inner")
    cot = [c for c in SYSTEMS if c in bang]

    print(f"\nBài có cả nhãn gold lẫn nhãn máy: {len(bang)}/{len(gold)}")
    print(f"Hệ nhãn có mặt: {', '.join(SYSTEMS[c][0] for c in cot)}")
    print("\n⚠️  Vòng 2 chỉ trục ENERGY đạt (κw 0,618). Trục VALENCE không đạt")
    print("    (κw 0,348) và đang chấm lại ở vòng 3 — số valence chỉ là chỉ báo.\n")

    print("-- Độ phủ trên tập gold --")
    for c in cot:
        ok = co_nhan(bang[c])
        print(f"  {SYSTEMS[c][0]:<22} ({SYSTEMS[c][1]:<9}) {int(ok.sum()):3d}/{len(bang)} bài")

    print("\n-- Tâm nhóm của mỗi hệ đoán tọa độ người chấm tốt tới đâu --")
    cham = pd.DataFrame([r for c in cot for r in cham_mot_he(bang, c, tam)])
    for truc in TRUC:
        phan = cham[cham["trục"] == truc].sort_values("spearman", ascending=False)
        print(f"\n  Trục {truc}:")
        print(phan.drop(columns="trục").to_string(index=False, na_rep="—",
                                                  float_format=lambda x: f"{x:.4f}"))

    print("\n-- Thứ tự năm nhóm trên thang gold có đúng không --")
    thu_tu = pd.DataFrame([r for c in cot for r in thu_tu_nhom(bang, c, tam)])
    print(thu_tu.to_string(index=False, na_rep="—", float_format=lambda x: f"{x:+.3f}"))

    print("\n-- Có tách được các nhóm trên thang gold không --")
    tach = pd.DataFrame([r for c in cot for r in tach_nhom(bang, c)])
    print(tach.to_string(index=False, na_rep="—", float_format=lambda x: f"{x:.4f}"))

    for c in cot:
        tb = bang_trung_binh(bang, c, tam)
        if tb.empty:
            continue
        print(f"\n-- {SYSTEMS[c][0]}: trung bình gold theo nhóm dự đoán --")
        print(tb.to_string(index=False))

    print("\n-- Báo kèm: khớp nhãn với nhóm suy từ argmax trên tọa độ gold --")
    print("   (chỉ số tham khảo; argmax trên tọa độ nén làm lệch phân bố, mục 45.3)")
    bang["gold_nhom"] = gold_thanh_nhom(bang, args.centroids)
    for c in cot:
        ok = co_nhan(bang[c])
        if not ok.any():
            continue
        khop = float((bang.loc[ok, c] == bang.loc[ok, "gold_nhom"]).mean())
        print(f"  {SYSTEMS[c][0]:<22} n={int(ok.sum()):3d} | khớp {100*khop:5.1f}%")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([
        cham.assign(phep_do="tam_nhom_doan_toa_do_tung_bai"),
        thu_tu.rename(columns={"spearman_nhóm": "spearman"}).assign(phep_do="thu_tu_nam_nhom"),
        tach.assign(phep_do="kruskal_tach_nhom"),
    ], ignore_index=True).to_csv(args.out, index=False)
    # `relative_to` ném ValueError khi --out nằm ngoài repo hoặc là đường dẫn
    # tương đối; in đường dẫn tuyệt đối thay vì làm hỏng cả lần chạy.
    try:
        hien = args.out.resolve().relative_to(MOOD_ROOT)
    except ValueError:
        hien = args.out.resolve()
    print(f"\nĐã ghi: {hien}")


if __name__ == "__main__":
    main()
