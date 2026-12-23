"""Xuất danh mục demo từ nhãn gold v2 — tọa độ do người nghe chấm, không phải máy đoán.

Vì sao đổi nguồn: bản trước đọc `KEY_KHONG_MO_TRUOC_KHI_GAN.csv` rồi lấy `valence`
và `energy` ở đó. Hai cột ấy là **đặc trưng gốc của Spotify** (hợp đồng
`mood-model/docs/data_contracts.md`, mục `track_mood.parquet`: "giá trị gốc"), nên
bảng tâm trạng của demo chạy bằng số của Spotify chứ không phải kết quả của nhóm.
Nó còn kéo theo `mood_pred`, `mood_confidence` và `tags` — đúng những thứ phải che
với người gán nhãn.

Nay danh mục lấy `v_gold` và `e_gold` trong `annotation/mood_gold_v2.csv`: điểm 1–5
của hai người gán nhãn, đã gộp và phán quyết theo hướng dẫn mục 5, quy về [0, 1].
Xác suất 5 nhóm tính bằng chính hỗn hợp Gaussian của `mood_space.group_probabilities`
áp lên tọa độ người chấm, thay cho cách dựng lại `(1 - confidence) / 4` trước đây.

⚠️ File sinh ra chứa ĐÁP ÁN của vòng gán nhãn. Không gửi cho người đang gán nhãn và
không commit chừng nào vòng 3 chưa khóa sổ.

Chạy từ thư mục gốc của repo:
    python demo/export_catalogue.py
"""

import argparse
import csv
import json
import math
from pathlib import Path


DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
ANNOTATION = ROOT / "mood-model" / "annotation"
CENTROIDS = ROOT / "mood-model" / "data" / "processed" / "mood_centroids.json"

GROUPS = ["vui", "buon", "thu_gian", "nang_dong", "cang_thang"]

# Dự phòng khi chưa có `mood_centroids.json` (file nằm trong `data/`, bị git ignore).
# Số lấy từ `reports/RESULTS.md` mục T4; đã đối chiếu với bản JSON thật: tâm khớp tới
# 3 chữ số, hiệp phương sai lệch nhiều nhất 1,7e-4. Dùng bản thật khi có.
LAM_TRON = {
    "vui":        (0.653, 0.643, 0.229, 0.195, 0.233),
    "buon":       (0.310, 0.589, 0.222, 0.265, 0.322),
    "thu_gian":   (0.402, 0.478, 0.249, 0.237, 0.430),
    "nang_dong":  (0.490, 0.795, 0.257, 0.169, 0.041),
    "cang_thang": (0.295, 0.876, 0.195, 0.163, -0.004),
}


def read_csv(name, thu_muc=None):
    # Giải mặc định bên trong chứ không ở chữ ký hàm, để test đổi được `ANNOTATION`.
    thu_muc = Path(thu_muc) if thu_muc else ANNOTATION
    with (thu_muc / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def doc_tam_nhom(duong_dan=CENTROIDS):
    """Tâm và hiệp phương sai 5 nhóm, kèm tên nguồn để ghi vào file sinh ra."""
    if duong_dan and Path(duong_dan).exists():
        fitted = json.loads(Path(duong_dan).read_text(encoding="utf-8"))
        tam = {g: (fitted["centroids"][g]["mean"], fitted["centroids"][g]["cov"])
               for g in GROUPS}
        return tam, "mood_centroids.json"
    tam = {}
    for g, (v, e, sv, se, rho) in LAM_TRON.items():
        tam[g] = ([v, e], [[sv ** 2, rho * sv * se], [rho * sv * se, se ** 2]])
    return tam, "hằng số làm tròn trong RESULTS mục T4"


def xac_suat_nhom(valence, energy, tam):
    """Giống `mood_space.group_probabilities`: mật độ Gaussian mỗi nhóm rồi chuẩn hóa.

    Viết lại bằng thư viện chuẩn vì `demo/` không nạp được `mood-model/src` (cả hai
    repo đều có gói tên `src`, nạp cùng lúc là đụng tên). Test
    `tests/test_export_catalogue.py` chốt rằng hai bản cho cùng kết quả.
    """
    mat_do = []
    for g in GROUPS:
        mean, cov = tam[g]
        dx = valence - mean[0]
        dy = energy - mean[1]
        (a, b), (c, d) = cov
        det = a * d - b * c
        # Nghịch đảo ma trận 2x2 viết tay: det phải dương với hiệp phương sai thật.
        if det <= 0:
            raise ValueError(f"Hiệp phương sai của nhóm {g} không khả nghịch.")
        bac_hai = (d * dx * dx - (b + c) * dx * dy + a * dy * dy) / det
        mat_do.append(math.exp(-0.5 * bac_hai) / math.sqrt(det))
    tong = sum(mat_do)
    if tong <= 0:
        return [1 / len(GROUPS)] * len(GROUPS)
    return [m / tong for m in mat_do]


def dung_danh_muc(tam):
    """Ghép gold v2 với link nghe thử. Bỏ qua bài thiếu tọa độ, trả về kèm danh sách bỏ."""
    links = {row["item_id"]: row for row in read_csv("mood_gold_blind.csv")}
    tracks, bo_qua = [], []
    for row in read_csv("mood_gold_v2.csv"):
        if not row["v_gold"] or not row["e_gold"]:
            bo_qua.append((row["item_id"], "thiếu v_gold hoặc e_gold"))
            continue
        audio = links.get(row["ma_goc"])
        if audio is None:
            bo_qua.append((row["item_id"], f"không có link cho {row['ma_goc']}"))
            continue
        v, e = float(row["v_gold"]), float(row["e_gold"])
        p = xac_suat_nhom(v, e, tam)
        tracks.append({
            "id": row["track_id"],
            "title": row["ten_bai"],
            "artist": row["nghe_si"],
            "preview": audio["link_nghe_30s"],
            "spotify": audio["link_spotify"],
            "v": round(v, 6),
            "e": round(e, 6),
            "mood": GROUPS[max(range(len(p)), key=p.__getitem__)],
            "p": [round(x, 6) for x in p],
        })
    return tracks, bo_qua


def ghi_file(tracks, nguon_tam, dich, tam=None):
    meta = {
        "nguon_toa_do": "mood_gold_v2.csv (v_gold, e_gold)",
        "nguon_tam_nhom": nguon_tam,
        "nhan": "người nghe chấm",
        "so_bai": len(tracks),
    }
    # Nhúng tâm nhóm để bản tĩnh chấm bằng đúng số của bản máy chủ, thay vì hằng số
    # làm tròn trong `ranking.js`. Tâm nhóm không phải đáp án của vòng gán nhãn: nó
    # học từ toàn bộ 50.683 bài và `/api/session` vẫn công khai phần tâm.
    if tam:
        meta["tam_nhom"] = {g: [list(map(float, tam[g][0])),
                                [list(map(float, hang)) for hang in tam[g][1]]]
                            for g in GROUPS}
    with Path(dich).open("w", encoding="utf-8", newline="\n") as output:
        output.write("// SINH TỰ ĐỘNG bởi demo/export_catalogue.py — đừng sửa tay.\n")
        output.write("// ⚠️ Chứa đáp án vòng gán nhãn: không gửi cho người đang gán nhãn.\n")
        output.write(f"globalThis.musicCatalogueMeta = {json.dumps(meta, ensure_ascii=True)};\n")
        output.write("globalThis.musicCatalogue = [\n")
        output.write(",\n".join(json.dumps(track, ensure_ascii=True) for track in tracks))
        output.write("\n];\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centroids", type=Path, default=CENTROIDS)
    parser.add_argument("--out", type=Path, default=DEMO / "catalogue.js")
    args = parser.parse_args()

    tam, nguon_tam = doc_tam_nhom(args.centroids)
    tracks, bo_qua = dung_danh_muc(tam)
    if not tracks:
        raise SystemExit("Không dựng được bài nào — kiểm tra lại mood_gold_v2.csv.")
    ghi_file(tracks, nguon_tam, args.out, tam)

    print(f"Đã ghi {len(tracks)} bài vào {args.out}")
    print(f"Tâm nhóm lấy từ: {nguon_tam}")
    for ma, ly_do in bo_qua:
        print(f"  bỏ qua {ma}: {ly_do}")
    print("⚠️ File này chứa đáp án nhãn gold (valence vòng 3, energy vòng 2). Đừng gửi cho người đang gán nhãn.")


if __name__ == "__main__":
    main()
