"""Xuất phiếu phán quyết vòng 3 — chỉ trục valence, chấm mù.

Sau vòng 3, 163/180 ô valence đã chốt bằng điểm hai người (Thy vòng 3 × Hân
vòng 2). Còn **17 ô lệch >= 2 bậc**: hai người đang ở hai vùng khác nhau của
thang chứ không phải làm tròn khác nhau, nên cần người thứ ba chấm mù (RESULTS
mục 48.4). Như chưa chấm vòng 2 (`nhan_nhu_v2.csv` rỗng) nên không có sẵn điểm
thứ ba — phải chấm mới.

Phiếu này khác phiếu phán quyết vòng 2 ở bốn chỗ, mỗi chỗ có lý do:

1. **Chỉ chấm valence.** Vòng 3 không đụng tới energy và lyrics; bắt chấm đủ
   ba trục chỉ tốn công mà không dùng tới điểm nào.
2. **Mã `Q###`, seed 44.** Khác hẳn `P###` của vòng 2 và `V###` của Thy. Người
   phán quyết không tra ngược được sang phiếu nào đã có.
3. **Hai loại bài chứng, không phải một.**
   - *neo* (12 bài): có `valence_chot` từ buổi hiệu chuẩn — một mốc **tuyệt
     đối**, đo được "điểm của người phán quyết có lệch thang chung không".
   - *chứng đồng thuận* (10 bài): Thy vòng 3 và Hân vòng 2 chấm **khớp hoàn
     toàn**, nên gold ở đó chắc nhất. Đo được "có khớp với chính gold vòng này
     không".
   Vòng 2 chỉ có loại thứ hai. Loại thứ nhất mạnh hơn vì nó không phụ thuộc
   vào việc hai người kia có cùng sai một chiều hay không.
4. **Thang mốc 5 bậc mở sẵn trong trang**, lấy từ buổi hiệu chuẩn — giống phiếu
   vòng 3 của Thy. Chính nó đã gỡ được chỗ nghẽn dồn mức 3 (mục 48.1), nên
   phiếu phán quyết không có lý do gì bỏ đi.

Lưu ý khi đọc kết quả: 12 bài neo lấy điểm chốt từ buổi hiệu chuẩn mà **chính
Như cũng tham gia chấm**. Nên nó đo "còn giữ đúng thang đã thống nhất không",
không phải một thước hoàn toàn độc lập. Mười bài chứng đồng thuận thì độc lập
với Như.

Chuỗi gỡ mù: `Q###` -> `B###` (key file này) -> `M###` (`NEO_KEY_KHONG_MO.csv`)
-> `track_id` (`KEY_KHONG_MO_TRUOC_KHI_GAN.csv`).

Chạy:
    python -m src.mood.xuat_phan_quyet_v3
    python -m src.mood.xuat_phan_quyet_v3 --n-chung 10 --seed 44
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .build_label_set_v2 import NEO_KEY, V2_DIR
from .gop_valence_v3 import KEY_V3, PHIEU_V3, chot_tung_o, doc_phieu_v3, go_mu
from .make_label_tool_v2 import KHO_LOI, build_html, load_lyrics, load_tracks
from .score_neo_v2 import doc_phieu
from .xuat_phieu_valence_v3 import HIEU_CHUAN, chon_moc

SEED = 44  # khác 42 (vòng 2) và 43 (phiếu valence của Thy)
TIEN_TO = "Q"
N_CHUNG = 10

COT_PHIEU = ["item_id", "link_nghe_30s", "link_spotify", "ten_bai", "nghe_si",
             "valence", "nghe_duoc", "ghi_chu"]
COT_META = ["link_nghe_30s", "link_spotify", "ten_bai", "nghe_si"]

PHIEU_PQ = V2_DIR / "phan_quyet_v3_valence.csv"
KEY_PQ = V2_DIR / "PHAN_QUYET_V3_KEY_KHONG_MO.csv"
HTML_PQ = V2_DIR / "phan_quyet_v3_valence.html"


def doc_meta(duong_dan: Path = PHIEU_V3, key: Path = KEY_V3) -> dict[str, dict]:
    """Metadata từng bài theo mã `B###`, lấy từ phiếu vòng 3 đã gỡ mù.

    Dùng phiếu của Thy làm nguồn vì nó có đủ 192 bài kèm link nghe; điểm của cô
    ấy không đọc tới.
    """
    with duong_dan.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ve = dict(zip(*_doc_key(key)))
    ra = {}
    for r in rows:
        ma = ve.get((r.get("item_id") or "").strip())
        if ma:
            ra[ma] = {c: r[c] for c in COT_META}
    return ra


def _doc_key(duong_dan: Path) -> tuple[list[str], list[str]]:
    d = pd.read_csv(duong_dan, dtype=str)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d.ma_v3.tolist(), d.ma_v2.tolist()


def chon_bai_chung(o: pd.DataFrame, n: int = N_CHUNG, seed: int = SEED) -> list[str]:
    """Bài chứng đồng thuận: hai người chấm KHỚP HOÀN TOÀN, gold chắc nhất.

    Không lấy bài "trong ±1" vì gold ở đó là trung bình nửa bậc (3,5), không so
    thẳng được với một điểm nguyên của người phán quyết.
    """
    ung_vien = sorted(o.loc[o.cach_chot.eq("khớp hoàn toàn"), "item_id"])
    if len(ung_vien) <= n:
        return ung_vien
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ung_vien, size=n, replace=False).tolist())


def dung_phieu(
    o: pd.DataFrame,
    meta: dict[str, dict],
    neo: pd.DataFrame,
    n_chung: int = N_CHUNG,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (phiếu mù, key không mở). Phiếu chỉ còn link + tên bài + nghệ sĩ."""
    tranh_chap = sorted(o.loc[o.phan_loai.eq("tranh_chap"), "item_id"])
    chung = chon_bai_chung(o, n=n_chung, seed=seed)
    ma_neo = neo.loc[neo.loai.eq("neo"), "item_id"].tolist()

    loai = {**{m: "tranh_chap" for m in tranh_chap},
            **{m: "chung_dong_thuan" for m in chung},
            **{m: "neo" for m in ma_neo}}
    thieu = sorted(m for m in loai if m not in meta)
    if thieu:
        raise ValueError(f"{len(thieu)} bài không có metadata: {thieu[:5]}")

    xep = sorted(loai)
    random.Random(seed).shuffle(xep)

    chot_neo = dict(zip(neo.item_id, pd.to_numeric(neo.valence_chot, errors="coerce")))
    diem = o.set_index("item_id")

    hang_phieu, hang_key = [], []
    for i, ma in enumerate(xep, start=1):
        ma_pq = f"{TIEN_TO}{i:03d}"
        hang_phieu.append({"item_id": ma_pq, **meta[ma],
                           "valence": "", "nghe_duoc": "", "ghi_chu": ""})
        hang_key.append({
            "ma_pq": ma_pq,
            "item_id": ma,
            "loai": loai[ma],
            "thy_v3": diem.thy_v3.get(ma, np.nan),
            "han_v2": diem.han_v2.get(ma, np.nan),
            "gold_tam": diem.valence_gold_moi.get(ma, np.nan),
            "valence_chot_hieu_chuan": chot_neo.get(ma, np.nan),
        })
    return (pd.DataFrame(hang_phieu, columns=COT_PHIEU), pd.DataFrame(hang_key))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phieu", type=Path, default=PHIEU_V3)
    p.add_argument("--key", type=Path, default=KEY_V3)
    p.add_argument("--neo-key", type=Path, default=NEO_KEY)
    p.add_argument("--v2-dir", type=Path, default=V2_DIR)
    p.add_argument("--kho-loi", type=Path, default=KHO_LOI)
    p.add_argument("--n-chung", type=int, default=N_CHUNG)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--khong-html", action="store_true")
    a = p.parse_args()

    neo = pd.read_csv(a.neo_key)
    ma_chinh = neo.loc[neo.loai.eq("chinh"), "item_id"].tolist()
    v3 = go_mu(doc_phieu_v3(a.phieu), a.key)["valence"]
    han = doc_phieu(["han"], a.v2_dir)["han"]["valence"]
    o = chot_tung_o(v3, han, ma_chinh)

    phieu, key = dung_phieu(o, doc_meta(a.phieu, a.key), neo,
                            n_chung=a.n_chung, seed=a.seed)

    a.v2_dir.mkdir(parents=True, exist_ok=True)
    p_phieu = a.v2_dir / PHIEU_PQ.name
    p_key = a.v2_dir / KEY_PQ.name
    phieu.to_csv(p_phieu, index=False)
    key.to_csv(p_key, index=False)

    dem = key.loai.value_counts()
    print("=" * 72)
    print("PHIẾU PHÁN QUYẾT VÒNG 3 — chỉ trục valence")
    print("=" * 72)
    print(f"{len(phieu)} bài = {dem.get('tranh_chap', 0)} ô tranh chấp"
          f" + {dem.get('neo', 0)} bài neo (mốc tuyệt đối)"
          f" + {dem.get('chung_dong_thuan', 0)} bài chứng đồng thuận")
    print(f"Tỷ lệ bài chứng: {1 - dem.get('tranh_chap', 0) / len(phieu):.0%} "
          f"— người phán quyết không đoán được bài nào đang tranh chấp")
    print(f"\nĐã ghi: {p_phieu}")
    print(f"Đã ghi: {p_key}  <-- KHÔNG MỞ trước khi phán quyết xong")

    if a.khong_html:
        return
    tracks = load_tracks(p_phieu, load_lyrics(a.kho_loi))
    for t in tracks:  # valence chấm CHỈ bằng tai — gỡ hẳn lời khỏi trang
        t["loi"] = t["chorus"] = t["cach_chorus"] = ""
        t["khong_loi"] = False
    moc = chon_moc(HIEU_CHUAN)
    noi_dung = build_html(
        tracks, title="Phán quyết vòng 3 — trục Valence, chấm mù",
        mode="valence_only",
    ).replace("/*__MOC__*/[]", json.dumps(moc, ensure_ascii=False))
    p_html = a.v2_dir / HTML_PQ.name
    p_html.write_text(noi_dung, encoding="utf-8")
    print(f"Đã ghi: {p_html} ({len(noi_dung) / 1024:.0f} KB)")
    print("\nThang mốc dựng từ buổi hiệu chuẩn:")
    for m in moc:
        print(f"  mức {m['muc']}: {m['ten_bai'][:38]:38s} | {m['nghe_si']}")
    print("\nMở trang, gõ `nhu` vào ô \"tên bạn\"; trang tải về "
          "`nhan_nhu_v3_valence.csv`.")
    print("Đổi tên thành `phan_quyet_v3_valence_da_cham.csv` rồi chạy:")
    print("  python -m src.mood.gop_valence_v3 --phan-quyet "
          "annotation/v2/phan_quyet_v3_valence_da_cham.csv")


if __name__ == "__main__":
    main()
