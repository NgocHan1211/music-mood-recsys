"""Kiểm bảng cảm xúc từ lời bài hát (TV2 xuất) trước khi cho vào pipeline.

File vào: `data/external/lyrics_sentiment_presentation.csv`, 27.756 dòng, cột
`track_id, title, artist, status, language, top_mood, mood_scores, confidence,
themes, error`.

Hai chuyện phải kiểm TRƯỚC khi dùng, vì cả hai đều âm thầm làm hỏng kết quả:

1. **Cột `track_id` không phải track_id.** Giá trị thật là `"<tên bài>\\t<nghệ
   sĩ>"`, không nối được với `Music_Info.csv` theo đúng hợp đồng. Bước này nối
   lại theo cặp (tên bài, nghệ sĩ) và xuất `track_id` thật.
2. **Phần lớn dòng không đọc lời.** Dòng nào có `mood_scores` dạng một-nóng
   (bốn giá trị 0,05 + một giá trị 0,55, tổng 0,75), `confidence` đúng 0,30,
   `language = unknown` và `themes` rỗng thì KHÔNG phải kết quả đọc lời. Bước
   này tách hai loại ra và đo xem loại dự phòng dựa vào cái gì.

Chỉ phần đọc lời thật mới được coi là hệ nhãn mới. Phần dự phòng nếu lọt vào
pipeline sẽ dồn phần lớn catalogue về một nhóm.

Chạy:
    python -m src.mood.danh_gia_nhan_loi
    python -m src.mood.danh_gia_nhan_loi --vao <đường dẫn csv>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import PROCESSED_DIR, RAW_DIR

VAO = Path(__file__).resolve().parents[2] / "data" / "external" / "lyrics_sentiment_presentation.csv"
RA = PROCESSED_DIR / "nhan_loi_da_noi.csv"

# Tên nhóm tiếng Anh trong file -> mã nhóm thống nhất của module.
VE_MA = {"happy": "vui", "sad": "buon", "relaxed": "thu_gian",
         "energetic": "nang_dong", "tense": "cang_thang"}

# Chữ ký của dòng dự phòng: một-nóng 0,05 × 4 + 0,55, tổng đúng 0,75.
NEN = 0.05
DINH = 0.55

# Từ khoá dò trong TÊN BÀI, để kiểm giả thuyết "dự phòng chấm theo tên".
# Đây là từ của người viết script kiểm, không phải từ của hệ sinh nhãn.
TU_KHOA = {
    "buon": ["sad", "cry", "tear", "lonely", "blue", "goodbye", "alone"],
    "vui": ["happy", "love", "sun", "smile", "dance", "baby"],
    "cang_thang": ["war", "kill", "death", "dark", "fear", "blood", "hate"],
    "nang_dong": ["rock", "fire", "run", "go", "power", "wild"],
}


def _khoa(ten: pd.Series, nghe_si: pd.Series) -> pd.Series:
    """Khoá nối (tên bài, nghệ sĩ), chuẩn hoá chữ thường và khoảng trắng."""
    return (ten.astype(str).str.strip().str.lower() + "\x00"
            + nghe_si.astype(str).str.strip().str.lower())


def doc_bang(duong_dan: Path = VAO) -> pd.DataFrame:
    """Đọc file, bỏ BOM, kiểm cột bắt buộc."""
    d = pd.read_csv(duong_dan, encoding="utf-8-sig")
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    thieu = {"title", "artist", "top_mood", "mood_scores", "confidence"} - set(d.columns)
    if thieu:
        raise ValueError(f"Bảng nhãn lời thiếu cột: {sorted(thieu)}")
    return d


def tach_diem(bang: pd.DataFrame) -> pd.DataFrame:
    """Bung `mood_scores` thành 5 cột `p_<nhóm>` và đánh dấu dòng dự phòng."""
    d = bang.copy()
    diem = d.mood_scores.map(json.loads)
    la = sorted(VE_MA)
    for en in la:
        thieu = diem.map(lambda x, k=en: k not in x)
        if thieu.any():
            raise ValueError(f"{int(thieu.sum())} dòng thiếu nhóm {en!r} trong mood_scores")
        d[f"p_{VE_MA[en]}"] = diem.map(lambda x, k=en: float(x[k]))
    cot = [f"p_{VE_MA[e]}" for e in la]
    m = d[cot].to_numpy(float)
    sap = np.sort(m, axis=1)
    d["du_phong"] = (np.isclose(sap[:, :4], NEN).all(axis=1)
                     & np.isclose(sap[:, 4], DINH))
    d["nhom_llm"] = d.top_mood.map(VE_MA)
    # `top_mood` đôi khi lệch khỏi argmax của chính nó -> ghi lại để báo.
    d["nhom_argmax"] = [cot[i][2:] for i in m.argmax(axis=1)]
    return d


def noi_track_id(bang: pd.DataFrame, duong_dan: Path | None = None) -> pd.DataFrame:
    """Gắn `track_id` thật từ `Music_Info.csv` theo cặp (tên bài, nghệ sĩ)."""
    mi = pd.read_csv(duong_dan or (RAW_DIR / "Music_Info.csv"))
    mi["_k"] = _khoa(mi.name, mi.artist)
    trung = mi["_k"].duplicated().sum()
    if trung:
        raise ValueError(f"Music_Info có {trung} cặp (tên, nghệ sĩ) trùng — khoá nối không an toàn")
    d = bang.copy()
    d["_k"] = _khoa(d.title, d.artist)
    d = d.merge(mi[["_k", "track_id", "valence", "energy"]].rename(
        columns={"track_id": "track_id_that"}), on="_k", how="left")
    return d.drop(columns="_k")


def thong_ke_nguon(bang: pd.DataFrame) -> pd.DataFrame:
    """Đếm theo ba nhóm: đọc lời thật / dự phòng về `thu_gian` / dự phòng khác."""
    d = bang.assign(loai=np.where(
        ~bang.du_phong, "doc_loi_that",
        np.where(bang.nhom_llm.eq("thu_gian"), "du_phong_thu_gian", "du_phong_khac")))
    ra = d.groupby("loai").agg(
        n=("loai", "size"),
        confidence_tb=("confidence", "mean"),
        co_themes=("themes", lambda s: int(s.notna().sum())),
        co_language=("language", lambda s: int((s.notna() & s.ne("unknown")).sum())),
    ).reset_index()
    ra["ty_le"] = (ra.n / len(d)).round(4)
    return ra.sort_values("n", ascending=False)


def do_tu_khoa_ten_bai(bang: pd.DataFrame) -> pd.DataFrame:
    """Tỷ lệ tên bài chứa từ khoá của nhóm, ở dòng dự phòng.

    Nếu dòng dự phòng chấm theo LỜI thì tỷ lệ này phải xấp xỉ nhóm nền. Chênh
    nhiều lần nghĩa là nó chấm theo TÊN BÀI — tức cùng tín hiệu với hệ L1, chứ
    không phải tín hiệu mới từ lời.
    """
    dp = bang[bang.du_phong]
    nen = dp[dp.nhom_llm.eq("thu_gian")]
    hang = []
    for nhom, tu in TU_KHOA.items():
        mau = "|".join(tu)
        d = dp[dp.nhom_llm.eq(nhom)]
        if d.empty:
            continue
        ty = float(d.title.astype(str).str.lower().str.contains(mau).mean())
        ty_nen = float(nen.title.astype(str).str.lower().str.contains(mau).mean())
        hang.append({
            "nhom": nhom, "n": len(d),
            "ten_co_tu_khoa": round(ty, 4),
            "nhom_nen_thu_gian": round(ty_nen, 4),
            "gap_lan": round(ty / ty_nen, 1) if ty_nen > 0 else float("inf"),
        })
    return pd.DataFrame(hang)


def doi_chieu_spotify(bang: pd.DataFrame) -> pd.DataFrame:
    """Kruskal-Wallis: nhóm cảm xúc từ lời có tách được valence/energy Spotify không.

    Chỉ chạy trên phần đọc lời thật. Lời bài hát mang thông tin SẮC THÁI nhiều
    hơn NĂNG LƯỢNG, nên nếu nhãn có thật thì valence phải tách rõ hơn energy.
    Đây là kiểm tra độc lập duy nhất làm được: phần đọc lời thật gần như không
    giao với 180 bài gold.
    """
    d = bang[~bang.du_phong]
    hang = []
    for truc in ("valence", "energy"):
        mau = [g[truc].dropna().to_numpy(float) for _, g in d.groupby("nhom_llm")
               if g[truc].notna().sum() >= 10]
        if len(mau) < 2:
            continue
        h, p = stats.kruskal(*mau)
        hang.append({"truc": truc, "so_nhom": len(mau),
                     "n": int(sum(len(x) for x in mau)),
                     "kruskal_H": round(float(h), 4), "p": float(p)})
    return pd.DataFrame(hang)


def trung_binh_theo_nhom(bang: pd.DataFrame) -> pd.DataFrame:
    """Valence/energy Spotify trung bình của từng nhóm, phần đọc lời thật."""
    d = bang[~bang.du_phong]
    return (d.groupby("nhom_llm")
            .agg(n=("nhom_llm", "size"),
                 valence_tb=("valence", "mean"), energy_tb=("energy", "mean"))
            .round(4).sort_values("valence_tb").reset_index())


def thu_tu_nhom(bang: pd.DataFrame, tam: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Spearman ở MỨC NHÓM: thứ tự 5 nhóm theo tâm so với thứ tự theo Spotify.

    Thước này không bị kéo bởi phương sai trong nhóm, nên nó trả lời đúng một
    câu: hệ nhãn có xếp 5 nhóm đúng chiều trên trục đó không. Dùng cùng công
    thức với `compare_gold_systems.thu_tu_nhom` để hai mục đọc được cạnh nhau.
    """
    d = bang[~bang.du_phong]
    hang = []
    for i, truc in enumerate(("valence", "energy")):
        tb = d.groupby("nhom_llm")[truc].mean()
        chung = [g for g in tb.index if g in tam]
        if len(chung) < 3:
            continue
        x = [tam[g][i] for g in chung]
        y = [tb[g] for g in chung]
        r = stats.spearmanr(x, y)
        hang.append({"truc": truc, "so_nhom": len(chung),
                     "spearman_nhom": round(float(r.statistic), 3),
                     "p": round(float(r.pvalue), 4)})
    return pd.DataFrame(hang)


def doc_tam_nhom(duong_dan: Path) -> dict[str, tuple[float, float]]:
    """Tâm 5 nhóm trên mặt phẳng (valence, energy)."""
    k = json.loads(duong_dan.read_text(encoding="utf-8"))
    tam = k.get("centroids", k)
    return {g: (float(v["mean"][0]), float(v["mean"][1])) for g, v in tam.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vao", type=Path, default=VAO)
    ap.add_argument("--ra", type=Path, default=RA)
    ap.add_argument("--centroids", type=Path,
                    default=PROCESSED_DIR / "mood_centroids.json")
    ap.add_argument("--gold", type=Path,
                    default=Path(__file__).resolve().parents[2] / "annotation" / "mood_gold_v2.csv")
    a = ap.parse_args()

    bang = noi_track_id(tach_diem(doc_bang(a.vao)))

    print("=" * 78)
    print("1. NỐI VỀ track_id THẬT")
    print("   Cột `track_id` trong file là chuỗi <tên bài> + TAB + <nghệ sĩ>, không nối được.")
    print(f"   Nối lại theo (tên bài, nghệ sĩ): "
          f"{int(bang.track_id_that.notna().sum())}/{len(bang)} dòng tìm được track_id")

    print("\n" + "=" * 78)
    print("2. BAO NHIÊU DÒNG THẬT SỰ ĐỌC LỜI")
    tk = thong_ke_nguon(bang)
    print(tk.to_string(index=False))
    lech = int((bang.nhom_llm != bang.nhom_argmax).sum())
    print(f"\n   `top_mood` không khớp argmax của chính `mood_scores`: {lech} dòng")

    print("\n" + "=" * 78)
    print("3. DÒNG DỰ PHÒNG CHẤM THEO CÁI GÌ")
    print("   (tỷ lệ tên bài chứa từ khoá của nhóm, so với nhóm nền `thu_gian`)")
    print(do_tu_khoa_ten_bai(bang).to_string(index=False))

    print("\n" + "=" * 78)
    print("4. PHẦN ĐỌC LỜI THẬT CÓ TÍN HIỆU KHÔNG")
    if a.gold.exists():
        gold = pd.read_csv(a.gold)
        that = set(bang.loc[~bang.du_phong, "track_id_that"].dropna())
        ca = set(bang.track_id_that.dropna())
        print(f"   Giao với {len(gold)} bài gold: {gold.track_id.isin(ca).sum()} bài có mặt, "
              f"trong đó {gold.track_id.isin(that).sum()} bài đọc lời thật")
    print("\n   Valence/energy Spotify trung bình theo nhóm (phần đọc lời thật):")
    print(trung_binh_theo_nhom(bang).to_string(index=False))
    print("\n   Có tách được hai trục không:")
    print(doi_chieu_spotify(bang).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if a.centroids.exists():
        print("\n   Thứ tự 5 nhóm có đúng chiều không (so với tâm nhóm):")
        print(thu_tu_nhom(bang, doc_tam_nhom(a.centroids)).to_string(index=False))

    a.ra.parent.mkdir(parents=True, exist_ok=True)
    cot = ["track_id_that", "title", "artist", "language", "nhom_llm", "nhom_argmax",
           "confidence", "du_phong", "themes",
           *[f"p_{g}" for g in sorted(VE_MA.values())]]
    bang[cot].rename(columns={"track_id_that": "track_id"}).to_csv(a.ra, index=False)
    print(f"\nĐã ghi {a.ra}")


if __name__ == "__main__":
    main()
