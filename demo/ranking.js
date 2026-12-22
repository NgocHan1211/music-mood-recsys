"use strict";

(() => {
  // Centroid, standard deviations and correlation from reports/RESULTS.md T4.
  // Chỉ dùng khi `catalogue.js` không mang theo tâm nhóm thật (xem bên dưới).
  const groups = [
    { id: "vui", label: "Vui", v: .653, e: .643, sv: .229, se: .195, rho: .233, color: "#f6c779" },
    { id: "buon", label: "Buồn", v: .310, e: .589, sv: .222, se: .265, rho: .322, color: "#95a6fd" },
    { id: "thu_gian", label: "Thư giãn", v: .402, e: .478, sv: .249, se: .237, rho: .430, color: "#85dec1" },
    { id: "nang_dong", label: "Năng động", v: .490, e: .795, sv: .257, se: .169, rho: .041, color: "#ffa17d" },
    { id: "cang_thang", label: "Căng thẳng", v: .295, e: .876, sv: .195, se: .163, rho: -.004, color: "#e695c6" },
  ];

  // `export_catalogue.py` nhúng tâm nhóm đã học vào `musicCatalogueMeta.tam_nhom`.
  // Có thì thay vào, để bản tĩnh dùng đúng số như bản máy chủ thay vì hằng số làm tròn.
  const fitted = globalThis.musicCatalogueMeta?.tam_nhom;
  if (fitted) {
    for (const group of groups) {
      const [mean, cov] = fitted[group.id];
      group.v = mean[0];
      group.e = mean[1];
      group.sv = Math.sqrt(cov[0][0]);
      group.se = Math.sqrt(cov[1][1]);
      group.rho = cov[0][1] / (group.sv * group.se);
    }
  }

  function groupWeights(v, e) {
    const densities = groups.map(group => {
      const x = (v - group.v) / group.sv;
      const y = (e - group.e) / group.se;
      const scale = 1 - group.rho ** 2;
      return Math.exp(-.5 * (x * x - 2 * group.rho * x * y + y * y) / scale)
        / (group.sv * group.se * Math.sqrt(scale));
    });
    const total = densities.reduce((sum, density) => sum + density, 0);
    return densities.map(density => density / total);
  }

  function moodScore(track, target, weights) {
    // track.p là vector xác suất 5 nhóm thật, tính từ tọa độ người nghe chấm
    // (xem demo/export_catalogue.py). Bản cũ chỉ giữ nhóm thắng rồi chia đều phần
    // còn lại cho bốn nhóm kia — một bản dựng lại, không phải xác suất.
    const fit = track.p.reduce((sum, probability, index) => sum + weights[index] * probability, 0);
    const distanceSquared = (track.v - target.v) ** 2 + (track.e - target.e) ** 2;
    return .6 * fit + .4 * Math.exp(-distanceSquared / (2 * .15 ** 2));
  }

  function tasteScore(track, likes) {
    // Chỉ dựa trên nghệ sĩ. Bản cũ còn tính tỷ lệ tag chung, nhưng `tags` là nguồn
    // sinh nhãn yếu T2 nên không được để lọt sang người gán nhãn; danh mục đã bỏ cột đó.
    // Đây vẫn chỉ là chỗ đứng tạm cho nhánh gu — bản có máy chủ dùng ALS thật.
    return likes.some(liked => liked.artist === track.artist) ? 1 : 0;
  }

  function normalize(values) {
    const min = Math.min(...values);
    const max = Math.max(...values);
    return values.map(value => max === min ? 0 : (value - min) / (max - min));
  }

  function recommend(catalogue, target, likedIds, alpha, limit = 8) {
    const likes = catalogue.filter(track => likedIds.has(track.id));
    const candidates = catalogue.filter(track => !likedIds.has(track.id));
    const weights = groupWeights(target.v, target.e);
    const mood = normalize(candidates.map(track => moodScore(track, target, weights)));
    const taste = normalize(candidates.map(track => tasteScore(track, likes)));
    const tasteWeight = likes.length ? alpha : 0;
    return candidates.map((track, index) => ({
      track,
      score: tasteWeight * taste[index] + (1 - tasteWeight) * mood[index],
    })).sort((a, b) => b.score - a.score || a.track.id.localeCompare(b.track.id))
      .slice(0, limit);
  }

  // Hành trình cảm xúc (T7): nội suy tuyến tính start→end gồm cả hai đầu mút, mỗi
  // điểm lấy bài có moodScore cao nhất chưa dùng. Giống src/mood/journey.py; điểm
  // mood để THÔ, không chuẩn hóa, vì không trộn với điểm gu.
  function journey(catalogue, start, end, steps) {
    if (!(steps >= 2 && steps <= catalogue.length)) {
      throw new RangeError("steps phải nằm trong 2.." + catalogue.length);
    }
    const used = new Set();
    const out = [];
    for (let i = 0; i < steps; i += 1) {
      const t = i / (steps - 1);
      const target = { v: start.v + (end.v - start.v) * t, e: start.e + (end.e - start.e) * t };
      const weights = groupWeights(target.v, target.e);
      // Tọa độ gold là bội của 0,125 nên rất nhiều bài trùng điểm tuyệt đối: 180 bài
      // chỉ nằm trên 44 tọa độ. Phải phá hòa theo `id` tăng dần — giống thứ tự
      // `np.argsort(..., kind="stable")` trên danh sách id đã sắp ở bản máy chủ —
      // nếu không hai bản sẽ cho hai playlist khác nhau trên cùng một cung.
      let best = null;
      for (const track of catalogue) {
        if (used.has(track.id)) continue;
        const score = moodScore(track, target, weights);
        if (!best || score > best.score
            || (score === best.score && track.id < best.track.id)) {
          best = { track, score };
        }
      }
      used.add(best.track.id);
      out.push({ step: i + 1, target, track: best.track, score: best.score });
    }
    return out;
  }

  globalThis.moodRanking = { groups, groupWeights, recommend, journey };
})();
