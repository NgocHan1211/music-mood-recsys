"use strict";

(() => {
  // Centroid, standard deviations and correlation from reports/RESULTS.md T4.
  const groups = [
    { id: "vui", label: "Vui", v: .653, e: .643, sv: .229, se: .195, rho: .233, color: "#f6c779" },
    { id: "buon", label: "Buồn", v: .310, e: .589, sv: .222, se: .265, rho: .322, color: "#95a6fd" },
    { id: "thu_gian", label: "Thư giãn", v: .402, e: .478, sv: .249, se: .237, rho: .430, color: "#85dec1" },
    { id: "nang_dong", label: "Năng động", v: .490, e: .795, sv: .257, se: .169, rho: .041, color: "#ffa17d" },
    { id: "cang_thang", label: "Căng thẳng", v: .295, e: .876, sv: .195, se: .163, rho: -.004, color: "#e695c6" },
  ];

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
    // The sample preserves only the winning class and its confidence.
    const rest = (1 - track.confidence) / (groups.length - 1);
    const fit = groups.reduce((sum, group, index) => {
      return sum + weights[index] * (group.id === track.mood ? track.confidence : rest);
    }, 0);
    const distanceSquared = (track.v - target.v) ** 2 + (track.e - target.e) ** 2;
    return .6 * fit + .4 * Math.exp(-distanceSquared / (2 * .15 ** 2));
  }

  function tasteScore(track, likes) {
    let best = 0;
    for (const liked of likes) {
      const shared = track.tags.filter(tag => liked.tags.includes(tag)).length;
      const union = track.tags.length + liked.tags.length - shared;
      const tagScore = union ? shared / union : 0;
      best = Math.max(best, liked.artist === track.artist ? 1 : tagScore);
    }
    return best;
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

  globalThis.moodRanking = { groups, groupWeights, recommend };
})();
