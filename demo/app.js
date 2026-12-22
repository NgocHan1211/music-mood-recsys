"use strict";

const catalogue = globalThis.musicCatalogue;
const catalogueMeta = globalThis.musicCatalogueMeta || {};
const { groups, groupWeights, recommend, journey } = globalThis.moodRanking;
const byId = id => document.getElementById(id);
const valence = byId("valence");
const energy = byId("energy");
const taste = byId("taste");
const pad = byId("mood-pad");
const player = byId("audio");
const spotify = byId("player-spotify");
const liked = new Set();
let playing = null;
let journeyOn = false;

function node(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  if (text) element.textContent = text;
  return element;
}

function render() {
  const target = { v: Number(valence.value) / 100, e: Number(energy.value) / 100 };
  const weights = groupWeights(target.v, target.e);
  const group = groups[weights.indexOf(Math.max(...weights))];
  byId("active-mood").textContent = group.label;
  byId("active-mood").style.color = group.color;
  byId("valence-value").value = valence.value + "%";
  byId("energy-value").value = energy.value + "%";
  byId("taste-value").value = (liked.size ? taste.value : 0) + "% gu";
  byId("mood-point").style.left = valence.value + "%";
  byId("mood-point").style.top = (100 - Number(energy.value)) + "%";
  taste.disabled = !liked.size;
  byId("reset-likes").hidden = !liked.size;
  byId("taste-help").textContent = liked.size
    ? "Đã thích " + liked.size + " bài trong phiên này. Bản tĩnh chỉ so theo nghệ sĩ."
    : "Bấm ♡ trên một bài để bắt đầu tạo gu nghe.";

  const results = journeyOn
    ? journey(catalogue, byGroup(byId("journey-from").value),
              byGroup(byId("journey-to").value), Number(byId("journey-steps").value))
    : recommend(catalogue, target, liked, Number(taste.value) / 100);
  byId("track-count").textContent = results.length + " bài";
  byId("recommendations-title").textContent = journeyOn ? "Hành trình cảm xúc" : "Gợi ý cho bạn";
  drawJourney(journeyOn ? results : null);
  const list = byId("tracks");
  const focused = document.activeElement;
  const focusIndex = [...list.children].findIndex(row => row.contains(focused));
  list.replaceChildren(...results.map(({ track, step }) => trackRow(track, step)));
  if (focusIndex >= 0) {
    const same = [...list.querySelectorAll("button")].find(button =>
      button.dataset.track === focused.dataset.track && button.className === focused.className);
    const fallback = list.children[Math.min(focusIndex, results.length - 1)];
    (same || fallback?.querySelector("button") || valence).focus({ preventScroll: true });
  }
}

function byGroup(id) {
  return groups.find(group => group.id === id);
}

function drawJourney(results) {
  const svg = byId("journey-map");
  svg.hidden = !results;
  if (!results) return;
  const ns = "http://www.w3.org/2000/svg";
  // Chỉ vẽ ĐIỂM MỤC TIÊU trên đoạn thẳng, không vẽ tọa độ thật của từng bài:
  // tọa độ bài là v_gold/e_gold, tức đáp án của vòng gán nhãn đang chạy.
  const diem = results.map(({ target }) => [target.v * 100, (1 - target.e) * 100]);
  const ve = (tag, attrs) => {
    const element = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
    return element;
  };
  const con = [svg.querySelector("desc"),
               ve("polyline", { class: "arc", points: diem.map(d => d.join(",")).join(" ") })];
  diem.forEach(([cx, cy], index) => {
    const cuoi = index === 0 || index === diem.length - 1;
    con.push(ve("circle", { class: cuoi ? "stop ends" : "stop", cx, cy, r: cuoi ? 3.4 : 2 }));
  });
  svg.replaceChildren(...con);
}

function trackRow(track, step) {
  const row = node("li", "track");
  const group = groups.find(item => item.id === track.mood);
  const play = node("button", "artwork", playing === track.id ? "■" : "▶");
  play.style.setProperty("--accent", group.color);
  play.dataset.track = track.id;
  play.type = "button";
  play.setAttribute("aria-label", (playing === track.id ? "Dừng " : "Nghe thử ") + track.title);
  play.addEventListener("click", () => playTrack(track));
  const info = node("div", "track-info");
  info.append(node("strong", "", track.title), node("span", "secondary", track.artist));
  const badge = node("span", "track-mood", group.label);
  badge.style.color = group.color;
  const like = node("button", "like", "♡");
  like.type = "button";
  like.dataset.track = track.id;
  like.setAttribute("aria-label", "Thích " + track.title);
  like.addEventListener("click", () => {
    liked.add(track.id);
    render();
  });
  if (step) {
    row.classList.add("track-step");
    row.prepend(node("span", "step-badge", String(step)));
  }
  row.append(play, info, badge, like);
  return row;
}

function playTrack(track) {
  if (playing === track.id) {
    playing = null;
    player.pause();
    player.currentTime = 0;
    render();
    return;
  }
  playing = track.id;
  byId("player-title").textContent = track.title + " · " + track.artist;
  byId("player-status").textContent = "";
  spotify.href = track.spotify;
  spotify.hidden = !track.spotify;
  player.hidden = !track.preview;
  player.src = track.preview;
  player.play().catch(error => {
    if (playing === track.id && error.name !== "AbortError") previewUnavailable();
  });
  render();
}

function previewUnavailable() {
  if (!playing) return;
  playing = null;
  player.hidden = true;
  byId("player-status").textContent = "Không tải được bản nghe thử. Bạn có thể mở bài trên Spotify.";
  render();
}

function selectGroup(group) {
  valence.value = Math.round(group.v * 100);
  energy.value = Math.round(group.e * 100);
  render();
}

function movePoint(event) {
  const rect = pad.getBoundingClientRect();
  const percent = x => Math.round(100 * Math.max(0, Math.min(1, x)));
  valence.value = percent((event.clientX - rect.left) / rect.width);
  energy.value = percent(1 - (event.clientY - rect.top) / rect.height);
  render();
}

for (const group of groups) {
  const button = node("button", "preset", group.label);
  button.type = "button";
  button.addEventListener("click", () => selectGroup(group));
  byId("presets").append(button);
}
for (const id of ["journey-from", "journey-to"]) {
  byId(id).replaceChildren(...groups.map(group => {
    const option = document.createElement("option");
    option.value = group.id;
    option.textContent = group.label;
    return option;
  }));
  byId(id).addEventListener("change", () => { if (journeyOn) render(); });
}
byId("journey-from").value = "buon";
byId("journey-to").value = "vui";
byId("journey-steps").addEventListener("input", () => {
  byId("journey-steps-value").value = byId("journey-steps").value + " bài";
  if (journeyOn) render();
});
byId("journey-steps-value").value = byId("journey-steps").value + " bài";
byId("journey-toggle").addEventListener("click", () => {
  journeyOn = !journeyOn;
  byId("journey-toggle").textContent = journeyOn ? "Quay lại gợi ý theo tâm trạng" : "Tạo hành trình";
  render();
});
for (const slider of [valence, energy, taste]) slider.addEventListener("input", render);
pad.addEventListener("pointerdown", event => {
  if (event.button !== 0 || !event.isPrimary) return;
  pad.setPointerCapture(event.pointerId);
  movePoint(event);
});
pad.addEventListener("pointermove", event => {
  if (pad.hasPointerCapture(event.pointerId)) movePoint(event);
});
byId("reset-likes").addEventListener("click", () => {
  liked.clear();
  render();
  valence.focus();
});
player.addEventListener("error", previewUnavailable);
player.addEventListener("ended", () => {
  playing = null;
  render();
});
byId("demo-note").textContent = "Danh mục mẫu DS300 · "
  + (catalogueMeta.so_bai ? catalogueMeta.so_bai + " bài · " : "")
  + "tọa độ: " + (catalogueMeta.nhan || "không rõ nguồn")
  + " · bản tĩnh chấm gu theo nghệ sĩ, bản có máy chủ dùng ALS.";
selectGroup(groups.find(group => group.id === "thu_gian"));
