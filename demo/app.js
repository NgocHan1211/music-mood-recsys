"use strict";

const catalogue = globalThis.musicCatalogue;
const { groups, groupWeights, recommend } = globalThis.moodRanking;
const byId = id => document.getElementById(id);
const valence = byId("valence");
const energy = byId("energy");
const taste = byId("taste");
const pad = byId("mood-pad");
const player = byId("audio");
const spotify = byId("player-spotify");
const liked = new Set();
let playing = null;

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
    ? "Đã thích " + liked.size + " bài trong phiên này."
    : "Bấm ♡ trên một bài để bắt đầu tạo gu nghe.";

  const results = recommend(catalogue, target, liked, Number(taste.value) / 100);
  byId("track-count").textContent = results.length + " bài";
  const list = byId("tracks");
  const focused = document.activeElement;
  const focusIndex = [...list.children].findIndex(row => row.contains(focused));
  list.replaceChildren(...results.map(({ track }) => trackRow(track)));
  if (focusIndex >= 0) {
    const same = [...list.querySelectorAll("button")].find(button =>
      button.dataset.track === focused.dataset.track && button.className === focused.className);
    const fallback = list.children[Math.min(focusIndex, results.length - 1)];
    (same || fallback?.querySelector("button") || valence).focus({ preventScroll: true });
  }
}

function trackRow(track) {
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
selectGroup(groups.find(group => group.id === "thu_gian"));
