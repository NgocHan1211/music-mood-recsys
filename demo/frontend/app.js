"use strict";

const el = id => document.getElementById(id);
const sliders = ["valence", "energy", "taste"].map(el);
const [valence, energy, taste] = sliders;
const pad = el("mood-pad");
const player = el("audio");
const accountMenu = el("account-menu");
const colors = { vui: "#f6c779", buon: "#95a6fd", thu_gian: "#85dec1", nang_dong: "#ffa17d", cang_thang: "#e695c6" };
let session, selectedTrack, pendingPlay, listRequest, timer;
let authMode = "login";
let tab = "discover";
let collection;
let tracks = [];

function node(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

async function api(path, body, signal) {
  const options = { signal };
  if (body !== undefined) {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  const response = await fetch("/api/" + path, options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error);
    error.status = response.status;
    throw error;
  }
  return data;
}

function showAuth() {
  session = null;
  listRequest?.abort();
  player.pause();
  player.removeAttribute("src");
  player.hidden = true;
  player.load();
  selectedTrack = pendingPlay = null;
  el("player-title").textContent = "Chọn một bài để nghe";
  el("player-status").textContent = "";
  el("player-spotify").hidden = true;
  el("account-email").textContent = "";
  accountMenu.open = false;
  accountMenu.hidden = true;
  el("library").hidden = true;
  el("auth").hidden = false;
}

function choosePreset(preset) {
  valence.value = Math.round(preset.v * 100);
  energy.value = Math.round(preset.e * 100);
  updateSliders();
}

function showLibrary(data) {
  session = data;
  const name = data.email.split("@")[0];
  el("account-email").textContent = data.email;
  el("profile-name").textContent = name;
  el("account-name").textContent = name;
  el("account-avatar").textContent = name.charAt(0).toLocaleUpperCase("vi");
  el("auth").hidden = true;
  el("library").hidden = false;
  accountMenu.hidden = false;
  el("model-mode").textContent = "Danh mục mẫu DS300 · " + data.mood + " · " + data.model;
  el("presets").replaceChildren(...data.presets.map(preset => {
    const button = node("button", "preset", preset.label);
    button.type = "button";
    button.onclick = () => choosePreset(preset);
    return button;
  }));
  for (const id of ["journey-from", "journey-to"]) {
    el(id).replaceChildren(...data.presets.map(preset => {
      const option = document.createElement("option");
      option.value = preset.id;
      option.textContent = preset.label;
      return option;
    }));
  }
  el("journey-from").value = "buon";
  el("journey-to").value = "vui";
  el("journey-steps-value").value = el("journey-steps").value + " bài";
  taste.value = 50;
  taste.disabled = true;
  const preset = data.presets.find(item => item.id === "thu_gian");
  valence.value = Math.round(preset.v * 100);
  energy.value = Math.round(preset.e * 100);
  syncControls();
  el("search").value = "";
  setTab("discover");
}

function renderDiscovery(data) {
  const palettes = ["ocean", "mauve", "amber", "pine", "berry"];
  function cards(container, items, describe) {
    el(container).replaceChildren(...items.map((item, index) => {
      const { title, subtitle, action, play = false } = describe(item);
      const button = node("button", "music-card", "");
      button.type = "button";
      const art = node("span", "cover cover-" + palettes[index % palettes.length], play ? "▶" : "");
      art.setAttribute("aria-hidden", "true");
      button.append(art, node("strong", "", title), node("span", "secondary", subtitle));
      button.onclick = action;
      return button;
    }));
  }
  el("discover-status").textContent = "";
  cards("trending", data.trending, track => ({
    title: track.title, subtitle: track.artist + " · " + track.play_count + " lượt",
    play: true, action: () => play(track),
  }));
  if (!data.trending.length) {
    el("trending").append(node("p", "secondary", "Chưa có lượt nghe trong 7 ngày qua."));
  }
  cards("playlists", data.playlists, playlist => ({
    title: playlist.label, subtitle: playlist.track_count + " bài",
    action: () => openCollection("mood", playlist.id, "Playlist " + playlist.label),
  }));
  cards("albums", data.artists, artist => ({
    title: artist.artist, subtitle: artist.track_count + " bài · tuyển tập",
    action: () => openCollection("artist", artist.artist, artist.artist),
  }));
}

function openCollection(key, value, title) {
  collection = { key, value, title };
  setTab("collection");
}

async function loadList() {
  if (!session) return;
  listRequest?.abort();
  const controller = new AbortController();
  listRequest = controller;
  const activeTab = tab;
  const params = new URLSearchParams({
    v: Number(valence.value) / 100, e: Number(energy.value) / 100, alpha: Number(taste.value) / 100,
  });
  const endpoint = activeTab === "recommend" ? "recommend?" + params
    : activeTab === "journey" ? "journey?" + new URLSearchParams({
        from: el("journey-from").value, to: el("journey-to").value, steps: el("journey-steps").value,
      })
    : activeTab === "collection" ? "collection?" + new URLSearchParams({ [collection.key]: collection.value })
    : activeTab;
  try {
    const data = await api(endpoint, undefined, controller.signal);
    if (controller.signal.aborted) return;
    if (activeTab === "discover") {
      renderDiscovery(data);
      return;
    }
    if (activeTab === "journey") {
      tracks = data.steps;
      drawJourney(data);
      renderTracks();
      return;
    }
    tracks = data.tracks;
    if (activeTab === "recommend") {
      el("active-mood").textContent = data.target;
      taste.disabled = !data.personalized;
      el("taste-help").textContent = data.personalized
        ? "Điểm gu được tính từ lịch sử nghe của tài khoản."
        : "Nghe một bài để bắt đầu tạo gu nghe.";
      syncControls();
    }
    renderTracks();
  } catch (error) {
    if (error.name === "AbortError") return;
    if (error.status === 401) showAuth();
    else el(activeTab === "discover" ? "discover-status" : "list-status").textContent = error.message;
  }
}

function syncControls() {
  el("valence-value").value = valence.value + "%";
  el("energy-value").value = energy.value + "%";
  el("taste-value").value = (taste.disabled ? "0" : taste.value) + "% gu";
  el("mood-point").style.left = valence.value + "%";
  el("mood-point").style.top = (100 - Number(energy.value)) + "%";
}

function updateSliders() {
  syncControls();
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (tab === "recommend") loadList();
    else if (session) setTab("recommend");
  }, 100);
}

function setTab(next) {
  clearTimeout(timer);
  tab = next;
  listRequest?.abort();
  accountMenu.open = false;
  el("profile").hidden = next !== "profile";
  el("discovery").hidden = next !== "discover";
  el("results").hidden = next === "discover" || next === "profile";
  el("mood-controls").hidden = next !== "recommend";
  el("journey-controls").hidden = next !== "journey";
  if (next !== "journey") clearJourney();
  el("results").classList.toggle("single-column", next !== "recommend");
  el("discover-status").textContent = next === "discover" ? "Đang tải…" : "";
  tracks = [];
  renderTracks();
  el("list-status").textContent = "Đang tải…";
  el("recommendations-title").textContent = next === "collection" ? collection.title
    : { recommend: "Gợi ý cho bạn", tracks: "Tìm bài hát", history: "Lịch sử nghe",
        journey: "Hành trình cảm xúc" }[next] || "";
  for (const button of document.querySelectorAll("[data-tab]")) {
    if (button.dataset.tab === next) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  if (next !== "profile") loadList();
}

function clearJourney() {
  el("journey-arc").textContent = "";
  el("journey-map").replaceChildren(el("journey-map").querySelector("desc"));
}

function drawJourney(data) {
  const svg = el("journey-map");
  const ns = "http://www.w3.org/2000/svg";
  const label = id => session?.presets.find(item => item.id === id)?.label || id;
  el("journey-arc").textContent = label(data.from) + " → " + label(data.to);
  // Chỉ vẽ ĐIỂM MỤC TIÊU, suy được từ tâm nhóm mà /api/session đã công khai.
  // Tọa độ thật của từng bài là v_gold/e_gold — đáp án vòng gán nhãn, không gửi ra.
  const x = v => v * 100;
  const y = e => (1 - e) * 100;
  const diem = data.steps.map(step => [x(step.target_v), y(step.target_e)]);
  const ve = (tag, attrs) => {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return node;
  };
  const con = [svg.querySelector("desc"),
               ve("polyline", { class: "arc", points: diem.map(d => d.join(",")).join(" ") })];
  diem.forEach(([cx, cy], index) => {
    const cuoi = index === 0 || index === diem.length - 1;
    con.push(ve("circle", { class: cuoi ? "stop ends" : "stop", cx, cy, r: cuoi ? 3.4 : 2 }));
  });
  svg.replaceChildren(...con);
}

function renderTracks() {
  const list = el("tracks");
  const normalize = text => text.toLocaleLowerCase("vi").normalize("NFD").replace(/\p{M}/gu, "").replaceAll("đ", "d");
  const query = tab === "tracks" ? normalize(el("search").value.trim()) : "";
  const matches = tracks.filter(track => normalize(track.title + " " + track.artist).includes(query));
  el("track-count").textContent = matches.length + " bài";
  el("list-status").textContent = matches.length ? "" : tab === "history" ? "Chưa có lượt nghe." : "Chưa có bài phù hợp.";
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.track : null;
  list.replaceChildren(...matches.map(track => {
    const row = node("li", "track", "");
    const button = node("button", "artwork", "▶");
    button.type = "button";
    button.dataset.track = track.id;
    button.style.setProperty("--accent", colors[track.mood] || "#9be8cc");
    button.setAttribute("aria-label", "Nghe thử " + track.title);
    button.onclick = () => play(track);
    const info = node("div", "track-info", "");
    info.append(node("strong", "", track.title), node("span", "secondary", track.artist));
    if (track.step) {
      row.classList.add("track-step");
      row.append(node("span", "step-badge", String(track.step)));
    }
    const preset = session?.presets.find(item => item.id === track.mood);
    const meta = node("span", "track-mood", preset?.label || "");
    row.append(button, info, meta);
    if (track.spotify) {
      const link = node("a", "track-link", "Spotify");
      link.href = track.spotify;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      row.append(link);
    }
    return row;
  }));
  if (focused) {
    const button = Array.from(list.querySelectorAll("button")).find(item => item.dataset.track === focused);
    if (button) button.focus({ preventScroll: true });
  }
}

function play(track) {
  selectedTrack = pendingPlay = track;
  el("player-title").textContent = track.title + " · " + track.artist;
  el("player-status").textContent = "";
  el("player-spotify").href = track.spotify;
  el("player-spotify").hidden = !track.spotify;
  player.hidden = false;
  player.src = track.preview;
  player.play().catch(error => {
    if (selectedTrack === track && error.name !== "AbortError") previewError();
  });
}

function previewError() {
  if (!selectedTrack) return;
  pendingPlay = null;
  player.hidden = true;
  el("player-status").textContent = "Preview chưa phát được. Bạn có thể mở bài trong Spotify.";
}

player.addEventListener("error", previewError);
player.addEventListener("playing", async () => {
  if (!pendingPlay) return;
  const track = pendingPlay;
  pendingPlay = null;
  try {
    await api("plays", { track_id: track.id });
    if (["recommend", "discover", "history"].includes(tab)) loadList();
  } catch (error) {
    if (selectedTrack === track) el("player-status").textContent = "Chưa lưu được lịch sử nghe. " + error.message;
  }
});

for (const slider of sliders) slider.addEventListener("input", updateSliders);
function movePoint(event) {
  const rect = pad.getBoundingClientRect();
  const percent = x => Math.round(100 * Math.max(0, Math.min(1, x)));
  valence.value = percent((event.clientX - rect.left) / rect.width);
  energy.value = percent(1 - (event.clientY - rect.top) / rect.height);
  updateSliders();
}
pad.addEventListener("pointerdown", event => {
  if (event.button !== 0 || !event.isPrimary) return;
  pad.setPointerCapture(event.pointerId);
  movePoint(event);
});
pad.addEventListener("pointermove", event => {
  if (pad.hasPointerCapture(event.pointerId)) movePoint(event);
});
for (const button of document.querySelectorAll("[data-tab]")) {
  button.onclick = () => {
    setTab(button.dataset.tab);
    if (button.dataset.tab === "tracks") el("search").focus();
    if (button.dataset.tab === "history") {
      const title = el("recommendations-title");
      title.tabIndex = -1;
      title.focus();
    }
  };
}
el("show-profile").onclick = () => {
  setTab("profile");
  const title = el("profile-title");
  title.tabIndex = -1;
  title.focus();
};
document.addEventListener("click", event => {
  if (!accountMenu.contains(event.target)) accountMenu.open = false;
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && accountMenu.open) {
    accountMenu.open = false;
    accountMenu.querySelector("summary").focus();
  }
});
for (const id of ["journey-from", "journey-to"]) {
  el(id).addEventListener("change", () => { if (tab === "journey") loadList(); });
}
el("journey-steps").addEventListener("input", () => {
  el("journey-steps-value").value = el("journey-steps").value + " bài";
  clearTimeout(timer);
  timer = setTimeout(() => { if (tab === "journey") loadList(); }, 120);
});
el("mood-cta").onclick = () => {
  setTab("recommend");
  valence.focus();
};
el("search-wrap").onsubmit = event => {
  event.preventDefault();
  if (tab !== "tracks") setTab("tracks");
};
el("search").addEventListener("input", () => {
  if (tab === "tracks") renderTracks();
  else setTab("tracks");
});

el("auth-toggle").onclick = () => {
  authMode = authMode === "login" ? "register" : "login";
  const registering = authMode === "register";
  el("auth-submit").textContent = registering ? "Tạo tài khoản" : "Đăng nhập";
  el("auth-toggle").textContent = registering ? "Đã có tài khoản" : "Tạo tài khoản";
  el("auth-form").elements.password.autocomplete = registering ? "new-password" : "current-password";
  el("auth-error").textContent = "";
};
el("auth-form").onsubmit = async event => {
  event.preventDefault();
  el("auth-submit").disabled = true;
  el("auth-error").textContent = "";
  try {
    await api(authMode, Object.fromEntries(new FormData(event.currentTarget)));
    event.target.reset();
    showLibrary(await api("session"));
  } catch (error) {
    el("auth-error").textContent = error.message;
  } finally {
    el("auth-submit").disabled = false;
  }
};
el("logout").onclick = async () => {
  try {
    await api("logout", {});
    showAuth();
  } catch (error) {
    if (error.status === 401) showAuth();
    else el("list-status").textContent = error.message;
  }
};
api("session").then(showLibrary).catch(error => {
  showAuth();
  if (error.status !== 401) el("auth-error").textContent = error.message;
});
