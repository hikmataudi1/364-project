import { initializeApp } from "https://www.gstatic.com/firebasejs/11.0.2/firebase-app.js";
import {
  getAuth, GoogleAuthProvider, onAuthStateChanged, signInWithPopup, signInWithRedirect, signOut,
} from "https://www.gstatic.com/firebasejs/11.0.2/firebase-auth.js";
import {
  getFirestore, collection, doc, setDoc, getDocs, deleteDoc, query, orderBy, limit, serverTimestamp, Timestamp,
} from "https://www.gstatic.com/firebasejs/11.0.2/firebase-firestore.js";
import { firebaseConfig, defaultApiUrl } from "./config.js";
import { render, clock, $ } from "./charts.js";

const firebase = initializeApp(firebaseConfig);
const auth = getAuth(firebase);
const db = getFirestore(firebase);

const store = {
  get(key, fallback) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch {} },
};

let user = null;
let session = null;
let pollTimer = null;
let lastState = null;
let lastSaved = 0;

const apiUrl = () => ($("api-url").value.trim() || defaultApiUrl).replace(/\/+$/, "");

async function api(path, options = {}) {
  const response = await fetch(apiUrl() + path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch {}
    throw new Error(`${response.status}: ${detail}`);
  }
  return response.json();
}

function show(view) {
  for (const name of ["live", "history"]) {
    $(`${name}-view`).classList.toggle("hidden", name !== view);
  }
  for (const button of $("nav").querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.view === view);
  }
  if (view === "history") loadHistory();
}

$("nav").addEventListener("click", (event) => {
  const view = event.target.dataset?.view;
  if (view) show(view);
});

$("sign-in").addEventListener("click", async () => {
  $("login-error").textContent = "";
  const provider = new GoogleAuthProvider();
  try {
    await signInWithPopup(auth, provider);
  } catch (error) {
    if (error.code === "auth/popup-blocked") return signInWithRedirect(auth, provider);
    if (error.code !== "auth/popup-closed-by-user") $("login-error").textContent = error.message;
  }
});

$("sign-out").addEventListener("click", () => signOut(auth));

onAuthStateChanged(auth, (current) => {
  user = current;
  $("login-view").classList.toggle("hidden", !!user);
  $("nav").classList.toggle("hidden", !user);
  $("user").classList.toggle("hidden", !user);
  if (!user) {
    $("live-view").classList.add("hidden");
    $("history-view").classList.add("hidden");
    return;
  }
  $("user-name").textContent = user.displayName || user.email;
  $("avatar").src = user.photoURL || "";
  $("avatar").hidden = !user.photoURL;
  show("live");
  loadModels();
});

async function loadModels() {
  $("api-url").value = store.get("apiUrl", defaultApiUrl);
  $("setup-msg").textContent = "Connecting to the model server…";
  $("setup-msg").classList.remove("error");
  $("start").disabled = true;
  try {
    const models = await api("/models");
    $("gesture-run").innerHTML = models.gesture.map((m) => {
      const parts = [m.model, m.lookahead_seconds != null ? `${m.lookahead_seconds}s look-ahead` : null,
        m.rotation_augmented ? "rotation robust" : null, m.bite_f1 ? `bite F1 ${m.bite_f1.f1}` : null].filter(Boolean);
      return `<option value="${m.run}">${m.run} (${parts.join(", ")})</option>`;
    }).join("");
    $("gesture-run").value = store.get("gestureRun", models.default_gesture);
    if (!$("gesture-run").value) $("gesture-run").value = models.default_gesture;
    $("profile").innerHTML = models.profiles.map((p) => `<option>${p}</option>`).join("");
    $("profile").value = store.get("profile", "sensor_logger");
    const watchSupported = models.sensor_sources?.includes("watch");
    $("sensor-source").querySelector('[value="watch"]').disabled = !watchSupported;
    $("sensor-source").value = watchSupported ? store.get("sensorSource", "phone") : "phone";
    $("axes").value = store.get("axes", "x,y,z");
    $("meal-on").checked = store.get("mealOn", "1") === "1";
    $("meal-on").dataset.run = models.default_meal || "";
    updateHint(models);
    $("gesture-run").onchange = () => updateHint(models);
    $("setup-msg").textContent = "Model server ready. The first request after a quiet period can take a minute while it wakes up.";
    $("start").disabled = false;
  } catch (error) {
    $("setup-msg").textContent = `Model server not reachable (${error.message}). Check the URL and press Start to retry.`;
    $("setup-msg").classList.add("error");
    $("start").disabled = false;
    $("start").dataset.retry = "1";
  }
}

function updateHint(models) {
  const m = models.gesture.find((item) => item.run === $("gesture-run").value);
  $("gesture-hint").textContent = !m ? "" : m.causal
    ? "causal: suited to live streaming"
    : `non-causal: results lag ${m.lookahead_seconds}s behind`;
}

$("start").addEventListener("click", async () => {
  if ($("start").dataset.retry) {
    delete $("start").dataset.retry;
    store.set("apiUrl", apiUrl());
    return loadModels();
  }
  store.set("apiUrl", apiUrl());
  store.set("gestureRun", $("gesture-run").value);
  store.set("profile", $("profile").value);
  store.set("sensorSource", $("sensor-source").value);
  store.set("axes", $("axes").value);
  store.set("mealOn", $("meal-on").checked ? "1" : "0");
  $("start").disabled = true;
  $("setup-msg").textContent = "Starting…";
  $("setup-msg").classList.remove("error");
  try {
    const created = await api("/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        gesture_run: $("gesture-run").value,
        meal_run: $("meal-on").checked ? $("meal-on").dataset.run || null : null,
        profile: $("profile").value,
        sensor_source: $("sensor-source").value,
        axes: $("axes").value.trim() || "x,y,z",
      }),
    });
    session = { ...created, startedAt: new Date(), saved: false };
    const watch = created.info.sensor_source === "watch";
    $("connect-title").textContent = watch ? "Connect your Apple Watch via iPhone" : "Connect your phone";
    $("phone-status-text").textContent = watch ? "Waiting for watch data" : "Waiting for phone data";
    $("connect-steps").innerHTML = watch
      ? `<li>Open Sensor Logger on the paired iPhone and Apple Watch. Enable Wrist Motion on the iPhone.</li>
         <li>On the iPhone, enable HTTP Push and paste this session URL.</li>
         <li>Turn on Standardise Units &amp; Frames. Wear the watch on your eating wrist.</li>
         <li>Start recording from the iPhone with the watch connected. Move the watch and check the graphs.</li>`
      : `<li>Open Sensor Logger and turn on Accelerometer, Gravity and Gyroscope.</li>
         <li>Enable HTTP Push and paste this session URL.</li>
         <li>Turn on Standardise Units &amp; Frames. Strap the phone to your eating wrist.</li>
         <li>Start recording and check the graphs.</li>`;
    $("setup-panel").classList.add("hidden");
    $("connect-panel").classList.remove("hidden");
    $("dashboard").classList.remove("hidden");
    $("push-url").textContent = created.push_url;
    $("qr").innerHTML = "";
    if (window.QRCode) new QRCode($("qr"), { text: created.push_url, width: 160, height: 160 });
    $("live-msg").textContent = "";
    $("stop").disabled = false;
    lastState = null;
    lastSaved = Date.now();
    poll();
  } catch (error) {
    $("setup-msg").textContent = `Could not start: ${error.message}`;
    $("setup-msg").classList.add("error");
  } finally {
    $("start").disabled = false;
  }
});

$("copy-url").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("push-url").textContent);
    $("copy-url").textContent = "Copied";
    setTimeout(() => ($("copy-url").textContent = "Copy"), 1500);
  } catch {}
});

$("replay-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file || !session) return;
  const form = new FormData();
  form.append("file", file);
  $("live-msg").textContent = `Uploading ${file.name}…`;
  try {
    await api(`/sessions/${session.id}/replay?speed=4`, { method: "POST", body: form });
    session.source = `replay ${file.name}`;
    $("live-msg").textContent = `Replaying ${file.name} at 4× speed.`;
  } catch (error) {
    $("live-msg").textContent = `Replay failed: ${error.message}`;
  }
  event.target.value = "";
});

function phoneStatus(state) {
  const c = state.connection || {};
  const watch = state.info?.sensor_source === "watch";
  const device = watch ? "Watch" : "Phone";
  const pill = $("phone-status");
  pill.classList.remove("live", "lost", "done");
  let text = `Waiting for ${device.toLowerCase()} data`;
  if (state.finished) { pill.classList.add("done"); text = "Finished"; }
  else if (c.replaying) { pill.classList.add("live"); text = "Replaying file"; }
  else if (c.seconds_since_message != null && c.seconds_since_message < 5) {
    pill.classList.add("live");
    text = state.signals && state.signals.acc.length
      ? `${device} streaming` : `Connected, waiting for ${device.toLowerCase()} data`;
  } else if (c.messages) { pill.classList.add("lost"); text = `No data for ${Math.round(c.seconds_since_message)} s`; }
  $("phone-status-text").textContent = text;
  const needed = watch ? ["wrist motion"] : ["accelerometer", "gravity", "gyroscope"];
  const missing = needed.filter((s) => c.sensors?.length && !c.sensors.includes(s));
  if (missing.length && !state.finished && !c.replaying) {
    $("live-msg").textContent = `Waiting for ${missing.join(", ")}. Check the selected sensors and watch connection in Sensor Logger.`;
    $("live-msg").dataset.sensorWarning = "1";
  } else if ($("live-msg").dataset.sensorWarning) {
    $("live-msg").textContent = "";
    delete $("live-msg").dataset.sensorWarning;
  }
  if (c.error) $("live-msg").textContent = `Input error: ${c.error}`;
}

async function poll() {
  clearTimeout(pollTimer);
  if (!session) return;
  try {
    const state = await api(`/sessions/${session.id}/state`);
    session.failures = 0;
    lastState = state;
    render(state);
    phoneStatus(state);
    if (state.time > 0 && Date.now() - lastSaved > 30000) {
      lastSaved = Date.now();
      saveSession(state, false).catch(() => {});
    }
    if (state.finished && !session.saved) return finishSession(false);
  } catch (error) {
    session.failures = (session.failures || 0) + 1;
    if (String(error.message).startsWith("404")) {
      $("live-msg").textContent = "The server no longer has this session (it restarted or expired).";
      if (lastState && lastState.time > 0) await saveSession(lastState, true).catch(() => {});
      return resetLive();
    }
    if (session.failures > 3) $("phone-status-text").textContent = "Model server unreachable, retrying";
  }
  pollTimer = setTimeout(poll, 500);
}

function summarize(state) {
  const events = (state.all_events || state.events || []).filter((e) => e.type === "bite" || e.type === "sip");
  return {
    events: events.slice(-3000).map((e) => ({ type: e.type, start: +e.start.toFixed(2), end: +e.end.toFixed(2) })),
    meals: (state.meals_found || []).map((m) => ({ start: m.start, end: m.end })),
  };
}

async function saveSession(state, final) {
  if (!user || !session || !state) return;
  const info = state.info || {};
  const { events, meals } = summarize(state);
  await setDoc(doc(db, "users", user.uid, "sessions", session.id), {
    startedAt: Timestamp.fromDate(session.startedAt),
    updatedAt: serverTimestamp(),
    finished: !!final,
    durationSeconds: Math.round(state.time || 0),
    bites: state.counts?.bite || 0,
    sips: state.counts?.sip || 0,
    bitesPerMinute: state.speed?.bites_per_minute ?? null,
    medianSecondsBetweenBites: state.speed?.median_seconds_between_bites ?? null,
    mealsDetected: meals.length,
    inMealAtEnd: !!state.meal?.in_meal,
    gestureModel: info.gesture_model || null,
    mealModel: info.meal_model || null,
    profile: info.profile || null,
    axes: info.axes || null,
    source: session.source || info.source || "phone push",
    sensorSource: info.sensor_source || "phone",
    events,
    meals,
  }, { merge: true });
}

async function finishSession(callStop) {
  $("stop").disabled = true;
  $("live-msg").textContent = "Saving…";
  try {
    const state = callStop
      ? await api(`/sessions/${session.id}/stop`, { method: "POST" })
      : await api(`/sessions/${session.id}/state?full=true`);
    render(state);
    if (state.time > 0) {
      await saveSession(state, true);
      session.saved = true;
      $("live-msg").textContent = `Saved to your history: ${state.counts.bite} bites, ${state.counts.sip} sips in ${clock(state.time)}.`;
    } else {
      $("live-msg").textContent = "No sensor data arrived, nothing to save.";
    }
  } catch (error) {
    $("live-msg").textContent = `Could not save: ${error.message}`;
    $("stop").disabled = false;
    return;
  }
  clearTimeout(pollTimer);
  const message = $("live-msg").textContent;
  resetLive();
  $("setup-msg").textContent = message;
}

function resetLive() {
  clearTimeout(pollTimer);
  session = null;
  $("setup-panel").classList.remove("hidden");
  $("connect-panel").classList.add("hidden");
}

$("stop").addEventListener("click", () => session && finishSession(true));

window.addEventListener("resize", () => lastState && render(lastState));
window.addEventListener("beforeunload", (event) => {
  if (session && lastState && lastState.time > 0 && !session.saved) {
    saveSession(lastState, false).catch(() => {});
    event.preventDefault();
  }
});

let history = [];

async function loadHistory() {
  if (!user) return;
  $("detail").classList.add("hidden");
  const rows = $("history-rows");
  try {
    const snap = await getDocs(query(collection(db, "users", user.uid, "sessions"), orderBy("startedAt", "desc"), limit(200)));
    history = snap.docs.map((d) => ({ id: d.id, ...d.data() }));
  } catch (error) {
    rows.innerHTML = `<tr><td colspan="8" class="msg error">Could not load history: ${error.message}</td></tr>`;
    return;
  }
  $("history-count").textContent = history.length ? `${history.length} saved` : "";
  if (!history.length) {
    rows.innerHTML = '<tr><td colspan="8" class="empty">No sessions yet. Start one from the Live tab.</td></tr>';
    $("totals").innerHTML = "";
    return;
  }
  rows.innerHTML = history.map((h, i) => {
    const date = h.startedAt?.toDate ? h.startedAt.toDate().toLocaleString() : "";
    return `<tr class="row" data-index="${i}"><td>${date}${h.finished ? "" : " <span class=\"sub\">(unfinished)</span>"}</td><td>${clock(h.durationSeconds || 0)}</td>`
      + `<td>${h.bites}</td><td>${h.sips}</td><td>${h.bitesPerMinute ? h.bitesPerMinute.toFixed(1) : "–"}</td>`
      + `<td>${h.mealsDetected ?? 0}</td><td class="sub">${h.gestureModel || ""}</td>`
      + `<td><button class="btn small" data-delete="${i}">Delete</button></td></tr>`;
  }).join("");

  const total = (key) => history.reduce((sum, h) => sum + (h[key] || 0), 0);
  const minutes = total("durationSeconds") / 60;
  const tile = (label, value, note) => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div><div class="note">${note}</div></div>`;
  const rates = history.filter((h) => h.bitesPerMinute).map((h) => h.bitesPerMinute);
  $("totals").innerHTML = tile("Sessions", history.length, "saved")
    + tile("Monitored", minutes < 60 ? `${minutes.toFixed(0)}m` : `${(minutes / 60).toFixed(1)}h`, "total time")
    + tile("Bites", total("bites"), "all sessions")
    + tile("Sips", total("sips"), "all sessions")
    + tile("Avg speed", rates.length ? (rates.reduce((a, b) => a + b, 0) / rates.length).toFixed(1) : "–", "bites per minute");
}

$("history-rows").addEventListener("click", async (event) => {
  const del = event.target.dataset?.delete;
  if (del != null) {
    event.stopPropagation();
    const item = history[+del];
    if (!confirm("Delete this session from your history? This cannot be undone.")) return;
    await deleteDoc(doc(db, "users", user.uid, "sessions", item.id));
    return loadHistory();
  }
  const row = event.target.closest("tr.row");
  if (row) showDetail(history[+row.dataset.index]);
});

function showDetail(h) {
  $("detail").classList.remove("hidden");
  const date = h.startedAt?.toDate ? h.startedAt.toDate().toLocaleString() : "";
  $("detail-title").innerHTML = `${date} <span class="sub">${h.bites} bites, ${h.sips} sips, ${clock(h.durationSeconds || 0)}, ${h.gestureModel || ""}${h.axes ? `, axes ${h.axes}` : ""}</span>`;
  const canvas = $("timeline");
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const span = Math.max(h.durationSeconds || 1, 1);
  const styles = getComputedStyle(document.documentElement);
  const color = (name) => styles.getPropertyValue(name).trim();
  ctx.fillStyle = color("--grid");
  ctx.fillRect(0, 20, width, 30);
  for (const m of h.meals || []) {
    ctx.fillStyle = color("--eating-soft");
    ctx.fillRect((m.start / span) * width, 14, Math.max(((m.end - m.start) / span) * width, 2), 42);
  }
  for (const e of h.events || []) {
    ctx.fillStyle = e.type === "bite" ? color("--eating") : color("--drinking");
    ctx.fillRect((e.start / span) * width, e.type === "bite" ? 20 : 35, Math.max(((e.end - e.start) / span) * width, 2), 15);
  }
  ctx.fillStyle = color("--faint");
  ctx.font = "11px " + color("--mono");
  ctx.fillText("0:00", 2, 66);
  ctx.textAlign = "right";
  ctx.fillText(clock(span), width - 2, 66);
  const events = (h.events || []).slice().reverse();
  $("detail-log").innerHTML = events.length
    ? events.map((e) => `<li><span class="t">${clock(e.start)}</span><span class="tag ${e.type}">${e.type}</span><span class="d">${(e.end - e.start).toFixed(1)} s</span></li>`).join("")
    : '<li class="empty">No bites or sips in this session.</li>';
  $("detail").scrollIntoView({ behavior: "smooth" });
}
