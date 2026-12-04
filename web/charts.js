const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const clock = (s) => {
  s = Math.max(0, Math.floor(s));
  const h = String(Math.floor(s / 3600)).padStart(2, "0");
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
  const sec = String(s % 60).padStart(2, "0");
  return `${h}:${m}:${sec}`;
};

function setupCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

const PAD = { left: 44, right: 8, top: 6, bottom: 18 };

function timeAxis(ctx, width, height, now, span, bottom) {
  ctx.fillStyle = css("--faint");
  ctx.font = "11px " + css("--mono");
  ctx.textAlign = "center";
  for (let s = 0; s <= span; s += 5) {
    const x = PAD.left + (width - PAD.left - PAD.right) * (1 - s / span);
    ctx.strokeStyle = css("--grid");
    ctx.beginPath();
    ctx.moveTo(x, PAD.top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.fillText(s === 0 ? "now" : `-${s}s`, x, height - 4);
  }
}

function xFor(t, now, span, width) {
  return PAD.left + (width - PAD.left - PAD.right) * (1 - (now - t) / span);
}

function drawSignals(canvas, data, now, key) {
  const { ctx, width, height } = setupCanvas(canvas);
  const bottom = height - PAD.bottom;
  const span = 30;
  timeAxis(ctx, width, height, now, span, bottom);
  const rows = data ? data[key] : [];
  if (!rows || !rows.length) return;

  let lo = Infinity, hi = -Infinity;
  for (const r of rows) for (const v of r) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (hi - lo < 1) { const mid = (hi + lo) / 2; lo = mid - 0.5; hi = mid + 0.5; }
  const margin = (hi - lo) * 0.08; lo -= margin; hi += margin;
  const y = (v) => PAD.top + (bottom - PAD.top) * (1 - (v - lo) / (hi - lo));

  ctx.fillStyle = css("--faint");
  ctx.textAlign = "right";
  ctx.font = "11px " + css("--mono");
  [hi, (hi + lo) / 2, lo].forEach((v) => ctx.fillText(v.toFixed(Math.abs(hi - lo) < 10 ? 1 : 0), PAD.left - 6, y(v) + 4));

  const colors = [css("--x"), css("--y"), css("--z")];
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  for (let c = 0; c < 3; c++) {
    ctx.strokeStyle = colors[c];
    ctx.beginPath();
    rows.forEach((r, i) => {
      const t = data.start + i / data.rate;
      const px = xFor(t, now, span, width);
      if (i === 0) ctx.moveTo(px, y(r[c])); else ctx.lineTo(px, y(r[c]));
    });
    ctx.stroke();
  }
}

function drawModel(canvas, model, events, now) {
  const { ctx, width, height } = setupCanvas(canvas);
  const strip = 16;
  const bottom = height - PAD.bottom - strip - 6;
  const span = 30;
  timeAxis(ctx, width, height, now, span, bottom);
  const y = (v) => PAD.top + (bottom - PAD.top) * (1 - v);

  ctx.fillStyle = css("--faint");
  ctx.textAlign = "right";
  ctx.font = "11px " + css("--mono");
  [1, 0.5, 0].forEach((v) => ctx.fillText(v.toFixed(1), PAD.left - 6, y(v) + 4));

  for (const e of events || []) {
    if (e.type === "meal" || e.end < now - span) continue;
    const x0 = Math.max(xFor(e.start, now, span, width), PAD.left);
    const x1 = xFor(e.end, now, span, width);
    ctx.fillStyle = e.type === "bite" ? css("--eating-soft") : css("--drinking-soft");
    ctx.fillRect(x0, PAD.top, Math.max(x1 - x0, 2), bottom - PAD.top);
  }

  if (!model || !model.labels.length) return;

  const series = [["eating", css("--eating")], ["drinking", css("--drinking")]];
  ctx.lineWidth = 1.8;
  for (const [name, color] of series) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    model[name].forEach((v, i) => {
      const px = xFor(model.start + i / model.rate, now, span, width);
      if (i === 0) ctx.moveTo(px, y(v)); else ctx.lineTo(px, y(v));
    });
    ctx.stroke();
  }

  const stripTop = bottom + 6;
  ctx.fillStyle = css("--grid");
  ctx.fillRect(PAD.left, stripTop, width - PAD.left - PAD.right, strip);
  const step = 1 / model.rate;
  let runStart = 0;
  for (let i = 1; i <= model.labels.length; i++) {
    if (i < model.labels.length && model.labels[i] === model.labels[runStart]) continue;
    const label = model.labels[runStart];
    if (label) {
      const x0 = Math.max(xFor(model.start + runStart * step, now, span, width), PAD.left);
      const x1 = xFor(model.start + i * step, now, span, width);
      ctx.fillStyle = label === 1 ? css("--eating") : css("--drinking");
      ctx.fillRect(x0, stripTop, Math.max(x1 - x0, 1.5), strip);
    }
    runStart = i;
  }
  ctx.fillStyle = css("--faint");
  ctx.textAlign = "right";
  ctx.fillText("label", PAD.left - 6, stripTop + 12);
}

function drawMeal(canvas, meal) {
  const { ctx, width, height } = setupCanvas(canvas);
  const bottom = height - PAD.bottom;
  const items = meal.history;
  const y = (v) => PAD.top + (bottom - PAD.top) * (1 - v);

  ctx.fillStyle = css("--faint");
  ctx.textAlign = "right";
  ctx.font = "11px " + css("--mono");
  [1, 0.5, 0].forEach((v) => ctx.fillText(v.toFixed(1), PAD.left - 6, y(v) + 4));

  const n = Math.max(items.length, 20);
  const slot = (width - PAD.left - PAD.right) / n;
  items.forEach((item, i) => {
    const x = PAD.left + (n - items.length + i) * slot;
    ctx.fillStyle = item.probability >= meal.start_threshold ? css("--eating") : css("--faint");
    const top = y(item.probability);
    ctx.fillRect(x + 1, top, Math.max(slot - 2, 1), bottom - top);
  });

  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = css("--muted");
  for (const t of [meal.start_threshold, meal.end_threshold]) {
    ctx.beginPath(); ctx.moveTo(PAD.left, y(t)); ctx.lineTo(width - PAD.right, y(t)); ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.fillStyle = css("--faint");
  ctx.textAlign = "left";
  ctx.fillText(`start ${meal.start_threshold} / end ${meal.end_threshold}`, PAD.left + 4, height - 4);
}

function renderLog(events, meal) {
  const log = $("log");
  const items = (events || []).slice().reverse();
  const gestureCount = items.filter((e) => e.type !== "meal").length;
  $("event-count").textContent = items.length ? `${items.length} event${items.length === 1 ? "" : "s"}, newest first` : "";
  if (!gestureCount && !items.length) {
    log.innerHTML = '<li class="empty">No bites or sips yet.</li>';
    return;
  }
  log.innerHTML = items.map((e) => {
    const detail = e.type === "meal" ? e.text : `${(e.end - e.start).toFixed(1)} s`;
    return `<li><span class="t">${clock(e.start)}</span><span class="tag ${e.type}">${e.type}</span><span class="d">${detail}</span></li>`;
  }).join("");
}




function render(state) {
  const info = state.info || {};
  $("source").textContent = [info.source, info.gesture_model && `gesture: ${info.gesture_model}`, info.meal_model && `meal: ${info.meal_model}`].filter(Boolean).join(" · ");
  $("clock").textContent = clock(state.time || 0);

  const status = $("status");
  status.classList.remove("live", "done", "lost");
  if (state.finished) { status.classList.add("done"); $("status-text").textContent = "Finished"; }
  else if (state.signals && state.connection && !state.connection.replaying && state.connection.seconds_since_message > 5) { status.classList.add("lost"); $("status-text").textContent = "Paused, no new data"; }
  else if (state.signals) { status.classList.add("live"); $("status-text").textContent = "Streaming"; }
  else { $("status-text").textContent = "Waiting for data"; }

  const counts = state.counts || { bite: 0, sip: 0 };
  $("bites").textContent = counts.bite;
  $("sips").textContent = counts.sip;
  const speed = state.speed || {};
  $("rate").textContent = speed.bites_per_minute ? speed.bites_per_minute.toFixed(1) : "–";
  $("gap").textContent = speed.median_seconds_between_bites ? speed.median_seconds_between_bites.toFixed(0) : "–";
  const events = state.events || [];
  const lastBite = events.filter((e) => e.type === "bite").pop();
  const lastSip = events.filter((e) => e.type === "sip").pop();
  $("bites-note").textContent = lastBite ? `last at ${clock(lastBite.start)}` : "";
  $("sips-note").textContent = lastSip ? `last at ${clock(lastSip.start)}` : "";

  const meal = state.meal;
  if (meal) {
    $("meal-panel").hidden = false;
    $("meal-state").textContent = meal.in_meal ? "Eating" : "Not eating";
    $("meal-state").style.color = meal.in_meal ? css("--eating") : "";
    $("meal-note").textContent = meal.in_meal ? `since ${clock(meal.since)}` : (meal.history.length ? "updates every 3 min" : "first update after 6 min");
    drawMeal($("meal"), meal);
  } else {
    $("meal-state").textContent = "Off";
    $("meal-note").textContent = "no meal model loaded";
  }

  const rates = state.rates;
  $("footer").innerHTML = rates
    ? `${info.sensor_source === "watch" ? "Watch" : "Phone"} ${rates.phone.toFixed(0)} readings/s → model ${rates.model.toFixed(0)}/s. Model look-ahead ${(info.lookahead || 0).toFixed(1)} s.`
      + (info.note ? ` <span class="note-warn">${info.note}</span>` : "")
    : "Waiting for sensor data.";

  const now = state.time || 0;
  drawSignals($("acc"), state.signals, now, "acc");
  drawSignals($("gyro"), state.signals, now, "gyro");
  drawModel($("model"), state.model, events, now);
  renderLog(events, meal);
}


export { render, clock, drawSignals, drawModel, drawMeal, renderLog, $ };
