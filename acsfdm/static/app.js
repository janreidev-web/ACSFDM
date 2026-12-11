const $ = (id) => document.getElementById(id);

let currentStatus = null;
let calActive = false;
let calPoints = [];
let hydratedInputs = false;

async function postJson(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    alert(err.detail || "Request failed");
    return null;
  }
  return res.json();
}

function stateBadgeClass(state) {
  if (state === "MOVING_FORWARD") return "pill pill-move";
  if (["STOPPED_AT_POINT", "DIBBLING_HOLE", "DISPENSING_SEED", "DISPENSING_FERTILIZER"].includes(state)) {
    return "pill pill-action";
  }
  if (["LINE_FINISHED", "ALERT_STOPPED", "POWER_OFF"].includes(state)) return "pill pill-alert";
  return "pill pill-ready";
}

function renderStatus(s) {
  currentStatus = s;
  const stEl = $("stateBadge");
  stEl.textContent = s.state;
  stEl.className = stateBadgeClass(s.state);

  $("trackBadge").textContent = `Track: ${s.tracking.method} (${s.tracking.ok ? "OK" : "HOLD"})`;
  $("fpsBadge").textContent = `${s.fps} FPS`;

  const pwr = $("btnPower");
  pwr.textContent = s.powered_on ? "POWER: ON" : "POWER: OFF";
  pwr.className = s.powered_on ? "btn btn-power on" : "btn btn-power off";

  $("rowLabel").textContent = `Row ${s.row_index + 1} (${s.seed_mode})`;
  $("mY").textContent = `${s.robot_y_cm.toFixed(1)} cm`;
  $("mX").textContent = `${s.robot_x_cm >= 0 ? "+" : ""}${s.robot_x_cm.toFixed(1)} cm`;
  $("mNext").textContent = s.next_checkpoint_type
    ? `${s.distance_to_stop_cm.toFixed(1)} cm (${s.next_checkpoint_type})`
    : "Done";
  $("mHoles").textContent = String(s.total_holes_planted);
  $("mSeeds").textContent = `${s.total_seeds_detected} / ${s.total_seeds_expected} (${s.seed_accuracy_pct}%)`;
  $("mFert").textContent = `${s.total_fertilizer_grams.toFixed(1)} g`;
  $("mSeedHopper").textContent = String(s.seed_hopper_remaining);
  $("mFertHopper").textContent = `${s.fertilizer_hopper_grams.toFixed(0)} g`;

  $("btnHybrid").classList.toggle("active", s.seed_mode === "HYBRID");
  $("btnOpv").classList.toggle("active", s.seed_mode === "OPV");
  $("btnCamOnboard").classList.toggle("active", s.config.camera_mode === "onboard");
  $("btnCamOverhead").classList.toggle("active", s.config.camera_mode === "overhead");
  $("chkBevInset").checked = s.tracking.show_bev_inset;
  $("chkTrackIdle").checked = s.tracking.track_when_idle;

  // Checkpoint strip
  const strip = $("checkpointStrip");
  strip.innerHTML = "";
  const nextY = s.next_checkpoint_y_cm;
  for (const cp of s.checkpoints) {
    const div = document.createElement("div");
    let cls = "cp-chip";
    if (cp.completed) cls += " done";
    else if (nextY !== null && Math.abs(cp.y_cm - nextY) < 0.05) cls += " active";
    if (cp.type === "LINE_END") cls += " eol";
    div.className = cls;
    const shortType = cp.type === "SEED" ? `S${cp.hole}` : cp.type === "FERTILIZER" ? `F${cp.hole}` : "EOL";
    const info =
      cp.type === "SEED" && cp.completed
        ? `${cp.y_cm.toFixed(0)}cm (${cp.seeds}s)`
        : cp.type === "FERTILIZER" && cp.completed
          ? `${cp.y_cm.toFixed(0)}cm (${cp.fert_g}g)`
          : `${cp.y_cm.toFixed(0)} cm`;
    div.innerHTML = `<span class="cp-title">${shortType}</span><span class="cp-sub">${info}</span>`;
    strip.appendChild(div);
  }

  // Notifications
  const alerts = $("alertsList");
  alerts.innerHTML = "";
  if (!s.notifications.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "No active alerts. Machine nominal.";
    alerts.appendChild(li);
  } else {
    for (const n of [...s.notifications].reverse()) {
      const li = document.createElement("li");
      li.textContent = n;
      alerts.appendChild(li);
    }
  }

  // Action log
  const logBox = $("actionLog");
  logBox.innerHTML = "";
  for (const e of [...s.action_log].reverse()) {
    const row = document.createElement("div");
    row.className = "log-row";
    row.textContent = `[${e.checkpoint_id} @ ${e.y_cm.toFixed(1)}cm] ${e.message}`;
    logBox.appendChild(row);
  }

  // ESP32 status
  const espBadge = $("espBadge");
  espBadge.textContent = `${s.esp32.transport.toUpperCase()} ${s.esp32.connected ? "OK" : "ERR"}`;
  espBadge.className = s.esp32.connected ? "pill pill-ok" : "pill pill-alert";
  $("wireLog").textContent = (s.esp32.recent_wire || []).join("\n") || "No commands transmitted yet.";

  if (!hydratedInputs) {
    hydratedInputs = true;
    $("selSource").value = s.config.source_type;
    $("inWebcamIdx").value = s.config.webcam_index;
    $("inHeight").value = s.calibration.mount_height_cm;
    $("inPitch").value = s.calibration.pitch_deg;
    $("inOffsetY").value = s.calibration.cam_offset_y_cm;
    $("inLineLen").value = s.config.grid.line_length_cm;
    $("inRowSpace").value = s.config.grid.row_spacing_cm;
    $("inFertOffset").value = s.config.grid.fertilizer_offset_cm;
    $("inHoleStep").value = s.config.grid.next_hole_step_cm;
    $("inSpeed").value = s.config.grid.robot_speed_cm_s;
    $("selTransport").value = s.config.esp32_transport;
    updateSourceExtraVisibility();
  }
}

function updateSourceExtraVisibility() {
  const src = $("selSource").value;
  $("sourceExtra").classList.toggle("hidden", src === "simulator");
  $("wrapWebcam").classList.toggle("hidden", src !== "webcam");
  $("wrapPath").classList.toggle("hidden", src !== "video_file" && src !== "stream_url");
}

function drawCalSvg() {
  const svg = $("calOverlay");
  svg.innerHTML = "";
  for (let i = 0; i < calPoints.length; i++) {
    const [x, y] = calPoints[i];
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", x);
    c.setAttribute("cy", y);
    c.setAttribute("r", "7");
    c.setAttribute("fill", "#fbbf24");
    svg.appendChild(c);

    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", x + 10);
    t.setAttribute("y", y - 8);
    t.setAttribute("fill", "#fde047");
    t.setAttribute("font-size", "16");
    t.textContent = `P${i + 1}`;
    svg.appendChild(t);
  }
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    if (res.ok) {
      renderStatus(await res.json());
    }
  } catch (_) {}
}

window.addEventListener("DOMContentLoaded", () => {
  $("btnStart").onclick = async () => renderStatus(await postJson("/api/control/start"));
  $("btnPause").onclick = async () => renderStatus(await postJson("/api/control/pause"));
  $("btnReset").onclick = async () => renderStatus(await postJson("/api/control/reset"));
  $("btnNextRow").onclick = async () => renderStatus(await postJson("/api/control/next_row"));
  $("btnRefill").onclick = async () => renderStatus(await postJson("/api/control/refill"));
  $("btnNudge").onclick = async () => renderStatus(await postJson("/api/nudge", { dy_cm: 5.0 }));

  $("btnPower").onclick = async () => {
    const next = !(currentStatus && currentStatus.powered_on);
    renderStatus(await postJson("/api/mode", { powered_on: next }));
  };

  $("btnHybrid").onclick = async () => renderStatus(await postJson("/api/mode", { seed_mode: "HYBRID" }));
  $("btnOpv").onclick = async () => renderStatus(await postJson("/api/mode", { seed_mode: "OPV" }));
  $("btnCamOnboard").onclick = async () => renderStatus(await postJson("/api/mode", { camera_mode: "onboard" }));
  $("btnCamOverhead").onclick = async () => renderStatus(await postJson("/api/mode", { camera_mode: "overhead" }));

  $("chkBevInset").onchange = async (e) => {
    renderStatus(await postJson("/api/mode", { show_bev_inset: e.target.checked }));
  };
  $("chkTrackIdle").onchange = async (e) => {
    renderStatus(await postJson("/api/mode", { track_when_idle: e.target.checked }));
  };

  $("selSource").onchange = updateSourceExtraVisibility;
  $("btnApplySource").onclick = async () => {
    const src = $("selSource").value;
    const val = $("inSourcePath").value.trim();
    const res = await postJson("/api/source", {
      source_type: src,
      webcam_index: Number($("inWebcamIdx").value || 0),
      video_path: src === "video_file" ? val : "",
      stream_url: src === "stream_url" ? val : "",
    });
    if (res) renderStatus(res);
  };

  $("btnApplyExt").onclick = async () => {
    const res = await postJson("/api/calibrate/extrinsics", {
      mount_height_cm: Number($("inHeight").value),
      pitch_deg: Number($("inPitch").value),
      cam_offset_y_cm: Number($("inOffsetY").value),
    });
    if (res) renderStatus(res);
  };

  $("btnResetCal").onclick = async () => {
    const res = await postJson("/api/calibrate/reset");
    if (res) renderStatus(res);
  };

  $("btnApplyGrid").onclick = async () => {
    const res = await postJson("/api/grid", {
      line_length_cm: Number($("inLineLen").value),
      row_spacing_cm: Number($("inRowSpace").value),
      fertilizer_offset_cm: Number($("inFertOffset").value),
      next_hole_step_cm: Number($("inHoleStep").value),
      robot_speed_cm_s: Number($("inSpeed").value),
    });
    if (res) renderStatus(res);
  };

  $("btnEspConnect").onclick = async () => {
    const t = $("selTransport").value;
    const ep = $("inEspEndpoint").value.trim();
    const res = await postJson("/api/esp32/connect", {
      transport: t,
      host: t === "tcp" ? ep : "192.168.4.1",
      serial_port: t === "serial" ? ep : "COM3",
    });
    if (res) renderStatus(res);
  };

  document.querySelectorAll(".act-btn").forEach((btn) => {
    btn.onclick = async () => {
      const out = await postJson("/api/esp32/action", { action: btn.dataset.action });
      if (out && out.status) renderStatus(out.status);
    };
  });

  // Interactive 4-point calibration on video
  $("btnCal4Pt").onclick = () => {
    calActive = !calActive;
    calPoints = [];
    drawCalSvg();
    $("calOverlay").classList.toggle("hidden", !calActive);
    $("calHint").classList.toggle("hidden", !calActive);
  };

  $("calOverlay").onclick = async (e) => {
    if (!calActive) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const fw = (currentStatus && currentStatus.calibration.frame_width) || 960;
    const fh = (currentStatus && currentStatus.calibration.frame_height) || 540;
    const u = ((e.clientX - rect.left) / rect.width) * fw;
    const v = ((e.clientY - rect.top) / rect.height) * fh;
    calPoints.push([u, v]);
    drawCalSvg();
    if (calPoints.length === 4) {
      const gnd = [
        [-33.0, 100.0],
        [33.0, 100.0],
        [33.0, 20.0],
        [-33.0, 20.0],
      ];
      const res = await postJson("/api/calibrate/4point", {
        image_points: calPoints,
        ground_points_cm: gnd,
      });
      calActive = false;
      calPoints = [];
      $("calOverlay").classList.add("hidden");
      $("calHint").classList.add("hidden");
      if (res) renderStatus(res);
    }
  };

  pollStatus();
  setInterval(pollStatus, 350);
});
