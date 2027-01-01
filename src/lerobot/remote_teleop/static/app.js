(() => {
  "use strict";

  const JOINT_SPECS = [
    { name: "shoulder_pan", label: "Shoulder Pan", min: -110, max: 110, unit: "°" },
    { name: "shoulder_lift", label: "Shoulder Lift", min: -110, max: 100, unit: "°" },
    { name: "elbow_flex", label: "Elbow Flex", min: -105, max: 105, unit: "°" },
    { name: "wrist_flex", label: "Wrist Flex", min: -100, max: 110, unit: "°" },
    { name: "wrist_roll", label: "Wrist Roll", min: -150, max: 150, unit: "°" },
    { name: "gripper", label: "Gripper", min: 0, max: 100, unit: "%" },
  ];

  const DEADZONE = 0.06;
  const TELEOP_INTERVAL_MS = 40; // 25 Hz
  const PING_INTERVAL_MS = 1000; // 1 Hz

  function generateClientId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return `ios-${window.crypto.randomUUID().slice(0, 8)}`;
    }
    const bytes = new Uint8Array(6);
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      window.crypto.getRandomValues(bytes);
    } else {
      for (let i = 0; i < bytes.length; i += 1) {
        bytes[i] = Math.floor(Math.random() * 256);
      }
    }
    return `ios-${Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")}`;
  }

  let clientId = sessionStorage.getItem("so101_client_id");
  if (!clientId) {
    clientId = generateClientId();
    sessionStorage.setItem("so101_client_id", clientId);
  }

  let pin = sessionStorage.getItem("so101_pin") || "";
  let authorized = false;
  let camMode = "top";
  let telemetry = null;
  let speedScale = 1.0;

  let ws = null;
  let wsReconnectDelay = 500;
  let wsReconnectTimer = null;
  let pingTimer = null;
  let staleWsTimer = null;
  let teleopTimer = null;
  let takeoverTimer = null;
  let estopUnconfirmed = false;
  let fieldsSeeded = false;

  // Dead-man input state
  const eeState = {
    xyActive: false,
    xyPointerId: null,
    vx: 0,
    vy: 0,
    zActive: false,
    zPointerId: null,
    vz: 0,
    pitchDir: 0,
    rollDir: 0,
    gripperActive: false,
    gripperTarget: 50,
  };

  const jointsState = {
    draggingName: null,
    targets: {
      shoulder_pan: 0,
      shoulder_lift: 0,
      elbow_flex: 0,
      wrist_flex: 0,
      wrist_roll: 0,
      gripper: 50,
    },
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    modeBadge: $("mode-badge"),
    dryRunPill: $("dry-run-pill"),
    wsBadge: $("ws-badge"),
    wsLabel: $("ws-label"),
    rttLabel: $("rtt-label"),
    hzBadge: $("hz-badge"),
    leaseBadge: $("lease-badge"),
    leaseBtn: $("lease-btn"),
    eePoseReadout: $("ee-pose-readout"),
    videoStage: $("video-stage"),
    camSlotTop: $("cam-slot-top"),
    camSlotWrist: $("cam-slot-wrist"),
    imgTop: $("img-top"),
    imgWrist: $("img-wrist"),
    emptyTop: $("empty-top"),
    emptyWrist: $("empty-wrist"),
    ikWarningBanner: $("ik-warning-banner"),
    watchdogBanner: $("watchdog-banner"),
    takeoverToast: $("takeover-toast"),
    errorBanner: $("error-banner"),
    xyPad: $("xy-pad"),
    xyKnob: $("xy-knob"),
    zPad: $("z-pad"),
    zKnob: $("z-knob"),
    eeGripperSlider: $("ee-gripper-slider"),
    eeGripperVal: $("ee-gripper-val"),
    jointsList: $("joints-list"),
    recTask: $("rec-task"),
    recRepo: $("rec-repo"),
    recState: $("rec-state"),
    recEpisodes: $("rec-episodes"),
    recFrames: $("rec-frames"),
    recStatusMsg: $("rec-status-msg"),
    btnRecStart: $("btn-rec-start"),
    btnRecSave: $("btn-rec-save"),
    btnRecDiscard: $("btn-rec-discard"),
    btnRecPush: $("btn-rec-push"),
    polPath: $("pol-path"),
    polTask: $("pol-task"),
    polState: $("pol-state"),
    polMeta: $("pol-meta"),
    polSteps: $("pol-steps"),
    polErrorMsg: $("pol-error-msg"),
    btnPolLoad: $("btn-pol-load"),
    btnPolStart: $("btn-pol-start"),
    btnPolStop: $("btn-pol-stop"),
    btnHome: $("btn-home"),
    btnClearEstop: $("btn-clear-estop"),
    btnTorque: $("btn-torque"),
    btnEstop: $("btn-estop"),
    pinModal: $("pin-modal"),
    pinForm: $("pin-form"),
    pinInput: $("pin-input"),
    pinError: $("pin-error"),
    stealModal: $("steal-modal"),
    stealHolderName: $("steal-holder-name"),
    btnStealCancel: $("btn-steal-cancel"),
    btnStealConfirm: $("btn-steal-confirm"),
    torqueModal: $("torque-modal"),
    btnTorqueCancel: $("btn-torque-cancel"),
    btnTorqueConfirm: $("btn-torque-confirm"),
  };

  const jointSliderMap = {};

  function buildJointSliders() {
    els.jointsList.innerHTML = "";
    for (const spec of JOINT_SPECS) {
      const card = document.createElement("div");
      card.className = "joint-card";

      const meta = document.createElement("div");
      meta.className = "slider-meta";

      const label = document.createElement("label");
      label.setAttribute("for", `joint-${spec.name}`);
      label.textContent = spec.label;

      const valueEl = document.createElement("span");
      valueEl.className = "mono";
      valueEl.textContent = `${jointsState.targets[spec.name]}${spec.unit}`;

      meta.append(label, valueEl);

      const input = document.createElement("input");
      input.id = `joint-${spec.name}`;
      input.type = "range";
      input.className = "range-input";
      input.min = String(spec.min);
      input.max = String(spec.max);
      input.step = "0.5";
      input.value = String(jointsState.targets[spec.name]);

      const startDrag = () => {
        jointsState.draggingName = spec.name;
      };

      const onInput = () => {
        jointsState.draggingName = spec.name;
        const val = parseFloat(input.value);
        jointsState.targets[spec.name] = val;
        valueEl.textContent = `${val.toFixed(1)}${spec.unit}`;
        sendJointsFrame(true);
      };

      const endDrag = () => {
        if (jointsState.draggingName === spec.name) {
          jointsState.draggingName = null;
          sendJointsFrame(false);
        }
      };

      input.addEventListener("pointerdown", startDrag);
      input.addEventListener("input", onInput);
      input.addEventListener("change", endDrag);
      input.addEventListener("pointerup", endDrag);
      input.addEventListener("pointercancel", endDrag);
      input.addEventListener("lostpointercapture", endDrag);

      card.append(meta, input);
      els.jointsList.appendChild(card);
      jointSliderMap[spec.name] = { input, valueEl, spec };
    }
  }

  async function apiRequest(path, method = "GET", body = null, pinOverride = null, timeoutMs = 4000) {
    const headers = {};
    const activePin = pinOverride !== null ? pinOverride : pin;
    if (activePin) {
      headers["X-Teleop-Pin"] = activePin;
    }
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    const opts = { method, headers };
    if (controller) {
      opts.signal = controller.signal;
    }
    if (body !== null) {
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let resp;
    try {
      resp = await fetch(path, opts);
    } finally {
      if (timer) clearTimeout(timer);
    }
    if (resp.status === 401 && pinOverride === null) {
      handleUnauthorized();
      throw new Error("Unauthorized");
    }
    let data = null;
    try {
      data = await resp.json();
    } catch {
      data = null;
    }
    return { status: resp.status, ok: resp.ok, data };
  }

  function handleUnauthorized() {
    authorized = false;
    pin = "";
    sessionStorage.removeItem("so101_pin");
    zeroAllInputs(false);
    syncVideoStreams();
    closeWebSocket();
    els.pinModal.classList.remove("hidden");
    els.pinInput.focus();
  }

  async function checkAuthAndBoot() {
    try {
      const res = await apiRequest("/api/auth/check", "GET", null, pin);
      if (res.data && res.data.pin_required && !res.data.authorized) {
        authorized = false;
        els.pinModal.classList.remove("hidden");
        return;
      }
      authorized = true;
      els.pinModal.classList.add("hidden");
      els.pinError.classList.add("hidden");
      await refreshStatusOnce();
      connectWebSocket();
      syncVideoStreams();
    } catch {
      setTimeout(checkAuthAndBoot, 1000);
    }
  }

  async function refreshStatusOnce() {
    try {
      const res = await apiRequest("/api/status");
      if (res.ok && res.data) {
        applyTelemetry(res.data);
      }
    } catch {
      // Ignored; WebSocket will hydrate state once connected.
    }
  }

  function setWsBadge(state, label) {
    els.wsBadge.dataset.state = state;
    els.wsLabel.textContent = label;
    if (state !== "connected") {
      els.rttLabel.textContent = "";
    }
  }

  function closeWebSocket() {
    if (wsReconnectTimer) {
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = null;
    }
    if (pingTimer) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
    if (staleWsTimer) {
      clearInterval(staleWsTimer);
      staleWsTimer = null;
    }
    if (ws) {
      const old = ws;
      ws = null;
      old.onclose = null;
      old.onerror = null;
      old.onmessage = null;
      old.onopen = null;
      try {
        old.close();
      } catch {
        // Ignore close errors.
      }
    }
    setWsBadge("disconnected", "OFFLINE");
  }

  function connectWebSocket() {
    if (!authorized || document.hidden) {
      return;
    }
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    setWsBadge("connecting", "CONNECTING");
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const params = new URLSearchParams({ client_id: clientId });
    if (pin) {
      params.set("pin", pin);
    }
    const url = `${proto}//${window.location.host}/ws?${params.toString()}`;
    const socket = new WebSocket(url);
    ws = socket;

    let lastTelemetryAt = Date.now();
    socket.onopen = () => {
      if (ws !== socket) return;
      wsReconnectDelay = 500;
      lastTelemetryAt = Date.now();
      setWsBadge("connected", "LIVE");
      syncVideoStreams(true);
      if (pingTimer) clearInterval(pingTimer);
      pingTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "ping", t: performance.now() }));
        }
      }, PING_INTERVAL_MS);
      if (staleWsTimer) clearInterval(staleWsTimer);
      staleWsTimer = setInterval(() => {
        if (ws === socket && socket.readyState === WebSocket.OPEN && Date.now() - lastTelemetryAt > 2500) {
          socket.close();
        }
      }, 1000);
    };

    socket.onmessage = (event) => {
      if (ws !== socket) return;
      lastTelemetryAt = Date.now();
      let msg = null;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "pong" && typeof msg.t === "number") {
        const rtt = Math.max(0, Math.round(performance.now() - msg.t));
        els.rttLabel.textContent = `${rtt}ms`;
      } else if (msg.type === "telemetry" && msg.data) {
        applyTelemetry(msg.data);
      }
    };

    socket.onclose = (ev) => {
      if (ws !== socket) return;
      ws = null;
      if (pingTimer) {
        clearInterval(pingTimer);
        pingTimer = null;
      }
      if (staleWsTimer) {
        clearInterval(staleWsTimer);
        staleWsTimer = null;
      }
      setWsBadge("disconnected", "OFFLINE");
      if (ev.code === 4401) {
        els.pinError.classList.remove("hidden");
        handleUnauthorized();
        return;
      }
      if (authorized && !document.hidden) {
        wsReconnectTimer = setTimeout(connectWebSocket, wsReconnectDelay);
        wsReconnectDelay = Math.min(5000, Math.round(wsReconnectDelay * 1.6));
      }
    };

    socket.onerror = () => {
      if (ws === socket) {
        socket.close();
      }
    };
  }

  function resolveCameraNames() {
    const cams = telemetry && Array.isArray(telemetry.cameras) ? telemetry.cameras : [];
    if (cams.length === 0) {
      return { top: null, wrist: null };
    }
    const top = cams.find((c) => c.toLowerCase().includes("top")) || cams[0] || null;
    const wrist =
      cams.find((c) => c !== top && c.toLowerCase().includes("wrist")) ||
      cams.find((c) => c !== top) ||
      null;
    return { top, wrist };
  }

  function detachImage(img) {
    if (img._retryTimer) {
      clearTimeout(img._retryTimer);
      img._retryTimer = null;
    }
    if (img.getAttribute("src") !== null || img.dataset.cam) {
      img.src = "";
      img.removeAttribute("src");
      delete img.dataset.cam;
    }
  }

  function attachImage(img, camName, force = false) {
    if (!force && img.dataset.cam === camName && img.getAttribute("src")) {
      return;
    }
    if (img._retryTimer) {
      clearTimeout(img._retryTimer);
      img._retryTimer = null;
    }
    const emptyEl = img === els.imgTop ? els.emptyTop : els.emptyWrist;
    img.onerror = () => {
      if (!authorized || document.hidden || img.dataset.cam !== camName) {
        return;
      }
      emptyEl.textContent = "VIDEO STALE — RECONNECTING...";
      emptyEl.classList.remove("hidden");
      if (img._retryTimer) clearTimeout(img._retryTimer);
      img._retryTimer = setTimeout(() => {
        if (authorized && !document.hidden && img.dataset.cam === camName) {
          attachImage(img, camName, true);
        }
      }, 1500);
    };
    img.onload = () => {
      emptyEl.classList.add("hidden");
    };
    const params = new URLSearchParams({ t: String(Date.now()) });
    if (pin) {
      params.set("pin", pin);
    }
    img.dataset.cam = camName;
    img.src = `/video/${encodeURIComponent(camName)}?${params.toString()}`;
  }

  function syncVideoStreams(force = false) {
    const showTop = camMode === "top" || camMode === "both";
    const showWrist = camMode === "wrist" || camMode === "both";

    els.videoStage.classList.remove("mode-top", "mode-wrist", "mode-both");
    els.videoStage.classList.add(`mode-${camMode}`);
    els.camSlotTop.classList.toggle("hidden", !showTop);
    els.camSlotWrist.classList.toggle("hidden", !showWrist);

    if (!authorized || document.hidden) {
      detachImage(els.imgTop);
      detachImage(els.imgWrist);
      return;
    }

    const { top, wrist } = resolveCameraNames();

    if (showTop && top) {
      els.emptyTop.classList.add("hidden");
      attachImage(els.imgTop, top, force);
    } else {
      detachImage(els.imgTop);
      els.emptyTop.classList.toggle("hidden", !showTop);
    }

    if (showWrist && wrist) {
      els.emptyWrist.classList.add("hidden");
      attachImage(els.imgWrist, wrist, force);
    } else {
      detachImage(els.imgWrist);
      els.emptyWrist.classList.toggle("hidden", !showWrist);
    }
  }

  function applyTelemetry(snap) {
    const prevTakeover = telemetry && telemetry.policy ? telemetry.policy.takeover_occurred : false;
    const prevCams = telemetry && Array.isArray(telemetry.cameras) ? telemetry.cameras.join(",") : "";
    telemetry = snap;

    const mode = String(snap.mode || "idle").toLowerCase();
    els.modeBadge.dataset.mode = mode;
    els.modeBadge.textContent = mode.replace(/_/g, " ").toUpperCase();

    els.dryRunPill.classList.toggle("hidden", !snap.dry_run);
    els.hzBadge.textContent = `${Number(snap.control_hz || 0).toFixed(1)} Hz`;

    const ownsLease = snap.lease_holder === clientId;
    els.leaseBadge.dataset.owned = ownsLease ? "true" : "false";
    els.leaseBadge.textContent = ownsLease ? "IN CONTROL" : "VIEW ONLY";
    els.leaseBtn.textContent = ownsLease ? "Release" : "Take Control";
    els.leaseBtn.classList.toggle("btn-primary", !ownsLease);
    els.leaseBtn.classList.toggle("btn-secondary", ownsLease);

    if (Array.isArray(snap.ee_pose) && snap.ee_pose.length >= 6) {
      const [x, y, z, roll, pitch] = snap.ee_pose;
      els.eePoseReadout.textContent =
        `X ${(x * 100).toFixed(1)}  Y ${(y * 100).toFixed(1)}  Z ${(z * 100).toFixed(1)} cm  ` +
        `P ${Number(pitch).toFixed(0)}° R ${Number(roll).toFixed(0)}°`;
    }

    // Overlays
    if (snap.ik_warning) {
      els.ikWarningBanner.textContent = snap.ik_warning;
      els.ikWarningBanner.classList.remove("hidden");
    } else {
      els.ikWarningBanner.classList.add("hidden");
    }
    els.watchdogBanner.classList.toggle("hidden", !snap.watchdog_tripped);

    if (snap.estop_active && estopUnconfirmed) {
      estopUnconfirmed = false;
    }
    if (estopUnconfirmed) {
      els.errorBanner.textContent = "E-STOP NOT CONFIRMED — CHECK CONNECTION";
      els.errorBanner.classList.remove("hidden");
    } else if (snap.last_error) {
      els.errorBanner.textContent = snap.last_error;
      els.errorBanner.classList.remove("hidden");
    } else {
      els.errorBanner.classList.add("hidden");
    }

    // Sync joints & gripper when user is not dragging them
    const joints = snap.joints_deg || {};
    for (const spec of JOINT_SPECS) {
      if (typeof joints[spec.name] === "number" && jointsState.draggingName !== spec.name) {
        const val = joints[spec.name];
        jointsState.targets[spec.name] = val;
        const widget = jointSliderMap[spec.name];
        if (widget) {
          widget.input.value = String(val);
          widget.valueEl.textContent = `${val.toFixed(1)}${spec.unit}`;
        }
      }
    }
    if (!eeState.gripperActive && typeof joints.gripper === "number") {
      eeState.gripperTarget = joints.gripper;
      els.eeGripperSlider.value = String(Math.round(joints.gripper));
      els.eeGripperVal.textContent = `${Math.round(joints.gripper)}%`;
    }

    // Safety bar state
    els.btnClearEstop.classList.toggle("hidden", !snap.estop_active);
    els.btnTorque.textContent = snap.torque_enabled ? "TORQUE OFF" : "ENABLE TORQUE";
    els.btnTorque.classList.toggle("btn-warn", !snap.torque_enabled);
    els.btnTorque.classList.toggle("btn-secondary", snap.torque_enabled);

    // Recorder panel
    const rec = snap.recorder || {};
    if (!fieldsSeeded) {
      if (rec.task && !els.recTask.value) els.recTask.value = rec.task;
      if (rec.repo_id && !els.recRepo.value) els.recRepo.value = rec.repo_id;
      if (snap.policy && snap.policy.policy_path && !els.polPath.value) {
        els.polPath.value = snap.policy.policy_path;
      }
      fieldsSeeded = true;
    }
    els.recState.textContent = rec.pushing
      ? "PUSHING"
      : rec.busy
        ? "SAVING"
        : rec.recording
          ? "RECORDING"
          : "IDLE";
    els.recEpisodes.textContent = String(rec.episodes_saved ?? 0);
    els.recFrames.textContent = String(rec.episode_frames ?? 0);
    const recMsg = rec.last_error || rec.last_push_status || "";
    els.recStatusMsg.textContent = recMsg;
    els.recStatusMsg.classList.toggle("hidden", !recMsg);
    els.recStatusMsg.classList.toggle("status-note-danger", Boolean(rec.last_error));

    // Policy panel
    const pol = snap.policy || {};
    els.polState.textContent = pol.running
      ? "RUNNING"
      : pol.loading
        ? "LOADING"
        : pol.loaded
          ? "READY"
          : "UNLOADED";
    els.polMeta.textContent = pol.policy_type
      ? `${pol.policy_type} / ${pol.device || "?"}`
      : "--";
    els.polSteps.textContent = String(pol.steps_executed ?? 0);
    if (pol.last_error) {
      els.polErrorMsg.textContent = pol.last_error;
      els.polErrorMsg.classList.remove("hidden");
    } else {
      els.polErrorMsg.classList.add("hidden");
    }

    if (pol.takeover_occurred && !prevTakeover) {
      els.takeoverToast.classList.remove("hidden");
      if (takeoverTimer) clearTimeout(takeoverTimer);
      takeoverTimer = setTimeout(() => {
        els.takeoverToast.classList.add("hidden");
      }, 3500);
    }

    const nextCams = Array.isArray(snap.cameras) ? snap.cameras.join(",") : "";
    if (nextCams !== prevCams) {
      syncVideoStreams();
    }
  }

  function isEeActive() {
    return (
      eeState.xyActive ||
      eeState.zActive ||
      eeState.pitchDir !== 0 ||
      eeState.rollDir !== 0 ||
      eeState.gripperActive
    );
  }

  function sendEeFrame(activeOverride = null) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const active = activeOverride !== null ? activeOverride : isEeActive();
    if (active && ws.bufferedAmount > 0) return;
    const payload = {
      type: "ee",
      active,
      vx: active ? eeState.vx : 0,
      vy: active ? eeState.vy : 0,
      vz: active ? eeState.vz : 0,
      pitch_vel: active ? eeState.pitchDir : 0,
      roll_vel: active ? eeState.rollDir : 0,
      gripper_vel: 0,
      gripper_target: active && eeState.gripperActive ? eeState.gripperTarget : null,
      speed_scale: speedScale,
      client_ts_ms: Date.now(),
    };
    ws.send(JSON.stringify(payload));
  }

  function sendJointsFrame(activeOverride = null) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const active = activeOverride !== null ? activeOverride : jointsState.draggingName !== null;
    if (active && ws.bufferedAmount > 0) return;
    const targets_deg =
      active && jointsState.draggingName
        ? { [jointsState.draggingName]: jointsState.targets[jointsState.draggingName] }
        : {};
    ws.send(
      JSON.stringify({
        type: "joints",
        active,
        targets_deg,
        client_ts_ms: Date.now(),
      })
    );
  }

  function zeroAllInputs(emitInactive = true) {
    const wasEe = isEeActive();
    const wasJoints = jointsState.draggingName !== null;

    eeState.xyActive = false;
    eeState.xyPointerId = null;
    eeState.vx = 0;
    eeState.vy = 0;
    eeState.zActive = false;
    eeState.zPointerId = null;
    eeState.vz = 0;
    eeState.pitchDir = 0;
    eeState.rollDir = 0;
    eeState.gripperActive = false;
    jointsState.draggingName = null;

    els.xyKnob.style.transform = "translate(0px, 0px)";
    els.zKnob.style.transform = "translateY(0px)";
    document.querySelectorAll(".btn-hold.active-hold").forEach((b) => {
      b.classList.remove("active-hold");
    });

    if (emitInactive) {
      if (wasEe) sendEeFrame(false);
      if (wasJoints) sendJointsFrame(false);
    }
  }

  function applyDeadzone(val) {
    if (Math.abs(val) < DEADZONE) return 0;
    const sign = val < 0 ? -1 : 1;
    return (sign * (Math.abs(val) - DEADZONE)) / (1 - DEADZONE);
  }

  function setupJoysticks() {
    // Circular XY joystick
    const updateXyFromPointer = (ev) => {
      const rect = els.xyPad.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const maxRadius = Math.max(20, rect.width / 2 - 28);
      let dx = ev.clientX - cx;
      let dy = ev.clientY - cy;
      const dist = Math.hypot(dx, dy);
      if (dist > maxRadius) {
        const scale = maxRadius / dist;
        dx *= scale;
        dy *= scale;
      }
      els.xyKnob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
      // Screen up (-dy) -> +vx (forward); screen left (-dx) -> +vy (left)
      eeState.vx = applyDeadzone(-dy / maxRadius);
      eeState.vy = applyDeadzone(-dx / maxRadius);
    };

    const endXy = (ev) => {
      if (!eeState.xyActive || (ev && eeState.xyPointerId !== null && ev.pointerId !== eeState.xyPointerId)) {
        return;
      }
      eeState.xyActive = false;
      eeState.xyPointerId = null;
      eeState.vx = 0;
      eeState.vy = 0;
      els.xyKnob.style.transform = "translate(0px, 0px)";
      sendEeFrame(isEeActive());
    };

    els.xyPad.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      eeState.xyActive = true;
      eeState.xyPointerId = ev.pointerId;
      try {
        els.xyPad.setPointerCapture(ev.pointerId);
      } catch {
        // Ignore if unsupported.
      }
      updateXyFromPointer(ev);
      sendEeFrame(true);
    });
    els.xyPad.addEventListener("pointermove", (ev) => {
      if (!eeState.xyActive || ev.pointerId !== eeState.xyPointerId) return;
      ev.preventDefault();
      updateXyFromPointer(ev);
    });
    els.xyPad.addEventListener("pointerup", endXy);
    els.xyPad.addEventListener("pointercancel", endXy);
    els.xyPad.addEventListener("lostpointercapture", endXy);

    // Vertical Z pad
    const updateZFromPointer = (ev) => {
      const rect = els.zPad.getBoundingClientRect();
      const cy = rect.top + rect.height / 2;
      const maxTravel = Math.max(20, rect.height / 2 - 22);
      let dy = ev.clientY - cy;
      if (dy > maxTravel) dy = maxTravel;
      if (dy < -maxTravel) dy = -maxTravel;
      els.zKnob.style.transform = `translateY(${dy.toFixed(1)}px)`;
      eeState.vz = applyDeadzone(-dy / maxTravel);
    };

    const endZ = (ev) => {
      if (!eeState.zActive || (ev && eeState.zPointerId !== null && ev.pointerId !== eeState.zPointerId)) {
        return;
      }
      eeState.zActive = false;
      eeState.zPointerId = null;
      eeState.vz = 0;
      els.zKnob.style.transform = "translateY(0px)";
      sendEeFrame(isEeActive());
    };

    els.zPad.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      eeState.zActive = true;
      eeState.zPointerId = ev.pointerId;
      try {
        els.zPad.setPointerCapture(ev.pointerId);
      } catch {
        // Ignore if unsupported.
      }
      updateZFromPointer(ev);
      sendEeFrame(true);
    });
    els.zPad.addEventListener("pointermove", (ev) => {
      if (!eeState.zActive || ev.pointerId !== eeState.zPointerId) return;
      ev.preventDefault();
      updateZFromPointer(ev);
    });
    els.zPad.addEventListener("pointerup", endZ);
    els.zPad.addEventListener("pointercancel", endZ);
    els.zPad.addEventListener("lostpointercapture", endZ);

    // Wrist momentary hold buttons
    document.querySelectorAll(".btn-hold").forEach((btn) => {
      const axis = btn.dataset.wrist;
      const dir = Number(btn.dataset.dir || "0");
      let activePid = null;

      const release = (ev) => {
        if (activePid === null || (ev && ev.pointerId !== activePid)) return;
        activePid = null;
        btn.classList.remove("active-hold");
        if (axis === "pitch") eeState.pitchDir = 0;
        if (axis === "roll") eeState.rollDir = 0;
        sendEeFrame(isEeActive());
      };

      btn.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        activePid = ev.pointerId;
        try {
          btn.setPointerCapture(ev.pointerId);
        } catch {
          // Ignore if unsupported.
        }
        btn.classList.add("active-hold");
        if (axis === "pitch") eeState.pitchDir = dir;
        if (axis === "roll") eeState.rollDir = dir;
        sendEeFrame(true);
      });
      btn.addEventListener("pointerup", release);
      btn.addEventListener("pointercancel", release);
      btn.addEventListener("lostpointercapture", release);
    });

    // EE Gripper slider
    const endGripper = () => {
      if (!eeState.gripperActive) return;
      eeState.gripperActive = false;
      sendEeFrame(isEeActive());
    };
    els.eeGripperSlider.addEventListener("pointerdown", () => {
      eeState.gripperActive = true;
    });
    els.eeGripperSlider.addEventListener("input", () => {
      eeState.gripperActive = true;
      const val = Number(els.eeGripperSlider.value);
      eeState.gripperTarget = val;
      els.eeGripperVal.textContent = `${val}%`;
      sendEeFrame(true);
    });
    els.eeGripperSlider.addEventListener("change", endGripper);
    els.eeGripperSlider.addEventListener("pointerup", endGripper);
    els.eeGripperSlider.addEventListener("pointercancel", endGripper);
    els.eeGripperSlider.addEventListener("lostpointercapture", endGripper);
  }

  function setupTabsAndSelectors() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        zeroAllInputs(true);
        const tabName = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${tabName}`);
        });
      });
    });

    document.querySelectorAll("[data-cam-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        camMode = btn.dataset.camMode || "top";
        document.querySelectorAll("[data-cam-mode]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        syncVideoStreams();
      });
    });

    document.querySelectorAll("[data-speed]").forEach((btn) => {
      btn.addEventListener("click", () => {
        speedScale = Number(btn.dataset.speed || "1.0");
        document.querySelectorAll("[data-speed]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
      });
    });
  }

  async function runAction(path, body = { client_id: clientId }, timeoutMs = 4000) {
    try {
      const res = await apiRequest(path, "POST", body, null, timeoutMs);
      if (res.data && res.data.status) {
        applyTelemetry(res.data.status);
      }
      if (!res.ok && res.data && res.data.message) {
        els.errorBanner.textContent = res.data.message;
        els.errorBanner.classList.remove("hidden");
      }
      return res;
    } catch (err) {
      const detail = err && err.name === "AbortError" ? "Request timed out" : "Network error";
      els.errorBanner.textContent = `${detail} (${path})`;
      els.errorBanner.classList.remove("hidden");
      return null;
    }
  }

  async function triggerEstopWithRetry() {
    zeroAllInputs(false);
    estopUnconfirmed = true;
    els.errorBanner.textContent = "E-STOP NOT CONFIRMED — CHECK CONNECTION";
    els.errorBanner.classList.remove("hidden");
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "estop" }));
      } catch {
        // REST fallback below handles delivery.
      }
    }
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        const res = await apiRequest("/api/estop", "POST", { client_id: clientId }, null, 1500);
        if (res.ok && res.data && res.data.status) {
          estopUnconfirmed = false;
          applyTelemetry(res.data.status);
          return;
        }
      } catch {
        // Retry promptly below.
      }
    }
    els.errorBanner.textContent = "E-STOP NOT CONFIRMED — CHECK CONNECTION";
    els.errorBanner.classList.remove("hidden");
  }

  function setupButtonsAndModals() {
    // PIN modal
    els.pinForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const candidate = els.pinInput.value.trim();
      let res = null;
      try {
        res = await apiRequest("/api/auth/check", "GET", null, candidate);
      } catch {
        els.pinError.textContent = "Cannot reach server. Check connection and try again.";
        els.pinError.classList.remove("hidden");
        return;
      }
      if (res.status === 429) {
        els.pinError.textContent = "Too many attempts. Please wait a minute and try again.";
        els.pinError.classList.remove("hidden");
        return;
      }
      if (res.data && res.data.authorized) {
        pin = candidate;
        sessionStorage.setItem("so101_pin", pin);
        els.pinInput.value = "";
        els.pinError.textContent = "Invalid PIN. Please try again.";
        els.pinError.classList.add("hidden");
        els.pinModal.classList.add("hidden");
        authorized = true;
        await refreshStatusOnce();
        connectWebSocket();
        syncVideoStreams(true);
      } else {
        els.pinError.textContent = "Invalid PIN. Please try again.";
        els.pinError.classList.remove("hidden");
      }
    });

    // Lease acquire / release
    els.leaseBtn.addEventListener("click", async () => {
      const ownsLease = telemetry && telemetry.lease_holder === clientId;
      if (ownsLease) {
        zeroAllInputs(true);
        await runAction("/api/lease/release", { client_id: clientId });
        return;
      }
      const res = await apiRequest("/api/lease/acquire", "POST", {
        client_id: clientId,
        force: false,
      });
      if (res.status === 409 && res.data) {
        els.stealHolderName.textContent = res.data.lease_holder || "another operator";
        els.stealModal.classList.remove("hidden");
      } else if (res.data && res.data.status) {
        applyTelemetry(res.data.status);
      }
    });

    els.btnStealCancel.addEventListener("click", () => {
      els.stealModal.classList.add("hidden");
    });

    els.btnStealConfirm.addEventListener("click", async () => {
      els.stealModal.classList.add("hidden");
      await runAction("/api/lease/acquire", { client_id: clientId, force: true });
    });

    // Safety bar (fire E-STOP immediately on pointerdown, with click kept for keyboard accessibility)
    let lastEstopTriggerMs = 0;
    els.btnEstop.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      lastEstopTriggerMs = Date.now();
      triggerEstopWithRetry();
    });
    els.btnEstop.addEventListener("click", () => {
      if (Date.now() - lastEstopTriggerMs < 600) {
        return;
      }
      triggerEstopWithRetry();
    });

    els.btnClearEstop.addEventListener("click", () => {
      runAction("/api/estop/clear", { client_id: clientId });
    });

    els.btnHome.addEventListener("click", () => {
      zeroAllInputs(true);
      runAction("/api/home", { client_id: clientId });
    });

    els.btnTorque.addEventListener("click", () => {
      const currentlyEnabled = telemetry ? Boolean(telemetry.torque_enabled) : true;
      if (currentlyEnabled) {
        els.torqueModal.classList.remove("hidden");
      } else {
        runAction("/api/torque", { client_id: clientId, enabled: true, confirmed: true });
      }
    });

    els.btnTorqueCancel.addEventListener("click", () => {
      els.torqueModal.classList.add("hidden");
    });

    els.btnTorqueConfirm.addEventListener("click", async () => {
      els.torqueModal.classList.add("hidden");
      zeroAllInputs(true);
      await runAction("/api/torque", { client_id: clientId, enabled: false, confirmed: true });
    });

    // Record tab
    els.btnRecStart.addEventListener("click", () => {
      const task = els.recTask.value.trim() || null;
      const repoId = els.recRepo.value.trim() || null;
      runAction("/api/record/start", { client_id: clientId, task, repo_id: repoId });
    });
    els.btnRecSave.addEventListener("click", () => runAction("/api/record/save"));
    els.btnRecDiscard.addEventListener("click", () => runAction("/api/record/discard"));
    els.btnRecPush.addEventListener("click", () => {
      const repoId = (telemetry && telemetry.recorder && telemetry.recorder.repo_id) || els.recRepo.value.trim();
      if (
        !window.confirm(
          `Upload recorded camera footage for "${repoId}" to Hugging Face Hub as a PRIVATE dataset?`
        )
      ) {
        return;
      }
      runAction("/api/record/push");
    });

    // Policy tab
    els.btnPolLoad.addEventListener("click", () => {
      const policyPath = els.polPath.value.trim();
      if (!policyPath) {
        els.polErrorMsg.textContent = "Enter a checkpoint path or HF repo ID.";
        els.polErrorMsg.classList.remove("hidden");
        return;
      }
      runAction("/api/policy/load", { client_id: clientId, policy_path: policyPath });
    });
    els.btnPolStart.addEventListener("click", () => {
      const task = els.polTask.value.trim() || null;
      runAction("/api/policy/start", { client_id: clientId, task });
    });
    els.btnPolStop.addEventListener("click", () => runAction("/api/policy/stop"));
  }

  function setupGlobalSafetyListeners() {
    window.addEventListener("blur", () => zeroAllInputs(true));
    window.addEventListener("pagehide", () => {
      zeroAllInputs(true);
      syncVideoStreams();
    });
    window.addEventListener("pageshow", () => {
      if (authorized) {
        connectWebSocket();
        syncVideoStreams();
      }
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        zeroAllInputs(true);
        syncVideoStreams();
        closeWebSocket();
      } else if (authorized) {
        connectWebSocket();
        syncVideoStreams();
      }
    });

    teleopTimer = setInterval(() => {
      if (document.hidden || !ws || ws.readyState !== WebSocket.OPEN) {
        return;
      }
      if (isEeActive()) {
        sendEeFrame(true);
      } else if (jointsState.draggingName !== null) {
        sendJointsFrame(true);
      }
    }, TELEOP_INTERVAL_MS);
  }

  buildJointSliders();
  setupTabsAndSelectors();
  setupJoysticks();
  setupButtonsAndModals();
  setupGlobalSafetyListeners();
  checkAuthAndBoot();
})();
