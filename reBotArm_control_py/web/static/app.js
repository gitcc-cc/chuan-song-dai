const defaultBindings = {
  mode_linear: ["Digit1", "主键盘 1"],
  mode_orientation: ["Digit2", "主键盘 2"],
  mode_manual_axis: ["Digit3", "主键盘 3"],
  jog_w: ["KeyW", "W"],
  jog_s: ["KeyS", "S"],
  jog_a: ["KeyA", "A"],
  jog_d: ["KeyD", "D"],
  jog_q: ["KeyQ", "Q"],
  jog_e: ["KeyE", "E"],
  step_plus: ["NumpadAdd", "小键盘 +"],
  step_minus: ["NumpadSubtract", "小键盘 -"],
  gripper_open: ["KeyZ", "Z"],
  gripper_close: ["KeyX", "X"],
  save_point: ["KeyP", "P"],
  save_variable_point: ["KeyO", "O"],
  estop: ["Space", "空格"],
  disable: ["Insert", "Ins"],
  enable: ["End", "End"],
  reset: ["KeyR", "R"],
};

const bindingDescriptions = {
  mode_linear: "切换到末端线性模式，WASDQE 控制末端上下、左右和前后。",
  mode_orientation: "切换到末端姿态模式，WASDQE 控制 Pitch、Yaw、Roll。",
  mode_manual_axis: "手动轴模式：上下方向键控制 J1，左右方向键控制 J2；小键盘 /、8 控制 J3，7、9 控制 J4，5、2 控制 J5，1、3 控制 J6。主键盘 1、2、3 始终用于模式切换。",
  jog_w: "线性模式：末端向上；姿态模式：Pitch 正向。",
  jog_s: "线性模式：末端向下；姿态模式：Pitch 负向。",
  jog_a: "线性模式：末端向前；姿态模式：Roll 正向。",
  jog_d: "线性模式：末端向后；姿态模式：Roll 负向。",
  jog_q: "线性模式：末端向左；姿态模式：Yaw 正向。",
  jog_e: "线性模式：末端向右；姿态模式：Yaw 负向。",
  step_plus: "全局运动速度增加 5%，同时影响手动运动、点位执行和回原点。",
  step_minus: "全局运动速度减少 5%，同时影响手动运动、点位执行和回原点。",
  gripper_open: "将夹爪移动到设置中的最大开度。",
  gripper_close: "将夹爪移动到完全闭合位置。",
  save_point: "仅在点位编程页面的快捷示教状态中使用，保存当前点并继续下一点。",
  save_variable_point: "仅在 g1 快捷示教中使用：锁定当前 RPY 姿态，XYZ 位置改由 MQTT 指令提供。",
  estop: "立即停止当前运动，保持机器人控制使能。",
  disable: "急停并掉使能，允许电机断电。",
  enable: "只上使能并保持当前位置，不执行回原点。",
  reset: "从当前位置慢速自动返回原点，必要时先恢复控制。",
};

const saved = JSON.parse(localStorage.getItem("b601-bindings") || "{}");
const bindings = Object.fromEntries(Object.entries(defaultBindings).map(([key, value]) => [key, saved[key] || value[0]]));
let captureAction = null;
let currentState = {mode: "linear"};
let activeMode = "linear";
let lastLimitWarning = "";
let activePage = "control";
let selectedProgram = "g1";
let lastProgramRender = "";
let refreshInFlight = false;
const pressedControlCodes = new Set();
let activeJogToken = null;
let jogCommandChain = Promise.resolve();
let utilityCommandChain = Promise.resolve();
let jointInputsDirty = false;
let poseInputsDirty = false;
let motionAccelerationDirty = false;
const gripperSettingsDirty = {opening: false, sensitivity: false, force: false};
const gripperSettingFields = {
  opening: {
    input: "gripper-max-opening",
    button: "gripper-max-save",
    action: "set_gripper_max_opening",
    invalid: "最大开度必须是大于 0 的毫米数。",
  },
  sensitivity: {
    input: "gripper-contact-sensitivity",
    button: "gripper-sensitivity-save",
    action: "set_gripper_contact_sensitivity",
    invalid: "夹物自动停灵敏度必须是 1～100 的整数。",
  },
  force: {
    input: "gripper-force",
    button: "gripper-force-save",
    action: "set_gripper_force",
    invalid: "夹紧力度必须是 1～100 的整数。",
  },
};

const $ = (id) => document.getElementById(id);

async function command(action, payload = {}) {
  const response = await fetch("/api/command", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action, ...payload}),
  });
  return response.json();
}

async function hardwareRequest(path, payload = {}) {
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  return response.json();
}

async function loadHardwarePorts() {
  try {
    const result = await (await fetch("/api/hardware/ports")).json();
    const select = $("hardware-channel");
    const selected = select.value;
    select.innerHTML = "";
    (result.ports || []).forEach((port) => {
      const option = document.createElement("option");
      option.value = port;
      option.textContent = port;
      select.appendChild(option);
    });
    if ([...select.options].some((option) => option.value === selected)) select.value = selected;
    updatePortButtonLabels();
  } catch (error) {
    $("hardware-status").textContent = `读取串口列表失败：${error.message}`;
  }
}

function updatePortButtonLabels() {
  const isCan = String($("hardware-channel").value).toLowerCase().startsWith("can");
  $("port-open-btn").textContent = isCan ? "打开 CAN" : "打开串口";
  $("port-close-btn").textContent = isCan ? "关闭 CAN" : "关闭串口";
  $("hardware-bitrate-row").hidden = !isCan;
}

function actionForCode(code) {
  return Object.entries(bindings).find(([, bound]) => bound === code)?.[0] || null;
}

function queueJogCommand(action, payload = {}) {
  jogCommandChain = jogCommandChain
    .catch(() => null)
    .then(() => command(action, payload));
  return jogCommandChain;
}

function queueUtilityCommand(action, payload = {}) {
  utilityCommandChain = utilityCommandChain
    .catch(() => null)
    .then(() => command(action, payload));
  return utilityCommandChain;
}

async function startJog(token, action, payload) {
  if (activeJogToken === token) {
    return {ok: true, message: "点动保持中"};
  }
  if (activeJogToken) await stopActiveJog();
  activeJogToken = token;
  const result = await queueJogCommand(action, payload);
  if (!result.ok && activeJogToken === token) activeJogToken = null;
  return result;
}

async function stopActiveJog() {
  if (!activeJogToken) return;
  activeJogToken = null;
  return queueJogCommand("jog_stop");
}

function scheduleJog(token, continuous) {
  startJog(token, continuous.action, continuous.payload)
    .then((result) => {
      if (!result?.ok) {
        showMotionWarning({
          title: "手动运动未启动",
          message: result?.message || "请检查机械臂连接和使能状态。",
        });
      }
      refresh();
    })
    .catch((error) => {
      showMotionWarning({title: "手动运动失败", message: error.message});
      refresh();
    });
}

async function releaseJog(token) {
  if (activeJogToken === token) await stopActiveJog();
  refresh();
}

function setMode(mode) {
  activeMode = mode;
  document.querySelectorAll("#mode-tabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
  });
  const labels = {
    linear: "线性模式",
    orientation: "姿态模式",
    manual_axis: "手动轴模式",
  };
  $("mode-pill").textContent = labels[mode] || "网页模式";
  $("hud-mode").textContent = labels[mode] || "网页";
}

function renderJoints(state) {
  const row = $("joint-row");
  const required = state.joint_required_velocity_deg_s || [];
  const actual = state.joint_actual_velocity_deg_s || [];
  row.innerHTML = (state.joints_deg || []).map((value, index) => `
    <div class="joint-state" title="J${index + 1} 速度单位：度/秒">
      <span>J${index + 1}</span>
      <b>${Number(value || 0).toFixed(1)}°</b>
      <small>需 ${Number(required[index] || 0).toFixed(1)}°/s</small>
      <small>实 ${Number(actual[index] || 0).toFixed(1)}°/s</small>
    </div>
  `).join("");
}

function renderJointInputs(state) {
  if (jointInputsDirty) return;
  const values = state.joints_deg || [];
  const limits = state.joint_limits_deg || [];
  for (let index = 0; index < 6; index += 1) {
    const input = $(`joint-input-${index}`);
    const limit = limits[index] || [-180, 180];
    input.min = String(limit[0]);
    input.max = String(limit[1]);
    if (document.activeElement !== input) {
      input.value = Number(values[index] || 0).toFixed(2);
    }
  }
}

function renderPoseInputs(state) {
  if (poseInputsDirty) return;
  const pose = state.pose || {};
  const values = {
    x: Number((pose.x || 0) * 1000),
    y: Number((pose.y || 0) * 1000),
    z: Number((pose.z || 0) * 1000),
    roll: Number((pose.roll || 0) * 180 / Math.PI),
    pitch: Number((pose.pitch || 0) * 180 / Math.PI),
    yaw: Number((pose.yaw || 0) * 180 / Math.PI),
  };
  Object.entries(values).forEach(([key, value]) => {
    const input = $(`pose-input-${key}`);
    if (document.activeElement !== input) input.value = value.toFixed(2);
  });
}

function showMotionWarning(warning) {
  const kindLabels = {
    joint_limit: "关节限位",
    ik_unreachable: "逆解未收敛",
    ik_invalid_result: "逆解结果无效",
    pose_accuracy: "位姿误差超限",
    joint_input: "轴位置输入错误",
    input_error: "输入参数错误",
    motion_cancelled: "运动已取消",
  };
  $("limit-title").textContent = warning?.title || "无法运动";
  $("limit-kind").textContent =
    kindLabels[warning?.kind] || warning?.kind || "运动错误";
  $("limit-message").textContent =
    warning?.message || "当前目标无法执行，机械臂目标没有修改。";
  const details = Array.isArray(warning?.details) ? warning.details : [];
  $("limit-details").innerHTML = details.map((item) => `
    <div class="warning-detail">
      <span>${escapeHtml(item.label || "信息")}</span>
      <strong>${escapeHtml(item.value || "--")}</strong>
      ${item.limit ? `<small>${escapeHtml(item.limit)}</small>` : ""}
    </div>
  `).join("");
  $("limit-modal").hidden = false;
}

function renderPrograms(state) {
  if (activePage !== "program") {
    lastProgramRender = "";
    return;
  }
  const data = state.programs || {};
  const renderKey = JSON.stringify({
    data,
    teaching: state.program_teaching,
    mqtt: state.mqtt_program,
    programMove: state.program_move,
  });
  if (renderKey === lastProgramRender) return;
  lastProgramRender = renderKey;
  const programSelect = $("program-key");
  if (programSelect.options.length !== 10) {
    programSelect.innerHTML = Array.from({length: 10}, (_, index) => {
      const key = `g${index + 1}`;
      return `<option value="${key}">${key}</option>`;
    }).join("");
  }
  const runningProgram = state.mqtt_program?.running_program || "";
  selectedProgram = runningProgram || data.selected_program || selectedProgram;
  programSelect.value = selectedProgram;

  const rows = data.programs?.[selectedProgram] || [];
  const body = $("program-body");
  const programBusy = Boolean(
    state.mqtt_program?.running_program || state.program_move?.active
  );
  const currentProgramRow = Number(state.mqtt_program?.current_row || 0);
  $("program-run").disabled = programBusy;
  $("program-stop").disabled = !programBusy;
  body.innerHTML = rows.map((point, index) => {
    const pose = point.pose || {};
    const variablePosition = point.position_source === "mqtt";
    const active = runningProgram === selectedProgram
      && currentProgramRow === index + 1;
    return `
      <tr data-row-id="${escapeHtml(point.id)}" class="${active ? "active-program-row" : ""}">
        <td>${index + 1}</td>
        <td>${escapeHtml(point.name)}</td>
        <td><select data-field="motion">
          <option value="axis" ${point.motion !== "linear" ? "selected" : ""}>点到点</option>
          <option value="linear" ${point.motion === "linear" ? "selected" : ""}>线性运动</option>
        </select></td>
        <td><select data-field="gripper_action">
          <option value="hold" ${point.gripper_action === "hold" ? "selected" : ""}>保持</option>
          <option value="open" ${point.gripper_action === "open" ? "selected" : ""}>张开</option>
          <option value="close" ${point.gripper_action === "close" ? "selected" : ""}>闭合</option>
        </select></td>
        <td>${variablePosition
          ? `MQTT XYZ · 当前Z ${Math.round((pose.z || 0) * 1000)} mm · RPY ${pose.roll == null ? "--" : Math.round(pose.roll * 180 / Math.PI)}, ${pose.pitch == null ? "--" : Math.round(pose.pitch * 180 / Math.PI)}, ${pose.yaw == null ? "--" : Math.round(pose.yaw * 180 / Math.PI)}°<br>
            <select data-field="height_source" aria-label="高度来源">
              <option value="current" ${point.height_source !== "program" ? "selected" : ""}>当前高度</option>
              <option value="program" ${point.height_source === "program" ? "selected" : ""}>物块高度</option>
            </select>`
          : `${Math.round((pose.x || 0) * 1000)}, ${Math.round((pose.y || 0) * 1000)}, ${Math.round((pose.z || 0) * 1000)}`}</td>
        <td class="row-actions">
          <button class="secondary" data-duplicate-row>复制</button>
          <button class="secondary" data-move-row="-1" ${index === 0 ? "disabled" : ""}>上移</button>
          <button class="secondary" data-move-row="1" ${index === rows.length - 1 ? "disabled" : ""}>下移</button>
          <button class="primary" data-move-to-row ${
            programBusy || (variablePosition && point.height_source === "program")
              ? "disabled"
              : ""
          }>移动到此处</button>
          <button class="danger subtle" data-delete-row>删除</button>
        </td>
      </tr>`;
  }).join("");

  if (state.program_teaching === selectedProgram) {
    body.insertAdjacentHTML("beforeend", `
      <tr class="pending-row">
        <td>${rows.length + 1}</td>
        <td>P${rows.length + 1} · ${selectedProgram === "g1" ? "按 P 固定点 / 按 O 可变点" : "移动到位后按 P"}</td>
        <td>${activeMode === "linear" ? "线性运动" : "点到点"} · 保存时自动记录</td>
        <td>保持</td>
        <td>尚未保存 · O 默认记录当前高度，可在保存后切换高度来源</td>
        <td></td>
      </tr>`);
    $("teach-status").textContent = selectedProgram === "g1"
      ? "g1 快捷示教中：按 P 保存完整固定点；按 O 保存姿态和当前高度，XY 由 MQTT 提供，高度可切换为物块高度。"
      : `${selectedProgram} 快捷示教中：按 P 保存当前点并自动继续下一点，到达方式记录保存时的移动模式。`;
  } else {
    $("teach-status").textContent = "未进入快捷示教。点击“添加点位”后按 P 保存当前点。";
  }

  body.querySelectorAll("tr[data-row-id]").forEach((row) => {
    const rowId = row.dataset.rowId;
    row.querySelectorAll("select[data-field]").forEach((select) => {
      select.addEventListener("change", () => command("update_program_row", {
        program: selectedProgram,
        row_id: rowId,
        changes: {[select.dataset.field]: select.value},
      }).then(refresh));
    });
    row.querySelectorAll("[data-move-row]").forEach((button) => {
      button.addEventListener("click", () => command("move_program_row", {
        program: selectedProgram,
        row_id: rowId,
        direction: Number(button.dataset.moveRow),
      }).then(refresh));
    });
    row.querySelector("[data-duplicate-row]").addEventListener("click", () => {
      command("duplicate_program_row", {
        program: selectedProgram,
        row_id: rowId,
      }).then(refresh);
    });
    row.querySelector("[data-move-to-row]").addEventListener("click", async () => {
      const button = row.querySelector("[data-move-to-row]");
      button.disabled = true;
      const result = await command("move_to_program_row", {
        program: selectedProgram,
        row_id: rowId,
      }).catch((error) => ({
        ok: false,
        message: `移动请求失败：${error.message || error}`,
      })).finally(() => {
        button.disabled = false;
      });
      if (!result.ok) {
        showMotionWarning({title: "无法移动到点位", message: result.message});
      }
      refresh();
    });
    row.querySelector("[data-delete-row]").addEventListener("click", () => {
      command("delete_program_row", {program: selectedProgram, row_id: rowId}).then(refresh);
    });
  });

  const mqtt = state.mqtt_program || {};
  const programPhase = state.program_move?.active
    ? state.program_move.phase
    : mqtt.running_program
      ? mqtt.phase === "completed"
        ? "completed"
        : "executing"
      : (mqtt.phase === "completed" || state.program_move?.phase === "completed")
        ? "completed"
        : "idle";
  const phaseLabels = {
    idle: "空闲",
    executing: "正在执行",
    completed: "完成",
  };
  const phaseLabel = phaseLabels[programPhase] || "空闲";
  $("program-execution-status").textContent = `程序状态：${phaseLabel}`;
  $("program-execution-status").className = `pill ${
    programPhase === "completed"
      ? "green"
      : programPhase === "idle"
        ? ""
        : "amber"
  }`;
  $("mqtt-program-status").textContent = mqtt.connected
    ? (mqtt.message || "MQTT 已连接")
    : "MQTT 未连接";
  $("mqtt-program-status").className = `pill ${mqtt.connected ? "green" : "amber"}`;
  const mqttConfig = data.mqtt || {};
  if (document.activeElement !== $("mqtt-host")) $("mqtt-host").value = mqttConfig.host || "127.0.0.1";
  if (document.activeElement !== $("mqtt-port")) $("mqtt-port").value = mqttConfig.port || 1883;
}

function renderBindings() {
  const host = $("modal-bindings");
  host.innerHTML = "";
  Object.entries(defaultBindings).forEach(([action, meta]) => {
    const item = document.createElement("div");
    item.className = "binding";
    item.innerHTML = `
      <div class="binding-description">
        <strong>${escapeHtml(meta[1])}</strong>
        <small>${escapeHtml(bindingDescriptions[action] || "")}</small>
      </div>
      <code>${escapeHtml(bindings[action])}</code>
      <button data-capture="${action}">录制</button>`;
    item.querySelector("button").addEventListener("click", () => {
      captureAction = action;
      item.querySelector("button").textContent = "请按键";
    });
    host.appendChild(item);
  });
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => "&#" + char.charCodeAt(0) + ";");
}

function renderState(state) {
  currentState = state;
  setMode(state.mode);
  const backendLabel = state.backend_label || "仿真模式";
  $("mqtt-pill").textContent = backendLabel;
  $("mqtt-pill").className = `pill ${state.backend === "hardware" ? "cyan" : "green"}`;
  $("hardware-btn").textContent = state.backend === "hardware" ? "机械臂连接" : "连接机械臂";
  $("backend-subtitle").textContent = state.backend === "hardware"
    ? `真实硬件 · ${state.channel || "未指定端口"} · URDF 实时状态`
    : "仿真控制台 · URDF 实时状态";
  if (state.backend === "hardware") {
    const controlLabel = state.control_enabled ? "已使能" : "只读待确认";
    const feedbackLabel = state.feedback_ok ? "反馈正常" : "无反馈";
    const portLabel = state.port_open ? "端口已打开" : "端口已关闭";
    const robotLabel = state.connected ? "机器人已连接" : "机器人未连接";
    $("hardware-status").textContent = `当前：${state.channel || "真实硬件"} · ${portLabel} · ${robotLabel} · ${controlLabel} · ${feedbackLabel}`;
    $("port-open-btn").disabled = Boolean(state.port_open);
    $("port-close-btn").disabled = !state.port_open;
    $("robot-connect-btn").disabled = !state.port_open || Boolean(state.connected);
    $("robot-disconnect-btn").disabled = !state.connected;
  } else {
    $("hardware-status").textContent = "当前：仿真模式";
    $("port-open-btn").disabled = false;
    $("port-close-btn").disabled = true;
    $("robot-connect-btn").disabled = true;
    $("robot-disconnect-btn").disabled = true;
  }
  renderJoints(state);
  renderJointInputs(state);
  renderPoseInputs(state);
  renderPrograms(state);
  $("reset-btn").textContent = "复位";
  $("reset-btn").disabled = false;
  const pose = state.pose || {};
  $("hud-x").textContent = `${((pose.x || 0) * 1000).toFixed(1)} mm`;
  $("hud-y").textContent = `${((pose.y || 0) * 1000).toFixed(1)} mm`;
  $("hud-z").textContent = `${((pose.z || 0) * 1000).toFixed(1)} mm`;
  $("pose-roll").textContent = `${((pose.roll || 0) * 180 / Math.PI).toFixed(1)}°`;
  $("pose-pitch").textContent = `${((pose.pitch || 0) * 180 / Math.PI).toFixed(1)}°`;
  $("pose-yaw").textContent = `${((pose.yaw || 0) * 180 / Math.PI).toFixed(1)}°`;
  const gripperSettings = state.gripper_settings || {};
  const motionAcceleration = Number(state.motion_acceleration_deg_s2 ?? 300);
  if (
    !motionAccelerationDirty &&
    document.activeElement !== $("motion-acceleration")
  ) {
    $("motion-acceleration").value = motionAcceleration.toFixed(0);
  }
  const maxOpening = Number(gripperSettings.max_opening_mm ?? 100);
  const gripperMm = Number(state.gripper_mm || 0);
  $("pose-gripper").textContent = `${gripperMm.toFixed(1)} mm`;
  $("gripper").max = maxOpening.toFixed(1);
  if (document.activeElement !== $("gripper")) {
    $("gripper").value = gripperMm.toFixed(1);
    $("gripper-value").textContent = `${gripperMm.toFixed(1)} mm`;
  } else {
    $("gripper-value").textContent =
      `${Number($("gripper").value || 0).toFixed(1)} mm`;
  }
  if (!gripperSettingsDirty.opening && document.activeElement !== $("gripper-max-opening")) {
    $("gripper-max-opening").value =
      maxOpening.toFixed(1);
  }
  if (!gripperSettingsDirty.sensitivity && document.activeElement !== $("gripper-contact-sensitivity")) {
    $("gripper-contact-sensitivity").value =
      Number(gripperSettings.contact_sensitivity ?? 50);
  }
  if (!gripperSettingsDirty.force && document.activeElement !== $("gripper-force")) {
    $("gripper-force").value =
      Number(gripperSettings.grip_force_percent ?? 35);
  }
  const speedPercent = Math.round(Number(state.speed_percent ?? 20));
  if (document.activeElement !== $("speed-percent")) $("speed-percent").value = speedPercent;
  $("speed-value").textContent = `${speedPercent}%`;
  const stepPercent = Math.round(Number(state.step_percent ?? 20));
  if (document.activeElement !== $("step-percent")) $("step-percent").value = stepPercent;
  $("step-value").textContent = `${stepPercent}%`;
  const gripperSpeed = Math.round(Number(state.gripper_speed_mm_s ?? 50));
  if (document.activeElement !== $("gripper-speed")) $("gripper-speed").value = gripperSpeed;
  const limit = state.limit_warning;
  const limitKey = limit ? JSON.stringify(limit) : "";
  if (limitKey && limitKey !== lastLimitWarning) {
    showMotionWarning(limit);
    lastLimitWarning = limitKey;
  } else if (!limitKey) {
    lastLimitWarning = "";
  }
  const controlEnabled = state.backend === "hardware"
    ? Boolean(state.control_enabled)
    : !state.estop;
  const controlLabel = state.estop
    ? "控制状态：已失能"
    : controlEnabled
      ? "控制状态：使能"
      : "控制状态：待使能";
  $("estop-pill").textContent = controlLabel;
  $("estop-pill").className = `pill ${controlEnabled && !state.estop ? "green" : "amber"}`;
  const logLines = [...(state.logs || [])];
  if (state.visualizer_error) {
    logLines.push(`模型服务异常：${state.visualizer_error}`);
  }
  $("logs").textContent = logLines.join("\n");
  $("logs").scrollTop = $("logs").scrollHeight;
  const frame = $("model-frame");
  if (!frame.src && state.meshcat_url) frame.src = state.meshcat_url;
}

async function refresh() {
  if (refreshInFlight) return;
  refreshInFlight = true;
  try {
    renderState(await (await fetch("/api/state")).json());
  } catch (error) {
    $("logs").textContent = `后端未连接：${error.message}`;
  } finally {
    refreshInFlight = false;
  }
}

document.querySelectorAll("#mode-tabs button").forEach((button) => {
  button.addEventListener("click", () => {
    setMode(button.dataset.mode);
    command("set_mode", {mode: button.dataset.mode}).then(refresh);
  });
});
document.querySelectorAll("[data-key]").forEach((button) => {
  const token = `button:${button.dataset.key}`;
  const key = button.dataset.key.replace(/^Key/, "").toLowerCase();
  button.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    scheduleJog(
      token,
      {action: "jog_start", payload: {key}},
    );
  });
  button.addEventListener("pointerup", () => releaseJog(token));
  button.addEventListener("pointercancel", () => releaseJog(token));
  button.addEventListener("pointerleave", () => releaseJog(token));
});
document.querySelectorAll("[data-gripper-target]").forEach((button) => {
  button.addEventListener("click", () => command("set_gripper", {
    value: button.dataset.gripperTarget === "open" ? 1 : 0,
  }).then(refresh));
});
$("gripper").addEventListener("input", (event) => {
  $("gripper-value").textContent = `${Number(event.target.value || 0).toFixed(1)} mm`;
});
$("gripper").addEventListener("change", (event) => {
  const maxOpening = Number($("gripper").max || 100);
  const openingMm = Number(event.target.value || 0);
  const normalized = maxOpening > 0 ? openingMm / maxOpening : 0;
  command("set_gripper", {value: Math.max(0, Math.min(1, normalized))}).then(refresh);
});
async function saveGripperSetting(kind) {
  const field = gripperSettingFields[kind];
  const input = $(field.input);
  const button = $(field.button);
  const value = Number(input.value);
  const valid = kind === "opening"
    ? Number.isFinite(value) && value > 0
    : Number.isInteger(value) && value >= 1 && value <= 100;
  if (!valid) {
    showMotionWarning({
      title: "夹爪设置无效",
      message: field.invalid,
    });
    return;
  }
  button.disabled = true;
  const payload = kind === "opening" ? {opening_mm: value} : {value};
  const result = await command(field.action, payload);
  button.disabled = false;
  if (result.ok) {
    gripperSettingsDirty[kind] = false;
    input.value = kind === "opening" ? value.toFixed(1) : String(value);
  } else {
    showMotionWarning({title: "夹爪设置失败", message: result.message});
  }
  await refresh();
}
$("gripper-max-opening").addEventListener("input", () => {
  gripperSettingsDirty.opening = true;
});
$("gripper-contact-sensitivity").addEventListener("input", () => {
  gripperSettingsDirty.sensitivity = true;
});
$("gripper-force").addEventListener("input", () => {
  gripperSettingsDirty.force = true;
});
$("gripper-max-save").addEventListener("click", () => saveGripperSetting("opening"));
$("gripper-sensitivity-save").addEventListener("click", () => saveGripperSetting("sensitivity"));
$("gripper-force-save").addEventListener("click", () => saveGripperSetting("force"));
$("apply-joints").addEventListener("click", async () => {
  const positions = Array.from({length: 6}, (_, index) => Number($(`joint-input-${index}`).value));
  if (positions.some((value) => !Number.isFinite(value))) {
    showMotionWarning({
      title: "轴位置无效",
      message: "请完整输入 J1～J6 六个数值角度。",
    });
    return;
  }
  const result = await command("set_joint_positions", {positions_deg: positions});
  if (result.ok) jointInputsDirty = false;
  if (!result.ok && !currentState.limit_warning) {
    showMotionWarning({title: "无法设置轴位置", message: result.message});
  }
  refresh();
});
$("apply-pose-position").addEventListener("click", async () => {
  const fields = ["x", "y", "z", "roll", "pitch", "yaw"];
  const values = Object.fromEntries(
    fields.map((key) => [key, Number($(`pose-input-${key}`).value)])
  );
  if (Object.values(values).some((value) => !Number.isFinite(value))) {
    showMotionWarning({
      title: "位姿输入错误",
      message: "请完整输入 XYZ 和 Roll、Pitch、Yaw 六个数值。",
    });
    return;
  }
  const result = await command("set_pose_position", {
    x_mm: values.x,
    y_mm: values.y,
    z_mm: values.z,
    roll_deg: values.roll,
    pitch_deg: values.pitch,
    yaw_deg: values.yaw,
  });
  if (result.ok) poseInputsDirty = false;
  if (!result.ok && !currentState.limit_warning) {
    showMotionWarning({
      title: "无法移动到位姿",
      message: result.message,
    });
  }
  refresh();
});
document.querySelectorAll("[id^='joint-input-']").forEach((input) => {
  input.addEventListener("focus", () => {
    jointInputsDirty = true;
  });
  input.addEventListener("input", () => {
    jointInputsDirty = true;
  });
});
document.querySelectorAll("[id^='pose-input-']").forEach((input) => {
  input.addEventListener("focus", () => {
    poseInputsDirty = true;
  });
  input.addEventListener("input", () => {
    poseInputsDirty = true;
  });
});
$("estop-btn").addEventListener("click", () => command("disable").then(refresh));
$("reset-btn").addEventListener("click", () => command("enable").then(refresh));
$("hardware-btn").addEventListener("click", async () => {
  await loadHardwarePorts();
  if (currentState.backend === "hardware") {
    $("hardware-channel").value = currentState.channel || "can0";
    $("hardware-config").value = currentState.hardware_yaml || "config/rebotarm_rs.yaml";
    if (currentState.can_bitrate) $("hardware-can-bitrate").value = String(currentState.can_bitrate);
  }
  updatePortButtonLabels();
  $("hardware-modal").hidden = false;
});
$("close-hardware-modal").addEventListener("click", () => {
  $("hardware-modal").hidden = true;
});
$("hardware-channel").addEventListener("change", updatePortButtonLabels);
async function runHardwareAction(path, pendingText, payload = {}) {
  $("hardware-status").textContent = pendingText;
  let result;
  try {
    result = await hardwareRequest(path, payload);
  } catch (error) {
    result = {ok: false, message: `操作失败：${error.message}`};
  }
  $("hardware-status").textContent = result.message;
  refresh();
  return result;
}
$("port-open-btn").addEventListener("click", () => runHardwareAction(
  "/api/hardware/port_open",
  `正在${$("port-open-btn").textContent}...`,
  {
    channel: $("hardware-channel").value,
    hw_config: $("hardware-config").value,
    gripper_angle_max: Number($("hardware-gripper-angle").value),
    can_bitrate: Number($("hardware-can-bitrate").value),
  },
));
$("port-close-btn").addEventListener("click", () => runHardwareAction(
  "/api/hardware/port_close",
  `正在${$("port-close-btn").textContent}...`,
));
$("robot-connect-btn").addEventListener("click", () => runHardwareAction(
  "/api/hardware/robot_connect",
  "正在连接机器人并读取反馈...",
));
$("robot-disconnect-btn").addEventListener("click", () => runHardwareAction(
  "/api/hardware/robot_disconnect",
  "正在断开机器人...",
));
$("close-limit-modal").addEventListener("click", async () => {
  $("limit-modal").hidden = true;
  await command("clear_warning");
  refresh();
});
document.querySelectorAll("[data-page]").forEach((button) => {
  button.addEventListener("click", () => {
    activePage = button.dataset.page;
    document.querySelectorAll("[data-page]").forEach((item) => {
      item.classList.toggle("active", item === button);
    });
    document.querySelectorAll(".page").forEach((page) => {
      page.classList.toggle("active", page.id === `page-${activePage}`);
    });
    renderPrograms(currentState);
  });
});
$("program-key").addEventListener("change", async (event) => {
  selectedProgram = event.target.value;
  await command("select_program", {program: selectedProgram});
  refresh();
});
$("program-add").addEventListener("click", async () => {
  await command("begin_teach", {program: selectedProgram});
  refresh();
});
$("program-stop-teach").addEventListener("click", () => command("stop_teach").then(refresh));
$("program-run").addEventListener("click", async () => {
  const result = await command("execute_program", {program: selectedProgram});
  if (!result.ok) {
    showMotionWarning({title: "无法启动程序", message: result.message});
  }
  await refresh();
});
$("program-stop").addEventListener("click", () => command("stop_program").then(refresh));
$("program-clear").addEventListener("click", () => command("clear_program", {program: selectedProgram}).then(refresh));
$("program-export").addEventListener("click", () => {
  const bundle = {
    format: "rebotarm-program-config",
    version: 1,
    exported_at: new Date().toISOString(),
    data: currentState.programs,
  };
  const blob = new Blob([JSON.stringify(bundle, null, 2)], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `rebotarm-programs-${new Date().toISOString().slice(0, 10)}.json`;
  link.click();
  URL.revokeObjectURL(url);
});
$("program-import").addEventListener("click", () => $("program-import-file").click());
$("program-import-file").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file) return;
  if (file.size > 2 * 1024 * 1024) {
    showMotionWarning({title: "程序配置导入失败", message: "配置文件不能超过 2 MB。"});
    return;
  }
  if (!window.confirm("导入将覆盖当前全部 g1～g10 程序和 MQTT 设置，是否继续？")) return;
  try {
    const config = JSON.parse(await file.text());
    const result = await command("import_program_config", {config});
    if (!result.ok) {
      showMotionWarning({title: "程序配置导入失败", message: result.message});
    }
  } catch (error) {
    showMotionWarning({title: "程序配置导入失败", message: error.message});
  }
  refresh();
});
$("mqtt-save").addEventListener("click", () => command("mqtt_save", {
  host: $("mqtt-host").value,
  port: Number($("mqtt-port").value),
}).then(refresh));
$("mqtt-connect").addEventListener("click", () => command("mqtt_connect", {
  host: $("mqtt-host").value,
  port: Number($("mqtt-port").value),
}).then(refresh));
$("mqtt-disconnect").addEventListener("click", () => command("mqtt_disconnect").then(refresh));
function openShortcutSettings() {
  captureAction = null;
  const settings = currentState.gripper_settings || {};
  $("motion-acceleration").value =
    Number(currentState.motion_acceleration_deg_s2 ?? 300).toFixed(0);
  motionAccelerationDirty = false;
  $("gripper-max-opening").value =
    Number(settings.max_opening_mm ?? 100).toFixed(1);
  $("gripper-contact-sensitivity").value =
    Number(settings.contact_sensitivity ?? 50);
  $("gripper-force").value =
    Number(settings.grip_force_percent ?? 35);
  gripperSettingsDirty.opening = false;
  gripperSettingsDirty.sensitivity = false;
  gripperSettingsDirty.force = false;
  $("shortcut-modal").hidden = false;
  renderBindings();
}
function closeShortcutSettings() {
  captureAction = null;
  $("shortcut-modal").hidden = true;
}
$("shortcut-settings-btn").addEventListener("click", openShortcutSettings);
$("close-shortcut-settings").addEventListener("click", closeShortcutSettings);
$("save-shortcut-settings").addEventListener("click", closeShortcutSettings);
$("motion-acceleration").addEventListener("input", () => {
  motionAccelerationDirty = true;
});
$("motion-acceleration-save").addEventListener("click", async () => {
  const value = Number($("motion-acceleration").value || 0);
  const result = await queueUtilityCommand("set_motion_acceleration", {value});
  if (result?.ok) motionAccelerationDirty = false;
  await refresh();
});
$("restore-bindings").addEventListener("click", () => {
  Object.entries(defaultBindings).forEach(([action, meta]) => { bindings[action] = meta[0]; });
  localStorage.removeItem("b601-bindings");
  renderBindings();
});
$("speed-percent").addEventListener("input", (event) => {
  $("speed-value").textContent = `${Math.round(Number(event.target.value) || 0)}%`;
});
$("speed-percent").addEventListener("change", (event) => {
  const value = Math.max(1, Math.min(100, Math.round(Number(event.target.value) || 1)));
  event.target.value = String(value);
  queueUtilityCommand("set_speed_percent", {value}).then(refresh);
});
$("step-percent").addEventListener("input", (event) => {
  $("step-value").textContent = `${Math.round(Number(event.target.value) || 0)}%`;
});
$("step-percent").addEventListener("change", (event) => {
  const value = Math.max(1, Math.min(100, Math.round(Number(event.target.value) || 1)));
  event.target.value = String(value);
  queueUtilityCommand("set_step_percent", {value}).then(refresh);
});
$("gripper-speed").addEventListener("change", (event) => {
  const value = Math.max(1, Math.min(100, Math.round(Number(event.target.value) || 1)));
  event.target.value = String(value);
  queueUtilityCommand("set_gripper_speed", {value}).then(refresh);
});

function adjustGlobalSpeed(delta) {
  const current = Number(currentState.speed_percent || 20);
  const value = Math.max(1, Math.min(100, current + delta));
  return queueUtilityCommand("set_speed_percent", {value});
}

function manualAxisSpec(code) {
  if (code === "ArrowUp" || code === "KeyW") return {kind: "axis", index: 0, direction: "+"};
  if (code === "ArrowDown" || code === "KeyS") return {kind: "axis", index: 0, direction: "-"};
  if (code === "ArrowLeft" || code === "KeyA") return {kind: "axis", index: 1, direction: "-"};
  if (code === "ArrowRight" || code === "KeyD") return {kind: "axis", index: 1, direction: "+"};
  if (code === "NumpadAdd") return {kind: "speed", delta: 5};
  if (code === "NumpadSubtract") return {kind: "speed", delta: -5};
  if (code === "NumpadDivide") return {kind: "axis", index: 2, direction: "-"};
  if (code === "Numpad8") return {kind: "axis", index: 2, direction: "+"};
  if (code === "Numpad7") return {kind: "axis", index: 3, direction: "-"};
  if (code === "Numpad9") return {kind: "axis", index: 3, direction: "+"};
  if (code === "Numpad5") return {kind: "axis", index: 4, direction: "+"};
  if (code === "Numpad2") return {kind: "axis", index: 4, direction: "-"};
  if (code === "Numpad1") return {kind: "axis", index: 5, direction: "-"};
  if (code === "Numpad3") return {kind: "axis", index: 5, direction: "+"};
  return null;
}

document.addEventListener("keydown", async (event) => {
  const isTextInput = ["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName);
  if (event.code === "Space" && !isTextInput) event.preventDefault();
  if (event.repeat || pressedControlCodes.has(event.code)) return;
  pressedControlCodes.add(event.code);
  if (captureAction) {
    event.preventDefault();
    bindings[captureAction] = event.code;
    localStorage.setItem("b601-bindings", JSON.stringify(bindings));
    captureAction = null;
    renderBindings();
    return;
  }
  if (isTextInput) return;
  const keyboardControlEnabled = activePage === "control" || Boolean(currentState.program_teaching);
  if (keyboardControlEnabled && activeMode === "manual_axis") {
    const manual = manualAxisSpec(event.code);
    if (manual?.kind === "axis") {
      event.preventDefault();
      const token = `key:${event.code}`;
      scheduleJog(
        token,
        {
          action: "axis_jog_start",
          payload: {index: manual.index, direction: manual.direction},
        },
      );
      return;
    }
    if (manual?.kind === "speed") {
      event.preventDefault();
      await adjustGlobalSpeed(manual.delta);
      refresh();
      return;
    }
  }
  const action = actionForCode(event.code);
  if (!action) return;
  if (
    !keyboardControlEnabled &&
    !["estop", "disable", "enable", "reset"].includes(action)
  ) {
    return;
  }
  event.preventDefault();
  let refreshAfterCommand = true;
  if (action.startsWith("jog_")) {
    const key = action.slice(4);
    scheduleJog(
      `key:${event.code}`,
      {action: "jog_start", payload: {key}},
    );
  }
  else if (action === "step_plus") await adjustGlobalSpeed(5);
  else if (action === "step_minus") await adjustGlobalSpeed(-5);
  else if (action === "mode_linear") {
    setMode("linear");
    await command("set_mode", {mode: "linear"});
  }
  else if (action === "mode_orientation") {
    setMode("orientation");
    await command("set_mode", {mode: "orientation"});
  }
  else if (action === "mode_manual_axis") {
    setMode("manual_axis");
    await command("set_mode", {mode: "manual_axis"});
  }
  else if (action === "gripper_open") await command("set_gripper", {value: 1});
  else if (action === "gripper_close") await command("set_gripper", {value: 0});
  else if (action === "save_point") {
    if (activePage === "program" && currentState.program_teaching) {
      queueUtilityCommand("save_program_point");
      refreshAfterCommand = false;
    }
  }
  else if (action === "save_variable_point") {
    if (
      activePage === "program" &&
      currentState.program_teaching === "g1" &&
      selectedProgram === "g1"
    ) {
      await queueUtilityCommand("save_variable_program_point");
    } else {
      showMotionWarning({
        title: "无法添加可变位置点",
        message: "只有 g1 的快捷示教状态可以按 O 添加 MQTT 可变位置点。",
      });
    }
  }
  else if (action === "estop") await command("estop");
  else if (action === "disable") await command("disable");
  else if (action === "enable") await command("enable");
  else if (action === "reset") await command("reset");
  if (refreshAfterCommand) refresh();
});
document.addEventListener("keyup", (event) => {
  if (
    event.code === "Space" &&
    !["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)
  ) {
    event.preventDefault();
  }
  pressedControlCodes.delete(event.code);
  releaseJog(`key:${event.code}`);
});
window.addEventListener("blur", () => {
  pressedControlCodes.clear();
  stopActiveJog().then(refresh);
});
const modelFrame = $("model-frame");
modelFrame.addEventListener("pointerdown", () => window.focus());
modelFrame.addEventListener("focus", () => {
  window.focus();
  modelFrame.blur();
});

renderBindings();
refresh();
setInterval(refresh, 100);
