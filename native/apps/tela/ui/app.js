(function () {
  "use strict";

  const SIZES = [
    ["auto", "gen.sizeAuto"],
    ["512x512", "512×512"],
    ["768x768", "768×768"],
    ["1024x1024", "1024×1024"],
    ["1280x736", "1280×736（≈16:9）"],
    ["736x1280", "736×1280（≈9:16）"],
    ["960x544", "960×544（544p 16:9）"],
    ["544x960", "544×960（544p 9:16）"],
    ["832x1216", "832×1216"],
    ["1216x832", "1216×832"],
    ["1536x1024", "1536×1024"]
  ];

  const MODES = {
    t2i: { video: false, imageOut: true, refs: "optional", size: "1024x1024", endpoint: "/v1/images/generations" },
    edit: { video: false, imageOut: true, refs: "required", size: "1024x1024", endpoint: "/v1/images/edits" },
    t2v: { video: true, imageOut: false, refs: "optional", size: "auto", endpoint: "/v1/videos" },
    i2v: { video: true, imageOut: false, refs: "required", size: "auto", endpoint: "/v1/videos" },
    realita: { video: true, imageOut: false, refs: "required", size: "960x544", endpoint: "/v1/videos", realita: true, defaultFrames: 39 }
  };

  const API_ROWS = [
    ["GET", "/health", "api.r.health"],
    ["GET", "/ui/api/config", "api.r.config"],
    ["GET", "/v1/models", "api.r.models"],
    ["POST", "/v1/images/generations", "api.r.t2i"],
    ["POST", "/v1/images/edits", "api.r.edit"],
    ["GET, POST", "/v1/videos", "api.r.t2v"],
    ["POST", "/v1/videos", "api.r.realita"],
    ["GET, DELETE", "/v1/videos/{id}", "api.r.job"],
    ["POST", "/free", "api.r.free"]
  ];

  const TEXT_FIELDS = [
    "prompt", "negative", "seed", "steps", "cfg", "megapixels", "width", "height",
    "frames", "seconds", "crf", "keyframeUntil", "pins", "refCache",
    "windowFrames", "windowOverlap", "audio", "pixFmt", "remake",
    "windowRope", "windowBlend", "outputFormat", "responseFormat", "sampler", "options", "model",
    "realitaTask", "realitaSteps", "realitaVideoShift", "realitaAudioShift",
    "realitaSinkChunks", "realitaLatestChunks", "realitaAudioChunks", "realitaMaxRopeOffset"
  ];

  const S = {
    lang: "zh",
    page: "status",
    mode: "t2i",
    files: [],
    guide: { first: null, last: null, refMask: null },
    mask: null,
    audioFile: null,
    segments: [{ prompt: "", chunks: 1 }],
    config: null,
    models: [],
    health: null,
    busy: false,
    pollTimer: null,
    startedAt: 0
  };

  const $ = (id) => document.getElementById(id);

  function detectLang() {
    const saved = localStorage.getItem("tela.lang");
    if (saved === "zh" || saved === "en") return saved;
    const tags = navigator.languages && navigator.languages.length ? navigator.languages : [navigator.language || "en"];
    return String(tags[0]).toLowerCase().startsWith("zh") ? "zh" : "en";
  }

  function t(key, vars) {
    const table = (window.I18N && window.I18N[S.lang]) || {};
    let text = table[key] != null ? table[key] : key;
    if (vars) {
      for (const k of Object.keys(vars)) text = text.split("{" + k + "}").join(String(vars[k]));
    }
    return text;
  }

  function applyI18n() {
    document.documentElement.lang = S.lang === "zh" ? "zh-CN" : "en";
    for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
    for (const el of document.querySelectorAll("[data-i18n-ph]")) el.placeholder = t(el.dataset.i18nPh);
    for (const btn of document.querySelectorAll("#langSwitch button")) btn.classList.toggle("on", btn.dataset.lang === S.lang);
  }

  const k_client_id_key = "tela.client-id";
  const k_client_id_pattern = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

  function newClientId() {
    const bytes = new Uint8Array(16);
    if (window.crypto && window.crypto.getRandomValues) window.crypto.getRandomValues(bytes);
    else for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
  }

  function clientId() {
    let id = localStorage.getItem(k_client_id_key) || "";
    if (!k_client_id_pattern.test(id)) {
      id = newClientId();
      localStorage.setItem(k_client_id_key, id);
    }
    return id;
  }

  function videoContentUrl(id) {
    return "/v1/videos/" + encodeURIComponent(id) + "/content?client=" + encodeURIComponent(clientId());
  }

  function authHeaders() {
    const key = $("apiKey").value.trim();
    const id = clientId();
    const headers = id ? { "X-Tela-Client": id } : {};
    return key ? Object.assign(headers, { Authorization: "Bearer " + key }) : headers;
  }

  async function request(method, path, body) {
    const init = { method, headers: Object.assign({}, authHeaders()) };
    if (body !== undefined) {
      if (body instanceof FormData) init.body = body;
      else {
        init.headers["Content-Type"] = "application/json";
        init.body = JSON.stringify(body);
      }
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (err) {
      throw new Error(t("err.network"));
    }
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (err) { data = null; }
    if (!res.ok) {
      const message = data && data.error && data.error.message ? data.error.message : text || res.statusText;
      if (res.status === 401) throw new Error(t("err.auth") + ": " + message);
      throw new Error(message || t("err.server"));
    }
    return data;
  }

  function setEngine(state, text, cls) {
    $("engineState").textContent = text;
    $("engineDot").className = "dot " + cls;
    if (state) $("engineState").dataset.state = state;
  }

  function formatSeconds(value) {
    if (value == null || value === "") return t("common.none");
    const num = Number(value);
    return Number.isFinite(num) ? num.toFixed(num < 10 ? 2 : 0) + t("common.sec") : String(value);
  }

  function showPage(page) {
    S.page = page;
    for (const el of document.querySelectorAll(".page")) el.classList.toggle("on", el.id === "page-" + page);
    for (const btn of document.querySelectorAll("#nav button")) btn.classList.toggle("on", btn.dataset.page === page && (!btn.dataset.mode || btn.dataset.mode === S.mode));
    const hash = "#" + (page === "generate" ? S.mode : page);
    if (location.hash !== hash) history.replaceState(null, "", hash);
    if (page === "jobs") loadJobs();
    if (page === "status") loadStatus();
  }

  function applyHash() {
    const target = (location.hash || "").replace("#", "");
    if (MODES[target]) setMode(target);
    else if (target && $("page-" + target)) showPage(target);
  }

  function setMode(mode) {
    if (S.busy) return;
    saveForm();
    S.mode = mode;
    S.files = [];
    S.mask = null;
    S.guide = { first: null, last: null, refMask: null };
    S.audioFile = null;
    S.segments = [{ prompt: "", chunks: 1 }];
    $("refFiles").value = "";
    $("maskFile").value = "";
    $("firstFrame").value = "";
    $("lastFrame").value = "";
    $("refMask").value = "";
    if ($("realitaAudio")) $("realitaAudio").value = "";
    renderThumbs();
    renderMode();
    loadForm();
    showPage("generate");
  }

  const k_size_multiple = 32;
  const k_auto_video_megapixels = 0.92;
  const k_negative_cfg = 2.0;

  function snapSize(value) {
    const n = Number(value);
    if (!Number.isFinite(n)) return 0;
    return Math.max(k_size_multiple, Math.round(n / k_size_multiple) * k_size_multiple);
  }

  function applyCustomSize() {
    const width = snapSize($("width").value);
    const height = snapSize($("height").value);
    if (width) $("width").value = width;
    if (height) $("height").value = height;
    renderSizeHint();
  }

  function renderSizeHint() {
    const hint = $("sizeHint");
    if (!hint) return;
    const preset = $("sizePreset").value;
    if (preset === "auto") {
      hint.textContent = t("gen.sizeAutoHint", { mp: k_auto_video_megapixels.toFixed(2) });
      return;
    }
    if (preset !== "custom") {
      hint.textContent = "";
      return;
    }
    const width = snapSize($("width").value);
    const height = snapSize($("height").value);
    hint.textContent = width && height
      ? t("gen.sizeSnap", { width: width, height: height })
      : t("gen.sizeHint");
  }

  function renderNegativeHint() {
    const hint = $("negativeHint");
    if (!hint) return;
    const negative = $("negative").value.trim();
    if (!negative) {
      hint.textContent = "";
      hint.className = "hint";
      return;
    }
    const raw = $("cfg").value.trim();
    const cfg = Number(raw);
    const disabled = raw !== "" && Number.isFinite(cfg) && cfg <= 1;
    let text = raw === ""
      ? t("gen.negativeAuto", { cfg: k_negative_cfg.toFixed(1) })
      : disabled ? t("gen.negativeDisabled") : t("gen.negativeActive");
    if (/\([^()]*:\s*-?\d+(?:\.\d+)?\s*\)/.test(negative)) text += " " + t("gen.negativeWeightWarn");
    hint.textContent = text;
    hint.className = "hint" + (disabled ? " bad" : "");
  }

  function renderMode() {
    const mode = MODES[S.mode];
    const isRealita = !!mode.realita;
    $("genTitle").textContent = t("mode." + S.mode + ".title");
    $("genSub").textContent = t("mode." + S.mode + ".sub");
    $("refsTitle").textContent = t("mode." + S.mode + ".refs");
    $("videoCard").hidden = !mode.video;
    $("imageCard").hidden = !mode.imageOut;
    $("guideRow").hidden = !mode.video || isRealita;
    $("maskRow").hidden = S.mode !== "edit";
    $("sizeRow").hidden = $("sizePreset").value !== "custom";
    $("realitaCard").hidden = !isRealita;
    $("negativeField").hidden = isRealita;
    $("negativeHint").hidden = isRealita;
    $("codecCard").hidden = isRealita;
    $("samplerField").hidden = isRealita;
    $("stepsField").hidden = isRealita;
    $("cfgField").hidden = isRealita;
    $("audioField").hidden = isRealita;
    $("keyframeField").hidden = isRealita;
    $("h3Row3").hidden = isRealita;
    $("windowDetails").hidden = isRealita;
    $("megapixelsField").hidden = isRealita;
    $("refFiles").accept = isRealita ? "image/*" : "image/*,video/*";
    renderSizeHint();
    renderNegativeHint();
    $("refsHint").textContent = isRealita ? t("realita.refHint") : (mode.refs === "required" ? t("gen.requiredRef") : "");
    $("codecDrop").disabled = !codecAvailable();
    renderCodec();
    renderFramesHint();
    renderModelHint();
    updateCodecWarn();
    renderRealita();
    renderSegments();
  }

  function realitaTask() {
    const el = $("realitaTask");
    return (el && el.value) || "ref2va";
  }

  function realitaNeedsAudio() {
    const task = realitaTask();
    return task === "refa2v" || task === "refa2va";
  }

  function renderRealita() {
    if (!MODES[S.mode].realita) return;
    const task = realitaTask();
    $("realitaTag").textContent = task;
    $("realitaAudioField").hidden = task === "ref2va";
    $("realitaAudioLabel").textContent = t(task === "refa2v" ? "realita.audioDriving" : "realita.audioRef");
    $("realitaHint").textContent = t("realita.hint." + task);
  }

  function renderSegments() {
    const box = $("segmentsBox");
    if (!box) return;
    if (!S.segments.length) S.segments = [{ prompt: "", chunks: 1 }];
    box.innerHTML = "";
    S.segments.forEach((seg, index) => {
      const row = document.createElement("div");
      row.className = "row";
      const p = document.createElement("label");
      p.className = "field";
      p.style.flex = "1 1 320px";
      const ps = document.createElement("span");
      ps.textContent = t("realita.segmentPrompt", { n: index + 1 });
      const input = document.createElement("input");
      input.type = "text";
      input.value = seg.prompt || "";
      input.placeholder = t("realita.segmentPromptPh");
      input.oninput = () => { seg.prompt = input.value; };
      p.append(ps, input);
      const c = document.createElement("label");
      c.className = "field";
      c.style.flex = "0 1 120px";
      const cs = document.createElement("span");
      cs.textContent = t("realita.segmentChunks");
      const num = document.createElement("input");
      num.type = "number";
      num.min = "1";
      num.step = "1";
      num.value = String(seg.chunks || 1);
      num.oninput = () => { seg.chunks = Math.max(1, Math.round(Number(num.value) || 1)); };
      c.append(cs, num);
      const del = document.createElement("button");
      del.type = "button";
      del.className = "ghost";
      del.style.marginBottom = "16px";
      del.textContent = "×";
      del.title = t("gen.remove");
      del.disabled = S.segments.length <= 1;
      del.onclick = () => {
        if (S.segments.length <= 1) return;
        S.segments.splice(index, 1);
        renderSegments();
        saveForm();
      };
      row.append(p, c, del);
      box.appendChild(row);
    });
  }

  function collectSegments() {
    const out = [];
    for (const seg of S.segments) {
      const prompt = String(seg.prompt || "").trim();
      if (!prompt) continue;
      const chunks = Math.max(1, Math.round(Number(seg.chunks) || 1));
      out.push({ prompt: prompt, num_chunks: chunks });
    }
    return out;
  }

  function codecAvailable() {
    return !!(S.config && S.config.codec && S.config.codec.available);
  }

  function codecEnabled() {
    return codecAvailable() && $("codecOn").checked;
  }

  function renderCodec() {
    const cfg = S.config && S.config.codec ? S.config.codec : null;
    const available = codecAvailable();
    const on = available && $("codecOn").checked;
    const tag = $("codecTag");
    tag.textContent = available ? (on ? t("codec.on") : t("codec.off")) : t("codec.unavailable");
    tag.className = "tag " + (available ? (on ? "ok" : "") : "warn");
    $("codecCard").classList.toggle("off", !on);
    $("codecBody").hidden = !on;
    $("codecOn").disabled = !available;
    $("dropVal").textContent = Number($("codecDrop").value).toFixed(2);
    renderCodecStatus(cfg, available);
  }

  function renderCodecStatus(cfg, available) {
    const box = $("codecStatus");
    const kv = $("codecKv");
    if (!box || !kv) return;
    box.innerHTML = "";
    kv.innerHTML = "";
    if (!S.config) {
      box.textContent = t("common.loading");
      return;
    }
    const line = document.createElement("div");
    line.innerHTML = '<span class="dot ' + (available ? "ok" : "bad") + '" style="display:inline-block;margin-right:8px"></span>' +
      (available ? t("codec.ready") : t("codec.unavailable"));
    box.appendChild(line);
    const rows = [
      [t("codec.gazer"), cfg.gazer ? t("common.yes") : t("common.no")],
      [t("codec.loraLoaded"), cfg.lora_loaded || t("common.none")],
      [t("codec.loraFiles"), (cfg.lora_files && cfg.lora_files.length ? cfg.lora_files.join(", ") : t("common.none"))]
    ];
    for (const [k, v] of rows) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      kv.appendChild(dt);
      kv.appendChild(dd);
    }
    const hint = $("codecHint");
    if (available) {
      hint.textContent = S.files.length ? t("codec.applied", { drop: Number($("codecDrop").value).toFixed(2) }) : "";
      hint.className = "hint";
      return;
    }
    hint.className = "hint bad";
    const reason = cfg && cfg.gazer ? t("codec.noLora") : t("codec.noGazer");
    const command = "tela serve --lora " + codecLoraName() + ":1.0:ref";
    hint.innerHTML = reason + " " + t("codec.startHint") + '<br><code class="mono">' + command + "</code>";
  }

  function codecLoraName() {
    const cfg = S.config && S.config.codec ? S.config.codec : null;
    if (cfg && cfg.lora_files && cfg.lora_files.length) return cfg.lora_files[0];
    return "codecopsd_minimax_h3_ref2va.safetensors";
  }

  function updateCodecWarn() {
    const warn = $("codecWarn");
    const needsRefs = S.files.length === 0;
    if (warn) {
      warn.textContent = codecEnabled() && needsRefs ? t("codec.noRefs") : "";
      warn.className = "hint" + (codecEnabled() && needsRefs ? " bad" : "");
    }
    renderCodecStatus(S.config && S.config.codec, codecAvailable());
  }

  function currentModel() {
    const id = $("model").value;
    return S.models.find((m) => m.id === id) || null;
  }

  function videoFps() {
    const model = currentModel();
    const fps = model && Number(model.default_fps);
    return fps > 0 ? fps : 24;
  }

  function snapFrames(value) {
    const n = Math.round(Number(value));
    if (!Number.isFinite(n) || n <= 0) return 0;
    if (n <= 5) return n;
    return 5 + 17 * Math.ceil((n - 5) / 17);
  }

  function renderFramesHint() {
    const fps = videoFps();
    const frames = Number($("frames").value);
    const tag = $("fpsTag");
    if (tag) tag.textContent = fps + " fps";
    const hint = $("framesHint");
    if (!hint) return;
    if (!Number.isFinite(frames) || frames <= 0) {
      hint.textContent = t("gen.framesHint", { fps: fps });
      return;
    }
    const snapped = snapFrames(frames);
    hint.textContent = snapped === Math.round(frames)
      ? t("gen.framesHint", { fps: fps })
      : t("gen.framesSnap", { fps: fps, frames: snapped, sec: (snapped / fps).toFixed(2) });
  }

  function applySeconds() {
    const fps = videoFps();
    const seconds = Number($("seconds").value);
    if (!Number.isFinite(seconds) || seconds <= 0) return;
    const frames = snapFrames(seconds * fps) || 5;
    $("frames").value = frames;
    $("seconds").value = (frames / fps).toFixed(2);
    renderFramesHint();
  }

  function applyFrames() {
    const fps = videoFps();
    const frames = snapFrames($("frames").value);
    if (!frames) return;
    $("frames").value = frames;
    $("seconds").value = (frames / fps).toFixed(2);
    renderFramesHint();
  }

  // RefA2V is driven by the recorded audio, so the default clip length should follow
  // the uploaded driving audio instead of the generic 39-frame default.
  function syncFramesToAudio(file) {
    if (!file || !MODES[S.mode].realita || realitaTask() !== "refa2v") return;
    const url = URL.createObjectURL(file);
    const probe = new Audio();
    probe.preload = "metadata";
    probe.onloadedmetadata = () => {
      const seconds = Number(probe.duration);
      URL.revokeObjectURL(url);
      if (!Number.isFinite(seconds) || seconds <= 0) return;
      const fps = videoFps();
      const frames = snapFrames(seconds * fps) || 5;
      $("frames").value = frames;
      $("seconds").value = (frames / fps).toFixed(2);
      renderFramesHint();
      saveForm();
    };
    probe.onerror = () => URL.revokeObjectURL(url);
    probe.src = url;
  }

  function renderModelHint() {
    const model = currentModel();
    const hint = $("modelHint");
    if (!hint) return;
    if (!model) {
      hint.textContent = "";
      return;
    }
    const caps = model.capabilities || {};
    const kinds = [];
    if (caps.image) kinds.push(t("kind.image"));
    if (caps.video) kinds.push(t("kind.video"));
    if (caps.audio) kinds.push(t("kind.audio"));
    hint.textContent = [model.format, kinds.join(" / "), model.bytes ? (model.bytes / 1e9).toFixed(1) + " GB" : ""]
      .filter(Boolean).join("  ·  ");
  }

  function buildOptions() {
    const opts = [];
    if (!MODES[S.mode].realita && codecEnabled() && S.files.length) {
      opts.push("ref-tokens=codec:" + Number($("codecDrop").value).toFixed(2));
      opts.push("ref-vlm-drop=" + ($("codecVlm").checked ? "on" : "off"));
    }
    for (const line of $("options").value.split("\n")) {
      const trimmed = line.trim();
      if (trimmed && trimmed.includes("=")) opts.push(trimmed);
    }
    return opts;
  }

  function putNumber(target, key, raw, integer) {
    const text = String(raw == null ? "" : raw).trim();
    if (text === "") return;
    const value = Number(text);
    if (!Number.isFinite(value)) return;
    target[key] = integer ? Math.round(value) : value;
  }

  function putText(target, key, raw) {
    const text = String(raw == null ? "" : raw).trim();
    if (text) target[key] = text;
  }

  function collectFields() {
    const target = {};
    const mode = MODES[S.mode];
    const isRealita = !!mode.realita;

    putText(target, "prompt", $("prompt").value);
    if (!isRealita) putText(target, "prompt-neg", $("negative").value);

    const size = $("sizePreset").value;
    if (size === "auto") {
      if (isRealita) {
        target.width = 960;
        target.height = 544;
      } else {
        const megapixels = Number($("megapixels").value);
        target.megapixels = Number.isFinite(megapixels) && megapixels > 0 ? megapixels : k_auto_video_megapixels;
      }
    } else {
      if (size === "custom") {
        const width = snapSize($("width").value);
        const height = snapSize($("height").value);
        if (width && height) {
          target.width = width;
          target.height = height;
        }
      } else if (size) target.size = size;
      if (!isRealita) putNumber(target, "megapixels", $("megapixels").value);
    }

    putText(target, "model", $("model").value);
    if (!isRealita) putText(target, "sampler", $("sampler").value);
    putNumber(target, "seed", $("seed").value, true);
    if (!isRealita) {
      putNumber(target, "steps", $("steps").value, true);
      if ($("negative").value.trim() && !$("cfg").value.trim()) target.cfg = k_negative_cfg;
      else putNumber(target, "cfg", $("cfg").value);
    }

    if (mode.video) {
      const frames = snapFrames($("frames").value);
      if (frames) target.frames = frames;
      if (isRealita) {
        target["realita-task"] = realitaTask();
        const segs = collectSegments();
        if (segs.length) target["realita-segments"] = JSON.stringify(segs);
        putNumber(target, "realita-steps", $("realitaSteps").value, true);
        putNumber(target, "realita-video-shift", $("realitaVideoShift").value);
        putNumber(target, "realita-audio-shift", $("realitaAudioShift").value);
        putNumber(target, "realita-sink-chunks", $("realitaSinkChunks").value, true);
        putNumber(target, "realita-latest-chunks", $("realitaLatestChunks").value, true);
        putNumber(target, "realita-audio-chunks", $("realitaAudioChunks").value, true);
        putNumber(target, "realita-max-rope-offset", $("realitaMaxRopeOffset").value, true);
      } else {
        putText(target, "audio", $("audio").value);
        putNumber(target, "keyframe-until", $("keyframeUntil").value);
        putText(target, "pins", $("pins").value);
        putText(target, "remake", $("remake").value);
        putText(target, "ref-cache", $("refCache").value);
        putNumber(target, "window-frames", $("windowFrames").value, true);
        if (target.cfg > 1 && !$("windowFrames").value.trim()) target["window-frames"] = 1000;
        putNumber(target, "window-overlap", $("windowOverlap").value, true);
        putText(target, "window-rope", $("windowRope").value);
        putText(target, "window-blend", $("windowBlend").value);
      }
      putNumber(target, "crf", $("crf").value, true);
      putText(target, "pix-fmt", $("pixFmt").value);
    } else {
      putText(target, "output_format", $("outputFormat").value);
      putText(target, "response_format", $("responseFormat").value);
    }

    const options = buildOptions();
    if (options.length) target.options = options;
    return target;
  }

  function readAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error(file.name));
      reader.readAsDataURL(file);
    });
  }

  async function buildImageJson() {
    const body = collectFields();
    if (S.files.length) body.refs = await Promise.all(S.files.map(readAsDataUrl));
    return body;
  }

  function appendFields(body, fields) {
    for (const [k, v] of Object.entries(fields)) {
      body.append(k, Array.isArray(v) ? JSON.stringify(v) : String(v));
    }
  }

  function appendGuides(body) {
    if (S.guide.first) body.append("first-frame", S.guide.first, S.guide.first.name);
    if (S.guide.last) body.append("last-frame", S.guide.last, S.guide.last.name);
    if (S.guide.refMask) body.append("ref-mask", S.guide.refMask, S.guide.refMask.name);
  }

  function buildFormData() {
    const body = new FormData();
    appendFields(body, collectFields());
    if (S.mode === "edit") {
      for (const file of S.files) body.append("image", file, file.name);
      if (S.mask) body.append("mask", S.mask, S.mask.name);
    } else if (MODES[S.mode].realita) {
      S.files.forEach((file, index) => {
        body.append(index === 0 ? "input_reference" : "ref", file, file.name);
      });
      if (S.audioFile) body.append("audio", S.audioFile, S.audioFile.name);
    } else {
      S.files.forEach((file, index) => {
        const key = S.mode === "i2v" && index === 0 ? "input_reference" : "ref";
        body.append(key, file, file.name);
      });
    }
    appendGuides(body);
    return body;
  }

  function hasMedia() {
    return S.files.length > 0 || !!S.audioFile || !!(S.guide.first || S.guide.last || S.guide.refMask);
  }

  function previewRequest() {
    const endpoint = MODES[S.mode].endpoint;
    const fields = collectFields();
    if (S.mode === "edit" || (MODES[S.mode].video && hasMedia())) {
      const lines = ["POST " + endpoint, "Content-Type: multipart/form-data", "X-Tela-Client: " + clientId(), ""];
      for (const [k, v] of Object.entries(fields)) lines.push(k + ": " + (Array.isArray(v) ? JSON.stringify(v) : v));
      if (MODES[S.mode].realita) {
        S.files.forEach((file, index) => lines.push((index === 0 ? "input_reference" : "ref") + ": " + file.name));
        if (S.audioFile) lines.push("audio: " + S.audioFile.name);
      } else {
        S.files.forEach((file, index) => {
          const key = S.mode === "edit" ? "image" : (S.mode === "i2v" && index === 0 ? "input_reference" : "ref");
          lines.push(key + ": " + file.name);
        });
      }
      if (S.mode === "edit" && S.mask) lines.push("mask: " + S.mask.name);
      if (S.guide.first) lines.push("first-frame: " + S.guide.first.name);
      if (S.guide.last) lines.push("last-frame: " + S.guide.last.name);
      if (S.guide.refMask) lines.push("ref-mask: " + S.guide.refMask.name);
      return lines.join("\n");
    }
    const body = Object.assign({}, fields);
    if (S.files.length) body.refs = S.files.map((file) => "<data-url " + file.name + ">");
    return "POST " + endpoint + "\nContent-Type: application/json\nX-Tela-Client: " + clientId() + "\n\n" + JSON.stringify(body, null, 2);
  }

  function setBusy(busy) {
    S.busy = busy;
    $("btnSubmit").disabled = busy;
  }

  function setGenMsg(text, cls) {
    const el = $("genMsg");
    el.textContent = text || "";
    el.className = "status-text" + (cls ? " " + cls : "");
  }

  async function submit() {
    if (S.busy) return;
    const mode = MODES[S.mode];
    if (!$("prompt").value.trim()) { setGenMsg(t("gen.requiredPrompt"), "bad"); return; }
    if (mode.refs === "required" && !S.files.length) {
      setGenMsg(mode.realita ? t("realita.requiredRef") : t("gen.requiredRef"), "bad");
      return;
    }
    if (mode.realita && realitaNeedsAudio() && !S.audioFile) {
      setGenMsg(t("realita.requiredAudio"), "bad");
      return;
    }
    setBusy(true);
    setGenMsg(t("gen.running"));
    $("resultCard").hidden = true;
    $("resultBody").innerHTML = "";
    S.startedAt = Date.now();
    try {
      if (mode.video) await submitVideo();
      else await submitImage();
    } catch (err) {
      setGenMsg(err.message, "bad");
    } finally {
      setBusy(false);
    }
  }

  async function submitImage() {
    let data;
    if (S.mode === "edit") data = await request("POST", "/v1/images/edits", buildFormData());
    else data = await request("POST", "/v1/images/generations", await buildImageJson());
    const item = data && data.data && data.data[0];
    if (!item) throw new Error(t("err.server"));
    const format = data.output_format === "jpeg" ? "jpeg" : (data.output_format || "png");
    const src = item.b64_json ? "data:image/" + format + ";base64," + item.b64_json : item.url;
    showImage(src, data.size || "", format);
    setGenMsg(t("gen.done", { sec: ((Date.now() - S.startedAt) / 1000).toFixed(1) }), "ok");
  }

  async function submitVideo() {
    const body = hasMedia() ? buildFormData() : collectFields();
    const job = await request("POST", "/v1/videos", body);
    setGenMsg(t("gen.queued", { id: job.id }));
    $("resultCard").hidden = false;
    $("jobProgress").hidden = false;
    await pollJob(job.id);
  }

  function showProgress(pct) {
    $("jobBar").style.width = Math.max(0, Math.min(100, pct)) + "%";
    $("jobPct").textContent = Math.round(pct) + "%";
  }

  async function pollJob(id) {
    if (S.pollTimer) clearTimeout(S.pollTimer);
    const tick = async () => {
      let job;
      try {
        job = await request("GET", "/v1/videos/" + id);
      } catch (err) {
        setGenMsg(err.message, "bad");
        return;
      }
      showProgress(job.progress || 0);
      setGenMsg(t("gen.rendering", { pct: Math.round(job.progress || 0) }));
      if (job.status === "completed") {
        $("jobProgress").hidden = true;
        const meta = job.tela ? job.tela.wall_ms : null;
        showVideo(videoContentUrl(id), job, meta);
        setGenMsg(t("gen.done", { sec: ((Date.now() - S.startedAt) / 1000).toFixed(1) }), "ok");
        return;
      }
      if (job.status === "failed") {
        $("jobProgress").hidden = true;
        const message = job.error && job.error.message ? job.error.message : t("gen.failed");
        setGenMsg(message, "bad");
        return;
      }
      S.pollTimer = setTimeout(tick, 1200);
    };
    await tick();
  }

  function resultMeta(parts) {
    $("resultMeta").textContent = parts.filter(Boolean).join("  ·  ");
  }

  function showImage(src, size, format) {
    $("resultCard").hidden = false;
    const body = $("resultBody");
    body.innerHTML = "";
    const img = document.createElement("img");
    img.src = src;
    img.alt = "result";
    body.appendChild(img);
    const link = document.createElement("a");
    link.className = "download";
    link.href = src;
    link.download = "tela-" + Date.now() + "." + (format === "jpeg" ? "jpg" : format || "png");
    link.textContent = t("gen.download");
    body.appendChild(link);
    resultMeta([size, format]);
  }

  function showVideo(src, job, wallMs) {
    $("resultCard").hidden = false;
    const body = $("resultBody");
    body.innerHTML = "";
    const video = document.createElement("video");
    video.src = src;
    video.controls = true;
    video.loop = true;
    body.appendChild(video);
    const link = document.createElement("a");
    link.className = "download";
    link.href = src;
    link.download = job.id + ".mp4";
    link.textContent = t("gen.download");
    body.appendChild(link);
    const seconds = job.frames ? (job.frames / videoFps()).toFixed(2) : "";
    resultMeta([job.size, (job.frames || 0) + "f", seconds ? seconds + t("common.sec") : "",
      wallMs ? (wallMs / 1000).toFixed(2) + t("common.sec") : ""]);
  }

  function thumbLabel(index) {
    if (S.mode === "i2v" && index === 0) return t("gen.firstRef");
    return String(index + 1);
  }

  function renderThumbs() {
    const box = $("thumbs");
    box.innerHTML = "";
    S.files.forEach((file, index) => {
      const cell = document.createElement("div");
      cell.className = "thumb";
      if (file.type.startsWith("image/")) {
        const img = document.createElement("img");
        img.src = URL.createObjectURL(file);
        img.onload = () => URL.revokeObjectURL(img.src);
        cell.appendChild(img);
      } else {
        const label = document.createElement("span");
        label.textContent = file.name;
        cell.appendChild(label);
      }
      const badge = document.createElement("b");
      badge.className = "idx";
      badge.textContent = thumbLabel(index);
      cell.appendChild(badge);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.title = t("gen.remove");
      remove.onclick = () => { S.files.splice(index, 1); renderThumbs(); updateCodecWarn(); };
      cell.appendChild(remove);
      box.appendChild(cell);
    });
    updateCodecWarn();
  }

  function loadModels() {
    const select = $("model");
    const previous = select.value;
    select.innerHTML = "";
    const auto = document.createElement("option");
    auto.value = "";
    auto.textContent = t("gen.default");
    select.appendChild(auto);
    for (const model of S.models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.format ? model.id + "  [" + model.format + "]" : model.id;
      select.appendChild(option);
    }
    if (previous) select.value = previous;
    if (!select.value && S.config && S.config.model && S.models.some((m) => m.id === S.config.model)) {
      select.value = S.config.model;
    }
    renderModelHint();
    renderFramesHint();
  }

  async function loadConfig() {
    try {
      S.config = await request("GET", "/ui/api/config");
      $("brandVer").textContent = S.config.version || "";
      renderCodec();
      renderApiTable();
      renderApiSnippet();
      renderNegSnippet();
      renderRealitaSnippet();
    } catch (err) {
      S.config = null;
    }
  }

  async function loadStatus() {
    try {
      S.health = await request("GET", "/health");
      renderHealth();
      await loadConfig();
      renderCodecStatus(S.config && S.config.codec, codecAvailable());
    } catch (err) {
      setEngine("offline", t("engine.offline"), "bad");
      $("engineGpu").textContent = err.message;
    }
  }

  function renderHealth() {
    const h = S.health;
    if (!h) return;
    const state = h.ready ? "ready" : (h.status === "draining" ? "draining" : "loading");
    setEngine(state, t("engine." + state), state === "ready" ? "ok" : state === "loading" ? "busy" : "bad");
    $("engineGpu").textContent = h.gpu || "";
    const total = Number(h.vram_total_mb) || 0;
    const free = Number(h.vram_free_mb) || 0;
    const used = total ? ((total - free) / total) * 100 : 0;
    $("vramBar").style.width = used.toFixed(1) + "%";
    $("vramText").textContent = total ? (total - free) + " / " + total + " MiB" : t("common.none");
    const kv = $("engineKv");
    kv.innerHTML = "";
    const rows = [
      [t("kv.version"), h.version || t("common.none")],
      [t("kv.model"), h.model || (S.config && S.config.model) || t("common.none")],
      [t("kv.renders"), h.renders != null ? h.renders : t("common.none")],
      [t("kv.queue"), (h.jobs_queued || 0) + " / " + (h.jobs_in_progress || 0)],
      [t("kv.preload"), h.preload_codecs ? t("common.yes") : t("common.no")]
    ];
    for (const [k, v] of rows) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      kv.appendChild(dt);
      kv.appendChild(dd);
    }
  }

  async function loadModelsTable() {
    try {
      const list = await request("GET", "/v1/models");
      S.models = (list && list.data) || [];
      const body = $("modelsBody");
      body.innerHTML = "";
      if (!S.models.length) {
        body.innerHTML = '<tr><td colspan="4" class="muted">' + t("common.none") + "</td></tr>";
      }
      for (const model of S.models) {
        const tr = document.createElement("tr");
        const id = document.createElement("td");
        id.className = "mono";
        id.textContent = model.id;
        const family = document.createElement("td");
        family.textContent = model.family || model.owned_by || t("common.none");
        const kind = document.createElement("td");
        kind.textContent = model.is_upscaler ? t("kind.upscaler") : t("kind.diffusion");
        const format = document.createElement("td");
        format.className = "mono";
        format.textContent = model.format || t("common.none");
        tr.append(id, family, kind, format);
        body.appendChild(tr);
      }
      loadModels();
    } catch (err) {
      $("modelsBody").innerHTML = '<tr><td colspan="4" class="muted">' + err.message + "</td></tr>";
    }
  }

  async function loadJobs() {
    const body = $("jobsBody");
    try {
      const list = await request("GET", "/v1/videos?limit=20");
      const rows = (list && list.data) || [];
      body.innerHTML = "";
      if (!rows.length) {
        body.innerHTML = '<tr><td colspan="6" class="muted">' + t("jobs.empty") + "</td></tr>";
        return;
      }
      for (const job of rows) {
        const tr = document.createElement("tr");
        const id = document.createElement("td");
        id.className = "mono";
        id.textContent = job.id;
        const state = document.createElement("td");
        const tag = document.createElement("span");
        tag.className = "tag " + (job.status === "completed" ? "ok" : job.status === "failed" ? "bad" : "warn");
        tag.textContent = t("state." + job.status) + (job.status === "in_progress" ? " " + (job.progress || 0) + "%" : "");
        state.appendChild(tag);
        const size = document.createElement("td");
        size.className = "mono";
        size.textContent = job.size || t("common.none");
        const frames = document.createElement("td");
        frames.className = "mono";
        frames.textContent = job.frames != null ? job.frames : t("common.none");
        const elapsed = document.createElement("td");
        elapsed.className = "mono";
        elapsed.textContent = job.elapsed_s != null ? formatSeconds(job.elapsed_s) : t("common.none");
        const actions = document.createElement("td");
        actions.className = "actions-cell";
        if (job.status === "completed") {
          const open = document.createElement("a");
          open.href = videoContentUrl(job.id);
          open.target = "_blank";
          open.textContent = t("jobs.open");
          actions.appendChild(open);
        }
        const del = document.createElement("button");
        del.className = "ghost";
        del.style.padding = "3px 9px";
        del.style.fontSize = "11.5px";
        del.textContent = t("jobs.delete");
        del.onclick = async () => {
          if (!confirm(t("jobs.confirmDelete", { id: job.id }))) return;
          try { await request("DELETE", "/v1/videos/" + job.id); loadJobs(); }
          catch (err) { alert(err.message); }
        };
        actions.appendChild(del);
        tr.append(id, state, size, frames, elapsed, actions);
        body.appendChild(tr);
      }
    } catch (err) {
      body.innerHTML = '<tr><td colspan="6" class="muted">' + err.message + "</td></tr>";
    }
  }

  function renderApiTable() {
    const table = $("apiTable");
    table.innerHTML = "";
    const head = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const key of ["api.col.method", "api.col.path", "api.col.purpose"]) {
      const th = document.createElement("th");
      th.textContent = t(key);
      headRow.appendChild(th);
    }
    head.appendChild(headRow);
    table.appendChild(head);
    const body = document.createElement("tbody");
    for (const [method, path, purpose] of API_ROWS) {
      const tr = document.createElement("tr");
      const m = document.createElement("td");
      m.className = "mono";
      m.textContent = method;
      const p = document.createElement("td");
      p.className = "mono";
      p.textContent = path;
      const u = document.createElement("td");
      u.textContent = t(purpose);
      tr.append(m, p, u);
      body.appendChild(tr);
    }
    table.appendChild(body);
  }

  function renderApiSnippet() {
    const drop = Number($("codecDrop").value).toFixed(2);
    const base = location.origin;
    $("codecCurl").textContent = [
      "curl -sS " + base + "/v1/videos \\",
      '  -F prompt="a slow dolly-in on a rainy street" \\',
      "  -F ref=@reference.png \\",
      '  -F \'options=["ref-tokens=codec:' + drop + '","ref-vlm-drop=on"]\''
    ].join("\n");
  }

  function renderNegSnippet() {
    const base = location.origin;
    $("negCurl").textContent = [
      "curl -sS " + base + "/v1/images/generations \\",
      '  -H "Content-Type: application/json" \\',
      '  -d \'{"prompt":"a lighthouse","prompt-neg":"blurry, watermark","cfg":2.0,"size":"1024x1024"}\''
    ].join("\n");
  }

  function renderRealitaSnippet() {
    const el = $("realitaCurl");
    if (!el) return;
    const base = location.origin;
    el.textContent = [
      "curl -sS " + base + "/v1/videos \\",
      '  -F prompt="A friendly presenter talks to the camera" \\',
      "  -F input_reference=@portrait.png \\",
      "  -F realita-task=ref2va \\",
      "  -F 'realita-segments=[{\"prompt\":\"she smiles and nods\",\"num_chunks\":1}]' \\",
      "  -F size=960x544 -F frames=39 -F seed=42 -F realita-steps=4",
      "",
      "# refa2v: add -F audio=@speech.wav (driving audio, lip-sync)",
      "# refa2va: add -F audio=@voice.wav (reference voice)"
    ].join("\n");
  }

  function storageKey() {
    return "tela.form.v2." + S.mode;
  }

  function saveForm() {
    const data = {};
    for (const id of TEXT_FIELDS) if ($(id)) data[id] = $(id).value;
    data.size = $("sizePreset").value;
    if (MODES[S.mode].realita) data.segments = JSON.stringify(S.segments);
    localStorage.setItem(storageKey(), JSON.stringify(data));
    localStorage.setItem("tela.codec.v2", JSON.stringify({ on: $("codecOn").checked, drop: $("codecDrop").value, vlm: $("codecVlm").checked }));
  }

  function loadForm() {
    let data = {};
    try { data = JSON.parse(localStorage.getItem(storageKey()) || "{}"); } catch (err) { data = {}; }
    for (const id of TEXT_FIELDS) if (data[id] != null && $(id)) $(id).value = data[id];
    $("prompt").value = data.prompt || "";
    $("negative").value = data.negative || "";
    $("seed").value = data.seed != null && data.seed !== "" ? data.seed : "-1";
    $("sizePreset").value = data.size || MODES[S.mode].size;
    $("responseFormat").value = data.responseFormat || "b64_json";
    if (MODES[S.mode].video && !$("frames").value) $("frames").value = MODES[S.mode].defaultFrames || 73;
    if (MODES[S.mode].video && !$("crf").value) $("crf").value = "12";
    if (MODES[S.mode].video && !$("seconds").value && $("frames").value) {
      $("seconds").value = (snapFrames($("frames").value) / videoFps()).toFixed(2);
    }
    if (MODES[S.mode].realita) {
      let segs = null;
      try { segs = data.segments ? JSON.parse(data.segments) : null; } catch (err) { segs = null; }
      S.segments = Array.isArray(segs) && segs.length
        ? segs.map((seg) => ({ prompt: String(seg.prompt || ""), chunks: Math.max(1, Math.round(Number(seg.chunks) || 1)) }))
        : [{ prompt: "", chunks: 1 }];
      renderSegments();
      renderRealita();
    }
    $("sizeRow").hidden = $("sizePreset").value !== "custom";
    applyCustomSize();
    renderFramesHint();
    renderModelHint();
    renderNegativeHint();
  }

  function loadCodecPrefs() {
    let prefs = null;
    try { prefs = JSON.parse(localStorage.getItem("tela.codec.v2") || "null"); } catch (err) { prefs = null; }
    $("codecOn").checked = prefs ? !!prefs.on : false;
    $("codecDrop").value = prefs && prefs.drop ? prefs.drop : "0.70";
    $("codecVlm").checked = prefs ? !!prefs.vlm : true;
  }

  function fillSizes() {
    const select = $("sizePreset");
    const previous = select.value;
    select.innerHTML = "";
    for (const [value, label] of SIZES) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label.startsWith("gen.") ? t(label) : label;
      select.appendChild(option);
    }
    const custom = document.createElement("option");
    custom.value = "custom";
    custom.textContent = t("gen.custom");
    select.appendChild(custom);
    if (previous) select.value = previous;
  }

  function bind() {
    for (const btn of document.querySelectorAll("#nav button")) {
      btn.onclick = () => { if (btn.dataset.mode) setMode(btn.dataset.mode); else showPage(btn.dataset.page); };
    }
    for (const btn of document.querySelectorAll("#langSwitch button")) {
      btn.onclick = () => {
        S.lang = btn.dataset.lang;
        localStorage.setItem("tela.lang", S.lang);
        applyI18n();
        fillSizes();
        renderMode();
        renderApiTable();
        renderApiSnippet();
        renderNegSnippet();
        renderRealitaSnippet();
        renderThumbs();
        renderFramesHint();
        if (S.health) renderHealth();
        if (S.page === "jobs") loadJobs();
      };
    }
    $("refFiles").onchange = (event) => {
      S.files = Array.from(event.target.files || []);
      renderThumbs();
      updateCodecWarn();
    };
    $("maskFile").onchange = (event) => { S.mask = (event.target.files || [])[0] || null; };
    $("realitaTask").onchange = () => { renderRealita(); syncFramesToAudio(S.audioFile); saveForm(); };
    $("realitaAudio").onchange = (event) => {
      S.audioFile = (event.target.files || [])[0] || null;
      syncFramesToAudio(S.audioFile);
      saveForm();
    };
    $("btnAddSegment").onclick = () => { S.segments.push({ prompt: "", chunks: 1 }); renderSegments(); saveForm(); };
    $("firstFrame").onchange = (event) => { S.guide.first = (event.target.files || [])[0] || null; };
    $("lastFrame").onchange = (event) => { S.guide.last = (event.target.files || [])[0] || null; };
    $("refMask").onchange = (event) => { S.guide.refMask = (event.target.files || [])[0] || null; };
    $("sizePreset").onchange = () => { $("sizeRow").hidden = $("sizePreset").value !== "custom"; renderSizeHint(); saveForm(); };
    $("width").onchange = () => { applyCustomSize(); saveForm(); };
    $("height").onchange = () => { applyCustomSize(); saveForm(); };
    $("seconds").onchange = () => { applySeconds(); saveForm(); };
    $("frames").onchange = () => { applyFrames(); saveForm(); };
    $("model").onchange = () => { renderModelHint(); renderFramesHint(); saveForm(); };
    $("codecOn").onchange = () => { renderCodec(); saveForm(); };
    $("codecDrop").oninput = () => { $("dropVal").textContent = Number($("codecDrop").value).toFixed(2); renderApiSnippet(); renderCodecStatus(S.config && S.config.codec, codecAvailable()); saveForm(); };
    $("codecVlm").onchange = saveForm;
    $("btnSubmit").onclick = submit;
    $("btnPreview").onclick = () => { $("modalBody").textContent = previewRequest(); $("modal").hidden = false; };
    $("modalClose").onclick = () => { $("modal").hidden = true; };
    $("modal").onclick = (event) => { if (event.target === $("modal")) $("modal").hidden = true; };
    $("btnRefreshStatus").onclick = () => { loadStatus(); loadModelsTable(); };
    $("btnJobsRefresh").onclick = loadJobs;
    $("btnFree").onclick = async () => {
      try {
        const res = await request("POST", "/free", {});
        alert(t("status.freed", { mb: res.vram_free_mb }));
        loadStatus();
      } catch (err) { alert(err.message); }
    };
    $("apiKey").onchange = () => { localStorage.setItem("tela.key", $("apiKey").value); loadStatus(); };
    window.addEventListener("hashchange", applyHash);
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") $("modal").hidden = true;
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") submit();
    });
    for (const id of TEXT_FIELDS) {
      if (id === "seconds" || id === "frames" || id === "model" || id === "width" || id === "height") continue;
      $(id).addEventListener("change", () => {
        saveForm();
        if (id === "negative" || id === "cfg") renderNegativeHint();
      });
    }
  }

  function boot() {
    S.lang = detectLang();
    $("apiKey").value = localStorage.getItem("tela.key") || "";
    applyI18n();
    fillSizes();
    loadCodecPrefs();
    bind();
    loadForm();
    renderMode();
    if (location.hash && location.hash.length > 1) applyHash();
    else showPage("status");
    loadStatus().then(() => {
      loadModelsTable();
      renderMode();
      loadForm();
    });
    setInterval(() => { if (S.page === "status") loadStatus(); }, 5000);
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
