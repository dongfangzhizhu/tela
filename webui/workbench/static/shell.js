(function () {
  "use strict";

  var TABS = {
    console: { src: "/console", label: "控制台" },
    desk: { src: "/desk/", label: "导演工作台" },
    studio: { src: "/studio", label: "Tela Studio" }
  };

  var buttons = Array.prototype.slice.call(document.querySelectorAll(".tab"));
  var panels = Array.prototype.slice.call(document.querySelectorAll(".frame-wrap"));
  var openLink = document.getElementById("openCurrent");
  var stage = document.getElementById("stage");
  var entryInfo = document.getElementById("entryInfo");
  var studioVer = document.getElementById("studioVer");

  var pillEngine = document.getElementById("pillEngine");
  var engineText = document.getElementById("engineText");
  var pillVram = document.getElementById("pillVram");
  var pillModel = document.getElementById("pillModel");

  function normalizeTab(name) {
    return Object.prototype.hasOwnProperty.call(TABS, name) ? name : "console";
  }

  function activate(tab, updateHash) {
    tab = normalizeTab(tab);
    buttons.forEach(function (btn) {
      var on = btn.dataset.tab === tab;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    panels.forEach(function (panel) {
      var on = panel.dataset.panel === tab;
      panel.classList.toggle("active", on);
      if (on) {
        var iframe = panel.querySelector("iframe");
        if (iframe && !iframe.getAttribute("src")) {
          iframe.setAttribute("src", iframe.dataset.src);
        }
      }
    });
    if (openLink) openLink.setAttribute("href", TABS[tab].src);
    document.title = TABS[tab].label + " · tela 统一工作台";
    if (updateHash && window.location.hash !== "#" + tab) {
      try {
        history.replaceState(null, "", "#" + tab);
      } catch (err) {
        window.location.hash = tab;
      }
    }
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activate(btn.dataset.tab, true);
    });
  });

  window.addEventListener("hashchange", function () {
    activate(window.location.hash.replace(/^#/, ""), false);
  });

  if (entryInfo) entryInfo.textContent = window.location.origin;

  // ---- status polling -------------------------------------------------------
  function setPill(el, cls, text) {
    if (!el) return;
    el.classList.remove("ok", "warn", "bad");
    if (cls) el.classList.add(cls);
    if (text !== undefined && text !== null) {
      var target = el.querySelector("span");
      if (target) target.textContent = text;
      else el.textContent = text;
    }
  }

  function shortModel(name) {
    var s = String(name || "").split(/[\\/]/).pop();
    s = s.replace(/\.safetensors$/i, "");
    s = s.replace(/^Minimax-h3_/i, "");
    return s || "—";
  }

  function render(data) {
    var eng = (data && data.engine) || {};
    if (eng.start_error) {
      setPill(pillEngine, "warn", "引擎未启动");
      pillEngine.title = eng.start_error;
    } else if (eng.ready) {
      setPill(pillEngine, "ok", "引擎就绪" + (eng.gpu ? " · " + eng.gpu : ""));
      pillEngine.title = "PID " + (eng.pid || "-") + " · " + (eng.base || "");
    } else if (eng.alive || eng.external_reused) {
      setPill(pillEngine, "warn", "引擎加载中…");
      pillEngine.title = String(eng.status || "") + (eng.error ? " · " + eng.error : "");
    } else if (eng.status === "unreachable" || eng.error) {
      setPill(pillEngine, "bad", "引擎未连接");
      pillEngine.title = String(eng.error || "");
    } else {
      setPill(pillEngine, "warn", "引擎检测中…");
      pillEngine.title = "";
    }

    if (eng.vram_total_mb) {
      var free = Number(eng.vram_free_mb || 0);
      var total = Number(eng.vram_total_mb || 0);
      pillVram.textContent = "显存 " + (free / 1024).toFixed(1) + " / " + (total / 1024).toFixed(1) + " GiB 空闲";
      pillVram.title = "空闲 " + free + " MiB / 总量 " + total + " MiB";
    } else {
      pillVram.textContent = "显存 —";
    }

    var model = eng.model ? shortModel(eng.model) : "—";
    pillModel.textContent = "模型 " + model;
    pillModel.title = String(eng.model || "");

    if (data && data.studio && data.studio.version && studioVer) {
      studioVer.textContent = data.studio.version;
    }
  }

  function poll() {
    if (document.hidden) return;
    fetch("/api/workbench/status", { cache: "no-store" })
      .then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      })
      .then(render)
      .catch(function (err) {
        setPill(pillEngine, "bad", "后端离线");
        pillEngine.title = String(err && err.message ? err.message : err);
      });
  }

  document.addEventListener("visibilitychange", function () {
    if (!document.hidden) poll();
  });

  activate(window.location.hash.replace(/^#/, "") || "console", true);
  poll();
  setInterval(poll, 3000);

  // expose a tiny helper for iframe pages to switch tabs if they ever want to
  window.workbench = { activate: activate };
})();
