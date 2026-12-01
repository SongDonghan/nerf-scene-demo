(function () {
  "use strict";

  var state = { run: null, preview: null, selStep: null, logSig: "", curShot: null };
  var $ = function (id) { return document.getElementById(id); };

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function toast(msg) {
    var t = $("toast");
    if (!t) { t = document.createElement("div"); t.id = "toast"; document.body.appendChild(t); }
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(t._h);
    t._h = setTimeout(function () { t.classList.remove("show"); }, 2400);
  }

  function api(path, opts) {
    return fetch(path, opts || {}).then(function (r) {
      if (!r.ok) throw new Error(r.status + " " + r.statusText);
      return r.json();
    });
  }

  function fmtTime(s) {
    if (s === null || s === undefined || isNaN(s)) return "--:--";
    s = Math.max(0, Math.round(s));
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    function p(n) { return (n < 10 ? "0" : "") + n; }
    return h ? h + ":" + p(m) + ":" + p(sec) : p(m) + ":" + p(sec);
  }

  var STATE_TEXT = {
    running: "训练中", starting: "启动中", finished: "已完成",
    failed: "失败", stopped: "已停止", idle: "空闲"
  };

  /* ------------------------------------------------------------ progress */

  function updateRun(run, gpu) {
    state.run = run || null;

    if (gpu) {
      $("gpuName").textContent = gpu.name || "GPU";
      var used = gpu.mem_used || 0, total = gpu.mem_total || 1;
      $("gpuText").textContent = used + " / " + total + " MiB";
      $("gpuBar").style.transform = "scaleX(" + Math.min(1, used / total).toFixed(3) + ")";
    }

    var st = run && run.state || "idle";
    $("state").dataset.state = st;
    $("stateText").textContent = STATE_TEXT[st] || st;

    var pct = run ? Math.max(0, Math.min(100, run.percent || 0)) : 0;
    $("pct").textContent = pct.toFixed(1);
    $("railFill").style.transform = "scaleX(" + (pct / 100).toFixed(4) + ")";

    $("expName").textContent = run && run.experiment || "—";
    $("expName").title = run && run.experiment || "";
    $("stepText").textContent = run
      ? String(run.step || 0) + " / " + String(run.total || 0)
      : "— / —";

    $("elapsed").textContent = run ? fmtTime(run.elapsed_s) : "--:--";
    $("eta").textContent = run && (st === "running" || st === "starting") ? fmtTime(run.eta_s) : "--:--";
    $("psnr").textContent = run && run.psnr !== null && run.psnr !== undefined
      ? Number(run.psnr).toFixed(2)
      : "—";
    $("psnr").title = run && run.model ? run.model : "";

    var busy = st === "running" || st === "starting";
    $("btnStop").disabled = !busy;
    $("btnStart").disabled = busy;

    drawChart((run && run.psnr_history) || []);
  }

  function drawTicks(entries, total) {
    var box = $("ticks");
    var want = entries.filter(function (e) { return total ? e.step / total <= 1 : true; });
    var sig = want.length + ":" + (want.length ? want[want.length - 1].step : 0);
    if (box._sig === sig) return;
    box._sig = sig;
    box.innerHTML = "";
    want.forEach(function (e) {
      var s = document.createElement("span");
      s.style.left = (total ? (e.step / total) * 100 : 0).toFixed(3) + "%";
      s.className = e.step === state.selStep ? "on" : "";
      box.appendChild(s);
    });
  }

  /* --------------------------------------------------------------- chart */

  function drawChart(hist) {
    var c = $("chart");
    if (!c) return;
    var dpr = window.devicePixelRatio || 1;
    var w = c.clientWidth || 640;
    var h = 208;
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
    var ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    var ink = cssVar("--ink") || "#1b1a17";
    var ink3 = cssVar("--ink-3") || "#9a9387";
    var rule = cssVar("--rule") || "#ddd7ca";
    var accent = cssVar("--accent") || "#b8401f";

    var pad = { l: 38, r: 10, t: 16, b: 22 };
    var innerW = w - pad.l - pad.r;
    var innerH = h - pad.t - pad.b;

    ctx.strokeStyle = rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, h - pad.b + 0.5);
    ctx.lineTo(w - pad.r, h - pad.b + 0.5);
    ctx.stroke();

    var pts = hist.filter(function (p) { return typeof p.psnr === "number"; });
    var vals = pts.map(function (p) { return p.psnr; });
    if (!vals.length) return;

    var lo = Math.min.apply(null, vals);
    var hi = Math.max.apply(null, vals);
    if (hi - lo < 1) { hi += 0.5; lo -= 0.5; }
    var padV = (hi - lo) * 0.18;
    lo -= padV; hi += padV;

    function X(i) { return pad.l + innerW * (vals.length > 1 ? i / (vals.length - 1) : 0.5); }
    function Y(v) { return pad.t + innerH * (1 - (v - lo) / (hi - lo)); }

    ctx.strokeStyle = rule;
    ctx.fillStyle = ink3;
    ctx.font = '10.5px "Cascadia Mono", Consolas, ui-monospace, monospace';
    ctx.textAlign = "right";
    for (var g = 0; g <= 3; g++) {
      var gy = pad.t + innerH * g / 3;
      ctx.beginPath(); ctx.moveTo(pad.l, gy + 0.5); ctx.lineTo(w - pad.r, gy + 0.5); ctx.stroke();
      var gv = hi - (hi - lo) * g / 3;
      ctx.fillText(gv.toFixed(1), pad.l - 10, gy + 3.6);
    }
    ctx.textAlign = "left";

    ctx.beginPath();
    ctx.moveTo(X(0), h - pad.b);
    for (var i = 0; i < vals.length; i++) ctx.lineTo(X(i), Y(vals[i]));
    ctx.lineTo(X(vals.length - 1), h - pad.b);
    ctx.closePath();
    ctx.fillStyle = cssVar("--accent-wash") || "rgba(184,64,31,.1)";
    ctx.fill();

    ctx.beginPath();
    for (i = 0; i < vals.length; i++) {
      if (i) ctx.lineTo(X(i), Y(vals[i]));
      else ctx.moveTo(X(i), Y(vals[i]));
    }
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = "round";
    ctx.stroke();

    var li = vals.length - 1;
    ctx.fillStyle = accent;
    ctx.fillRect(X(li) - 2.5, Y(vals[li]) - 2.5, 5, 5);

    ctx.fillStyle = ink;
    ctx.font = '12px "Cascadia Mono", Consolas, ui-monospace, monospace';
    ctx.textAlign = "right";
    ctx.fillText(vals[li].toFixed(2) + " dB", w - pad.r, Math.max(12, Y(vals[li]) - 10));

    ctx.fillStyle = ink3;
    ctx.font = '10.5px "Cascadia Mono", Consolas, ui-monospace, monospace';
    ctx.textAlign = "left";
    ctx.fillText(String(pts[0].step), pad.l, h - 5);
    ctx.textAlign = "right";
    ctx.fillText(String(pts[li].step), w - pad.r, h - 5);
    ctx.textAlign = "left";
  }

  /* ------------------------------------------------------------- preview */

  function shotUrl(pv, entry, idx) {
    return pv.base + "&f=" + encodeURIComponent(entry.files[idx || 0]) + "&t=" + Math.round(entry.ts);
  }

  function setImage(url) {
    if (!url || url === state.curShot) return;
    var a = $("imgA"), b = $("imgB");
    var showEl = a.classList.contains("on") ? b : a;
    var hideEl = showEl === a ? b : a;
    showEl.onload = function () {
      showEl.classList.add("on");
      hideEl.classList.remove("on");
      var blank = $("stageEmpty");
      if (blank) blank.classList.add("off");
    };
    showEl.src = url;
    state.curShot = url;
  }

  function renderSheet(pv) {
    var strip = $("strip");
    var entries = (pv && pv.entries) || [];
    if (!entries.length) { strip.innerHTML = ""; strip._sig = null; return; }
    var sig = entries.length + ":" + entries[entries.length - 1].step;
    if (strip._sig === sig) return;
    strip._sig = sig;
    strip.innerHTML = "";
    entries.forEach(function (e) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "thumb" + (e.step === state.selStep ? " cur" : "");
      b.setAttribute("role", "listitem");
      var im = document.createElement("img");
      im.loading = "lazy";
      im.alt = "第 " + e.step + " 步的渲染";
      im.src = shotUrl(pv, e, 0);
      var s = document.createElement("span");
      s.textContent = e.step;
      b.appendChild(im);
      b.appendChild(s);
      b.onclick = function () {
        state.selStep = e.step;
        setImage(shotUrl(pv, e, 0));
        Array.prototype.forEach.call(strip.children, function (c) { c.classList.remove("cur"); });
        b.classList.add("cur");
        drawTicks((state.preview && state.preview.entries) || [], (state.run && state.run.total) || 0);
      };
      strip.appendChild(b);
    });
    strip.scrollLeft = strip.scrollWidth;
  }

  function updatePreview(pv) {
    state.preview = pv || null;
    var entries = (pv && pv.entries) || [];
    if (!entries.length) {
      renderSheet(pv);
      $("imgA").classList.remove("on");
      $("imgB").classList.remove("on");
      state.curShot = null;
      $("stageEmpty").classList.remove("off");
      return;
    }
    var last = entries[entries.length - 1];
    renderSheet(pv);
    drawTicks(entries, (state.run && state.run.total) || 0);
    if (state.selStep === null || state.selStep === last.step) {
      state.selStep = last.step;
      setImage(shotUrl(pv, last, 0));
    }
  }

  /* ----------------------------------------------------------------- log */

  function updateLog(data) {
    if (!data) return;
    $("logRun").textContent = data.run || "";
    var sig = data.size + ":" + data.mtime;
    if (sig === state.logSig) return;
    state.logSig = sig;
    var el = $("log");
    var near = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    el.textContent = data.text || "";
    if ($("fFollow").checked && near) el.scrollTop = el.scrollHeight;
  }

  /* ---------------------------------------------------------------- poll */

  function fillDatasets(list) {
    var sel = $("fData");
    if (sel._done || !list || !list.length) return;
    sel._done = true;
    list.forEach(function (d) {
      var o = document.createElement("option");
      o.value = d; o.textContent = d;
      sel.appendChild(o);
    });
    sel.value = list[list.length - 1];
    if (!$("fExp").value || $("fExp").value.indexOf("-") < 0) {
      $("fExp").value = "splatfacto-" + sel.value.split("/").pop();
    }
    $("fModel").onchange = function () {
      $("fExp").value = $("fModel").value + "-" + $("fData").value.split("/").pop();
    };
    sel.onchange = function () { $("fModel").dispatchEvent(new Event("change")); };
  }

  function showJob(j) {
    if (!j || !j.name) { $("jobBox").hidden = true; return; }
    $("jobBox").hidden = false;
    $("jobName").textContent = j.name;
    $("jobState").textContent = j.running ? "运行中" : (j.ok ? "完成" : "结束");
    var tail = (j.tail || []).join("\n");
    $("jobLog").textContent = tail;
    $("jobLog").hidden = !tail;
  }

  function pollState() {
    api("/api/state").then(function (s) {
      fillDatasets(s.datasets || []);
      var exp = s.run && s.run.experiment;
      if (exp && exp !== state.exp) {
        state.exp = exp;
        state.selStep = null;
        state.curShot = null;
        $("strip")._sig = null;
        $("ticks")._sig = null;
      }
      updateRun(s.run, s.gpu);
      if (s.job) showJob(s.job); else $("jobBox").hidden = true;
    }).catch(function () {});
  }

  function pollPreview() { api("/api/preview").then(updatePreview).catch(function () {}); }
  function pollLog() { api("/api/log").then(updateLog).catch(function () {}); }

  /* ------------------------------------------------------------- actions */

  function post(path, body) {
    return api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {})
    });
  }

  $("btnStart").onclick = function () {
    var body = {
      dataset: $("fData").value,
      model: $("fModel").value,
      iters: Number($("fIters").value) || 30000,
      res_scale: Number($("fRes").value) || 1.0,
      exp: $("fExp").value,
      all_frames: $("fAll").checked,
      live: $("fLive").checked,
      preview_every: Number($("fPrev").value) || 500
    };
    post("/api/start", body).then(function (r) {
      if (r.error) return toast(r.error);
      state.selStep = null;
      state.curShot = null;
      $("strip")._sig = null;
      $("ticks")._sig = null;
      $("stageEmpty").classList.remove("off");
      setTimeout(pollState, 900);
    }).catch(function (e) { toast("启动失败：" + e.message); });
  };

  $("btnStop").onclick = function () {
    var b = $("btnStop");
    if (!b._armed) {
      b._armed = true;
      b.textContent = "确认停止";
      clearTimeout(b._t);
      b._t = setTimeout(function () { b._armed = false; b.textContent = "停止"; }, 2600);
      return;
    }
    b._armed = false;
    b.textContent = "停止";
    clearTimeout(b._t);
    post("/api/stop").then(function () { toast("已发送停止指令"); }).catch(function (e) { toast(e.message); });
  };

  $("btnVideo").onclick = function () {
    post("/api/render_video", { frames: 240 }).then(function (r) {
      toast(r.error || "开始渲染视频");
    }).catch(function (e) { toast(e.message); });
  };

  $("btnViewer").onclick = function () {
    post("/api/viewer").then(function (r) { toast(r.error || "viewer 启动中"); });
  };

  setInterval(pollState, 1000);
  setInterval(pollPreview, 2500);
  setInterval(pollLog, 1500);
  window.addEventListener("resize", function () {
    drawChart((state.run && state.run.psnr_history) || []);
  });

  pollState(); pollPreview(); pollLog();
})();
