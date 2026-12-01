(function () {
  "use strict";
  var state = { run: null, preview: null, selStep: null, lastIdx: -1, logSig: "", follow: true };
  var $ = function (id) { return document.getElementById(id); };

  function toast(msg) {
    var t = $("toast");
    if (!t) { t = document.createElement("div"); t.id = "toast"; document.body.appendChild(t); }
    t.textContent = msg; t.classList.add("show");
    clearTimeout(t._h); t._h = setTimeout(function () { t.classList.remove("show"); }, 2600);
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
  function cls(el, name) { el.className = name; }

  // ------------------------------------------------------------ hero / gpu
  function updateHero(run, gpu) {
    if (gpu) {
      $("gpuName").textContent = gpu.name || "GPU";
      var used = gpu.mem_used || 0, total = gpu.mem_total || 1;
      $("gpuText").textContent = used + " / " + total + " MiB · " + (gpu.util || 0) + "%";
      $("gpuBar").style.width = Math.min(100, used / total * 100).toFixed(1) + "%";
    }
    var pill = $("statePill");
    if (!run) {
      cls(pill, "pill idle"); pill.querySelector("span").textContent = "空闲";
      $("expName").textContent = "--"; $("modelTag").textContent = "--";
      return;
    }
    var st = run.state || "?";
    var label = { running: "训练中", starting: "启动中", finished: "已完成", failed: "失败", stopped: "已停止" }[st] || st;
    cls(pill, "pill " + ({ running: "running", starting: "running", finished: "done", failed: "fail", stopped: "fail" }[st] || "idle"));
    pill.querySelector("span").textContent = label + (run.alive === false && st === "running" ? "（进程已退出）" : "");

    $("expName").textContent = run.experiment || "--";
    $("expName").title = run.experiment || "";
    $("modelTag").textContent = (run.model || "--") + " · " + (run.step || 0) + " it";
    var pct = Math.max(0, Math.min(100, run.percent || 0));
    $("pct").innerHTML = pct.toFixed(1) + "<span>%</span>";
    $("stepText").textContent = "step " + (run.step || 0) + " / " + (run.total || 0);
    var C = 2 * Math.PI * 86;
    $("ringFg").style.strokeDashoffset = (C * (1 - pct / 100)).toFixed(1);
    $("elapsed").textContent = fmtTime(run.elapsed_s);
    $("eta").textContent = (st === "running" || st === "starting") ? fmtTime(run.eta_s) : "--:--";
    $("psnr").textContent = (run.psnr === null || run.psnr === undefined) ? "--" : Number(run.psnr).toFixed(2);
    drawChart(run.psnr_history || []);
    $("btnStop").disabled = !(st === "running" || st === "starting");
    $("btnStart").disabled = (st === "running" || st === "starting");
  }

  // ------------------------------------------------------------ curve
  function drawChart(hist) {
    var c = $("chart"), dpr = window.devicePixelRatio || 1;
    var w = c.clientWidth || 600, h = 180;
    c.width = w * dpr; c.height = h * dpr;
    var ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    var pad = { l: 38, r: 10, t: 12, b: 22 };
    var vals = hist.map(function (p) { return p.psnr; });
    if (!vals.length) {
      ctx.fillStyle = "#4d576b"; ctx.font = "12px system-ui";
      ctx.fillText("等待第一条 PSNR 记录 …", pad.l, h / 2);
      return;
    }
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    if (hi - lo < 1) { hi += .5; lo -= .5; }
    var padV = (hi - lo) * .12; lo -= padV; hi += padV;
    var X = function (i) { return pad.l + (w - pad.l - pad.r) * (vals.length > 1 ? i / (vals.length - 1) : .5); };
    var Y = function (v) { return pad.t + (h - pad.t - pad.b) * (1 - (v - lo) / (hi - lo)); };

    ctx.strokeStyle = "rgba(255,255,255,.055)"; ctx.lineWidth = 1;
    ctx.fillStyle = "#5b6579"; ctx.font = "10.5px ui-monospace,Consolas,monospace";
    for (var g = 0; g <= 4; g++) {
      var v = lo + (hi - lo) * g / 4, y = Y(v);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillText(v.toFixed(1), 6, y + 3.5);
    }
    var grad = ctx.createLinearGradient(0, pad.t, 0, h - pad.b);
    grad.addColorStop(0, "rgba(129,140,248,.34)"); grad.addColorStop(1, "rgba(34,211,238,0)");
    ctx.beginPath(); ctx.moveTo(X(0), h - pad.b);
    for (var i = 0; i < vals.length; i++) ctx.lineTo(X(i), Y(vals[i]));
    ctx.lineTo(X(vals.length - 1), h - pad.b); ctx.closePath();
    ctx.fillStyle = grad; ctx.fill();

    var stroke = ctx.createLinearGradient(pad.l, 0, w - pad.r, 0);
    stroke.addColorStop(0, "#22d3ee"); stroke.addColorStop(.6, "#818cf8"); stroke.addColorStop(1, "#c084fc");
    ctx.beginPath();
    for (i = 0; i < vals.length; i++) { var px = X(i), py = Y(vals[i]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
    ctx.strokeStyle = stroke; ctx.lineWidth = 2.1; ctx.lineJoin = "round"; ctx.stroke();

    var li = vals.length - 1;
    ctx.beginPath(); ctx.arc(X(li), Y(vals[li]), 3.6, 0, 7); ctx.fillStyle = "#c084fc"; ctx.fill();
    ctx.fillStyle = "#cfd8ea"; ctx.font = "11px ui-monospace,Consolas,monospace";
    ctx.fillText(vals[li].toFixed(2) + " dB", Math.min(w - pad.r - 52, X(li) + 8), Math.max(14, Y(vals[li]) - 9));
  }

  // ------------------------------------------------------------ preview
  var curShot = null;
  function setImage(url, label, step) {
    if (!url) return;
    if (url === curShot) return;
    var a = $("imgA"), b = $("imgB");
    var showEl = a.classList.contains("on") ? b : a;
    var hideEl = showEl === a ? b : a;
    showEl.onload = function () {
      showEl.classList.add("on");
      hideEl.classList.remove("on");
    };
    showEl.src = url;
    curShot = url;
    $("stageEmpty").style.display = "none";
    $("shotLabel").textContent = label || "";
    state.selStep = step === undefined ? state.selStep : step;
  }

  function renderStrip(pv) {
    var strip = $("strip");
    if (!pv || !pv.entries || !pv.entries.length) { strip.innerHTML = ""; return; }
    var sig = pv.entries.length + ":" + pv.entries[pv.entries.length - 1].step;
    if (strip._sig === sig) return;
    strip._sig = sig;
    strip.innerHTML = "";
    pv.entries.forEach(function (e) {
      var d = document.createElement("div");
      d.className = "thumb" + (e.step === state.selStep ? " cur" : "");
      d.dataset.step = e.step;
      var im = document.createElement("img");
      im.loading = "lazy";
      im.src = pv.base + "&f=" + encodeURIComponent(e.files[0]) + "&t=" + Math.round(e.ts);
      var s = document.createElement("span");
      s.textContent = e.step;
      d.appendChild(im); d.appendChild(s);
      d.onclick = function () {
        setImage(pv.base + "&f=" + encodeURIComponent(e.files[0]) + "&t=" + Math.round(e.ts),
                 "step " + e.step + " · 视角 " + e.files[0].replace(/.*_(\d+)\.png$/, "$1"), e.step);
        Array.prototype.forEach.call(strip.children, function (c) { c.classList.remove("cur"); });
        d.classList.add("cur");
      };
      strip.appendChild(d);
    });
    strip.scrollLeft = strip.scrollWidth;
  }

  function updatePreview(pv) {
    state.preview = pv;
    var live = $("liveDot");
    if (pv && pv.entries && pv.entries.length) {
      var last = pv.entries[pv.entries.length - 1];
      live.classList.toggle("on", !!pv.worker);
      $("previewStep").textContent = "step " + last.step + " · " + pv.entries.length + " 个快照";
      renderStrip(pv);
      if (state.selStep === null || state.selStep === last.step) {
        setImage(pv.base + "&f=" + encodeURIComponent(last.files[0]) + "&t=" + Math.round(last.ts),
                 "step " + last.step + " · 视角 0", last.step);
      }
    } else {
      live.classList.remove("on");
      $("previewStep").textContent = pv && pv.worker ? "等待第一个 checkpoint …" : "未开启实时预览";
    }
  }

  // ------------------------------------------------------------ log
  function updateLog(data) {
    if (!data) return;
    $("logRun").textContent = data.run || "";
    var sig = data.size + ":" + data.mtime;
    if (sig === state.logSig) return;
    state.logSig = sig;
    var el = $("log");
    var near = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    el.textContent = data.text || "(空)";
    if ($("fFollow").checked && (near || state.lastIdx !== data.size)) el.scrollTop = el.scrollHeight;
  }

  // ------------------------------------------------------------ polling
  function pollState() {
    api("/api/state").then(function (s) {
      state.datasets = s.datasets || [];
      fillDatasets(s.datasets);
      updateHero(s.run, s.gpu);
      if (s.job) showJob(s.job);
      else $("jobBox").hidden = true;
    }).catch(function () {});
  }
  function pollPreview() {
    api("/api/preview").then(updatePreview).catch(function () {});
  }
  function pollLog() {
    api("/api/log").then(updateLog).catch(function () {});
  }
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
    sel.onchange = function () {
      $("fModel").dispatchEvent(new Event("change"));
    };
    $("fModel").onchange = function () {
      $("fExp").value = $("fModel").value + "-" + $("fData").value.split("/").pop();
    };
  }

  function showJob(j) {
    $("jobBox").hidden = false;
    $("jobName").textContent = j.name || "任务";
    $("jobState").textContent = j.running ? "运行中" : (j.ok ? "完成" : "失败/已结束");
    $("jobLog").textContent = (j.tail || []).join("\n");
  }

  // ------------------------------------------------------------ actions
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
      preview_every: Number($("fPrev").value) || 1000
    };
    post("/api/start", body).then(function (r) {
      if (r.error) return toast(r.error);
      toast("已启动：" + body.exp + "（" + body.iters + " 迭代）");
      state.selStep = null; curShot = null; $("strip")._sig = null;
      setTimeout(pollState, 900);
    }).catch(function (e) { toast("启动失败：" + e.message); });
  };
  $("btnStop").onclick = function () {
    if (!confirm("停止当前训练的整个进程树？")) return;
    post("/api/stop").then(function () { toast("已发送停止指令"); }).catch(function (e) { toast(e.message); });
  };
  $("btnVideo").onclick = function () {
    post("/api/render_video", { frames: 240 }).then(function (r) {
      toast(r.error || "正在渲染环绕视频（约 2 分钟）");
    }).catch(function (e) { toast(e.message); });
  };
  $("btnViewer").onclick = function () {
    post("/api/viewer").then(function (r) { toast(r.error || "viewer 启动中，10 秒后 http://localhost:7007"); });
  };

  setInterval(pollState, 1000);
  setInterval(pollPreview, 2500);
  setInterval(pollLog, 1500);
  setInterval(function () { $("clock").textContent = new Date().toLocaleTimeString("zh-CN"); }, 1000);
  window.addEventListener("resize", function () { drawChart((state.run && state.run.psnr_history) || []); });
  pollState(); pollPreview(); pollLog();
})();
