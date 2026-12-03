/* 少图采集页：挑帧 → POST /api/pick_start（服务端造子集并起训练）→ 轮询 /api/state 看进度 → 训完给漫游链接。
   造子集走 scripts/views-subset.py --index，和手敲命令是同一条路径，GUI 只负责挑帧和起训。 */
(function () {
  "use strict";

  var elDs = document.getElementById("ds");
  var elGrid = document.getElementById("grid");
  var elHint = document.getElementById("dsHint");
  var elPickHint = document.getElementById("pickHint");
  var elPick = document.getElementById("nPick");
  var elPct = document.getElementById("pct");
  var elPsnr = document.getElementById("psnr");
  var elSub = document.getElementById("sub");
  var elBar = document.getElementById("bar");
  var elStatus = document.getElementById("status");
  var elLog = document.getElementById("log");
  var elDone = document.getElementById("done");
  var elIters = document.getElementById("iters");
  var btnGo = document.getElementById("btnGo");
  var btnClear = document.getElementById("btnClear");

  var frames = [];
  var picked = [];      // 选中的帧号，按点击顺序
  var running = false;
  var runName = "";
  // 起训时记一个时间戳（YYYYMMDD-HHMMSS），用来把「旧 run 的 finished」挡在外面：
  // 训练进程要两三秒才建 run 目录，这期间 /api/state 还报上一轮，不能拿它当本轮结果。
  function stamp() {
    var d = new Date();
    function p(n) { return (n < 10 ? "0" : "") + n; }
    return "" + d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + "-" + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
  }
  var since = "";

  function setStatus(t) { elStatus.textContent = t; }
  // 调试用：控制台 / 自动化可以直接读这几个状态量
  window.__pick = { since: "", runName: "", running: false, log: [] };

  function paintPick() {
    elPick.textContent = String(picked.length);
    var nodes = elGrid.querySelectorAll(".thumb");
    for (var i = 0; i < nodes.length; i++) {
      var idx = Number(nodes[i].dataset.i);
      var at = picked.indexOf(idx);
      nodes[i].classList.toggle("on", at >= 0);
      nodes[i].querySelector(".no").textContent = at >= 0 ? String(at + 1) : String(idx);
    }
    btnGo.disabled = running || picked.length < 2;
    elPickHint.textContent = picked.length < 2
      ? "点缩略图选中/取消；至少 2 张才训练（3 张以下没有留出视角）。"
      : "已选 " + picked.length + " 张，序号是点击顺序；训练时按这些帧造子集。";
  }

  function renderGrid() {
    elGrid.innerHTML = "";
    for (var i = 0; i < frames.length; i++) {
      var f = frames[i];
      var d = document.createElement("div");
      d.className = "thumb";
      d.dataset.i = String(f.i);
      d.tabIndex = 0;
      d.style.backgroundImage = "url('" + f.thumb + "')";
      d.setAttribute("role", "button");
      d.setAttribute("aria-label", "第 " + f.i + " 帧 " + f.name);
      var no = document.createElement("span");
      no.className = "no";
      no.textContent = String(f.i);
      d.appendChild(no);
      d.addEventListener("click", onThumb);
      d.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onThumb.call(this, e); }
      });
      elGrid.appendChild(d);
    }
    paintPick();
  }

  function onThumb() {
    var i = Number(this.dataset.i);
    var at = picked.indexOf(i);
    if (at >= 0) { picked.splice(at, 1); } else { picked.push(i); }
    paintPick();
  }

  function evenPicks(n) {
    if (!frames.length) { return; }
    picked = [];
    var count = frames.length;
    var k = Math.min(n, count);
    for (var i = 0; i < k; i++) {
      var idx = Math.round(i * count / k);
      if (idx >= count) { idx = count - 1; }
      if (picked.indexOf(idx) < 0) { picked.push(idx); }
    }
    paintPick();
  }

  function loadFrames(data) {
    elHint.textContent = "读取帧列表…";
    elGrid.innerHTML = "";
    picked = [];
    paintPick();
    return fetch("/api/dataset_frames?data=" + encodeURIComponent(data))
      .then(function (r) { return r.json(); })
      .then(function (j) {
        if (j.error) { elHint.textContent = j.error; return; }
        frames = j.frames || [];
        elHint.textContent = "共 " + frames.length + " 帧";
        renderGrid();
        evenPicks(6);
        if (!running) { setStatus("已挑 6 张（可改），点「开始训练」"); }
      })
      .catch(function (e) { elHint.textContent = "读取失败：" + e.message; });
  }

  function loadDatasets() {
    return fetch("/api/state")
      .then(function (r) { return r.json(); })
      .then(function (j) {
        var list = j.datasets || [];
        elDs.innerHTML = "";
        for (var i = 0; i < list.length; i++) {
          var o = document.createElement("option");
          o.value = list[i];
          o.textContent = list[i];
          elDs.appendChild(o);
        }
        var preferred = localStorage.getItem("pick.ds");
        if (preferred && list.indexOf(preferred) >= 0) { elDs.value = preferred; }
        if (list.length) { return loadFrames(elDs.value); }
        setStatus("data/ 下还没有数据集");
      });
  }

  function showLog(lines) {
    if (!lines || !lines.length) { elLog.hidden = true; return; }
    elLog.hidden = false;
    elLog.textContent = lines.join("\n");
  }

  function poll() {
    fetch("/api/log").then(function (r) { return r.json(); }).then(function (j) {
      if (j.run && j.text) {
        var lines = j.text.split("\n").filter(function (s) { return s.trim(); });
        showLog(lines.slice(-6));
      }
    }).catch(function () {});
    fetch("/api/state").then(function (r) { return r.json(); }).then(function (j) {
      var run = j.run;
      if (!run) { return; }
      var rd = String(run.run_dir || "").split(/[\\/]/).pop();
      if (!rd) { if (running) { setTimeout(poll, 2000); } return; }
      window.__pick.log.push(rd + " / " + since + " / " + String(run.state));
      if (since && rd < since) {             // 上一轮的 run，等本轮的目录出现
        if (running) { setTimeout(poll, 2000); }   // 提前 return 也要续上下一轮，否则轮询就断了
        return;
      }
      if (!runName) { runName = rd; }
      if (rd !== runName) { if (running) { setTimeout(poll, 2000); } return; }
      var pct = Number(run.percent || 0);   // status.json 里 0~100
      elPct.textContent = pct.toFixed(0) + "%";
      elBar.style.transform = "scaleX(" + (pct / 100).toFixed(3) + ")";   // 只动 transform，不动 width
      elPsnr.textContent = run.psnr != null ? Number(run.psnr).toFixed(2) : "--";
      var state = String(run.state || "");
      if (state === "running" || state === "starting") {
        setStatus("训练中 · " + (run.step || 0) + " / " + (run.total || "?") + " 步");
        running = true;
        btnGo.disabled = true;
      } else if (state === "finished" || state === "stopped" || state === "failed") {
        running = false;
        btnGo.disabled = false;
        var ok = state !== "failed";
        setStatus(ok ? "训练结束（" + state + "）" : "训练失败，看下面的日志");
        if (ok) {
          elDone.hidden = false;
          elDone.innerHTML = "";
          var a = document.createElement("a");
          a.href = "/splat?run=" + encodeURIComponent(runName);
          a.textContent = "在漫游里打开 →";
          elDone.appendChild(a);
          var tips = document.createElement("span");
          tips.style.color = "var(--mute)";
          tips.textContent = "  从第一个训练相机机位进去；只有 " + picked.length + " 张图，换方位看会有薄片。";
          elDone.appendChild(tips);
        }
      }
      if (running) { setTimeout(poll, 2500); }
    }).catch(function () { if (running) { setTimeout(poll, 4000); } });
  }

  elDs.addEventListener("change", function () {
    localStorage.setItem("pick.ds", elDs.value);
    loadFrames(elDs.value);
  });
  var quick = document.querySelectorAll("[data-pick]");
  for (var i = 0; i < quick.length; i++) {
    quick[i].addEventListener("click", function () {
      evenPicks(Number(this.dataset.pick));
    });
  }
  btnClear.addEventListener("click", function () { picked = []; paintPick(); });

  btnGo.addEventListener("click", function () {
    if (!picked.length) { return; }
    running = true;
    btnGo.disabled = true;
    elDone.hidden = true;
    setStatus("造子集 + 起训练…");
    fetch("/api/pick_start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: elDs.value,
        picks: picked.slice(),
        iters: Number(elIters.value || 3000)
      })
    }).then(function (r) { return r.json(); }).then(function (j) {
      if (j.error) {
        running = false;
        btnGo.disabled = false;
        setStatus("起训练失败：" + j.error);
        return;
      }
      elSub.textContent = j.subset || "--";
      setStatus("已起训（" + (j.picks || []).length + " 张图，" + j.iters + " 步）");
      runName = "";
      since = stamp();
      running = true;
      window.__pick = { since: since, runName: "", running: true, log: ["start " + since] };
      setTimeout(poll, 3000);
    }).catch(function (e) {
      running = false;
      btnGo.disabled = false;
      setStatus("请求失败：" + e.message);
    });
  });

  loadDatasets().then(function () {
    return fetch("/api/state");
  }).then(function (r) { return r && r.json(); }).then(function (j) {
    var run = j && j.run;
    if (run && (run.state === "running" || run.state === "starting")) {
      running = true;
      since = "";
      runName = String(run.run_dir || "").split(/[\\/]/).pop();
      btnGo.disabled = true;
      elSub.textContent = "--";
      setStatus("已有训练在跑，接着看进度");
      poll();
    }
  }).catch(function () {});
})();
