/* 实验室：单图前馈与深度先验。
   数据都来自现成产物——/api/lab 给两边共用的一份快照，/api/dp2/infer 现算一张。
   这里只排版和发请求，任何指标都不在前端重算。 */
(function () {
  "use strict";

  function $(id) { return document.getElementById(id); }
  function txt(el, v) { if (el) { el.textContent = v == null || v === "" ? "—" : String(v); } }
  function fmt(v, d) { return v == null || v === "" ? "—" : (Number(v).toFixed(d)); }

  function figs(el, rows) {
    if (!el) { return; }
    el.textContent = "";
    rows.forEach(function (it) {
      var d = document.createElement("div");
      d.className = "figtile";
      var dt = document.createElement("dt");
      var dd = document.createElement("dd");
      dt.textContent = it[0];
      dd.textContent = it[1];
      if (it[2]) { dd.className = it[2]; }
      d.appendChild(dt);
      d.appendChild(dd);
      el.appendChild(d);
    });
  }

  /* ---------- 顶栏：GPU 与状态，与其它工作台同一份 /api/state ---------- */
  function paintGpu() {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        var g = s.gpu || {};
        if ($("gpuName")) { $("gpuName").textContent = g.name || "GPU"; }
        if ($("gpuText")) { $("gpuText").textContent = g.name ? (g.mem_used + " / " + g.mem_total + " MiB") : "--"; }
        if ($("gpuBar") && g.mem_total) { $("gpuBar").style.width = Math.round(100 * g.mem_used / g.mem_total) + "%"; }
        if ($("stateText")) { $("stateText").textContent = s.job ? "运行中" : "就绪"; }
      })
      .catch(function () {});
  }

  /* ---------- 两侧共用的数字 ---------- */
  function loadLab() {
    fetch("/api/lab", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        var ts = s.triposr || {};
        figs($("tsFigs"), [
          ["本机跑过", ts.runs ? ts.runs + " 次" : "还没跑过"],
          ["最近一次", ts.latest || "—"],
          ["高斯数", ts.splats == null ? "—" : Number(ts.splats).toLocaleString("en-US")]
        ]);

        var dp = s.dp2 || {};
        /* 整场口径最小的那档才是「最好的一次」：dp2-*.json 按文件名排序，B 档可能排前面 */
        var models = (dp.models || []).slice().sort(function (a, b) {
          return (a.deploy == null ? 9 : a.deploy) - (b.deploy == null ? 9 : b.deploy);
        });
        var head = models[0] || {};
        if (head.model) {
          $("dpMeta").textContent = head.model + (head.frames ? " · " + head.frames + " 帧" : "");
        }
        if (head.deploy != null) { $("dpAbs").textContent = Number(head.deploy).toFixed(4); }
        if (dp.reference != null) { $("dpRef").textContent = Number(dp.reference).toFixed(4); }
      })
      .catch(function () {});
  }

  /* ---------- 深度先验：选图 → 跑模型 → 彩色深度图 ---------- */
  var picked = null;

  function say(msg) {
    var el = $("dpMsg");
    if (!el) { return; }
    el.textContent = msg || "";
    el.hidden = !msg;
  }

  function showResult(meta) {
    var urls = meta.urls || {};
    $("dpBody").hidden = false;
    $("dpColor").src = urls.color || "";
    txt($("dpCap"), (meta.model || "Depth Pro 2") + " · " + (meta.width || "?") + "×" + (meta.height || "?"));
    figs($("dpFigs"), [
      ["焦距", meta.f_px ? Math.round(meta.f_px) + " px" : "—"],
      ["深度范围", (meta.depth_min != null && meta.depth_max != null)
        ? Number(meta.depth_min).toFixed(2) + " – " + Number(meta.depth_max).toFixed(2) + " m"
        : "—"],
      ["耗时", meta.total_seconds != null ? meta.total_seconds + " s" : (meta.seconds != null ? meta.seconds + " s" : "—")]
    ]);
    [["dpDlColor", "color"], ["dpDl16", "depth16"], ["dpDlPly", "ply"]].forEach(function (p) {
      var el = $(p[0]);
      if (!el) { return; }
      if (urls[p[1]]) {
        el.href = urls[p[1]];
        el.setAttribute("download", urls[p[1]].split("/").pop());
        el.hidden = false;
      } else {
        el.hidden = true;
      }
    });
  }

  function loadRuns() {
    fetch("/api/dp2/infer/runs", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        var runs = s.runs || [];
        var box = $("dpRuns");
        if (!box) { return; }
        box.textContent = "";
        txt($("dpHistHint"), runs.length ? runs.length + " 张" : "");
        if (!runs.length) {
          var p = document.createElement("p");
          p.className = "dpEmpty";
          p.textContent = "还没有生成过。";
          box.appendChild(p);
          return;
        }
        runs.forEach(function (m) {
          var b = document.createElement("button");
          b.type = "button";
          b.className = "dpRun";
          b.addEventListener("click", function () { showResult(m); say(""); });
          var im = document.createElement("img");
          im.alt = "";
          im.loading = "lazy";
          im.src = (m.urls || {}).color || "";
          var cap = document.createElement("span");
          cap.className = "dpRunCap";
          cap.textContent = (m.model || "—") + " · " + (m.at || m.set || "");
          var rng = document.createElement("span");
          rng.className = "dpRunRange";
          rng.textContent = (m.depth_min != null && m.depth_max != null)
            ? Number(m.depth_min).toFixed(2) + " – " + Number(m.depth_max).toFixed(2) + " m"
            : "";
          b.appendChild(im);
          b.appendChild(cap);
          b.appendChild(rng);
          box.appendChild(b);
        });
      })
      .catch(function () { txt($("dpHistHint"), "未连接"); });
  }

  function onPick(e) {
    var f = e.target.files && e.target.files[0];
    if (!f) { return; }
    picked = f;
    txt($("dpName"), f.name);
    $("dpGo").disabled = false;
    say("");
  }

  function generate() {
    if (!picked) { return; }
    var go = $("dpGo");
    go.disabled = true;
    go.textContent = "正在算…";
    say("");
    var fr = new FileReader();
    fr.onload = function () {
      fetch("/api/dp2/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: picked ? picked.name : "input.png", data: fr.result, model: $("dpModel").value })
      })
        .then(function (r) { return r.json(); })
        .then(function (res) {
          if (res.error) { say(res.error); return; }
          showResult(res);
          loadRuns();
        })
        .catch(function (err) { say("请求失败：" + err); })
        .then(function () {
          go.disabled = !picked;
          go.textContent = "生成深度图";
        });
    };
    fr.onerror = function () {
      say("读不了这张图");
      go.disabled = false;
      go.textContent = "生成深度图";
    };
    fr.readAsDataURL(picked);
  }

  paintGpu();
  loadLab();
  loadRuns();
  document.addEventListener("pane:show", function (e) {
    if (e.detail && e.detail.pane === "depth") { loadRuns(); }
  });
  if ($("dpFile")) { $("dpFile").addEventListener("change", onPick); }
  if ($("dpGo")) { $("dpGo").addEventListener("click", generate); }
})();
