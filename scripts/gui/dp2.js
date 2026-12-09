/* 深度先验：选图 → 跑 Depth Pro 2 → 彩色深度图。
   数据来自 /api/lab（评测数字）与 /api/dp2/infer（现算一张），前端不重算任何指标。 */
(function () {
  "use strict";

  function $(id) { return document.getElementById(id); }
  function txt(el, v) { if (el) { el.textContent = v == null || v === "" ? "—" : String(v); } }

  function figs(el, rows) {
    if (!el) { return; }
    el.textContent = "";
    rows.forEach(function (it) {
      var d = document.createElement("div");
      var dt = document.createElement("dt");
      var dd = document.createElement("dd");
      d.className = "figtile";
      dt.textContent = it[0];
      dd.textContent = it[1];
      d.appendChild(dt);
      d.appendChild(dd);
      el.appendChild(d);
    });
  }

  function paintGpu() {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        var g = s.gpu || {};
        if ($("gpuName")) { $("gpuName").textContent = g.name || "GPU"; }
        if ($("gpuText")) { $("gpuText").textContent = g.name ? (g.mem_used + " / " + g.mem_total + " MiB") : "--"; }
        if ($("gpuBar") && g.mem_total) { $("gpuBar").style.setProperty("--fill", Math.min(1, g.mem_used / g.mem_total).toFixed(3)); }
        if ($("stateText")) { $("stateText").textContent = s.job ? "运行中" : "就绪"; }
      })
      .catch(function () {});
  }

  function loadLab() {
    fetch("/api/lab", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        var dp = s.dp2 || {};
        var models = (dp.models || []).slice().sort(function (a, b) {
          return (a.deploy == null ? 9 : a.deploy) - (b.deploy == null ? 9 : b.deploy);
        });
        var head = models[0] || {};
        if (head.model) {
          txt($("dpMeta"), head.model + (head.frames ? " · " + head.frames + " 帧" : ""));
          txt($("dpViewMeta"), head.model);
        }
        if (head.deploy != null) { txt($("dpAbs"), Number(head.deploy).toFixed(4)); }
        if (dp.reference != null) { txt($("dpRef"), Number(dp.reference).toFixed(4)); }
      })
      .catch(function () {});
  }

  var picked = null;

  function say(msg) {
    var el = $("dpMsg");
    if (!el) { return; }
    el.textContent = msg || "";
    el.hidden = !msg;
  }

  function showResult(meta) {
    var urls = meta.urls || {};
    if ($("dpBody")) { $("dpBody").hidden = false; }
    if ($("dpColor")) { $("dpColor").src = urls.color || ""; }
    txt($("dpCap"), (meta.model || "Depth Pro 2") + " · " + (meta.width || "?") + "×" + (meta.height || "?"));

    var range = (meta.depth_min != null && meta.depth_max != null)
      ? Number(meta.depth_min).toFixed(2) + " – " + Number(meta.depth_max).toFixed(2) + " m"
      : "—";
    var focal = meta.f_px ? Math.round(meta.f_px) + " px" : "—";
    var spent = meta.total_seconds != null ? meta.total_seconds + " s" : (meta.seconds != null ? meta.seconds + " s" : "—");

    if ($("runEmpty")) { $("runEmpty").hidden = true; }
    figs($("dpFigs"), [["焦距", focal], ["深度范围", range], ["耗时", spent]]);
    figs($("runFigs"), [
      ["模型", meta.model || "—"],
      ["焦距", focal],
      ["深度范围", range],
      ["耗时", spent]
    ]);

    var log = $("dpLog");
    if (log) {
      log.hidden = false;
      log.textContent = [
        "模型   " + (meta.model || "—"),
        "图像   " + (meta.image || "—") + "  " + (meta.width || "?") + "×" + (meta.height || "?"),
        "焦距   " + focal + "（" + (meta.focal_source || "—") + "）",
        "深度   " + range + "，判读用分位裁剪 " + (meta.clip ? meta.clip.join(" / ") : "—") + " %",
        "点云   " + (meta.points || 0) + " 点",
        "耗时   " + spent + "（模型 " + (meta.seconds != null ? meta.seconds + " s" : "—") + "）"
      ].join("\n");
    }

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
          b.addEventListener("click", function () { showResult(m); });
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
        // 刷新之后把最近一次放回「运行 / 查看」，否则两个页签都是空的
        if ($("dpBody") && $("dpBody").hidden) { showResult(runs[0]); }
      })
      .catch(function () { txt($("dpHistHint"), "未连接"); });
  }

  function onPick(e) {
    var f = e.target.files && e.target.files[0];
    if (!f) { return; }
    picked = f;
    txt($("dpName"), f.name);
    if ($("dpGo")) { $("dpGo").disabled = false; }
    say("");
  }

  function generate() {
    if (!picked) { return; }
    var go = $("dpGo");
    go.disabled = true;
    go.textContent = "正在算…";
    say("正在算，S 档约 1 秒，B 档慢一些。");
    var fr = new FileReader();
    fr.onload = function () {
      fetch("/api/dp2/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: picked.name, data: fr.result, model: $("dpModel").value })
      })
        .then(function (r) { return r.json(); })
        .then(function (res) {
          if (res.error) { say(res.error); return; }
          say("");
          showResult(res);
          loadRuns();
          if (window.Panes) { window.Panes.show("view"); }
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
    if (e.detail && e.detail.pane === "view") { loadRuns(); }
  });
  if ($("dpFile")) { $("dpFile").addEventListener("change", onPick); }
  if ($("dpGo")) { $("dpGo").addEventListener("click", generate); }
})();
