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

  /* ---- 点云预览：直接读 dp2-infer.py 写的 ply（xyz float32 + rgb uint8，little endian） ---- */
  function PcView(canvas) {
    var st = { pos: null, col: null, radius: 1, yaw: 0.4, pitch: 0.28, zoom: 1, drag: null, ready: false, url: "" };

    function parse(buf) {
      var bytes = new Uint8Array(buf), head = "", i = 0;
      for (; i < bytes.length && head.length < 8192; i++) {
        head += String.fromCharCode(bytes[i]);
        if (head.indexOf("end_header") > -1) { break; }
      }
      if (head.indexOf("end_header") < 0) { return null; }
      var mv = /element vertex (\d+)/.exec(head);
      var n = mv ? parseInt(mv[1], 10) : 0;
      var off = head.indexOf("end_header") + "end_header".length;
      while (off < bytes.length && (bytes[off] === 10 || bytes[off] === 13)) { off++; }
      var stride = 15;
      if (!n || off + n * stride > bytes.length) { return null; }
      var dv = new DataView(buf, off);
      var k, b, x, y, z;
      var lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
      for (k = 0; k < n; k++) {
        b = k * stride;
        x = dv.getFloat32(b, true); y = dv.getFloat32(b + 4, true); z = dv.getFloat32(b + 8, true);
        if (x < lo[0]) { lo[0] = x; } if (x > hi[0]) { hi[0] = x; }
        if (y < lo[1]) { lo[1] = y; } if (y > hi[1]) { hi[1] = y; }
        if (z < lo[2]) { lo[2] = z; } if (z > hi[2]) { hi[2] = z; }
      }
      var cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2, cz = (lo[2] + hi[2]) / 2;
      var pos = new Float32Array(n * 3), col = new Uint8Array(n * 3), r2 = 0;
      for (k = 0; k < n; k++) {
        b = k * stride;
        x = dv.getFloat32(b, true) - cx; y = dv.getFloat32(b + 4, true) - cy; z = dv.getFloat32(b + 8, true) - cz;
        pos[k * 3] = x; pos[k * 3 + 1] = y; pos[k * 3 + 2] = z;
        col[k * 3] = dv.getUint8(b + 12); col[k * 3 + 1] = dv.getUint8(b + 13); col[k * 3 + 2] = dv.getUint8(b + 14);
        var d2 = x * x + y * y + z * z;
        if (d2 > r2) { r2 = d2; }
      }
      // 单视角深度图的点云在 Z 方向很长，按最大半径归一化会把画面压成一条线；
      // 取抽样的 92 分位当半径，远处的少数点允许出画
      var sample = [], step = Math.max(1, Math.floor(n / 4000));
      for (k = 0; k < n; k += step) {
        var sx = pos[k * 3], sy = pos[k * 3 + 1], sz = pos[k * 3 + 2];
        sample.push(Math.sqrt(sx * sx + sy * sy + sz * sz));
      }
      sample.sort(function (a, b) { return a - b; });
      var rad = sample.length ? sample[Math.floor(sample.length * 0.92)] : Math.sqrt(r2);
      return { pos: pos, col: col, radius: rad || Math.sqrt(r2) || 1 };
    }

    function render() {
      if (!st.pos) { return; }
      var dpr = Math.min(2, window.devicePixelRatio || 1);
      var w = Math.max(1, Math.round(canvas.clientWidth * dpr));
      var h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w) { canvas.width = w; }
      if (canvas.height !== h) { canvas.height = h; }
      var ctx = canvas.getContext("2d");
      var img = ctx.createImageData(w, h);
      var data = img.data;
      var cyw = Math.cos(st.yaw), syw = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
      var scale = Math.min(w, h) * 0.42 * st.zoom;
      var n = st.pos.length / 3, k;
      for (k = 0; k < n; k++) {
        var x = st.pos[k * 3] / st.radius, y = st.pos[k * 3 + 1] / st.radius, z = st.pos[k * 3 + 2] / st.radius;
        var xr = x * cyw + z * syw;
        var zr = -x * syw + z * cyw;
        var yr = y * cp - zr * sp;
        var zz = y * sp + zr * cp;
        var persp = 2.6 / (2.6 + zz);
        var px = (w / 2 + xr * scale * persp) | 0;
        var py = (h / 2 - yr * scale * persp) | 0;
        if (px < 0 || py < 0 || px >= w - 1 || py >= h - 1) { continue; }
        var o = (py * w + px) * 4, r = st.col[k * 3], g = st.col[k * 3 + 1], bl = st.col[k * 3 + 2];
        data[o] = r; data[o + 1] = g; data[o + 2] = bl; data[o + 3] = 255;
        data[o + 4] = r; data[o + 5] = g; data[o + 6] = bl; data[o + 7] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }

    function load(url) {
      if (!url) { return; }
      if (st.url === url && st.ready) { render(); return; }
      st.url = url;
      st.ready = false;
      fetch(url, { cache: "no-store" }).then(function (r) { return r.arrayBuffer(); }).then(function (buf) {
        var p = parse(buf);
        if (!p) { return; }
        st.pos = p.pos; st.col = p.col; st.radius = p.radius;
        st.ready = true;
        render();
      }).catch(function () {});
    }

    canvas.addEventListener("pointerdown", function (e) {
      st.drag = { x: e.clientX, y: e.clientY };
      if (canvas.setPointerCapture) { try { canvas.setPointerCapture(e.pointerId); } catch (err) {} }
    });
    window.addEventListener("pointermove", function (e) {
      if (!st.drag) { return; }
      st.yaw += (e.clientX - st.drag.x) * 0.01;
      st.pitch = Math.max(-1.25, Math.min(1.25, st.pitch + (e.clientY - st.drag.y) * 0.01));
      st.drag = { x: e.clientX, y: e.clientY };
      render();
    });
    window.addEventListener("pointerup", function () { st.drag = null; });
    canvas.addEventListener("wheel", function (e) {
      e.preventDefault();
      st.zoom = Math.max(0.4, Math.min(4, st.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      render();
    }, { passive: false });
    window.addEventListener("resize", function () { if (st.ready && !canvas.hidden) { render(); } });

    return { load: load, render: render };
  }

  var pcView = PcView($("dpCloud"));
  var cur = null;
  var mode = "color";
  var capBase = "";

  function setMode(m) {
    mode = m;
    var seg = $("dpPrevSeg");
    if (seg) {
      [].forEach.call(seg.querySelectorAll("[data-pv]"), function (b) {
        var on = b.getAttribute("data-pv") === m;
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
    }
    if (!cur) { return; }
    var u = cur.urls || {};
    var img = $("dpColor"), cv = $("dpCloud");
    if ($("dpCap")) { $("dpCap").textContent = capBase + (m === "cloud" ? " · 拖动旋转，滚轮缩放" : ""); }
    if (m === "cloud") {
      if (img) { img.hidden = true; }
      if (cv) {
        cv.hidden = false;
        window.requestAnimationFrame(function () { pcView.load(u.ply); });
      }
    } else {
      if (cv) { cv.hidden = true; }
      if (img) {
        img.hidden = false;
        img.src = m === "gray" ? (u.depth16 || u.color || "") : (u.color || "");
      }
    }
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
    cur = meta;
    if ($("dpBody")) { $("dpBody").hidden = false; }
    if ($("dpPrevSeg")) { $("dpPrevSeg").hidden = false; }
    capBase = (meta.model || "Depth Pro 2") + " · " + (meta.width || "?") + "×" + (meta.height || "?");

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
    setMode(mode);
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
    if (e.detail && e.detail.pane === "view") {
      loadRuns();
      if (mode === "cloud") { setMode("cloud"); }
    }
  });
  if ($("dpPrevSeg")) {
    $("dpPrevSeg").addEventListener("click", function (e) {
      var b = e.target.closest ? e.target.closest("[data-pv]") : null;
      if (b) { setMode(b.getAttribute("data-pv")); }
    });
  }
  if ($("dpFile")) { $("dpFile").addEventListener("change", onPick); }
  if ($("dpGo")) { $("dpGo").addEventListener("click", generate); }
})();
