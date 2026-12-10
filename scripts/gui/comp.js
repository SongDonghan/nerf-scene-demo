// 合成预览页（阶段2 遮挡）：把 comp-view.js 的渲染器接到三页签上。
// 三个页签：新建（选对位结果 + 动作）→ 运行（打包/读数/日志）→ 查看（实时合成画面）。
import { createCompViewer } from "/comp-view.js?v=22";

var $ = function (id) { return document.getElementById(id); };
function txt(el, s) { if (el) { el.textContent = s; } }
function show(el, v) { if (el) { el.hidden = !v; } }

var viewer = null;
var payload = null;
var duration = 0;
var playing = true;
var dragging = false;
var statTimer = 0;

function setState(s) { txt($("stateText"), s); }

function say(msg) {
  var el = $("cvMsg");
  if (!el) { return; }
  el.textContent = msg || "";
  el.hidden = !msg;
}

function logline(s) {
  var pre = $("cvLog");
  if (!pre) { return; }
  pre.hidden = false;
  pre.textContent = (pre.textContent ? pre.textContent + "\n" : "") + s;
  pre.scrollTop = pre.scrollHeight;
}

function loadOptions() {
  return fetch("/api/comp/options", { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (o) {
      var runs = (o.runs || []).filter(function (m) { return m.composite; });
      var selR = $("cvRun");
      selR.textContent = "";
      if (!runs.length) {
        var op = document.createElement("option");
        op.textContent = "还没有对位结果";
        op.value = "";
        selR.appendChild(op);
        say("先去「静态对位」跑一次，再回来合成。");
        return null;
      }
      runs.forEach(function (m) {
        var op = document.createElement("option");
        op.value = m.name;
        op.textContent = (m.label || m.name) + " · " + (m.dataset || "");
        selR.appendChild(op);
      });
      // 默认选 360_room 那次对位：garden 的地平面估计不稳，当展示图会误导
      for (var r = 0; r < selR.options.length; r++) {
        if (/room/i.test(selR.options[r].textContent)) { selR.selectedIndex = r; break; }
      }
      var selA = $("cvAction");
      selA.textContent = "";
      (o.actions || []).forEach(function (a) {
        var op = document.createElement("option");
        op.value = a.path;
        op.textContent = a.name;
        selA.appendChild(op);
      });
      // 默认挑一个带动作的完整人体：排在最前的是头部/未绑动作的 GLB，选中会「人不动」
      var want = 0;
      for (var i = 0; i < selA.options.length; i++) {
        if (/walk/i.test(selA.options[i].value)) { want = i; break; }
      }
      for (var j = 0; j < selA.options.length && !want; j++) {
        if (/(dance|idle)/i.test(selA.options[j].value)) { want = j; break; }
      }
      selA.selectedIndex = want;
      $("cvGo").disabled = false;
      return o;
    })
    .catch(function () { say("接口没起来？"); return null; });
}

function ensureViewer() {
  if (viewer) { return viewer; }
  viewer = createCompViewer($("cvCanvas"));
  window.__compView = viewer;
  return viewer;
}

function fmt(n, d) {
  if (n === null || n === undefined || isNaN(n)) { return "—"; }
  return Number(n).toFixed(d === undefined ? 2 : d);
}

function loadScene() {
  var set = $("cvRun").value;
  var act = $("cvAction").value;
  if (!set) { return; }
  $("cvGo").disabled = true;
  $("cvGo").textContent = "载入中…";
  say("打包点云、载入人物，第一次要几秒。");
  setState("运行中");
  txt($("cvRunState"), "载入中");
  txt($("cvRunSet"), set);
  show($("cvRunEmpty"), false);
  $("cvLog").textContent = "";
  $("cvLog").hidden = false;

  fetch("/api/comp/scene?set=" + encodeURIComponent(set) + "&action=" + encodeURIComponent(act), { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (p) {
      if (p.error) { throw new Error(p.error); }
      payload = p;
      (p.log || []).forEach(logline);
      logline("高斯 " + p.scene.count + " 点 · " + fmt(p.scene.bytes / 1048576, 2) + " MB · " + fmt(p.scene.point_m * 1000, 0) + " mm");
      txt($("cvRunScene"), (p.set || "") + " · frame " + (p.camera.frame_index != null ? p.camera.frame_index : "—"));
      txt($("cvRunPerson"), (p.person.name || "") + " · " + fmt(p.person.height_m, 2) + " m");
      txt($("cvRunCount"), p.scene.count);
      txt($("cvViewMeta"), (p.set || "") + " · " + p.camera.render_size.join("×"));
      return loadRuntime(p);
    })
    .then(function (info) {
      txt($("cvRunState"), "就绪");
      setState("就绪");
      show($("cvEmpty"), false);
      say("");
      if (window.Panes) { window.Panes.show("view"); }
      var sel = $("cvClip");
      sel.textContent = "";
      (info.clips || []).forEach(function (name, i) {
        var op = document.createElement("option");
        op.value = String(i);
        op.textContent = name || ("clip " + i);
        sel.appendChild(op);
      });
      sel.disabled = !(info.clips || []).length;
      duration = info.duration || 0;
      playing = true;
      txt($("cvPlay"), "暂停");
      $("cvPlay").disabled = !(info.clips || []).length;
      $("cvReset").disabled = false;
      $("cvTime").disabled = !(info.clips || []).length;
      if (duration) { $("cvTime").max = "1000"; }
    })
    .catch(function (err) {
      txt($("cvRunState"), "失败");
      setState("就绪");
      say("载入失败：" + (err && err.message ? err.message : err));
      logline("!! " + (err && err.message ? err.message : err));
    })
    .then(function () {
      $("cvGo").disabled = false;
      $("cvGo").textContent = "载入合成";
    });
}

function loadRuntime(p) {
  var v = ensureViewer();
  // composite 里 c2w 是 4×4 嵌套数组，渲染器要摊平的 16 个数
  var c2w = p.camera.c2w;
  if (Array.isArray(c2w) && Array.isArray(c2w[0])) {
    // composite 里 c2w 是行主序 4×4（平移在最后一列），three 要列主序的 16 个数
    var flat = [];
    for (var ci = 0; ci < 4; ci++) {
      for (var ri = 0; ri < 4; ri++) { flat.push(c2w[ri][ci]); }
    }
    c2w = flat;
  }
  window.__compDbg = { set: p.set, c2w: c2w.slice(0, 16) };
  v.setCamera(c2w, {
    width: p.camera.width, height: p.camera.height,
    fl_x: p.camera.fl_x, fl_y: p.camera.fl_y,
    cx: p.camera.cx, cy: p.camera.cy,
    distance: p.camera.distance
  });
  v.setLock($("cvLock").checked);
  v.setOcclusion($("cvOcc").checked);
  if ($("cvPts")) { v.setPoints($("cvPts").checked); }
  if ($("cvDist")) { v.setDepth(parseFloat($("cvDist").value) || 0); }
  if ($("cvLat")) { v.setLateral(parseFloat($("cvLat").value) || 0); }
  v.setBackground(p.photo || null).then(function (ok) { logline(ok ? "底图已加载" : "没有底图，只画点云"); });
  v.start();
  return v.loadSplat(p.scene.url, p.scene.meta).then(function () {
    return v.loadPerson(p.person.url, p.person);
  });
}

function tickStat() {
  var d = window.__compDiag;
  if (d) {
    txt($("cvStat"), d.count + " 高斯 · " + d.w + "×" + d.h + " · " + d.fps + " fps · 动作 " + fmt(d.t, 2) + " s" + (d.err ? " · glErr " + d.err : ""));
    if (!dragging && duration && d.play) {
      $("cvTime").value = String(Math.round((d.t / duration) * 1000));
    }
    if (d.play !== playing) {
      playing = d.play;
      txt($("cvPlay"), playing ? "暂停" : "播放");
    }
  }
  statTimer = window.setTimeout(tickStat, 400);
}

function wire() {
  $("cvGo").addEventListener("click", loadScene);
  $("cvLock").addEventListener("change", function () {
    if (viewer) { viewer.setLock(this.checked); }
  });
  $("cvOcc").addEventListener("change", function () {
    if (viewer) { viewer.setOcclusion(this.checked); }
  });
  if ($("cvPts")) {
    $("cvPts").addEventListener("change", function () {
      if (viewer) { viewer.setPoints(this.checked); }
    });
  }
  $("cvPlay").addEventListener("click", function () {
    if (!viewer) { return; }
    playing = !playing;
    viewer.setPlaying(playing);
    txt($("cvPlay"), playing ? "暂停" : "播放");
  });
  $("cvReset").addEventListener("click", function () {
    if (!viewer) { return; }
    viewer.resetView();
    $("cvLock").checked = true;
    if ($("cvDist")) { $("cvDist").value = "0"; txt($("cvDistV"), "0.0 m"); viewer.setDepth(0); }
    if ($("cvLat")) { $("cvLat").value = "0"; txt($("cvLatV"), "0.0 m"); viewer.setLateral(0); }
  });
  if ($("cvDist")) {
    $("cvDist").addEventListener("input", function () {
      var d = parseFloat(this.value) || 0;
      txt($("cvDistV"), d.toFixed(1) + " m");
      if (viewer) { viewer.setDepth(d); }
    });
  }
  if ($("cvLat")) {
    $("cvLat").addEventListener("input", function () {
      var d = parseFloat(this.value) || 0;
      txt($("cvLatV"), d.toFixed(1) + " m");
      if (viewer) { viewer.setLateral(d); }
    });
  }
  $("cvClip").addEventListener("change", function () {
    if (!viewer) { return; }
    viewer.play(parseInt(this.value, 10) || 0);
    playing = true;
    txt($("cvPlay"), "暂停");
  });
  var t = $("cvTime");
  t.addEventListener("pointerdown", function () { dragging = true; });
  t.addEventListener("pointerup", function () { dragging = false; });
  t.addEventListener("input", function () {
    if (!viewer || !duration) { return; }
    var v = (parseInt(t.value, 10) || 0) / 1000 * duration;
    viewer.setPlaying(false);
    viewer.setTime(v);
    playing = false;
    txt($("cvPlay"), "播放");
  });
  document.addEventListener("pane:show", function (e) {
    if (!e.detail) { return; }
    if (e.detail.pane === "view" && viewer) { viewer.start(); }
  });
}

function paintGpu() {
  fetch("/api/state", { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (s) {
      var g = s.gpu || {};
      if (g.name) { txt($("gpuName"), g.name); }
      if (g.used != null && g.total != null) {
        txt($("gpuText"), g.used + " / " + g.total + " MiB");
        var bar = $("gpuBar");
        if (bar) { bar.style.width = Math.max(2, Math.min(100, (g.used / g.total) * 100)) + "%"; }
      }
    })
    .catch(function () {});
}

wire();
paintGpu();
tickStat();
loadOptions();
