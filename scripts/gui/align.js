/* 阶段1「对齐」：新建（选场景/人物/机位）→ 运行（三步流水线日志）→ 查看（硬对位图与读数）。
   后端 /api/align/run 起 scripts/align-run.py，日志落在 results/align-runs/<set>/align.log，
   这里只轮询 /api/align/log 把 stdout 贴到「运行」页，不重算任何几何。 */
(function () {
  "use strict";

  function $(id) { return document.getElementById(id); }
  function txt(el, v) { if (el) { el.textContent = v == null || v === "" ? "—" : String(v); } }

  var runs = [];
  var curScene = "";
  var curPerson = "";
  var cur = null;
  var running = "";
  var timer = 0;

  function num(v, digits, unit) {
    if (v === null || v === undefined || v === "") { return "—"; }
    var n = Number(v);
    if (!isFinite(n)) { return "—"; }
    return n.toFixed(digits) + (unit || "");
  }

  function paintGpu() {
    fetch("/api/state", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (s) {
      var g = s.gpu || {};
      txt($("gpuName"), g.name || "GPU");
      txt($("gpuText"), g.name ? (g.mem_used + " / " + g.mem_total + " MiB") : "--");
      if ($("gpuBar") && g.mem_total) { $("gpuBar").style.setProperty("--fill", Math.min(1, g.mem_used / g.mem_total).toFixed(3)); }
      txt($("stateText"), running ? "运行中" : "就绪");
    }).catch(function () {});
  }

  function say(msg) {
    var el = $("alMsg");
    if (!el) { return; }
    el.textContent = msg || "";
    el.hidden = !msg;
  }

  /* ---------------- 新建：场景 / 人物 下拉 ---------------- */
  function fillSelect(sel, items, label) {
    if (!sel) { return; }
    sel.textContent = "";
    items.forEach(function (it) {
      var o = document.createElement("option");
      o.value = it.path;
      o.textContent = label(it);
      sel.appendChild(o);
    });
  }

  function loadOptions() {
    fetch("/api/align/options", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var scenes = d.scenes || [], persons = d.persons || [];
        fillSelect($("alScene"), scenes, function (it) {
          return it.name + (it.frames ? " · " + it.frames + " 帧" : "");
        });
        fillSelect($("alPerson"), persons, function (it) { return it.name + " · " + it.file; });
        // 默认停在出图质量最稳的那组（房间 + 走路姿势的贴图人物）
        if ($("alScene") && scenes.length) {
          var room = scenes.filter(function (s) { return s.name === "360_room"; })[0];
          if (room) { $("alScene").value = room.path; }
        }
        if ($("alPerson") && persons.length) {
          var walk = persons.filter(function (p) { return p.file === "walk_fit_tex.glb"; })[0];
          if (walk) { $("alPerson").value = walk.path; }
        }
        if ($("alGo")) { $("alGo").disabled = !(scenes.length && persons.length); }
        if (!scenes.length || !persons.length) {
          say("没有可用的场景或人物（场景要有 transforms.json + sparse_pc.ply，人物要有 *_fit_tex.glb）。");
        }
      })
      .catch(function () { say("读不到可选场景（/api/align/options 失败）。"); });
  }

  /* ---------------- 运行：起任务 + 轮询日志 ---------------- */
  function setRunFigs(state, scene, person) {
    txt($("alRunState"), state);
    txt($("alRunScene"), scene);
    txt($("alRunPerson"), person);
  }

  function paintLog(data) {
    var log = $("alLog");
    if (!log) { return; }
    log.hidden = false;
    log.textContent = data.log || "（还没有输出）";
    log.scrollTop = log.scrollHeight;
    if ($("alRunEmpty")) { $("alRunEmpty").hidden = true; }
    setRunFigs(data.running ? "运行中" : (data.done ? "完成" : "失败"), curScene || data.set, curPerson || "—");
    txt($("alRunSet"), data.set || "—");
  }

  function watch(set) {
    running = set;
    window.clearInterval(timer);
    timer = window.setInterval(function () {
      fetch("/api/align/log?set=" + encodeURIComponent(set), { cache: "no-store" })
        .then(function (r) { return r.json(); })
        .then(function (d) {
          if (d.error) { say(d.error); window.clearInterval(timer); running = ""; return; }
          paintLog(d);
          if (!d.running) {
            window.clearInterval(timer);
            running = "";
            loadRuns(function () { if (d.done) { loadRuns(); } });
            paintGpu();
          }
        })
        .catch(function () {});
    }, 1200);
  }

  function start() {
    var go = $("alGo");
    var body = {
      dataset: $("alScene").value,
      person: $("alPerson").value,
      camera_height: $("alCamH").value,
      fill: $("alFill").value,
      frame: $("alFrame").value,
      yaw: $("alYaw").value,
      width: 896
    };
    go.disabled = true;
    go.textContent = "正在跑…";
    say("");
    fetch("/api/align/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (res.error) { say(res.error); return; }
        curScene = $("alScene").selectedOptions[0].textContent;
        curPerson = $("alPerson").selectedOptions[0].textContent;
        setRunFigs("运行中", curScene, curPerson);
        if (window.Panes) { window.Panes.show("run"); }
        watch(res.set);
        paintGpu();
      })
      .catch(function (err) { say("请求失败：" + err); })
      .then(function () {
        go.disabled = false;
        go.textContent = "生成对位";
      });
  }

  /* ---------------- 查看：结果列表 + 读数 ---------------- */
  function row(label, value) {
    var figsEl = $("alFigs");
    var line = document.createElement("div");
    line.className = "alRow";
    var k = document.createElement("b");
    k.textContent = label;
    var v = document.createElement("span");
    v.textContent = value;
    line.appendChild(k);
    line.appendChild(v);
    figsEl.appendChild(line);
  }

  function paint(run) {
    cur = run;
    $("alImg").src = run.image;
    $("alCap").textContent = run.dataset + " · " + (run.source_image || "") + " · frame #" + run.frame;
    $("alDl").href = run.composite;
    $("alDl").setAttribute("download", "composite.json");
    txt($("alViewMeta"), run.dataset + " · " + (run.render ? run.render[0] + "×" + run.render[1] : ""));
    $("alFigs").textContent = "";
    row("场景", run.dataset + " · " + (run.points ? Number(run.points).toLocaleString("en-US") + " 点" : "—"));
    row("机位", "frame #" + run.frame + " · 相机高 " + num(run.camera_height_m, 2, " m"));
    row("人物", (run.person_glb || "—") + " · " + num(run.person_height_m, 2, " m"));
    row("站位距离", num(run.distance_m, 2, " m"));
    row("尺度", num(run.meters_per_unit, 4, " m/单位"));
    row("地平面 RMS", num(run.ground_rms_m, 3, " m"));
    row("朝向", num(run.yaw_deg, 1, "°"));
    $("alBody").hidden = false;
    $("alEmpty").hidden = true;
  }

  function build(list) {
    // 越接近常规站立视角的机位越可信，排前面；同分再按名字稳定排序
    runs = list.slice().sort(function (a, b) {
      var da = Math.abs((Number(a.camera_height_m) || 9) - 1.6);
      var db = Math.abs((Number(b.camera_height_m) || 9) - 1.6);
      return da - db || String(a.name).localeCompare(String(b.name));
    });
    var runsEl = $("alRuns");
    if (!runs.length) {
      $("alEmpty").hidden = false;
      $("alBody").hidden = true;
      runsEl.hidden = true;
      txt($("alViewMeta"), "阶段1 · 对齐");
      return;
    }
    if (runs.length > 1) {
      runsEl.hidden = false;
      runsEl.textContent = "";
      runs.forEach(function (r, i) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "tab" + (i === 0 ? " is-on" : "");
        b.setAttribute("role", "tab");
        b.setAttribute("aria-selected", i === 0 ? "true" : "false");
        b.dataset.name = r.name;
        b.textContent = r.label || r.dataset || r.name;
        runsEl.appendChild(b);
      });
    } else {
      runsEl.hidden = true;
    }
    if (!cur || !runs.some(function (r) { return r.name === cur.name; })) { paint(runs[0]); }
    else { paint(cur); }
  }

  function primeRunLog() {
    if (running) { return; }
    var last = runs.filter(function (r) { return /-\d{8}-\d{6}$/.test(r.name); })[0];
    if (!last) { return; }
    fetch("/api/align/log?set=" + encodeURIComponent(last.name), { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (!d || d.error) { return; }
        curScene = last.dataset || "";
        curPerson = last.person_glb || "";
        paintLog(d);
      })
      .catch(function () {});
  }

  function loadRuns(after) {
    fetch("/api/align/runs", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        build((d && d.runs) || []);
        primeRunLog();
        if (after) { after(); }
      })
      .catch(function () {
        $("alEmpty").hidden = false;
        $("alEmpty").textContent = "读不到结果（/api/align/runs 失败）。";
        txt($("stateText"), "读取失败");
      });
  }

  var runsEl = $("alRuns");
  if (runsEl) {
    runsEl.addEventListener("click", function (e) {
      var b = e.target.closest ? e.target.closest("[data-name]") : null;
      if (!b) { return; }
      var hit = runs.filter(function (r) { return r.name === b.dataset.name; })[0];
      if (!hit) { return; }
      Array.prototype.forEach.call(runsEl.querySelectorAll(".tab"), function (t) {
        var on = t === b;
        t.classList.toggle("is-on", on);
        t.setAttribute("aria-selected", on ? "true" : "false");
      });
      paint(hit);
    });
  }

  if ($("alGo")) { $("alGo").addEventListener("click", start); }
  document.addEventListener("pane:show", function (e) {
    if (e.detail && e.detail.pane === "view") { loadRuns(); }
  });

  paintGpu();
  loadOptions();
  loadRuns();
})();