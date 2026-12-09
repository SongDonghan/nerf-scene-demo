// 阶段1「对齐」结果页：读 /api/align 列 results/align-* 的硬对位图与 composite 摘要。
(function () {
  var runsEl = document.getElementById("alRuns");
  var bodyEl = document.getElementById("alBody");
  var emptyEl = document.getElementById("alEmpty");
  var imgEl = document.getElementById("alImg");
  var capEl = document.getElementById("alCap");
  var figsEl = document.getElementById("alFigs");
  var runsBody = document.getElementById("alRunsBody");
  var dlEl = document.getElementById("alDl");
  var metaEl = document.getElementById("alMeta");
  var stateEl = document.getElementById("stateText");
  var runs = [];

  function num(v, digits, unit) {
    if (v === null || v === undefined || v === "") return "—";
    var n = Number(v);
    if (!isFinite(n)) return "—";
    return n.toFixed(digits) + (unit || "");
  }

  function row(label, value) {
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
    imgEl.src = run.image;
    capEl.textContent = run.dataset + " · " + (run.source_image || "") + " · frame #" + run.frame;
    dlEl.href = run.composite;
    metaEl.textContent = run.dataset + " · " + (run.render ? run.render[0] + "×" + run.render[1] : "");
    figsEl.innerHTML = "";
    row("场景", run.dataset + " · " + (run.points ? run.points.toLocaleString() + " 点" : "—"));
    row("机位", "frame #" + run.frame + " · 相机高 " + num(run.camera_height_m, 2, " m"));
    row("人物", (run.person_glb || "—") + " · " + num(run.person_height_m, 2, " m"));
    row("站位距离", num(run.distance_m, 2, " m"));
    row("尺度", num(run.meters_per_unit, 4, " m/单位"));
    row("地平面 RMS", num(run.ground_rms_m, 3, " m"));
    row("朝向", num(run.yaw_deg, 1, "°"));
    bodyEl.hidden = false;
    emptyEl.hidden = true;
  }

  function build(runList) {
    // 越接近常规站立视角的机位越可信，排前面；同分再按名字稳定排序
    runs = runList.slice().sort(function (a, b) {
      var da = Math.abs((Number(a.camera_height_m) || 9) - 1.6);
      var db = Math.abs((Number(b.camera_height_m) || 9) - 1.6);
      return da - db || a.name.localeCompare(b.name);
    });
    if (!runs.length) {
      emptyEl.hidden = false;
      bodyEl.hidden = true;
      return;
    }
    if (runs.length > 1) {
      runsEl.hidden = false;
      runsEl.innerHTML = "";
      runs.forEach(function (r, i) {
        var b = document.createElement("button");
        b.className = "tab" + (i === 0 ? " is-on" : "");
        b.type = "button";
        b.setAttribute("role", "tab");
        b.setAttribute("aria-selected", i === 0 ? "true" : "false");
        b.dataset.name = r.name;
        b.textContent = r.dataset || r.name;
        runsEl.appendChild(b);
      });
    } else {
      runsEl.hidden = true;
    }
    paint(runs[0]);
  }

  runsEl.addEventListener("click", function (e) {
    var b = e.target.closest("[data-name]");
    if (!b) return;
    var hit = runs.filter(function (r) { return r.name === b.dataset.name; })[0];
    if (!hit) return;
    Array.prototype.forEach.call(runsEl.querySelectorAll(".tab"), function (t) {
      var on = t === b;
      t.classList.toggle("is-on", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });
    paint(hit);
  });

  fetch("/api/align", { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (d) { build((d && d.runs) || []); })
    .catch(function () {
      emptyEl.hidden = false;
      emptyEl.textContent = "读不到结果（/api/align 失败）。";
      stateEl.textContent = "读取失败";
    });
})();