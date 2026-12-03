/* 单图 → 3D 页：上传图 → /api/ff_start 拉起 scripts/ff-init.py → 轮询 /api/ff_runs。
   生成完给一个「在漫游里打开」的入口，直接进 /splat?ff=<set>（和 Brush/splatfacto 同一个查看器）。 */
(function () {
  "use strict";

  var elFile = document.getElementById("file");
  var elDrop = document.getElementById("drop");
  var elPrev = document.getElementById("preview");
  var elGo = document.getElementById("btnGo");
  var elStatus = document.getElementById("status");
  var elLog = document.getElementById("log");
  var elRuns = document.getElementById("runs");
  var elRunsHint = document.getElementById("runsHint");
  var picked = null;      // { name, data }
  var busy = false;
  var pollTimer = 0;

  function setStatus(html) { elStatus.innerHTML = html; }

  function showLog(lines) {
    if (!lines || !lines.length) { elLog.hidden = true; return; }
    elLog.hidden = false;
    elLog.textContent = lines.join("\n");
  }

  function pick(file) {
    if (!file) return;
    var fr = new FileReader();
    fr.onload = function () {
      picked = { name: file.name, data: String(fr.result) };
      elPrev.style.backgroundImage = "url(" + picked.data + ")";
      elPrev.hidden = false;
      elGo.disabled = false;
      setStatus("已选 <b>" + file.name + "</b>，点「生成 3D」");
    };
    fr.readAsDataURL(file);
  }

  elDrop.addEventListener("click", function (e) {
    if (e.target === elFile) return;
    elFile.click();
  });
  elFile.addEventListener("change", function () { pick(elFile.files && elFile.files[0]); });
  ["dragenter", "dragover"].forEach(function (ev) {
    elDrop.addEventListener(ev, function (e) { e.preventDefault(); elDrop.classList.add("over"); });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    elDrop.addEventListener(ev, function (e) { e.preventDefault(); elDrop.classList.remove("over"); });
  });
  elDrop.addEventListener("drop", function (e) {
    var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    pick(f);
  });

  function renderRuns(runs) {
    elRuns.innerHTML = "";
    if (!runs || !runs.length) {
      var p = document.createElement("p");
      p.className = "empty";
      p.textContent = "还没有生成过。";
      elRuns.appendChild(p);
      elRunsHint.textContent = "";
      return;
    }
    elRunsHint.textContent = "共 " + runs.length + " 个";
    runs.forEach(function (r) {
      var row = document.createElement("div");
      row.className = "run";
      if (r.image) {
        var img = document.createElement("img");
        img.src = r.image + "&v=" + encodeURIComponent(r.at);
        img.alt = "";
        row.appendChild(img);
      }
      var meta = document.createElement("div");
      meta.className = "meta";
      var b = document.createElement("b");
      b.textContent = r.done ? "已生成 " + (r.splats || r.count || 0).toLocaleString("en-US") + " 颗高斯" : "生成中…";
      meta.appendChild(b);
      var parts = [r.at];
      if (r.radius) parts.push("场景半径 " + Number(r.radius).toFixed(2) + " m");
      if (r.seconds) parts.push(r.seconds + " s");
      meta.appendChild(document.createTextNode(parts.join(" · ")));
      row.appendChild(meta);
      if (r.done) {
        var a = document.createElement("a");
        a.href = "/splat?ff=" + encodeURIComponent(r.id);
        a.textContent = "漫游查看 →";
        row.appendChild(a);
      }
      elRuns.appendChild(row);
    });
  }

  function poll() {
    fetch("/api/ff_runs").then(function (r) { return r.json(); }).then(function (d) {
      renderRuns(d.runs || []);
      var job = d.job || {};
      if (job.state === "running") {
        busy = true;
        elGo.disabled = true;
        setStatus("正在生成 <b>" + (job.set || "") + "</b>…（模型加载 + 前馈 + marching cubes 约 1 分钟）");
        showLog(job.log);
        return;
      }
      // 只有本轮刚跑完/出错才把日志留在页面上，正常打开就带一坨旧日志太吵
      showLog(busy || job.state === "error" ? job.log : []);
      if (busy) {
        busy = false;
        elGo.disabled = !picked;
        if (job.state === "done") {
          setStatus("生成完成：<a href=\"/splat?ff=" + encodeURIComponent(job.set || "") + "\">在漫游里打开 →</a>");
        } else if (job.state === "error") {
          setStatus("生成失败，看下面的日志");
        }
      } else if (job.state === "idle") {
        setStatus(picked ? "点「生成 3D」" : "还没有选图");
      }
    }).catch(function () {});
  }

  elGo.addEventListener("click", function () {
    if (!picked || busy) return;
    busy = true;
    elGo.disabled = true;
    setStatus("正在启动…");
    fetch("/api/ff_start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(picked)
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (d.error) {
        busy = false;
        elGo.disabled = false;
        setStatus("起不来：" + d.error);
        return;
      }
      poll();
    }).catch(function (e) {
      busy = false;
      elGo.disabled = false;
      setStatus("请求失败：" + e.message);
    });
  });

  poll();
  pollTimer = setInterval(function () { if (busy) poll(); }, 1500);
  window.addEventListener("beforeunload", function () { clearInterval(pollTimer); });
})();
