/* 独立的高斯云页：/splat?run=<run>
   Brush 和 splatfacto 共用同一个 WebGL2 查看器，区别只在数据从哪来：
     Brush       /api/splat        最新 export_*.ply 转出来的 bin
     splatfacto  /api/splat_steps  训练时每个检查点导出的 splat/step_* 目录（取最新一版）
   所以先问 steps，拿到就用；没有 steps 再退回 Brush 的单文件接口。 */
(function () {
  "use strict";

  var QS = new URLSearchParams(location.search);
  var RUN = QS.get("run") || "";
  var FF = QS.get("ff") || "";  // 单图生成的结果（outputs/_ff/<set>），跟训练的 run 不是一个来源
  /* 返回入口跟着来路走：/ff 的生成历史进来回 /ff，训练 run 进来回工作台 */
  var elBack = document.getElementById("backLink");
  if (elBack && !FF) { elBack.href = "/"; elBack.textContent = "← 工作台"; }
  var elTitle = document.getElementById("title");
  var elSub = document.getElementById("sub");
  var elEmpty = document.getElementById("empty");
  var view = window.createSplatViewer("view");

  function fail(msg) {
    elEmpty.hidden = false;
    elEmpty.textContent = msg;
    elSub.textContent = "没有可显示的模型";
  }

  function ok(title, count, source, url, meta) {
    elEmpty.hidden = true;
    elTitle.textContent = title;
    elSub.textContent = Number(count || 0).toLocaleString("en-US") + " 个高斯" +
      (source ? " · " + source : "");
    view.show(true);
    return view.load(url, meta || {}).catch(function (e) { fail("加载失败：" + e.message); });
  }

  document.getElementById("btnReset").addEventListener("click", function () { view.reset(); });

  /* 漫游（自由飞行）/ 轨道（绕着场景转）两个模式；键盘、滚轮由 splat-view.js 处理 */
  var modeBtns = document.querySelectorAll("[data-sm]");
  function syncBtns() {
    for (var i = 0; i < modeBtns.length; i++) {
      var on = modeBtns[i].dataset.sm === view.mode();
      /* 顶栏是 .dock 停靠栏：选中态只认 .is-on（aria-selected 同步），胶囊由 dock.js 投放 */
      modeBtns[i].classList.toggle("is-on", on);
      modeBtns[i].setAttribute("aria-selected", on ? "true" : "false");
    }
  }
  for (var i = 0; i < modeBtns.length; i++) {
    modeBtns[i].addEventListener("click", function () {
      view.setMode(this.dataset.sm);
      syncBtns();
    });
  }

  function brush() {
    fetch("/api/splat?run=" + encodeURIComponent(RUN))
      .then(function (r) { return r.json(); })
      .then(function (m) {
        if (m.error) { fail(m.error); return; }
        return ok(m.title || "Brush 点云", m.count, m.source,
          "/api/splat.bin?run=" + encodeURIComponent(RUN), m);
      })
      .catch(function (e) { fail("加载失败：" + e.message); });
  }

  if (FF) {
    fetch("/api/ff_steps?set=" + encodeURIComponent(FF))
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var steps = (d && d.steps) || [];
        if (!steps.length) { fail(d.error || "这个单图结果还没有 splat.bin（生成可能失败了）"); return; }
        var p = steps[0];
        return ok(p.title || "单图生成", p.count, "TripoSR 前馈",
          "/api/ff.bin?set=" + encodeURIComponent(FF) + "&v=" + p.bytes, p);
      })
      .catch(function (e) { fail("加载失败：" + e.message); });
    return;
  }

  fetch("/api/splat_steps?run=" + encodeURIComponent(RUN))
    .then(function (r) { return r.json(); })
    .then(function (d) {
      var steps = (d && d.steps) || [];
      if (!steps.length) { brush(); return; }
      var p = steps[steps.length - 1];
      return ok(p.title || "第 " + p.step + " 步", p.count, p.title || "",
        "/preview?run=" + encodeURIComponent(RUN) + "&f=" + encodeURIComponent(p.file) + "&v=" + p.bytes, p);
    })
    .catch(function () { brush(); });
})();
