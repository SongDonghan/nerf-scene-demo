/* 独立的 Brush 点云页：把 renderer 交给 splat-view.js，这里只管取 meta / 写标题 / 绑定复位。 */
(function () {
  "use strict";

  var RUN = new URLSearchParams(location.search).get("run") || "";
  var elTitle = document.getElementById("title");
  var elSub = document.getElementById("sub");
  var elEmpty = document.getElementById("empty");
  var view = window.createSplatViewer("view");

  function fail(msg) {
    elEmpty.hidden = false;
    elEmpty.textContent = msg;
    elSub.textContent = "没有可显示的模型";
  }

  document.getElementById("btnReset").addEventListener("click", function () { view.reset(); });

  /* 漫游（自由飞行）/ 轨道（绕着场景转）两个模式；键盘、滚轮由 splat-view.js 处理 */
  var modeBtns = document.querySelectorAll("[data-sm]");
  function syncBtns() {
    for (var i = 0; i < modeBtns.length; i++) {
      var on = modeBtns[i].dataset.sm === view.mode();
      modeBtns[i].classList.toggle("on", on);
      modeBtns[i].setAttribute("aria-pressed", on ? "true" : "false");
    }
  }
  for (var i = 0; i < modeBtns.length; i++) {
    modeBtns[i].addEventListener("click", function () {
      view.setMode(this.dataset.sm);
      syncBtns();
    });
  }

  fetch("/api/splat?run=" + encodeURIComponent(RUN))
    .then(function (r) { return r.json(); })
    .then(function (m) {
      if (m.error) { fail(m.error); return; }
      elTitle.textContent = m.title || "Brush 点云";
      elSub.textContent = (m.count || 0).toLocaleString("en-US") + " 个高斯 · " + (m.source || "");
      view.show(true);
      return view.load("/api/splat.bin?run=" + encodeURIComponent(RUN), m);
    })
    .catch(function (e) { fail("加载失败：" + e.message); });
})();
