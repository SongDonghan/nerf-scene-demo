/* 停靠栏（导航 / 数据来源 / 评测分组）：三处标签栏共用同一块玻璃底与同一颗胶囊。
   胶囊跟着选中项走（移动时沿方向拉伸、到位回弹），悬停按指针到各项中心的距离放大当前项与邻居。
   定位由 MutationObserver 驱动，panes.js / app.js 只管切 is-on，不再自己量宽度。 */
(function () {
  "use strict";
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var SPREAD = 62;   // 放大影响半径（px）
  var GROW = 0.08;   // 峰值放大
  var docks = [];

  function kids(dock) {
    return Array.prototype.filter.call(dock.children, function (el) {
      return el.tagName === "A" || (el.classList && el.classList.contains("tab"));
    });
  }

  function current(dock) {
    var list = kids(dock);
    for (var i = 0; i < list.length; i++) {
      if (list[i].classList.contains("is-on") || list[i].getAttribute("aria-selected") === "true") { return list[i]; }
    }
    return null;
  }

  function pillOf(dock) {
    var p = dock.querySelector(".tabpill");
    if (!p) {
      p = document.createElement("span");
      p.className = "tabpill";
      p.setAttribute("aria-hidden", "true");
    }
    if (p.parentNode !== dock) { dock.insertBefore(p, dock.firstChild); }
    return p;
  }

  /* 只写 --pill-at / --pill-w（像素），位移交给 CSS 的 translate 过渡；
     方向决定拉伸的固定边，让胶囊往它前进的那一侧先长出去。 */
  function place(dock, animate) {
    var p = dock._pill || (dock._pill = pillOf(dock));
    var it = current(dock);
    if (!it) { p.style.opacity = "0"; return; }
    var x = it.offsetLeft;
    var w = it.offsetWidth;
    var prev = p._x == null ? x : p._x;
    p.style.opacity = "1";
    p.style.setProperty("--pill-w", w + "px");
    p.style.setProperty("--pill-at", x + "px");
    if (animate && x !== prev && !reduce) {
      p.style.transformOrigin = (x >= prev ? "left" : "right") + " center";
      p.classList.remove("is-move");
      void p.offsetWidth;
      p.classList.add("is-move");
    }
    p._x = x;
  }

  function lit(dock, cx) {
    var list = kids(dock), act = current(dock), best = 1;
    list.forEach(function (el) {
      var r = el.getBoundingClientRect();
      var d = Math.abs(cx - (r.left + r.width / 2));
      var s = 1 + GROW * Math.exp(-(d * d) / (SPREAD * SPREAD));
      el.style.setProperty("--dock-s", s.toFixed(3));
      if (el === act) { best = s; }
    });
    var p = dock._pill || (dock._pill = pillOf(dock));
    p.style.setProperty("--pill-s", best.toFixed(3));
  }

  function dim(dock) {
    kids(dock).forEach(function (el) { el.style.removeProperty("--dock-s"); });
    if (dock._pill) { dock._pill.style.removeProperty("--pill-s"); }
  }

  function boot() {
    docks = Array.prototype.slice.call(document.querySelectorAll(".dock"));
    docks.forEach(function (dock) {
      var p = dock._pill = pillOf(dock);
      p.style.transition = "none";
      place(dock, false);
      void p.offsetWidth;
      p.style.transition = "";
      if (window.MutationObserver) {
        new MutationObserver(function (muts) {
          var onlyPill = muts.every(function (m) { return m.target === p; });
          if (!onlyPill) { place(dock, true); }
        }).observe(dock, { subtree: true, attributes: true, attributeFilter: ["class", "aria-selected"] });
      }
      dock.addEventListener("pointerleave", function () { dim(dock); });
      /* 分区（评测页签）第一次显示时宽度才从 0 变成真实值，MutationObserver 抓不到，
         这里补一个尺寸观察，切换页签 / 字体回流 / 窗口缩放都能重新贴合 */
      if (window.ResizeObserver) {
        new ResizeObserver(function () { place(dock, false); }).observe(dock);
      }
    });
    document.addEventListener("pointermove", function (e) {
      var dock = e.target.closest ? e.target.closest(".dock") : null;
      if (dock) { lit(dock, e.clientX); return; }
      docks.forEach(dim);
    }, { passive: true });
    document.addEventListener("pane:show", function () {
      window.requestAnimationFrame(function () { docks.forEach(function (d) { place(d, false); }); });
    });
    window.addEventListener("resize", function () { docks.forEach(function (d) { dim(d); place(d, false); }); });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(function () { docks.forEach(function (d) { place(d, false); }); });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
