/* 工作台分区：新建 / 运行 / 漫游 / 评测。
   单页滚动改成分区之后，这里只做四件事：切 pane、移动导航胶囊、把当前分区记进 hash 与
   localStorage、给需要「第一次切到才加载」的模块留钩子（少图那 120 张缩略图、漫游画布重算）。 */
(function () {
  "use strict";
  var KEY = "ws.pane";
  var NAMES = ["new", "run", "roam", "eval"];
  var cur = "";
  var once = {};
  var always = {};
  var pill = null;
  var first = true;

  function panes() { return document.querySelectorAll("[data-pane]"); }
  function tabs() { return document.querySelectorAll("[data-ptab]"); }

  function tabOf(name) {
    var ts = tabs();
    for (var i = 0; i < ts.length; i++) { if (ts[i].dataset.ptab === name) { return ts[i]; } }
    return null;
  }

  /* 胶囊只动 translate 和 scale（不动 left/width 的过渡）：宽度按当前页签量一次，
     位移交给 CSS 变量插值；移动方向决定拉伸的固定边，到位后动画自己弹回 1。 */
  function movePill(tab) {
    if (!pill || !tab) { return; }
    var x = tab.offsetLeft;
    var w = tab.offsetWidth;
    var prev = pill._x == null ? x : pill._x;
    pill.style.setProperty("--pill-at", x + "px");
    pill.style.setProperty("--pill-w", w + "px");
    pill._x = x;
    var dir = x >= prev ? "left" : "right";
    pill.style.transformOrigin = dir + " center";
    if (first) { pill.style.transition = "none"; first = false; }
    else {
      pill.classList.remove("is-move");
      void pill.offsetWidth;
      pill.classList.add("is-move");
    }
    window.setTimeout(function () { pill.style.transition = ""; }, 40);
  }

  function paint(name) {
    var list = panes(), ts, i, on;
    for (i = 0; i < list.length; i++) {
      on = list[i].dataset.pane === name;
      list[i].classList.toggle("is-on", on);
      list[i].hidden = !on;
    }
    ts = tabs();
    for (i = 0; i < ts.length; i++) {
      on = ts[i].dataset.ptab === name;
      ts[i].classList.toggle("is-on", on);
      ts[i].setAttribute("aria-selected", on ? "true" : "false");
      if (on) { ts[i].setAttribute("aria-current", "page"); } else { ts[i].removeAttribute("aria-current"); }
    }
    movePill(tabOf(name));
  }

  function fire(bucket, name) {
    var q = (bucket[name] || []).slice();
    if (!q.length) { return; }
    bucket[name] = [];
    q.forEach(function (fn) {
      try { fn(); } catch (e) { if (window.console) { console.error(e); } }
    });
  }

  function show(name, opts) {
    opts = opts || {};
    if (NAMES.indexOf(name) < 0) { name = NAMES[0]; }
    if (name === cur && !opts.force) { return; }
    paint(name);
    cur = name;
    try { localStorage.setItem(KEY, name); } catch (e) {}
    if (opts.hash !== false) {
      var want = "#" + name;
      if (location.hash !== want) {
        if (opts.replace === false) { location.hash = want; }
        else { history.replaceState(null, "", want); }
      }
    }
    fire(once, name);
    fire(always, name);
    document.dispatchEvent(new CustomEvent("pane:show", { detail: { pane: name } }));
  }

  function initial() {
    var h = String(location.hash || "").replace(/^#/, "").split(/[^a-z]/)[0];
    if (NAMES.indexOf(h) >= 0) { return h; }
    try {
      var last = String(localStorage.getItem(KEY) || "");
      if (NAMES.indexOf(last) >= 0) { return last; }
    } catch (e) {}
    return NAMES[0];
  }

  function boot() {
    pill = document.querySelector(".tabpill");
    show(initial(), { force: true, hash: false });
    var ts = tabs();
    for (var i = 0; i < ts.length; i++) {
      ts[i].addEventListener("click", function (e) {
        e.preventDefault();
        show(this.dataset.ptab, { replace: false });
      });
    }
    /* 字体加载完、窗口尺寸变化后页签宽度会变，胶囊要重新贴合当前项 */
    window.addEventListener("resize", function () { movePill(tabOf(cur)); });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(function () { movePill(tabOf(cur)); });
    }
    window.addEventListener("hashchange", function () {
      var h = String(location.hash || "").replace(/^#/, "").split(/[^a-z]/)[0];
      if (NAMES.indexOf(h) >= 0 && h !== cur) { show(h, { hash: false }); }
    });
  }

  window.Panes = {
    show: function (name) { show(name, { replace: false }); },
    current: function () { return cur; },
    once: function (name, fn) { (once[name] = once[name] || []).push(fn); },
    onShow: function (name, fn) { (always[name] = always[name] || []).push(fn); }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();