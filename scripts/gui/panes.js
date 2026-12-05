/* 工作台分区切换：场景模块（新建 / 运行 / 漫游 / 评测）与人物模块（动作 / 骨架 / 重定向）
   共用这一份。分区名单不再写死，直接按 `[data-ptab]` 枚举——两个模块各放各的页签，
   切换逻辑、hash 路由、懒加载钩子完全一致。
   存进 localStorage 的键由 body 的 data-pane-key 决定，两个模块各自记住上次停在哪一页。 */
(function () {
  "use strict";
  var KEY = (document.body && document.body.dataset.paneKey) || "ws.pane";
  var NAMES = [];
  var cur = "";
  var once = {};
  var always = {};

  function panes() { return document.querySelectorAll("[data-pane]"); }
  function tabs() { return document.querySelectorAll("[data-ptab]"); }

  function collect() {
    var ts = tabs();
    NAMES = [];
    for (var i = 0; i < ts.length; i++) {
      var n = ts[i].dataset.ptab;
      if (NAMES.indexOf(n) < 0) { NAMES.push(n); }
    }
    if (!NAMES.length) { NAMES = ["main"]; }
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
    /* 胶囊由 dock.js 用 MutationObserver 跟着 is-on 走，这里不再自己量宽度 */
  }

  function fire(bucket, name) {
    var q = (bucket[name] || []).slice();
    if (!q.length) { return; }
    bucket[name] = [];
    q.forEach(function (fn) {
      try { fn(); } catch (e) { if (window.console) { console.error(e); } }
    });
  }

  function hashName() {
    return String(location.hash || "").replace(/^#/, "").split(/[^a-z]/)[0];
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
    var h = hashName();
    if (NAMES.indexOf(h) >= 0) { return h; }
    try {
      var last = String(localStorage.getItem(KEY) || "");
      if (NAMES.indexOf(last) >= 0) { return last; }
    } catch (e) {}
    return NAMES[0];
  }

  function boot() {
    collect();
    show(initial(), { force: true, hash: false });
    var ts = tabs();
    for (var i = 0; i < ts.length; i++) {
      ts[i].addEventListener("click", function (e) {
        e.preventDefault();
        show(this.dataset.ptab, { replace: false });
      });
    }
    window.addEventListener("hashchange", function () {
      var h = hashName();
      if (NAMES.indexOf(h) >= 0 && h !== cur) { show(h, { hash: false }); }
    });
  }

  window.Panes = {
    show: function (name) { show(name, { replace: false }); },
    current: function () { return cur; },
    names: function () { return NAMES.slice(); },
    once: function (name, fn) { (once[name] = once[name] || []).push(fn); },
    onShow: function (name, fn) { (always[name] = always[name] || []).push(fn); }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
