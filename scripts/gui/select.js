/* 自有下拉：原生 select 继续持有值与 change 事件，面板自己画（玻璃 + 自有滚动条）。
   原来这段写在 app.js 里，只有 /ws 能吃到；抽出来给 /lab、/ff、/pick 一起用，
   否则同一个工作台里两个下拉长得不一样。 */
(function () {
  "use strict";
  var selOpen = null;   /* 同一时刻只允许一个面板展开，否则两个下拉会叠在一起 */

  function enhanceSelect(sel) {
    if (!sel || sel._sel) return;
    var wrap = document.createElement("div");
    wrap.className = "sel";
    sel.parentNode.insertBefore(wrap, sel);
    wrap.appendChild(sel);
    sel.classList.add("native-sel");
    sel.tabIndex = -1;

    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "selbtn";
    btn.setAttribute("aria-haspopup", "listbox");
    btn.setAttribute("aria-expanded", "false");
    var val = document.createElement("span");
    val.className = "selval";
    var chev = document.createElement("i");
    chev.className = "selchev";
    btn.appendChild(val);
    btn.appendChild(chev);

    var panel = document.createElement("div");
    panel.className = "selpanel";
    panel.hidden = true;
    var ul = document.createElement("ul");
    ul.setAttribute("role", "listbox");
    panel.appendChild(ul);

    wrap.appendChild(btn);
    /* 面板挂到 body 上：.pane 有 transform、.card 有 backdrop-filter，两者都会让
       position:fixed 退回成"相对这个祖先定位"，面板就会飘到别处。放 body 才真的是视口坐标。 */
    document.body.appendChild(panel);

    function options() { return Array.prototype.slice.call(sel.options); }
    function current() { return sel.options[sel.selectedIndex]; }
    function label() {
      var o = current();
      val.textContent = o ? o.text : "";
      btn.title = o ? o.text : "";
    }
    function close() {
      panel.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      if (selOpen === close) { selOpen = null; }
    }
    function choose(o) {
      if (!o || o.disabled) return;
      sel.value = o.value;
      close();
      label();
      sel.dispatchEvent(new Event("change", { bubbles: true }));
      btn.focus();
    }
    function build() {
      ul.innerHTML = "";
      options().forEach(function (o) {
        var li = document.createElement("li");
        li.className = "selopt";
        li.setAttribute("role", "option");
        li.setAttribute("aria-selected", o.selected ? "true" : "false");
        if (o.disabled) li.setAttribute("aria-disabled", "true");
        var t = document.createElement("span");
        var raw = o.text || "";
        var cut = raw.indexOf("（");
        if (cut > 0 && raw.slice(-1) === "）") {
          t.textContent = raw.slice(0, cut);
          var tag = document.createElement("em");
          tag.textContent = raw.slice(cut + 1, -1).replace(/^brush\s*/, "");
          li.appendChild(t);
          li.appendChild(tag);
        } else {
          t.textContent = raw;
          li.appendChild(t);
        }
        li.onclick = function () { choose(o); };
        ul.appendChild(li);
      });
    }
    /* 面板贴在下拉按钮下方，用 fixed：卡片要裁圆角、.src 要裁自己的滚动，祖先一律 overflow:hidden，
       absolute 面板会被拦腰切掉（/ff 的分辨率下拉就只剩半截）。下方放不下就翻到按钮上方。 */
    function place() {
      if (panel.hidden) { return; }
      var r = btn.getBoundingClientRect();
      var vw = window.innerWidth, vh = window.innerHeight, PAD = 8, GAP = 6;
      var w = Math.min(Math.max(r.width, 292), vw - PAD * 2);
      var maxH = Math.min(264, vh - PAD * 2);
      panel.style.width = w + "px";
      panel.style.right = "auto";
      panel.style.left = Math.min(Math.max(r.left, PAD), vw - PAD - w) + "px";
      panel.style.maxHeight = maxH + "px";
      var ph = Math.min(panel.scrollHeight || 0, maxH);
      var below = vh - r.bottom - GAP - PAD;
      var above = r.top - GAP - PAD;
      var up = ph > below && above > below;
      var top = up ? r.top - GAP - ph : r.bottom + GAP;
      panel.style.top = Math.max(PAD, Math.min(top, vh - PAD - ph)) + "px";
    }
    function open() {
      if (selOpen && selOpen !== close) { selOpen(); }
      selOpen = close;
      build();
      panel.hidden = false;
      btn.setAttribute("aria-expanded", "true");
      place();
      var active = ul.querySelector('[aria-selected="true"]');
      if (active && active.scrollIntoView) {
        active.scrollIntoView({ block: "center" });
      }
    }
    function move(dir) {
      var list = options();
      var i = sel.selectedIndex;
      for (var n = 0; n < list.length; n++) {
        i += dir;
        if (i < 0) i = list.length - 1;
        if (i >= list.length) i = 0;
        if (!list[i].disabled) { choose(list[i]); return; }
      }
    }

    btn.onclick = function (e) {
      e.stopPropagation();
      if (panel.hidden) open(); else close();
    };
    btn.onkeydown = function (e) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (panel.hidden) open();
        else move(e.key === "ArrowDown" ? 1 : -1);
      } else if (e.key === "Escape") {
        close();
      }
    };
    panel.onclick = function (e) { e.stopPropagation(); };
    document.addEventListener("click", close);
    /* 面板已脱离布局流，页面滚动（.main 自己滚）时得手动跟 */
    window.addEventListener("scroll", function () { place(); }, true);
    window.addEventListener("resize", function () { place(); });

    /* label[for] 默认会去激活原生 select（弹系统灰列表）；现在改成打开自绘面板 */
    if (sel.id) {
      var lab = document.querySelector('label[for="' + sel.id + '"]');
      if (lab) {
        lab.addEventListener("click", function (e) {
          e.preventDefault();
          e.stopPropagation();
          if (panel.hidden) { open(); } else { btn.focus(); }
        });
      }
    }

    sel.addEventListener("change", function () {
      label();
      if (!panel.hidden) build();
    });
    if (window.MutationObserver) {
      new MutationObserver(function () { label(); if (!panel.hidden) build(); })
        .observe(sel, { childList: true, subtree: true, attributes: true });
    }
    label();
    sel._sel = true;
  }

  window.enhanceSelect = enhanceSelect;
  Array.prototype.forEach.call(document.querySelectorAll("select"), enhanceSelect);
})();
