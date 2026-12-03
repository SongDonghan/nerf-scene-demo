/* 液态玻璃的交互层：所有 .card 都跟着光标出一团径向光斑、靠近光标的边框提亮；
   倾斜只给小卡（几乎占满一屏的大卡跟着转会让整页晃），角度上限 2°。
   一律事件委托 + rAF，卡片是运行时渲染的（历史列表、评测面板）也不用逐个绑定。 */
(function () {
  "use strict";
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var coarse = window.matchMedia && window.matchMedia("(pointer: coarse)").matches;
  var MAX_TILT = 2;
  var MAX_W = 640;   // 只有长宽都不超过这个数的卡才算「小卡」
  var MAX_H = 480;
  var frame = 0;
  var live = null;
  var pt = null;

  function apply() {
    frame = 0;
    if (!live || !pt) { return; }
    var r = live.getBoundingClientRect();
    if (!r.width || !r.height) { return; }
    var nx = Math.min(1, Math.max(0, (pt.x - r.left) / r.width));
    var ny = Math.min(1, Math.max(0, (pt.y - r.top) / r.height));
    live.style.setProperty("--spot-x", (nx * 100).toFixed(1) + "%");
    live.style.setProperty("--spot-y", (ny * 100).toFixed(1) + "%");
    live.style.setProperty("--spot-a", "1");
    live.classList.add("is-spot");
    if (r.width <= MAX_W && r.height <= MAX_H) {
      live.classList.add("is-lit");
      live.style.setProperty("--tilt-x", ((nx - 0.5) * MAX_TILT * 2).toFixed(2) + "deg");
      live.style.setProperty("--tilt-y", ((0.5 - ny) * MAX_TILT * 2).toFixed(2) + "deg");
    }
  }

  function onMove(e) {
    if (reduce || coarse) { return; }
    var card = e.target.closest ? e.target.closest(".card") : null;
    if (!card) { return; }
    if (card !== live) {
      if (live) { reset(live); }
      live = card;
    }
    pt = { x: e.clientX, y: e.clientY };
    if (!frame) { frame = window.requestAnimationFrame(apply); }
  }

  function reset(card) {
    card.classList.remove("is-spot");
    card.classList.remove("is-lit");
    card.style.setProperty("--spot-a", "0");
    card.style.setProperty("--tilt-x", "0deg");
    card.style.setProperty("--tilt-y", "0deg");
  }

  function onOut(e) {
    var card = e.target.closest ? e.target.closest(".card") : null;
    if (!card) { return; }
    if (e.relatedTarget && card.contains(e.relatedTarget)) { return; }
    if (card === live) { live = null; }
    reset(card);
  }

  document.addEventListener("pointermove", onMove, { passive: true });
  document.addEventListener("pointerout", onOut, { passive: true });
  window.addEventListener("blur", function () { if (live) { reset(live); live = null; } });
})();
