/* 实验室开始页：中间那行打字机，词表只写实验室在用的技术。
   节奏与开始页完全相同（慢进快出），改词表就换内容。 */
(function () {
  var REDUCE = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var WORDS = ["TripoSR", "Depth Pro 2", "Monocular Metric Depth", "Vision Transformer", "Marching Cubes", "Triplane NeRF", "GSplat Rasterizer", "DINOv2"];

  var elWord = document.getElementById("typeWord");
  var elCaret = document.getElementById("typeCaret");
  var elDs = document.getElementById("dsCount");
  var elGpu = document.getElementById("gpuText");
  var elState = document.getElementById("homeState");

  function rand(a, b) { return a + Math.random() * (b - a); }
  function blinkOff() { if (elCaret) { elCaret.classList.add("is-typing"); } }
  function blinkOn() { if (elCaret) { elCaret.classList.remove("is-typing"); } }

  function typeDelay(t) { var ease = t * t; return (150 - 62 * ease) + rand(-10, 10); }
  function eraseDelay(t) { return (54 - 16 * t) + rand(-5, 5); }

  function runTyper() {
    if (!elWord) { return; }
    var idx = 1;
    var text = "";
    var word = WORDS[0];
    elWord.textContent = "";

    function tickType() {
      blinkOff();
      text = word.slice(0, text.length + 1);
      elWord.textContent = text;
      var n = word.length;
      if (text.length < n) {
        setTimeout(tickType, typeDelay(text.length / n));
      } else {
        blinkOn();
        setTimeout(tickErase, rand(2200, 2650) + n * 22);
      }
    }

    function tickErase() {
      blinkOff();
      text = text.slice(0, -1);
      elWord.textContent = text;
      if (text.length > 0) {
        setTimeout(tickErase, eraseDelay(1 - text.length / word.length));
      } else {
        blinkOn();
        word = WORDS[idx];
        idx = (idx + 1) % WORDS.length;
        setTimeout(tickType, 620);
      }
    }

    setTimeout(tickType, 600);
  }

  if (REDUCE) {
    if (elWord) { elWord.textContent = WORDS[0]; }
    if (elCaret) { elCaret.hidden = true; }
  } else {
    runTyper();
  }

  function paint(s) {
    if (elDs) { elDs.textContent = String((s.datasets || []).length); }
    var g = s.gpu;
    if (elGpu) {
      elGpu.textContent = g && g.name ? g.name + " · " + (g.mem_used || 0) + " / " + (g.mem_total || 0) + " MiB" : "GPU --";
    }
    if (elState) { elState.textContent = s.job ? "训练中" : "就绪"; }
  }

  function poll() {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(paint)
      .catch(function () { if (elState) { elState.textContent = "未连接"; } });
  }

  poll();
  setInterval(poll, 15000);
})();
