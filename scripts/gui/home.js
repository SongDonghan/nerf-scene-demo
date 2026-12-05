/* 开始页：左边一个循环的打字机，底下一条从 /api/state 来的状态。
   右侧两张卡不进 JS——它们就是链接，走路由 CSS 的按钮动效管。 */
(function () {
  var REDUCE = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var WORDS = ["3D Gaussian Splatting", "TripoSR", "gsplat", "Anny", "Mixamo", "marching cubes"];

  var elWord = document.getElementById("typeWord");
  var elCaret = document.getElementById("typeCaret");
  var elDs = document.getElementById("dsCount");
  var elGpu = document.getElementById("gpuText");
  var elState = document.getElementById("homeState");

  /* ---- 打字机：逐字母出、整词停、从尾部逐字母删，删空换下一个词 ---- */
  function rand(a, b) { return a + Math.random() * (b - a); }
  function blinkOff() { if (elCaret) elCaret.classList.add("is-typing"); }
  function blinkOn() { if (elCaret) elCaret.classList.remove("is-typing"); }

  function runTyper() {
    if (!elWord) return;
    var idx = 0;
    var text = "";

    function tickType() {
      var word = WORDS[idx];
      blinkOff();
      text = word.slice(0, text.length + 1);
      elWord.textContent = text;
      if (text.length < word.length) {
        setTimeout(tickType, rand(42, 74));
      } else {
        blinkOn();
        setTimeout(tickErase, rand(1250, 1850));
      }
    }

    function tickErase() {
      var word = WORDS[idx];
      blinkOff();
      text = text.slice(0, -1);
      elWord.textContent = text;
      if (text.length > 0) {
        setTimeout(tickErase, rand(22, 34));
      } else {
        idx = (idx + 1) % WORDS.length;
        blinkOn();
        setTimeout(tickType, 320);
      }
    }

    elWord.textContent = "";
    setTimeout(tickType, 420);
  }

  if (REDUCE) {
    if (elWord) elWord.textContent = WORDS[0];
    if (elCaret) elCaret.hidden = true;
  } else {
    runTyper();
  }

  /* ---- 底部状态：数据集数量 + GPU + 是否在跑 ---- */
  function paint(s) {
    if (elDs) elDs.textContent = String((s.datasets || []).length);
    var g = s.gpu;
    if (elGpu) {
      elGpu.textContent = g && g.name
        ? g.name + " · " + (g.mem_used || 0) + " / " + (g.mem_total || 0) + " MiB"
        : "GPU --";
    }
    if (elState) elState.textContent = s.job ? "训练中" : "就绪";
  }

  function poll() {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(paint)
      .catch(function () {
        if (elState) elState.textContent = "未连接";
      });
  }

  poll();
  setInterval(poll, 15000);
})();
