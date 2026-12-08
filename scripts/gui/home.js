/* 开始页：左边一个循环的打字机，底下一条从 /api/state 来的状态。
   节奏是「慢进快出」：起手略犹豫，越打越顺；停够了再从尾部收回去。
   右侧两张卡不进 JS——它们就是链接，动效由 CSS 与视图转场负责。 */
(function () {
  var REDUCE = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  /* 词表就是这条产品的技术清单：前面是主路径在用的，最后三样是实验室里的
     （TripoSR 单图前馈、度量深度 Depth Pro 2、它背后的单目深度网络与骨干）。 */
  var WORDS = ["3D Gaussian Splatting", "COLMAP SfM", "Poisson Reconstruction", "YuNet", "Umeyama + ICP", "TripoSR", "Gsplat", "Anny", "Mixamo", "Marching Cubes", "Triplane NeRF", "Monocular Metric Depth", "Depth Pro 2", "DINOv2"];

  var elWord = document.getElementById("typeWord");
  var elCaret = document.getElementById("typeCaret");
  var elDs = document.getElementById("dsCount");
  var elGpu = document.getElementById("gpuText");
  var elState = document.getElementById("homeState");

  function rand(a, b) { return a + Math.random() * (b - a); }
  function blinkOff() { if (elCaret) elCaret.classList.add("is-typing"); }
  function blinkOn() { if (elCaret) elCaret.classList.remove("is-typing"); }

  /* 打字：t 从 0 到 1，延迟从 150ms 收到 88ms（二次缓出），再加 ±10ms 的呼吸。
   字放大到两行之后节奏也得跟着放慢，否则一行还没读完就翻页了。 */
  function typeDelay(t) {
    var ease = t * t;
    return (150 - 62 * ease) + rand(-10, 10);
  }

  /* 删除：从头到尾微微加速，收尾不拖沓 */
  function eraseDelay(t) {
    return (54 - 16 * t) + rand(-5, 5);
  }

  function runTyper() {
    if (!elWord) return;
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
        setTimeout(tickErase, rand(2400, 2850) + n * 22);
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
        setTimeout(tickType, 640);
      }
    }

    setTimeout(tickType, 620);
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
      .catch(function () { if (elState) elState.textContent = "未连接"; });
  }

  poll();
  setInterval(poll, 15000);
})();
