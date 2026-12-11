/* 数据来源面板：单图（TripoSR 前馈）与少图（挑帧 → 造子集 → 训练）共用一份实现。
   工作台「新建」页与 /ff、/pick 两个薄壳页都挂这一份，避免两套 UI 走偏。
   用法：SourceUI.mount(root) —— root 带 data-src="single" 或 "few"；
        opts.datasets 可选（工作台已有数据集列表就不必再请求）；
        opts.onDone(kind, id) 在生成/训练结束时回调，缺省在面板里给链接。 */
(function () {
  "use strict";

  var CSS = {
    state: "/api/state",
    ffRuns: "/api/ff_runs",
    ffStart: "/api/ff_start",
    ffRefine: "/api/ff_refine",
    frames: "/api/dataset_frames?data=",
    pickStart: "/api/pick_start",
    log: "/api/log"
  };

  function frag(html) {
    var t = document.createElement("template");
    t.innerHTML = html.trim();
    return t.content.firstElementChild;
  }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) { n.className = cls; }
    if (text != null) { n.textContent = text; }
    return n;
  }

  /* 历史行与完成提示里的动作统一成按钮：蓝字链接在两个分段里样式对不上表格控件 */
  function actBtn(text) {
    var b = el("button", "btn srcAct", text);
    b.type = "button";
    return b;
  }

  function stamp() {
    var d = new Date();
    function p(n) { return (n < 10 ? "0" : "") + n; }
    return "" + d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + "-" +
      p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
  }

  function getJSON(url) {
    return fetch(url, { cache: "no-store" }).then(function (r) { return r.json(); });
  }

  function postJSON(url, body) {
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (r) { return r.json(); });
  }

  /* ---------------------------------------------------------------- 单图 */

  var SINGLE_HTML = [
    '<div class="src src-single">',
    '  <p class="srcLead">TripoSR 前馈：一张图直接出一个能走进去的高斯场景，不用训练（约 30 秒）。</p>',
    '  <div class="drop" tabindex="0" role="button" aria-label="选择一张图片">',
    '    <b>拖一张图进来，或点这里选</b>',
    '    <small>物体居中、背景干净的照片效果最好（PNG / JPG）</small>',
    '    <div class="srcPrev" hidden></div>',
    '    <input class="srcFile" type="file" accept="image/*" hidden>',
    '  </div>',
    // 前馈的全部可调项都摆出来：分辨率/高斯数是画质与显存的旋钮，阈值与前景占比管轮廓，
    // 微调步数与环绕视角决定「再微调 3DGS」那一轮；分块与种子留给显存吃紧和复现
    '  <div class="srcRow srcOpts">',
    '    <div class="field"><label for="fFfRes">分辨率</label>',
    '      <select id="fFfRes" class="srcSel"><option value="192" selected>192</option><option value="256">256</option></select></div>',
    '    <div class="field"><label for="fFfPoints">高斯数</label>',
    '      <select id="fFfPoints" class="srcSel"><option value="100000">10 万</option><option value="200000" selected>20 万</option><option value="400000">40 万</option></select></div>',
    '    <div class="field"><label for="fFfFg">前景占比</label>',
    '      <input id="fFfFg" class="srcNum" type="number" value="0.85" min="0.3" max="1" step="0.05"></div>',
    '    <div class="field"><label for="fFfThr">阈值</label>',
    '      <input id="fFfThr" class="srcNum" type="number" value="25" min="1" step="1"></div>',
    '    <div class="field"><label for="fFfChunk">分块</label>',
    '      <input id="fFfChunk" class="srcNum" type="number" value="8192" min="512" step="512"></div>',
    '    <div class="field"><label for="fFfSeed">种子</label>',
    '      <input id="fFfSeed" class="srcNum" type="number" value="0" min="0" step="1"></div>',
    '    <div class="field"><label for="fFfViews">环绕视角</label>',
    '      <input id="fFfViews" class="srcNum" type="number" value="24" min="8" max="64" step="4"></div>',
    '    <div class="field"><label for="fFfRefineIters">微调步数</label>',
    '      <input id="fFfRefineIters" class="srcNum" type="number" value="1500" min="200" step="100"></div>',
    '    <label class="check srcChk"><input id="fFfNobg" type="checkbox"><span>不抠背景</span></label>',
    '  </div>',
    '  <div class="srcRow">',
    '    <button class="btn solid srcGo" type="button" disabled>生成 3D</button>',
    '    <span class="srcStatus">还没有选图</span>',
    '  </div>',
    '  <pre class="srcLog" hidden></pre>',
    '  <div class="srcHist">',
    '    <div class="srcHistHead"><b>生成过的</b><span class="srcHint srcHistHint"></span></div>',
    '    <div class="srcRuns"></div>',
    '  </div>',
    '</div>'
  ].join("");

  function mountSingle(root, opts) {
    opts = opts || {};
    var box = frag(SINGLE_HTML);
    root.appendChild(box);
    if (opts.lead === false) { box.querySelector(".srcLead").remove(); }
    var elDrop = box.querySelector(".drop");
    var elFile = box.querySelector(".srcFile");
    var elPrev = box.querySelector(".srcPrev");
    var elDropB = box.querySelector(".drop b");
    var elDropSmall = box.querySelector(".drop small");
    var elGo = box.querySelector(".srcGo");
    var elStatus = box.querySelector(".srcStatus");
    var elLog = box.querySelector(".srcLog");
    var elRuns = box.querySelector(".srcRuns");
    var elRunsHint = box.querySelector(".srcHistHint");
    var fRes = box.querySelector("#fFfRes");
    var fPoints = box.querySelector("#fFfPoints");
    var fFg = box.querySelector("#fFfFg");
    var fThr = box.querySelector("#fFfThr");
    var fChunk = box.querySelector("#fFfChunk");
    var fSeed = box.querySelector("#fFfSeed");
    var fViews = box.querySelector("#fFfViews");
    var fRefineIters = box.querySelector("#fFfRefineIters");
    var fNobg = box.querySelector("#fFfNobg");
    // 单图页把「运行日志」与「生成过的」分到另外两个页签：事件已绑在节点上，挪走不影响
    var logSlot = document.querySelector('[data-single-slot="log"]');
    if (logSlot) { logSlot.appendChild(elLog); }
    var histSlot = document.querySelector('[data-single-slot="hist"]');
    if (histSlot) { histSlot.appendChild(box.querySelector(".srcHist")); }
    // 分段懒挂载出来的 select 不在启动时那次批量增强里，要自己包一层自绘面板
    [fRes, fPoints].forEach(function (s) { if (window.enhanceSelect) { window.enhanceSelect(s); } });
    var picked = null;
    var busy = false;
    var timer = 0;
    var dead = false;

    function status(html) { elStatus.innerHTML = html; }

    // 单图前馈只出一个物体；「再微调」把前馈点云当初始点、拿环绕视角当监督，
    // 让 splatfacto 再优化一遍（产物进「运行」页签，和普通训练一样能漫游）。
    var elRefine = el("button", "btn", "再微调 3DGS");
    elRefine.type = "button";
    elRefine.hidden = true;
    elRefine.style.marginLeft = "10px";
    elStatus.parentNode.insertBefore(elRefine, elStatus.nextSibling);
    elRefine.addEventListener("click", function () {
      var setName = elRefine.dataset.set || "";
      if (!setName || elRefine.disabled) { return; }
      elRefine.disabled = true;
      elRefine.textContent = "正在转数据集…";
      var refineIters = Math.max(200, Number(fRefineIters.value) || 1500);
      var views = Math.max(8, Math.min(64, Number(fViews.value) || 24));
      postJSON(CSS.ffRefine, { set: setName, iters: refineIters, views: views }).then(function (d) {
        if (d.error) {
          elRefine.disabled = false;
          elRefine.textContent = "再微调 3DGS";
          status("微调起不来：" + d.error);
          return;
        }
        elRefine.textContent = "已开始微调";
        status("前馈点云当初始点，微调 splatfacto（" + refineIters + " 步 / " + views + " 视角）；训完在「运行」页签看进度与漫游。");
        if (opts.onDone) { opts.onDone("run", ""); }
      }).catch(function () {
        elRefine.disabled = false;
        elRefine.textContent = "再微调 3DGS";
      });
    });

    function showLog(list) {
      if (!list || !list.length) { elLog.hidden = true; return; }
      elLog.hidden = false;
      elLog.textContent = list.join("\n");
    }

    function take(file) {
      if (!file) { return; }
      var fr = new FileReader();
      fr.onload = function () {
        picked = { name: file.name, data: String(fr.result) };
        elPrev.style.backgroundImage = "url(" + picked.data + ")";
        elPrev.hidden = false;
        elGo.disabled = false;
        // 选过图以后拖拽区只剩缩略图，标题换成文件名，避免还写着「拖一张图进来」
        elDropB.textContent = file.name;
        elDropSmall.textContent = "点这里换一张；生成后可再微调 3DGS";
        status("已选 <b>" + file.name + "</b>，点「生成 3D」");
      };
      fr.readAsDataURL(file);
    }

    elDrop.addEventListener("click", function (e) {
      if (e.target === elFile) { return; }
      elFile.click();
    });
    elDrop.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); elFile.click(); }
    });
    elFile.addEventListener("change", function () { take(elFile.files && elFile.files[0]); });
    ["dragenter", "dragover"].forEach(function (ev) {
      elDrop.addEventListener(ev, function (e) { e.preventDefault(); elDrop.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      elDrop.addEventListener(ev, function (e) { e.preventDefault(); elDrop.classList.remove("over"); });
    });
    elDrop.addEventListener("drop", function (e) {
      take(e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]);
    });

    function renderRuns(runs) {
      elRuns.innerHTML = "";
      if (!runs || !runs.length) {
        elRuns.appendChild(el("p", "srcEmpty", "还没有生成过。"));
        elRunsHint.textContent = "";
        return;
      }
      elRunsHint.textContent = "共 " + runs.length + " 个";
      runs.forEach(function (r) {
        var row = el("div", "srcRun");
        // 老产物没有留输入图，也要放个占位块，否则各行缩进参差
        var img = el("div", "srcThumb");
        if (r.image) { img.style.backgroundImage = "url(" + r.image + "&v=" + encodeURIComponent(r.at) + ")"; }
        row.appendChild(img);
        var meta = el("div", "srcRunMeta");
        meta.appendChild(el("b", null, r.done
          ? "已生成 " + (r.splats || r.count || 0).toLocaleString("en-US") + " 颗高斯"
          : "生成中…"));
        var bits = [r.at];
        if (r.radius) { bits.push("场景半径 " + Number(r.radius).toFixed(2) + " m"); }
        if (r.seconds) { bits.push(r.seconds + " s"); }
        meta.appendChild(document.createTextNode(bits.join(" · ")));
        row.appendChild(meta);
        if (r.done) {
          var acts = el("div", "srcActs");
          var bRoam = actBtn("漫游");
          bRoam.title = "在「漫游」页签打开这个场景";
          // 工作台里就地切到漫游页；薄壳页 /ff 没有 openFFInRoam，退回整页跳转
          bRoam.addEventListener("click", function () {
            if (window.openFFInRoam) { window.openFFInRoam(r.id); return; }
            location.href = "/splat?ff=" + encodeURIComponent(r.id);
          });
          acts.appendChild(bRoam);
          if (r.pc) {
            // 点云是独立薄壳页（WebGL 画布要独占一块地方），新标签打开，工作台这边不丢进度
            var aPc = el("a", "btn srcAct", "点云");
            aPc.href = "/pc?ff=" + encodeURIComponent(r.id);
            aPc.target = "_blank";
            aPc.rel = "noopener";
            aPc.title = "新标签页看这个场景的稀疏点云";
            acts.appendChild(aPc);
          }
          row.appendChild(acts);
        }
        elRuns.appendChild(row);
      });
    }

    function poll() {
      if (dead) { return; }
      getJSON(CSS.ffRuns).then(function (d) {
        renderRuns(d.runs || []);
        var job = d.job || {};
        if (job.state === "running") {
          busy = true;
          elGo.disabled = true;
          status("正在生成 <b>" + (job.set || "") + "</b>…（模型加载 + 前馈 + marching cubes 约 1 分钟）");
          showLog(job.log);
          return;
        }
        showLog(busy || job.state === "error" ? job.log : []);
        if (busy) {
          busy = false;
          elGo.disabled = !picked;
          if (job.state === "done") {
            var doneSet = job.set || "";
            status("生成完成");
            var bCom = actBtn("在漫游里打开");
            bCom.addEventListener("click", function () {
              if (window.openFFInRoam) { window.openFFInRoam(doneSet); return; }
              if (doneSet) { location.href = "/splat?ff=" + encodeURIComponent(doneSet); }
            });
            elStatus.appendChild(document.createTextNode(" "));
            elStatus.appendChild(bCom);
            // 同一个 set 也先塞进漫游页，点页签就直接能走，不用再等加载
            if (window.openFFInRoam && doneSet) { window.openFFInRoam(doneSet); }
            elRefine.dataset.set = job.set || "";
            elRefine.hidden = false;
            elRefine.disabled = false;
            elRefine.textContent = "再微调 3DGS";
            if (opts.onDone) { opts.onDone("ff", job.set || ""); }
          } else if (job.state === "error") {
            status("生成失败，看下面的日志");
          }
        } else if (job.state === "idle") {
          status(picked ? "点「生成 3D」" : "还没有选图");
        }
      }).catch(function () {});
    }

    elGo.addEventListener("click", function () {
      if (!picked || busy) { return; }
      busy = true;
      elGo.disabled = true;
      status("正在启动…");
      postJSON(CSS.ffStart, {
        name: picked.name,
        data: picked.data,
        resolution: Number(fRes.value) || 192,
        points: Number(fPoints.value) || 200000,
        fg_ratio: Number(fFg.value) || 0.85,
        threshold: Number(fThr.value) || 25,
        chunk: Number(fChunk.value) || 8192,
        seed: Number(fSeed.value) || 0,
        no_bg: !!fNobg.checked
      }).then(function (d) {
        if (d.error) {
          busy = false;
          elGo.disabled = false;
          status("起不来：" + d.error);
          return;
        }
        poll();
      }).catch(function (e) {
        busy = false;
        elGo.disabled = false;
        status("请求失败：" + e.message);
      });
    });

    poll();
    timer = setInterval(function () { if (busy) { poll(); } }, 1500);

    return {
      reload: poll,
      stop: function () { dead = true; clearInterval(timer); }
    };
  }

  /* ---------------------------------------------------------------- 少图 */

  var FEW_HTML = [
    '<div class="src src-few">',
    '  <p class="srcLead">从数据集里挑几张图造子集，训一个能走进去的高斯场景。挑得越少，外插视角的薄片越明显。</p>',
    '  <div class="srcRow">',
    '    <label class="srcLabel" for="fFewData">数据集</label>',
    '    <select id="fFewData" class="srcSelect"></select>',
    '    <span class="srcHint srcDsHint">共 0 帧</span>',
    '    <span class="srcSpacer"></span>',
    '    <button class="btn" type="button" data-pick="3">自动挑 3</button>',
    '    <button class="btn" type="button" data-pick="6">自动挑 6</button>',
    '    <button class="btn" type="button" data-pick="12">自动挑 12</button>',
    '    <button class="btn srcClear" type="button">清空</button>',
    '  </div>',
    '  <div class="srcGrid"></div>',
    '  <div class="srcRow srcFoot">',
    '    <div class="field srcIter"><label for="fFewIters">迭代</label>',
    '      <input id="fFewIters" class="srcNum" type="number" value="3000" min="500" step="500"></div>',
    // 预览步长 = 每多少步存一次预览/点云（nerfstudio 的 --steps-per-save），
    // 分辨率 = 训练时图像下采样比例，两者都是起训前就该定下来的参数
    '    <div class="field srcIter"><label for="fFewPrev">预览步长</label>',
    '      <select id="fFewPrev" class="srcSel"><option value="200">200</option><option value="500" selected>500</option><option value="1000">1000</option><option value="2000">2000</option></select></div>',
    '    <div class="field srcIter"><label for="fFewRes">分辨率</label>',
    '      <select id="fFewRes" class="srcSel"><option value="0.5">0.5</option><option value="1" selected>1.0</option></select></div>',
    '    <button class="btn solid srcGo" type="button" disabled>开始训练</button>',
    '    <span class="srcHint srcStatus">先选数据集</span>',
    '  </div>',
    '  <div class="srcBar"><i></i></div>',
    '  <div class="srcKv">已选 <b class="srcNPick">0</b> 张 · 进度 <b class="srcPct">--</b> · PSNR <b class="srcPsnr">--</b> · 子集 <b class="srcSub">--</b></div>',
    '  <pre class="srcLog" hidden></pre>',
    '  <div class="srcDone" hidden></div>',
    '</div>'
  ].join("");

  function mountFew(root, opts) {
    opts = opts || {};
    var box = frag(FEW_HTML);
    root.appendChild(box);
    if (opts.lead === false) { box.querySelector(".srcLead").remove(); }
    var elDs = box.querySelector(".srcSelect");
    /* 这个 select 是本分段懒挂载后才有的，app.js 启动时那次批量增强扫不到它 */
    if (window.enhanceSelect) { window.enhanceSelect(elDs); }
    var elGrid = box.querySelector(".srcGrid");
    var elDsHint = box.querySelector(".srcDsHint");
    var elNPick = box.querySelector(".srcNPick");
    var elPct = box.querySelector(".srcPct");
    var elPsnr = box.querySelector(".srcPsnr");
    var elSub = box.querySelector(".srcSub");
    var elBar = box.querySelector(".srcBar i");
    var elStatus = box.querySelector(".srcStatus");
    var elLog = box.querySelector(".srcLog");
    var elDone = box.querySelector(".srcDone");
    var elIters = box.querySelector("#fFewIters");
    var elPrevEvery = box.querySelector("#fFewPrev");
    var elRes = box.querySelector("#fFewRes");
    [elPrevEvery, elRes].forEach(function (s) { if (window.enhanceSelect) { window.enhanceSelect(s); } });
    var btnGo = box.querySelector(".srcGo");
    var btnClear = box.querySelector(".srcClear");

    var frames = [];
    var picked = [];
    var running = false;
    var runName = "";
    var since = "";

    function status(t) { elStatus.textContent = t; }

    function paint() {
      elNPick.textContent = String(picked.length);
      var nodes = elGrid.querySelectorAll(".srcThumb");
      for (var i = 0; i < nodes.length; i++) {
        var idx = Number(nodes[i].dataset.i);
        var at = picked.indexOf(idx);
        nodes[i].classList.toggle("on", at >= 0);
        nodes[i].querySelector(".no").textContent = at >= 0 ? String(at + 1) : String(idx);
      }
      btnGo.disabled = running || picked.length < 2;
      if (!running) {
        status(picked.length < 2
          ? "点缩略图选中/取消；至少 2 张才训练（3 张以下没有留出视角）"
          : "已选 " + picked.length + " 张，序号是点击顺序");
      }
    }

    function renderGrid() {
      elGrid.innerHTML = "";
      elGrid.scrollTop = 0;   /* 换数据集后别停在上一份的滚动位置，否则选中的几张都滚到视野外 */
      frames.forEach(function (f) {
        var d = el("div", "srcThumb");
        d.dataset.i = String(f.i);
        d.tabIndex = 0;
        d.style.backgroundImage = "url('" + f.thumb + "')";
        d.setAttribute("role", "button");
        d.setAttribute("aria-label", "第 " + f.i + " 帧 " + f.name);
        d.appendChild(el("span", "no", String(f.i)));
        d.addEventListener("click", onThumb);
        d.addEventListener("keydown", function (e) {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onThumb.call(this, e); }
        });
        elGrid.appendChild(d);
      });
      paint();
      fitGrid();
    }

    // 缩略图墙按整行铺到视口底：滚到哪一行都不会露出半张图，墙自己不画滚动条
    function fitGrid() {
      var first = elGrid.firstElementChild;
      if (!first) { return; }
      var rowH = first.getBoundingClientRect().height;
      var top = elGrid.getBoundingClientRect().top;
      if (!rowH || top <= 0) { return; }
      var gap = parseFloat(getComputedStyle(elGrid).rowGap) || 0;
      // 墙下面还有提示、页脚、进度条，先减掉它们，墙才不会被挤到视口外
      var tail = 0;
      var seen = false;
      var kids = elGrid.parentElement.children;
      for (var i = 0; i < kids.length; i++) {
        var c = kids[i];
        if (c === elGrid) { seen = true; continue; }
        if (!seen || c.hidden) { continue; }
        var r = c.getBoundingClientRect();
        if (!r.height) { continue; }
        var cs = getComputedStyle(c);
        tail += r.height + (parseFloat(cs.marginTop) || 0) + (parseFloat(cs.marginBottom) || 0);
      }
      var rows = Math.floor((window.innerHeight - top - tail - 12 + gap) / (rowH + gap));
      rows = Math.max(2, Math.min(8, rows));
      elGrid.style.maxHeight = "none";
      elGrid.style.height = Math.round(rows * rowH + (rows - 1) * gap) + "px";
      elGrid.style.flex = "0 0 auto";
    }

    function onThumb() {
      var i = Number(this.dataset.i);
      var at = picked.indexOf(i);
      if (at >= 0) { picked.splice(at, 1); } else { picked.push(i); }
      paint();
    }

    function evenPicks(n) {
      if (!frames.length) { return; }
      picked = [];
      var count = frames.length;
      var k = Math.min(n, count);
      for (var i = 0; i < k; i++) {
        var idx = Math.round(i * count / k);
        if (idx >= count) { idx = count - 1; }
        if (picked.indexOf(idx) < 0) { picked.push(idx); }
      }
      paint();
    }

    function loadFrames(data) {
      elDsHint.textContent = "读取帧列表…";
      elGrid.innerHTML = "";
      picked = [];
      paint();
      return fetch(CSS.frames + encodeURIComponent(data), { cache: "no-store" })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          if (j.error) { elDsHint.textContent = j.error; return; }
          frames = j.frames || [];
          elDsHint.textContent = "共 " + frames.length + " 帧";
          renderGrid();
          evenPicks(6);
          if (!running) { status("已挑 6 张（可改），点「开始训练」"); }
        })
        .catch(function (e) { elDsHint.textContent = "读取失败：" + e.message; });
    }

    function fillDatasets(list) {
      elDs.innerHTML = "";
      (list || []).forEach(function (name) {
        var o = document.createElement("option");
        o.value = name;
        o.textContent = name;
        elDs.appendChild(o);
      });
      var preferred = localStorage.getItem("pick.ds");
      if (preferred && (list || []).indexOf(preferred) >= 0) { elDs.value = preferred; }
      if (!(list || []).length) {
        status("data/ 下还没有数据集");
        return Promise.resolve();
      }
      return loadFrames(elDs.value);
    }

    function showLog(list) {
      if (!list || !list.length) { elLog.hidden = true; return; }
      elLog.hidden = false;
      elLog.textContent = list.join("\n");
    }

    function poll() {
      if (!running) { return; }
      getJSON(CSS.log).then(function (j) {
        if (j.run && j.text) {
          var list = j.text.split("\n").filter(function (s) { return s.trim(); });
          showLog(list.slice(-6));
        }
      }).catch(function () {});
      getJSON(CSS.state).then(function (j) {
        var run = j.run;
        if (!run) { setTimeout(poll, 2000); return; }
        var rd = String(run.run_dir || "").split(/[\\/]/).pop();
        if (!rd) { setTimeout(poll, 2000); return; }
        if (since && rd < since) { setTimeout(poll, 2000); return; }
        if (!runName) { runName = rd; }
        if (rd !== runName) { setTimeout(poll, 2000); return; }
        var pct = Number(run.percent || 0);
        elPct.textContent = pct.toFixed(0) + "%";
        elBar.style.transform = "scaleX(" + (pct / 100).toFixed(3) + ")";
        elPsnr.textContent = run.psnr != null ? Number(run.psnr).toFixed(2) : "--";
        var state = String(run.state || "");
        if (state === "running" || state === "starting") {
          running = true;
          btnGo.disabled = true;
          status("训练中 · " + (run.step || 0) + " / " + (run.total || "?") + " 步");
        } else if (state === "finished" || state === "stopped" || state === "failed") {
          running = false;
          btnGo.disabled = false;
          if (state === "failed") {
            status("训练失败，看下面的日志");
            return;
          }
          status("训练结束（" + state + "）");
          elDone.hidden = false;
          elDone.innerHTML = "";
          var bRun = actBtn("在漫游里打开");
          bRun.title = "从第一个训练相机机位进去";
          bRun.addEventListener("click", function () {
            if (window.openFFInRoam) { window.openFFInRoam(runName); return; }
            location.href = "/splat?run=" + encodeURIComponent(runName);
          });
          elDone.appendChild(bRun);
          elDone.appendChild(el("span", "srcHint",
            "从第一个训练相机机位进去；只有 " + picked.length + " 张图，换方位看会有薄片。"));
          if (opts.onDone) { setTimeout(function () { opts.onDone("run", runName); }, 0); }
          return;
        }
        setTimeout(poll, 2500);
      }).catch(function () { setTimeout(poll, 4000); });
    }

    elDs.addEventListener("change", function () {
      localStorage.setItem("pick.ds", elDs.value);
      loadFrames(elDs.value);
    });
    var quick = box.querySelectorAll("[data-pick]");
    for (var i = 0; i < quick.length; i++) {
      quick[i].addEventListener("click", function () { evenPicks(Number(this.dataset.pick)); });
    }
    btnClear.addEventListener("click", function () { picked = []; paint(); });

    window.addEventListener("resize", fitGrid);
    // 分区淡入时高度还在动，等过渡走完再折一次
    document.addEventListener("pane:show", function () { fitGrid(); setTimeout(fitGrid, 80); });

    btnGo.addEventListener("click", function () {
      if (!picked.length || running) { return; }
      running = true;
      btnGo.disabled = true;
      elDone.hidden = true;
      status("造子集 + 起训练…");
      postJSON(CSS.pickStart, {
        dataset: elDs.value,
        picks: picked.slice(),
        iters: Number(elIters.value || 3000),
        preview_every: Number(elPrevEvery.value || 500),
        res_scale: Number(elRes.value || 1)
      }).then(function (j) {
        if (j.error) {
          running = false;
          btnGo.disabled = false;
          status("起训练失败：" + j.error);
          return;
        }
        elSub.textContent = j.subset || "--";
        status("已起训（" + (j.picks || []).length + " 张图，" + j.iters + " 步）");
        runName = "";
        since = stamp();
        setTimeout(poll, 3000);
      }).catch(function (e) {
        running = false;
        btnGo.disabled = false;
        status("请求失败：" + e.message);
      });
    });

    var ready = opts.datasets
      ? fillDatasets(opts.datasets)
      : getJSON(CSS.state).then(function (j) { return fillDatasets(j.datasets || []); });

    // 打开时如果已经有训练在跑，就直接接着看进度（工作台首页切过来最常见）
    ready.then(function () {
      return getJSON(CSS.state);
    }).then(function (j) {
      var run = j && j.run;
      if (run && (run.state === "running" || run.state === "starting")) {
        running = true;
        since = "";
        runName = String(run.run_dir || "").split(/[\\/]/).pop();
        btnGo.disabled = true;
        status("已有训练在跑，接着看进度");
        poll();
      }
    }).catch(function () {});

    return {
      reload: function () { return loadFrames(elDs.value); },
      stop: function () { running = false; }
    };
  }

  function mount(root, opts) {
    if (!root || root.dataset.mounted === "1") { return null; }
    root.dataset.mounted = "1";
    var kind = root.dataset.src;
    if (kind === "single") { return mountSingle(root, opts); }
    if (kind === "few") { return mountFew(root, opts); }
    return null;
  }

  window.SourceUI = { mount: mount, single: mountSingle, few: mountFew };

  /* 工作台「新建」页与 /ff、/pick 薄壳页都只放一个 <div data-src>，这里负责挂载：
     分区/分段没显示时不挂（少图那 120 张缩略图会一开页就发请求）。 */
  function tryMount(root) {
    if (!root || root.dataset.mounted === "1") { return; }
    var pane = root.closest(".pane");
    /* 单图面板很轻（一个下拉 + 一次 /api/ff_runs），页签没显示也先挂上：
       /ff 是新建/运行/查看三页签，「生成过的」被挪进「查看」，要是等「新建」
       第一次显示才挂载，直接落到 /ff#view 就会看到一张空卡片。少图那 120 张缩略图
       仍然保持懒挂载。 */
    if (root.dataset.src !== "single" && pane && !pane.classList.contains("is-on")) { return; }
    var seg = root.closest(".segbody");
    if (seg && seg.hidden) { return; }
    mount(root, {
      onDone: function (kind, id) {
        // kind=ff 是单图生成结果，kind=run 是起训/微调：都切到漫游，前者直接载入那套高斯
        if (kind === "ff" && id && window.openFFInRoam) { window.openFFInRoam(id); return; }
        if (window.Panes) { window.Panes.show("roam"); }
      }
    });
  }

  function mountVisible() {
    var list = document.querySelectorAll("[data-src]");
    for (var i = 0; i < list.length; i++) { tryMount(list[i]); }
  }

  function segBoot() {
    var btns = document.querySelectorAll("[data-seg]");
    if (!btns.length) { return; }
    var bodies = document.querySelectorAll("[data-segbody]");
    function pick(name) {
      var i, on;
      for (i = 0; i < btns.length; i++) {
        on = btns[i].dataset.seg === name;
        btns[i].classList.toggle("is-on", on);
        btns[i].setAttribute("aria-selected", on ? "true" : "false");
      }
      for (i = 0; i < bodies.length; i++) { bodies[i].hidden = bodies[i].dataset.segbody !== name; }
      try { localStorage.setItem("new.seg", name); } catch (e) {}
      setTimeout(mountVisible, 0);
    }
    for (var i = 0; i < btns.length; i++) {
      btns[i].addEventListener("click", function () { pick(this.dataset.seg); });
    }
    var last = "data";
    try { last = localStorage.getItem("new.seg") || "data"; } catch (e) {}
    pick(last);
  }

  function boot() {
    segBoot();
    mountVisible();
    document.addEventListener("pane:show", function () { setTimeout(mountVisible, 0); });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
