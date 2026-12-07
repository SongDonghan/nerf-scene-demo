/* 采集页：新建 / 运行 / 素材 三页。
   新建负责收素材（图片或视频，人物或场景），运行页按会话类型展示真实的步骤状态，
   素材页列出 data/capture/ 下已归档的会话。状态全部来自服务端扫描到的产物，不画假进度。 */
(function () {
  var KINDS = {
    person: {
      label: "人物",
      hint: "手机绕人物一圈拍 20–30 张，或拍一段环绕视频；支持 JPG/PNG/MP4/MOV",
      steps: [
        { key: "intake", name: "收素材",   tech: "本地归档",           what: "把手机拍的图/视频落到 data/capture/<会话>/raw/" },
        { key: "frames", name: "抽帧筛选", tech: "ffmpeg + 拉普拉斯方差", what: "视频按固定间隔抽帧，糊帧按清晰度剔掉" },
        { key: "detect", name: "人脸检测", tech: "YuNet",              what: "找出每帧的人脸框与五点，用于后面的对齐尺度" },
        { key: "sfm",    name: "稀疏重建", tech: "COLMAP 增量式 SfM",   what: "SIFT 匹配 + 光束法平差，解出每张照片的相机位姿" },
        { key: "dense",  name: "稠密重建", tech: "Poisson 表面重建",     what: "点云泊松重建出封闭网格，球裁掉薄翅与浮空碎块" },
        { key: "clean",  name: "网格清理", tech: "Taubin 平滑 + 删扇形",  what: "删掉糊住后脑的平面扇形，只封小洞，再贴一层 Anny 内衬" },
        { key: "paint",  name: "上色",     tech: "多视角投影 + 顶点色",   what: "按相机可见性与余弦权重，把照片颜色烘到顶点上", skip: "上色在 person-build 的脸部贴图里跟下一步一起跑，没有单独入口" },
        { key: "fit",    name: "对齐绑骨", tech: "Umeyama + ICP / Anny", what: "五官对齐到 Anny 骨架，刚性绑到 head 骨，导出 GLB" }
      ]
    },
    scene: {
      label: "场景",
      hint: "绕着场景走一圈拍 30–80 张，或拍一段环绕视频；支持 JPG/PNG/MP4/MOV",
      steps: [
        { key: "intake",  name: "收素材",   tech: "本地归档",             what: "把手机拍的图/视频落到 data/capture/<会话>/raw/" },
        { key: "frames",  name: "抽帧筛选", tech: "ffmpeg + 拉普拉斯方差", what: "视频按固定间隔抽帧，糊帧按清晰度剔掉" },
        { key: "sfm",     name: "相机位姿", tech: "COLMAP 增量式 SfM",     what: "SIFT 匹配 + 光束法平差，解出每张照片的相机位姿" },
        { key: "dense",   name: "稠密点云", tech: "OpenMVS / 深度图融合",  what: "多视角深度图融合出稠密点云，作为训练初始点" },
        { key: "train",   name: "训练",     tech: "3D Gaussian Splatting", what: "用点云与位姿训练高斯场，迭代中做致密化与剪枝" },
        { key: "preview", name: "预览",     tech: "Gsplat 实时渲染",       what: "把检查点导成网页高斯，页面里直接转着看，检查有没有漏拍" }
      ]
    }
  };

  var elPick = document.getElementById("capPick");
  var elDrop = document.getElementById("capDrop");
  var elHint = document.getElementById("capDropHint");
  var elList = document.getElementById("capList");
  var elName = document.getElementById("capName");
  var elSend = document.getElementById("capSend");
  var elSteps = document.getElementById("capSteps");
  var elStepMeta = document.getElementById("capStepMeta");
  var elSess = document.getElementById("capSess");
  var elCount = document.getElementById("capFileCount");
  var elMeta = document.getElementById("capSessionMeta");
  var elKind = document.getElementById("capKind");
  var elPct = document.getElementById("capPct");
  var elRail = document.getElementById("capRailFill");
  var elExpName = document.getElementById("capExpName");
  var elDoneText = document.getElementById("capDoneText");
  var elLog = document.getElementById("capLog");
  var elLogRun = document.getElementById("capLogRun");
  var elAuto = document.getElementById("capAutoRun");
  var runTimer = null;
  var logTimer = null;

  var picked = [];
  var state = null;
  var kind = "person";

  function fmtSize(n) {
    if (!n) return "0 B";
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(0) + " KB";
    return (n / 1024 / 1024).toFixed(1) + " MB";
  }

  function kindOf(f) {
    var t = (f.type || "").toLowerCase();
    if (t.indexOf("video") === 0) return "video";
    if (t.indexOf("image") === 0) return "image";
    return /\.(mp4|mov|m4v|avi|mkv)$/i.test(f.name) ? "video" : "image";
  }

  function setKind(k) {
    kind = KINDS[k] ? k : "person";
    Array.prototype.forEach.call(elKind.children, function (b) {
      if (!b.dataset.kind) return;
      var on = b.dataset.kind === kind;
      b.classList.toggle("is-on", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    elHint.textContent = KINDS[kind].hint;
    paintSteps();
  }

  function paintPicked() {
    elList.textContent = "";
    if (!picked.length) {
      var empty = document.createElement("p");
      empty.className = "capEmpty";
      empty.textContent = "还没有选文件";
      elList.appendChild(empty);
    }
    picked.forEach(function (f, i) {
      var row = document.createElement("div");
      row.className = "capItem";
      var tag = document.createElement("span");
      tag.className = "chip";
      tag.textContent = kindOf(f) === "video" ? "视频" : "图片";
      var nm = document.createElement("span");
      nm.className = "capItemName";
      nm.textContent = f.name;
      var sz = document.createElement("span");
      sz.className = "capItemSize num";
      sz.textContent = fmtSize(f.size);
      var del = document.createElement("button");
      del.type = "button";
      del.className = "btn quiet capDel";
      del.textContent = "移除";
      del.addEventListener("click", function () { picked.splice(i, 1); paintPicked(); });
      row.appendChild(tag); row.appendChild(nm); row.appendChild(sz); row.appendChild(del);
      elList.appendChild(row);
    });
    var images = picked.filter(function (f) { return kindOf(f) === "image"; }).length;
    var videos = picked.length - images;
    if (picked.length) {
      elMeta.textContent = "待上传 " + images + " 张图 / " + videos + " 段视频";
    } else if (state && state.name) {
      elMeta.textContent = "会话 " + state.name + " · " + state.files.length + " 个文件";
    } else {
      elMeta.textContent = "未指定会话";
    }
    if (!state) elCount.textContent = String(picked.length);
  }

  function addFiles(list) {
    Array.prototype.forEach.call(list, function (f) { picked.push(f); });
    paintPicked();
  }

  elPick.addEventListener("change", function () { addFiles(elPick.files); elPick.value = ""; });
  ["dragenter", "dragover"].forEach(function (ev) {
    elDrop.addEventListener(ev, function (e) { e.preventDefault(); elDrop.classList.add("is-over"); });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    elDrop.addEventListener(ev, function (e) { e.preventDefault(); elDrop.classList.remove("is-over"); });
  });
  elDrop.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files) addFiles(e.dataTransfer.files);
  });

  Array.prototype.forEach.call(elKind.children, function (b) {
    if (!b.dataset.kind) return;
    b.addEventListener("click", function () { setKind(b.dataset.kind); });
  });

  function postFile(name, file) {
    var url = "/api/cap/upload?name=" + encodeURIComponent(name) +
      "&kind=" + encodeURIComponent(kind) + "&file=" + encodeURIComponent(file.name);
    return fetch(url, { method: "POST", body: file }).then(function (r) { return r.json(); });
  }

  elSend.addEventListener("click", function () {
    var name = (elName.value || "").trim();
    if (!picked.length) { elStepMeta.textContent = "先选文件"; return; }
    if (!/^[\w.\-]{1,40}$/.test(name)) { elStepMeta.textContent = "会话名只能字母数字与 ._-"; return; }
    elSend.disabled = true;
    elStepMeta.textContent = "上传中 0/" + picked.length;
    var done = 0;
    var chain = Promise.resolve();
    picked.forEach(function (f) {
      chain = chain.then(function () {
        return postFile(name, f).then(function (res) {
          done += 1;
          elStepMeta.textContent = "上传中 " + done + "/" + picked.length;
          if (res && res.error) throw new Error(res.error);
        });
      });
    });
    chain.then(function () {
      picked = [];
      paintPicked();
      elSend.disabled = false;
      return loadState(name).then(function () { show("run"); });
    }).catch(function (err) {
      elSend.disabled = false;
      elStepMeta.textContent = "上传失败：" + (err && err.message ? err.message : "未知错误");
    });
  });

  function steps() { return (KINDS[(state && state.kind) || kind] || KINDS.person).steps; }

  function stepStatus(s) {
    if (!state) return "todo";
    var hit = state.stages && state.stages[s.key];
    return (hit && hit.state) || "todo";
  }

  function stepPct(s) {
    if (!state || !state.stages) return 0;
    var hit = state.stages[s.key];
    return hit && typeof hit.pct === "number" ? hit.pct : (hit && hit.state === "done" ? 1 : 0);
  }

  function isRunning() { return !!(state && state.run && state.run.step); }

  function runStep(step) {
    if (!state || !state.name) {
      elLog.textContent = "先在上面新建一个会话，或到「素材」里选一个已采集的";
      return;
    }
    if (elAuto) elAuto.disabled = true;
    fetch("/api/cap/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: state.name, step: step })
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (d && d.error) {
        elLog.textContent = d.error;
        if (elAuto) elAuto.disabled = false;
        return;
      }
      loadState(state.name);
      loadLog(state.name);
    }).catch(function (err) {
      elLog.textContent = "起不了这一步：" + (err && err.message ? err.message : "未知错误");
      if (elAuto) elAuto.disabled = false;
    });
  }

  function paintSteps() {
    var list = steps();
    elSteps.textContent = "";
    list.forEach(function (s, i) {
      var st = stepStatus(s);
      var pct = stepPct(s);
      var li = document.createElement("li");
      li.className = "capStep is-" + st;
      var idx = document.createElement("span");
      idx.className = "capStepIdx num";
      idx.textContent = String(i + 1).padStart(2, "0");
      var body = document.createElement("div");
      body.className = "capStepBody";
      var head = document.createElement("div");
      head.className = "capStepHead";
      var nm = document.createElement("span");
      nm.className = "capStepName";
      nm.textContent = s.name;
      var tech = document.createElement("span");
      tech.className = "chip capTech";
      tech.textContent = s.tech;
      head.appendChild(nm); head.appendChild(tech);
      var what = document.createElement("p");
      what.className = "capStepWhat";
      what.textContent = s.what;
      body.appendChild(head); body.appendChild(what);
      var prog = document.createElement("span");
      prog.className = "capStepProg";
      var mark = document.createElement("span");
      mark.className = "capStepMark";
      var thisRun = isRunning() && state.run.step === s.key;
      mark.textContent = thisRun ? "运行中"
        : (st === "done" ? "已生成" : (st === "running" ? "运行中" : (st === "ready" ? "可运行" : "待输入")));
      if (thisRun) li.classList.add("is-busy");
      var pctEl = document.createElement("span");
      pctEl.className = "capStepPct num";
      pctEl.textContent = Math.round(pct * 100) + "%";
      var bar = document.createElement("span");
      bar.className = "capStepBar";
      var fill = document.createElement("i");
      fill.style.width = Math.round(pct * 100) + "%";
      bar.appendChild(fill);
      prog.appendChild(pctEl);
      prog.appendChild(bar);
      var hit = state && state.stages && state.stages[s.key];
      if (hit && hit.detail) prog.title = hit.detail;
      li.appendChild(idx); li.appendChild(body); li.appendChild(mark); li.appendChild(prog);
      // 「可运行」的一步才给按钮；没脚本的步骤（dense/clean/preview）只留说明，不放假按钮
      if (s.skip) {
        // 这一步没有独立脚本：说清谁来干，别摆一个点了没反应的「跑」
        what.title = s.skip;
        if (st !== "done") mark.textContent = "并入下一步";
      } else if (s.key === "preview" && st === "done" && state && state.view) {
        // 场景预览：直接跳到 /splat 查看器转着看这一轮训练的结果
        var look = document.createElement("a");
        look.className = "btn capStepRun";
        look.textContent = "打开";
        look.href = "/splat?run=" + encodeURIComponent(state.view);
        look.target = "_blank";
        look.rel = "noopener";
        li.appendChild(look);
      } else if (st === "ready" && !isRunning()) {
        var go = document.createElement("button");
        go.type = "button";
        go.className = "btn capStepRun";
        go.textContent = "跑";
        go.addEventListener("click", function () { runStep(s.key); });
        li.appendChild(go);
      }
      elSteps.appendChild(li);
    });
    var doneN = list.filter(function (s) { return stepStatus(s) === "done"; }).length;
    var overall = state && typeof state.pct === "number"
      ? state.pct
      : list.reduce(function (a, s) { return a + stepPct(s); }, 0) / Math.max(1, list.length);
    var whole = Math.round(overall * 100);
    elPct.textContent = String(whole);
    elRail.style.transform = "scaleX(" + (overall || 0) + ")";
    elExpName.textContent = (state && state.name)
      ? (KINDS[state.kind || "person"].label + " · " + state.name)
      : "未开始";
    elDoneText.textContent = (state && state.name) ? (doneN + " / " + list.length + " 步") : "--";
    elStepMeta.textContent = (state && state.name)
      ? (doneN + "/" + list.length + " 步完成")
      : "未开始";
    if (elAuto) {
      // 只有「真能跑」的步骤都完成了才算跑完（dense/clean/paint/preview 这些页面不给按钮）
      var runnable = list.filter(function (s) { return !s.skip; });
      var allDone = state && runnable.every(function (s) { return stepStatus(s) === "done"; });
      elAuto.disabled = !state || isRunning() || allDone;
      elAuto.textContent = isRunning() ? "正在跑…" : (allDone ? "全部跑完" : "跑下一步");
    }
  }

  function paintSessions(list) {
    elSess.textContent = "";
    if (!list || !list.length) {
      var p = document.createElement("p");
      p.className = "capEmpty";
      p.textContent = "data/capture/ 还是空的";
      elSess.appendChild(p);
      return;
    }
    list.forEach(function (s) {
      var row = document.createElement("button");
      row.type = "button";
      row.className = "capSessItem";
      var nm = document.createElement("span");
      nm.className = "capSessName";
      nm.textContent = s.name;
      var tag = document.createElement("span");
      tag.className = "chip";
      tag.textContent = KINDS[s.kind] ? KINDS[s.kind].label : "人物";
      var meta = document.createElement("span");
      meta.className = "capSessMeta";
      meta.textContent = s.images + " 张图 · " + s.videos + " 段视频 · " + fmtSize(s.bytes);
      row.appendChild(nm); row.appendChild(tag); row.appendChild(meta);
      row.addEventListener("click", function () {
        elName.value = s.name;
        setKind(s.kind || "person");
        loadState(s.name).then(function () { show("run"); });
      });
      elSess.appendChild(row);
    });
  }

  function loadState(name) {
    var q = name ? ("?name=" + encodeURIComponent(name)) : "";
    return fetch("/api/cap/state" + q, { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        state = s && !s.error && s.name ? s : null;
        if (state) {
          if (elName && !elName.value) elName.value = state.name;
          setKind(state.kind || "person");
          elCount.textContent = String(state.files.length);
        }
        paintSteps();
        paintPicked();
        // 状态回来之后立刻取一次日志：否则先 show("run") 再 loadState 时会短暂显示空面板
        if (state && document.querySelector('.pane[data-pane="cap-run"].is-on')) loadLog(state.name);
      });
  }

  function loadLog(name) {
    if (!name) {
      // 页刚打开、state 还没回来的时候不要急着写「没有日志」，否则会闪一下假的空状态
      elLog.textContent = state ? "没有日志：这个数据集不是从「新建」上传跑起来的" : "";
      elLogRun.textContent = "";
      return;
    }
    return fetch("/api/cap/log?name=" + encodeURIComponent(name), { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var text = (d && d.text) || "";
        var atBottom = elLog.scrollTop + elLog.clientHeight >= elLog.scrollHeight - 24;
        const empty = "没有日志：这个数据集不是从「新建」上传跑起来的";
        if (elLog.textContent !== (text || empty)) {
          elLog.textContent = text || empty;
          if (atBottom) elLog.scrollTop = elLog.scrollHeight;
        }
        elLogRun.textContent = (d && d.source) ? d.source : "";
      })
      .catch(function () {});
  }

  function loadSessions() {
    return fetch("/api/cap/sessions", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) { paintSessions((d && d.sessions) || []); });
  }

  function show(key) {
    // 页签名沿用 #new/#run/#sessions，但 pane 的 data-pane 加 cap- 前缀，
    // 免得撞上人物页 .pane[data-pane="new"] 那套 flex 规则。
    var paneKey = "cap-" + key;
    Array.prototype.forEach.call(document.querySelectorAll(".pane"), function (p) {
      p.classList.toggle("is-on", p.getAttribute("data-pane") === paneKey);
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-ptab]"), function (a) {
      var on = a.getAttribute("data-ptab") === key;
      a.classList.toggle("is-on", on);
      a.setAttribute("aria-selected", on ? "true" : "false");
    });
    if (window.history && history.replaceState) history.replaceState(null, "", "#" + key);
    if (key === "sessions") loadSessions();
    // 运行页定时重取状态与日志：训练/重建跑起来时百分比和终端输出都会自己走
    if (runTimer) { clearInterval(runTimer); runTimer = null; }
    if (logTimer) { clearInterval(logTimer); logTimer = null; }
    if (key === "run") {
      var cur = function () { return elName.value || (state && state.name) || ""; };
      loadLog(cur());
      runTimer = setInterval(function () { loadState(cur()); }, 5000);
      logTimer = setInterval(function () { loadLog(cur()); }, 4000);
    }
    document.dispatchEvent(new CustomEvent("pane:show"));
  }

  Array.prototype.forEach.call(document.querySelectorAll("[data-ptab]"), function (a) {
    a.addEventListener("click", function (e) { e.preventDefault(); show(a.getAttribute("data-ptab")); });
  });

  function paintGpu() {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        var g = s.gpu || {};
        var name = document.getElementById("gpuName");
        var txt = document.getElementById("gpuText");
        var bar = document.getElementById("gpuBar");
        if (name) name.textContent = g.name || "GPU";
        if (txt) txt.textContent = g.name ? (g.mem_used + " / " + g.mem_total + " MiB") : "--";
        if (bar && g.mem_total) bar.style.width = Math.round(100 * g.mem_used / g.mem_total) + "%";
        var st = document.getElementById("stateText");
        if (st) st.textContent = s.job ? "运行中" : "就绪";
      })
      .catch(function () {});
  }

  if (elAuto) elAuto.addEventListener("click", function () { runStep("auto"); });

  var hash = (location.hash || "").replace("#", "");
  show(["new", "run", "sessions"].indexOf(hash) >= 0 ? hash : "new");
  setKind("person");
  paintPicked();
  loadState("");
  paintGpu();
  setInterval(paintGpu, 15000);
})();
