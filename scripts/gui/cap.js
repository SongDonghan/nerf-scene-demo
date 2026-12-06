/* 采集页：文件先落到 data/capture/<会话>/raw/，再按真实存在的目录点亮流程步骤。
   这里不做假进度：步骤状态只有三种 —— 已生成（产物在）、可运行（输入齐了）、待输入（缺输入）。 */
(function () {
  var STEPS = [
    { key: "intake",  name: "收素材",   tech: "本地归档",       what: "把手机拍的图/视频落到 data/capture/<会话>/raw/" },
    { key: "frames",  name: "抽帧筛选", tech: "ffmpeg + 拉普拉斯方差", what: "视频按固定间隔抽帧，糊帧按清晰度剔掉" },
    { key: "detect",  name: "人脸检测", tech: "YuNet",          what: "找出每帧的人脸框与五点，用于后面的对齐尺度" },
    { key: "sfm",     name: "稀疏重建", tech: "COLMAP 增量式 SfM", what: "SIFT 匹配 + 光束法平差，解出每张照片的相机位姿" },
    { key: "dense",   name: "稠密重建", tech: "OpenMVS + Poisson",  what: "多视角深度图融合，泊松表面重建出封闭网格" },
    { key: "clean",   name: "网格清理", tech: "Taubin 平滑 + 连通块过滤", what: "去掉扫描噪点与浮空碎块，只留最大连通块" },
    { key: "paint",   name: "上色",     tech: "多视角投影 + 顶点色", what: "按相机可见性与余弦权重，把照片颜色烘到顶点上" },
    { key: "fit",     name: "对齐绑骨", tech: "Umeyama + ICP / Anny", what: "五官对齐到 Anny 骨架，刚性绑到 head 骨，导出 GLB" }
  ];

  var elPick = document.getElementById("capPick");
  var elDrop = document.getElementById("capDrop");
  var elList = document.getElementById("capList");
  var elName = document.getElementById("capName");
  var elSend = document.getElementById("capSend");
  var elSteps = document.getElementById("capSteps");
  var elStepMeta = document.getElementById("capStepMeta");
  var elSess = document.getElementById("capSess");
  var elCount = document.getElementById("capFileCount");
  var elMeta = document.getElementById("capSessionMeta");

  var picked = [];
  var state = null;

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
    if (elCount) elCount.textContent = String(state ? state.files.length : picked.length);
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

  function postFile(name, file) {
    var url = "/api/cap/upload?name=" + encodeURIComponent(name) + "&file=" + encodeURIComponent(file.name);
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
      return loadState(name);
    }).catch(function (err) {
      elSend.disabled = false;
      elStepMeta.textContent = "上传失败：" + (err && err.message ? err.message : "未知错误");
    });
  });

  function stepStatus(s) {
    if (!state) return "todo";
    if (s.key === "intake") return state.files.length ? "done" : "todo";
    var hit = state.stages && state.stages[s.key];
    if (!hit) return state.files.length ? "todo" : "todo";
    return hit.state || "todo";
  }

  function paintSteps() {
    elSteps.textContent = "";
    STEPS.forEach(function (s, i) {
      var st = stepStatus(s);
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
      var mark = document.createElement("span");
      mark.className = "capStepMark";
      mark.textContent = st === "done" ? "已生成" : (st === "ready" ? "可运行" : "待输入");
      li.appendChild(idx); li.appendChild(body); li.appendChild(mark);
      elSteps.appendChild(li);
    });
    var doneN = STEPS.filter(function (s) { return stepStatus(s) === "done"; }).length;
    elStepMeta.textContent = (state && state.name)
      ? ("会话 " + state.name + " · " + doneN + "/" + STEPS.length + " 步完成")
      : "未开始";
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
      var meta = document.createElement("span");
      meta.className = "capSessMeta";
      meta.textContent = s.images + " 张图 · " + s.videos + " 段视频 · " + fmtSize(s.bytes);
      row.appendChild(nm); row.appendChild(meta);
      row.addEventListener("click", function () { elName.value = s.name; loadState(s.name); show("intake"); });
      elSess.appendChild(row);
    });
  }

  function loadState(name) {
    var q = name ? ("?name=" + encodeURIComponent(name)) : "";
    return fetch("/api/cap/state" + q, { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        state = s && !s.error ? s : null;
        if (state && elName && !elName.value) elName.value = state.name;
        if (state && state.name) {
          elMeta.textContent = "会话 " + state.name + " · " + state.files.length + " 个文件";
        }
        paintSteps();
        paintPicked();
      });
  }

  function loadSessions() {
    return fetch("/api/cap/sessions", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) { paintSessions((d && d.sessions) || []); });
  }

  /* 页签：和人物/场景两页同一套 dock 胶囊 */
  function show(key) {
    var panes = document.querySelectorAll(".pane");
    Array.prototype.forEach.call(panes, function (p) {
      p.classList.toggle("is-on", p.getAttribute("data-pane") === key);
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-ptab]"), function (a) {
      var on = a.getAttribute("data-ptab") === key;
      a.classList.toggle("is-on", on);
      a.setAttribute("aria-selected", on ? "true" : "false");
    });
    if (window.history && history.replaceState) history.replaceState(null, "", "#" + key);
    if (key === "sessions") loadSessions();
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

  var hash = (location.hash || "").replace("#", "");
  show(hash === "sessions" ? "sessions" : "intake");
  paintSteps();
  paintPicked();
  loadState("");
  loadSessions();
  paintGpu();
  setInterval(paintGpu, 15000);
})();
