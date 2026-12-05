/* 人物工作台的两个静态页签（骨架 / 重定向）与顶栏状态。
   数据都从 /api/char/info 来：骨架统计读 data/anny/rig-rest.npz，动作列表扫 data/anny/*.glb
   并从 GLB 的动画采样器里读时长——不在页面里写死数字，重跑重定向脚本后这里自动跟着变。
   动作页签（three.js 播放器）归 char.js。 */
(function () {
  "use strict";

  var elMetaClips = document.getElementById("charClipCount");
  var elGpuName = document.getElementById("gpuName");
  var elGpuText = document.getElementById("gpuText");
  var elGpuBar = document.getElementById("gpuBar");
  var elState = document.getElementById("stateText");
  var elRigMeta = document.getElementById("rigMeta");
  var elRigFigs = document.getElementById("rigFigs");
  var elRigBones = document.getElementById("rigBones");
  var elRigCount = document.getElementById("rigBoneCount");
  var elRtMeta = document.getElementById("rtMeta");
  var elRtClips = document.getElementById("rtClips");

  function n(v) { return Number(v || 0).toLocaleString("en-US"); }
  function mb(b) { return (Number(b || 0) / 1048576).toFixed(2) + " MB"; }

  function fig(label, value) {
    var d = document.createElement("div");
    var dt = document.createElement("dt");
    var dd = document.createElement("dd");
    dt.textContent = label;
    dd.className = "num";
    dd.textContent = value;
    d.appendChild(dt);
    d.appendChild(dd);
    return d;
  }

  function paintRig(info) {
    var rig = info.rig;
    if (!rig) {
      elRigMeta.textContent = info.rig_error ? "读取失败" : "没有骨架文件";
      return;
    }
    elRigMeta.textContent = "data/anny/rig-rest.npz · " + mb(rig.bytes);
    elRigFigs.textContent = "";
    elRigFigs.appendChild(fig("骨骼", n(rig.bones)));
    elRigFigs.appendChild(fig("顶点", n(rig.verts)));
    elRigFigs.appendChild(fig("三角面", n(rig.faces)));
    elRigFigs.appendChild(fig("每顶点影响", n(rig.influences)));
    elRigFigs.appendChild(fig("尺寸（m）", (rig.size || []).map(function (x) { return x.toFixed(2); }).join(" × ")));
    elRigCount.textContent = n((info.bones || []).length);
    elRigBones.textContent = "";
    (info.bones || []).forEach(function (name) {
      var li = document.createElement("li");
      li.textContent = name;
      elRigBones.appendChild(li);
    });
  }

  function paintClips(info) {
    var clips = info.clips || [];
    if (elMetaClips) elMetaClips.textContent = String(clips.length);
    if (!clips.length) {
      elRtClips.innerHTML = '<tr><td colspan="5" class="rtEmpty">data/anny 下还没有 GLB</td></tr>';
      if (elRtMeta) elRtMeta.textContent = "0 条";
      return;
    }
    var total = 0;
    elRtClips.textContent = "";
    clips.forEach(function (c) {
      total += c.bytes || 0;
      var tr = document.createElement("tr");
      var td1 = document.createElement("td");
      td1.textContent = c.label || c.key;
      var td2 = document.createElement("td");
      td2.className = "rtFile";
      td2.textContent = c.fbx || "—";
      var td3 = document.createElement("td");
      td3.className = "num";
      td3.textContent = c.duration == null ? "—" : c.duration.toFixed(2) + " s";
      var td4 = document.createElement("td");
      td4.className = "num";
      td4.textContent = c.keys ? n(c.keys) : "—";
      var td5 = document.createElement("td");
      td5.className = "num";
      td5.textContent = mb(c.bytes);
      [td1, td2, td3, td4, td5].forEach(function (td) { tr.appendChild(td); });
      elRtClips.appendChild(tr);
    });
    if (elRtMeta) elRtMeta.textContent = clips.length + " 条 · " + mb(total);
  }

  function load() {
    fetch("/api/char/info", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (info) {
        paintRig(info);
        paintClips(info);
      })
      .catch(function () {
        if (elRtMeta) elRtMeta.textContent = "读取失败";
        if (elRigMeta) elRigMeta.textContent = "读取失败";
      });
  }

  /* ---- 顶栏的 GPU / 状态：和场景工作台同一份 /api/state ---- */
  function paintState(s) {
    var g = s.gpu || {};
    if (elGpuName) elGpuName.textContent = g.name || "GPU";
    if (elGpuText) elGpuText.textContent = (g.mem_used || 0) + " / " + (g.mem_total || 0) + " MiB";
    if (elGpuBar) elGpuBar.style.setProperty("--fill", String(Math.min(1, Math.max(0, (g.util || 0) / 100))));
    if (elState) elState.textContent = s.job ? "训练中" : "就绪";
  }

  function pollState() {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(paintState)
      .catch(function () { if (elState) elState.textContent = "未连接"; });
  }

  load();
  pollState();
  setInterval(pollState, 15000);
})();
