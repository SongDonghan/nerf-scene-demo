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
  var elRigFitFigs = document.getElementById("rigFitFigs");
  var elRigFitSrc = document.getElementById("rigFitSrc");
  var elRtMeta = document.getElementById("rtMeta");
  var elRtClips = document.getElementById("rtClips");
  var elEvalMeta = document.getElementById("evalMeta");
  var elEvalFigs = document.getElementById("evalFigs");
  var elEvalFrames = document.getElementById("evalFrames");
  var elIouBars = document.getElementById("iouBars");
  var elIouRule = document.querySelector(".iouRule");
  var elIouBig = document.getElementById("iouBig");
  var elIouCap = document.getElementById("iouCap");
  var elIouThumbs = document.getElementById("iouThumbs");
  var elIouGridHead = document.getElementById("iouGridHead");
  var elIouGridBody = document.getElementById("iouGridBody");
  var elIouGridFrames = document.getElementById("iouGridFrames");
  var elIouGirthNote = document.getElementById("iouGirthNote");
var elBodyFigs = document.getElementById("bodyFigs");
var elBodyGridBody = document.getElementById("bodyGridBody");
var elBodyNote = document.getElementById("bodyNote");
var elFaceFigs = document.getElementById("faceFigs");
var elFaceNote = document.getElementById("faceNote");
var elFaceFill = document.getElementById("faceFill");
var elFaceMark = document.getElementById("faceMark");
var elSumSil = document.getElementById("sumSil");
var elSumSilNote = document.getElementById("sumSilNote");
var elSumFace = document.getElementById("sumFace");
var elSumFaceNote = document.getElementById("sumFaceNote");
var elSumBody = document.getElementById("sumBody");
var elSumBodyNote = document.getElementById("sumBodyNote");
var sumState = {};

// 评测页顶上三格总览：剪影 / 脸 / 围度各一个数，点一下滚到对应段落。
// 数值由各自的 paint 函数回填，这里不再多读一遍盘。
function paintSum() {
  var s = sumState.sil;
  if (elSumSil) elSumSil.textContent = s && s.v != null ? s.v.toFixed(4) : "--";
  if (elSumSilNote) elSumSilNote.textContent = s ? s.note : "读取中";
  var f = sumState.face;
  if (elSumFace) elSumFace.textContent = f && f.v != null ? f.v.toFixed(4) : "--";
  if (elSumFaceNote) elSumFaceNote.textContent = f ? f.note : "读取中";
  var b = sumState.body;
  if (elSumBody) elSumBody.textContent = b ? b.v : "--";
  if (elSumBodyNote) elSumBodyNote.textContent = b ? b.note : "读取中";
}

var elEvalSum = document.getElementById("evalSum");
if (elEvalSum) {
  elEvalSum.addEventListener("click", function (e) {
    var btn = e.target.closest ? e.target.closest(".evalSumCard") : null;
    if (!btn) return;
    var sec = document.getElementById(btn.getAttribute("data-jump"));
    if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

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

  /* 量测版：fit-person2.json 解出来的体型，配 anny-fit.glb / *_fit.glb 两条资产。
     只在真有文件时画，没跑过拟合就整块留空，不编数字。 */
  function paintFit(info) {
    if (!elRigFitFigs) return;
    var fit = info.fit;
    if (!fit) {
      elRigFitFigs.style.display = "none";
      var src0 = elRigFitSrc;
      if (src0) src0.textContent = "还没有拟合结果";
      return;
    }
    elRigFitFigs.style.display = "";
    if (elRigFitSrc) elRigFitSrc.textContent = fit.file || "fit-person2.json";
    var seg = fit.segments_model_m || {};
    elRigFitFigs.textContent = "";
    elRigFitFigs.appendChild(fig("身高（m）", (fit.height_model_m || 0).toFixed(2)));
    elRigFitFigs.appendChild(fig("肩宽（cm）", ((seg.shoulder_width || 0) * 100).toFixed(1)));
    elRigFitFigs.appendChild(fig("髋宽（cm）", ((seg.hip_width || 0) * 100).toFixed(1)));
    elRigFitFigs.appendChild(fig("拟合残差", ((fit.rel_rms || 0) * 100).toFixed(1) + "%"));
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

  /* ---- 评测页：逐帧轮廓 IoU（柱子）+ 叠图核验 + 围度网格 ----
     IoU 的柱高按 0.40–0.90 映射（低于 0.40 一律贴底），虚线落在 0.85 判据处；
     数值、图片、网格全部来自 /api/char/info 的 eval 段，脚本没跑过就整块留空。 */
  var IOU_LO = 0.55;
  var IOU_HI = 0.86;

  function iouHeight(v) {
    var t = (Number(v) - IOU_LO) / (IOU_HI - IOU_LO);
    return Math.max(0, Math.min(1, t)) * 100;
  }

  function iouBand(v) {
    if (v >= 0.78) return "is-hi";
    if (v >= 0.62) return "is-mid";
    return "is-lo";
  }

  function showOverlay(item, btn) {
    if (!item) return;
    elIouBig.src = "/iou/" + item.file;
    elIouBig.alt = "第 " + item.frame + " 帧轮廓叠图";
    elIouCap.textContent = "第 " + item.frame + " 帧 · IoU " +
      (item.iou == null ? "--" : item.iou.toFixed(4));
    var all = elIouThumbs.querySelectorAll("button");
    for (var i = 0; i < all.length; i++) { all[i].classList.toggle("is-on", all[i] === btn); }
  }

  function paintIou(ev, info) {
    var iou = ev.iou;
    if (!iou || !iou.values || !iou.values.length) {
      if (elEvalMeta) elEvalMeta.textContent = ev.iou_error ? "读取失败" : "还没有 IoU 结果";
      if (elEvalFigs) elEvalFigs.innerHTML = '<div><dt>逐帧 IoU</dt><dd class="num">--</dd></div>';
      return;
    }
    var thr = ev.threshold || 0.85;
    var cut = {};
    (iou.cut || []).forEach(function (n) { cut[n] = true; });
    var cleanMean = iou.mean_clean == null ? iou.mean : iou.mean_clean;
    var cleanN = iou.clean_frames || 0;
    var th = iou.thickness || {};
    var shell = [th.torso, th.arm, th.leg, th.head]
      .filter(function (x) { return x != null; })
      .map(function (x) { return Math.round(x * 1000) + " mm"; })
      .join(" / ");
    var rawClean = iou.raw_clean == null ? (iou.raw_mean || 0) : iou.raw_clean;
    if (elEvalMeta) {
      var bits = ["data/anny/" + iou.file, iou.frames + " 帧"];
      if (cleanN) bits.push("干净 " + cleanN + " 帧");
      if (shell) bits.push("壳 " + shell);
      if (rawClean) bits.push("逐帧精修 +" + (cleanMean - rawClean).toFixed(4));
      elEvalMeta.textContent = bits.join(" · ");
    }
    if (elEvalFrames) elEvalFrames.textContent = String(iou.frames);
    sumState.sil = {
      v: cleanMean,
      note: "判据 " + thr.toFixed(2) + " · 差 " + (thr - cleanMean).toFixed(4) +
        " · 干净 " + cleanN + "/" + iou.frames + " 帧",
    };
    elEvalFigs.textContent = "";
    elEvalFigs.appendChild(fig("均值（干净帧）", cleanMean.toFixed(4)));
    elEvalFigs.appendChild(fig("全帧均值", iou.mean.toFixed(4)));
    elEvalFigs.appendChild(fig("最好", iou.max.toFixed(4)));
    elEvalFigs.appendChild(fig("最差", iou.min.toFixed(4)));
    elEvalFigs.appendChild(fig("判据（M2）", thr.toFixed(2)));
    elEvalFigs.appendChild(fig("缺口", (thr - cleanMean).toFixed(4)));
    if (rawClean) elEvalFigs.appendChild(fig("未精修（只对齐包围盒）", rawClean.toFixed(4)));

    if (elIouRule) {
      elIouRule.style.setProperty("--at", iouHeight(thr).toFixed(2) + "%");
    }
    var vals = iou.values;
    var frag = document.createDocumentFragment();
    for (var i = 0; i < vals.length; i++) {
      var v = vals[i];
      var b = document.createElement("i");
      b.className = "iouBar " + iouBand(v) + (cut[i + 1] ? " is-cut" : "");
      b.style.height = iouHeight(v).toFixed(2) + "%";
      b.title = "第 " + (i + 1) + " 帧 · " + v.toFixed(4) +
        (cut[i + 1] ? "（画框裁到，不计入均值）" : "");
      frag.appendChild(b);
    }
    elIouBars.textContent = "";
    elIouBars.appendChild(frag);

    var ovs = ev.overlay || [];
    elIouThumbs.textContent = "";
    ovs.forEach(function (item, k) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "iouThumb";
      var img = document.createElement("img");
      img.src = "/iou/" + item.file;
      img.alt = "第 " + item.frame + " 帧";
      img.loading = "lazy";
      var idx = document.createElement("em");
      idx.className = "num";
      idx.textContent = String(item.frame);
      var tag = document.createElement("span");
      tag.className = "num";
      tag.textContent = item.iou == null ? "--" : item.iou.toFixed(3);
      btn.appendChild(img);
      btn.appendChild(idx);
      btn.appendChild(tag);
      if (item.cut) {
        btn.classList.add("is-cut");
        btn.title = "第 " + item.frame + " 帧画框裁到，不计入均值";
      }
      btn.addEventListener("click", function () { showOverlay(item, btn); });
      elIouThumbs.appendChild(btn);
      if (k === 0) showOverlay(item, btn);
    });
    if (elIouBig) elIouBig.style.display = ovs.length ? "" : "none";
    if (!ovs.length && elIouCap) elIouCap.textContent = "还没有叠图（person-iou.py --overlay）";
  }

  function paintGirth(ev) {
    var g = ev.girth;
    if (!g || !(g.grid || []).length) {
      if (elIouGridBody) elIouGridBody.innerHTML = '<tr><td class="rtEmpty">还没有围度网格</td></tr>';
      if (elIouGirthNote) elIouGirthNote.textContent = "跑 scripts/anny-girth.py 后这页会自动出现网格。";
      return;
    }
    var muscles = [], weights = [];
    g.grid.forEach(function (c) {
      if (muscles.indexOf(c.muscle) < 0) muscles.push(c.muscle);
      if (weights.indexOf(c.weight) < 0) weights.push(c.weight);
    });
    muscles.sort(function (a, b) { return a - b; });
    weights.sort(function (a, b) { return a - b; });
    var key = {};
    g.grid.forEach(function (c) { key[c.muscle + "|" + c.weight] = c.iou_mean; });

    if (elIouGridFrames) elIouGridFrames.textContent = String(g.frames || g.grid[0].frames || 6);
    elIouGridHead.textContent = "";
    var th0 = document.createElement("th");
    th0.scope = "col";
    th0.textContent = "muscle \\ weight";
    elIouGridHead.appendChild(th0);
    weights.forEach(function (w) {
      var th = document.createElement("th");
      th.scope = "col";
      th.className = "num";
      th.textContent = String(w);
      elIouGridHead.appendChild(th);
    });

    var best = Number((g.chosen || {}).iou_mean || 0);
    elIouGridBody.textContent = "";
    muscles.forEach(function (m) {
      var tr = document.createElement("tr");
      var td0 = document.createElement("td");
      td0.className = "iouGridRow";
      td0.textContent = String(m);
      tr.appendChild(td0);
      weights.forEach(function (w) {
        var v = Number(key[m + "|" + w] || 0);
        var td = document.createElement("td");
        td.className = "num iouCell " + iouBand(v);
        td.textContent = v.toFixed(3);
        if (Math.abs(v - best) < 1e-9) { td.classList.add("is-best"); td.title = "网格最优，但仍不采用"; }
        tr.appendChild(td);
      });
      elIouGridBody.appendChild(tr);
    });

    var ch = g.chosen || {};
    if (elIouGirthNote) {
      elIouGirthNote.textContent = (g.note ? g.note + " " : "") +
        "网格最优 muscle " + ch.muscle + " / weight " + ch.weight + " = " +
        (ch.iou_mean == null ? "--" : Number(ch.iou_mean).toFixed(3)) +
        "，但 IoU 沿 weight 单调升到上界 1.0 才饱和——解的是羽绒服厚度，所以 GUI 仍用 " +
        "fit-person2.json（muscle / weight 0.5）。";
    }
  }

  /* 像不像：照片正脸 vs three.js 渲染出的贴图头，各取一次 SFace 嵌入算余弦。
     同一人判据 0.363。另外两个数用来判断「0.25 到底多差」：
     texture_bound 是贴图自己的天花板（图集里那块脸缩回照片尺寸再比），
     calib 是把照片自己折腾一遍（缩到 120 px / 模糊 / 调 gamma）再自比。 */
  function paintFace(ev) {
    var f = ev.face;
    if (!f) {
      if (elFaceNote) {
        elFaceNote.textContent = ev.face_error
          ? "读取失败：" + ev.face_error
          : "跑 scripts/person-face-score.py 后这页会自动出现。";
      }
      return;
    }
    // 主口径用「脸宽对齐到照片 116 px 再比」的那一个：同一张渲染图，脸宽 85~430 px 时
    // 余弦能从 0.31 摆到 0.38（DEVELOPMENT §31），不锁脸宽就没法跨版本比。
    var cos = Number(f.matched != null ? f.matched : f.cosine) || 0;
    var thr = Number(f.threshold || 0.363);
    var head = ev.head && ev.head.params ? ev.head.params : {};
    if (elFaceFigs) {
      elFaceFigs.textContent = "";
      elFaceFigs.appendChild(fig("余弦（对齐脸宽）", cos.toFixed(4)));
      elFaceFigs.appendChild(fig("改头形前", f.base && f.base.matched != null ? Number(f.base.matched).toFixed(4) : "--"));
      elFaceFigs.appendChild(fig("头形 sx / sz", head.sx != null
        ? Number(head.sx).toFixed(2) + " / " + Number(head.sz).toFixed(2) : "--"));
      elFaceFigs.appendChild(fig("贴图天花板", f.bound == null ? "--" : Number(f.bound).toFixed(3)));
    }
    sumState.face = {
      v: cos,
      note: "判据 " + thr.toFixed(3) + " · " + (f.verdict || "--") + " · 天花板 " +
        (f.bound == null ? "--" : Number(f.bound).toFixed(3)),
    };
    if (elFaceFill) elFaceFill.style.transform = "scaleX(" + Math.max(0, Math.min(1, cos)).toFixed(4) + ")";
    if (elFaceMark) elFaceMark.style.left = (Math.max(0, Math.min(1, thr)) * 100).toFixed(2) + "%";
    if (elFaceNote) {
      var bits = ["照片 " + (f.photo_px || 0) + " px 脸、渲染 " + (f.render_px || 0) +
        " px 脸，两边都缩放到照片那一档再取嵌入，判定「" + (f.verdict || "--") + "」。"];
      if (f.base && f.base.matched != null) {
        bits.push("改头形前是 " + Number(f.base.matched).toFixed(3) + "，把 Anny 的通用头按本人拉长 6%、加宽 3% 后到 " +
          cos.toFixed(3) + "。");
      }
      if (f.bound != null) {
        bits.push("图集里那块脸和照片比是 " + Number(f.bound).toFixed(3) + "，说明贴图本身没丢人，缺的全在头形。");
      }
      bits.push("这一项只能配着看图：把头顶到 1.24 倍能把余弦刷到 0.83，但脸会缩成头上一小块、下巴一圈纹理撕裂" +
        "——所以每次改头形都要核「脸占满头宽、贴图不裂」才算过。");
      elFaceNote.textContent = bits.join("");
    }
  }

  // 围度：body-person2.json 是「把衣服厚度也当参数解」之后的结果。
  // 旧口径那一列是同一具模型在旧参数（壳写死 20/40/20/50、weight 顶到 1.0）下的围长，
  // 两个都画出来，差多少一眼能看出来。
  var GIRTH_ROWS = [
    ["chest", "胸"], ["waist", "腰"], ["hip", "臀"], ["neck", "颈"],
    ["upperarm", "上臂"], ["thigh", "大腿"], ["shin", "小腿"],
  ];

  function cm(v) { return v == null ? "--" : (Number(v) * 100).toFixed(1); }

  // 区间上下界几乎一样时就别写成 "97.2–97.2"，那不是区间、是单点。
  function cmRange(r) {
    if (!r) return null;
    var a = Number(r[0]), b = Number(r[1]);
    if (Math.abs(b - a) < 0.005) return cm(a);
    return cm(a) + "–" + cm(b);
  }

  // 围度这块讲的是一个「解不唯一」的事：剪影只能看见「人 + 衣服」的合影。
  // 放开解（free）会把羽绒服算进身体——胸 97、腰 100 cm 的体型；
  // 一旦把体型按正常体重锚住（locked），厚度自己浮出来 30–60 mm，围度回到 82/76/93。
  // 所以主列是锁体重的解，副列是放开解，两个数就是这组数据能说的全部。
  function paintBody(ev) {
    var b = ev && ev.body;
    if (!b) {
      if (elBodyNote) elBodyNote.textContent = "跑 scripts/person-body.py 后这页自动出现。";
      return;
    }
    var chosen = b.chosen || {};
    var th = chosen.thickness_m || {};
    var alt = b.alt || null;
    var altTh = (alt && alt.thickness_m) || th;
    var locked = alt && alt.girth ? alt : null;
    sumState.body = {
      v: cm(locked ? locked.girth.waist : (b.girth && b.girth.waist)) + " cm",
      note: "腰（剥衣）· 放开解 " + cm(b.girth && b.girth.waist) + " cm",
    };
    if (elBodyFigs) {
      elBodyFigs.innerHTML = "";
      elBodyFigs.appendChild(fig("剪影 IoU 锁体重 / 放开",
        (alt ? Number(alt.iou).toFixed(4) : "--") + " / " +
        (chosen.iou == null ? "--" : Number(chosen.iou).toFixed(4))));
      elBodyFigs.appendChild(fig("体型 muscle / weight（锁定时）",
        (chosen.muscle == null ? "--" : chosen.muscle) + " / " +
        (alt && alt.weight != null ? alt.weight : "--")));
      elBodyFigs.appendChild(fig("衣服厚度 躯干/臂/腿/头（锁定时）",
        [altTh.torso, altTh.arm, altTh.leg, altTh.head].map(function (v) {
          return v == null ? "--" : Math.round(Number(v) * 1000);
        }).join(" / ") + " mm"));
    }
    if (elBodyGridBody) {
      elBodyGridBody.innerHTML = "";
      GIRTH_ROWS.forEach(function (row) {
        var lk = locked ? locked.girth[row[0]] : null;
        var free = b.girth ? b.girth[row[0]] : null;
        var tr = document.createElement("tr");
        tr.appendChild(cell(row[1]));
        tr.appendChild(cell(cm(lk), "num"));
        tr.appendChild(cell(cm(free), "num"));
        var diff = (lk != null && free != null) ? (Number(free) - Number(lk)) * 100 : null;
        tr.appendChild(cell(diff == null ? "--" : (diff >= 0 ? "+" : "") + diff.toFixed(1), "num"));
        elBodyGridBody.appendChild(tr);
      });
    }
    if (elBodyNote) {
      var note = "放开解会把羽绒服算进身体：躯干壳 0 mm、体型顶到最壮，" +
        "胸 " + cm(b.girth && b.girth.chest) + "、腰 " + cm(b.girth && b.girth.waist) + " cm —— 那不是本人。" +
        (locked
          ? "把体型锚在正常体重（phenotype weight " + alt.weight + "，约 64 kg / BMI 20.6）重解，"
            + "厚度自己浮出来 " + [altTh.torso, altTh.arm, altTh.leg, altTh.head].map(function (v) {
              return Math.round(Number(v) * 1000);
            }).join("/") + " mm，围度回到 胸 " + cm(locked.girth.chest) + "、腰 " + cm(locked.girth.waist)
            + "、臀 " + cm(locked.girth.hip) + " cm，IoU " + Number(alt.iou).toFixed(4) + "。"
          : "");
      note += "两列之间就是这套剪影定不了的部分：要定死，量一次体重或腰围就行" +
        "（scripts/person-body.py --weight <0–1> 把体型钉住，厚度和围度立刻有唯一解）。";
      elBodyNote.textContent = note;
    }
  }

  function paintEval(info) {
    var ev = info.eval;
    if (!ev) {
      if (elEvalMeta) elEvalMeta.textContent = "没有评测结果";
      return;
    }
    paintIou(ev, info);
    paintGirth(ev);
    paintFace(ev);
    paintBody(ev);
    paintSum();
  }

  function load() {
    fetch("/api/char/info", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (info) {
        paintRig(info);
        paintFit(info);
        paintClips(info);
        paintEval(info);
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

  /* ---- 新建页：列 data/ns 下的数据集，点「生成」跑 scripts/person-build.py ---- */
  var elNewBody = document.getElementById("newBody");
  var elNewLog = document.getElementById("newLog");
  var elNewWho = document.getElementById("newWho");
  var elNewMeta = document.getElementById("newMeta");
  var newTimer = null;
  var newBusy = "";

  function cell(text, cls) {
    var td = document.createElement("td");
    td.textContent = text;
    if (cls) td.className = cls;
    return td;
  }

  function mark(on) { return on ? "✓" : "—"; }

  function paintNew(d) {
    if (!elNewBody) return;
    var rows = d.datasets || [];
    elNewBody.innerHTML = "";
    if (!rows.length) {
      var empty = document.createElement("tr");
      var td = cell("data/ns 下没有数据集", "rtEmpty");
      td.colSpan = 8;
      empty.appendChild(td);
      elNewBody.appendChild(empty);
      if (elNewMeta) elNewMeta.textContent = "data/ns · 空";
      return;
    }
    if (elNewMeta) elNewMeta.textContent = "data/ns · " + rows.length + " 个数据集";
    rows.forEach(function (r) {
      var tr = document.createElement("tr");
      tr.className = "newRow";
      var tdName = cell(r.name);
      tdName.className = "mono";
      tr.appendChild(tdName);
      tr.appendChild(cell(n(r.images), "num"));
      tr.appendChild(cell(mark(r.transforms), r.transforms ? "is-yes" : "is-no"));
      tr.appendChild(cell(mark(r.masks), r.masks ? "is-yes" : "is-no"));
      tr.appendChild(cell(mark(r.keypoints), r.keypoints ? "is-yes" : "is-no"));
      tr.appendChild(cell(mark(r.joints3d), r.joints3d ? "is-yes" : "is-no"));
      tr.appendChild(cell((r.glbs || []).length ? (r.glbs.length + " 个") : "—",
        (r.glbs || []).length ? "num is-yes" : "num is-no"));

      var tdOp = document.createElement("td");
      var go = document.createElement("button");
      go.className = "btn quiet";
      go.type = "button";
      // 360_* 是场景数据集（只有图和相机，没有人），点「生成」会白跑一遍分割再空手回来，
      // 所以直接置灰，别让人等十分钟才知道。
      var sceneSet = /^360_/.test(r.name) && !r.masks && !r.keypoints && !r.joints3d;
      go.textContent = newBusy === r.name ? "跑着…"
        : sceneSet ? "无人物"
        : ((r.glbs || []).length ? "重跑" : "生成");
      go.disabled = !!newBusy || !r.transforms || sceneSet;
      if (sceneSet) go.title = "场景数据集（360_*），没有人像可建";
      else if (!r.transforms) go.title = "缺 transforms.json，三角化要 COLMAP 相机";
      go.addEventListener("click", function () { startBuild(r.name); });
      tdOp.appendChild(go);
      if ((r.glbs || []).length && r.person) {
        var open = document.createElement("a");
        open.className = "btn solid quiet";
        // 带上 #clips：panes.js 会记住上次停在哪一页，不指定的话可能落在「新建」上。
        open.href = "/char?person=" + encodeURIComponent(r.name) + "#clips";
        open.textContent = "打开";
        open.style.marginLeft = "6px";
        open.style.textDecoration = "none";
        tdOp.appendChild(open);
      }
      if ((r.glbs || []).length && !r.person) {
        // 只有网格（比如只装了个扫描头）：动作播不了，但网格本身能转着看
        var peek = document.createElement("a");
        peek.className = "btn solid quiet";
        peek.href = "/char?head=" + encodeURIComponent(r.name) + "#clips";
        peek.textContent = "看头部";
        peek.style.marginLeft = "6px";
        peek.style.textDecoration = "none";
        peek.title = "这个数据集还没有骨架，只能预览头部网格";
        tdOp.appendChild(peek);
      }
      tr.appendChild(tdOp);
      elNewBody.appendChild(tr);
    });
  }

  function loadNew() {
    fetch("/api/char/datasets", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(paintNew)
      .catch(function () {
        if (elNewBody) elNewBody.innerHTML = '<tr><td colspan="8" class="rtEmpty">读取失败</td></tr>';
      });
  }

  function paintBuild(name, st) {
    if (elNewWho) elNewWho.textContent = name;
    if (elNewLog) {
      elNewLog.textContent = st.log && st.log.trim() ? st.log : "（还没有输出）";
      elNewLog.scrollTop = elNewLog.scrollHeight;
    }
    if (!st.running) {
      newBusy = "";
      if (newTimer) { clearInterval(newTimer); newTimer = null; }
      if (elNewLog && st.exit != null) {
        elNewLog.textContent += "\n\n[退出码 " + st.exit + "]";
      }
      loadNew();
    }
  }

  function pollBuild(name) {
    fetch("/api/char/build?name=" + encodeURIComponent(name), { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (st) { if (st && st.ok !== false) paintBuild(name, st); })
      .catch(function () {});
  }

  function startBuild(name) {
    if (newBusy) return;
    newBusy = name;
    if (elNewLog) elNewLog.textContent = "启动 " + name + " …";
    fetch("/api/char/build", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name }),
    })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (!res.ok) {
          newBusy = "";
          if (elNewLog) elNewLog.textContent = "启动失败：" + (res.error || "未知原因");
          return;
        }
        loadNew();
        pollBuild(name);
        if (newTimer) clearInterval(newTimer);
        newTimer = setInterval(function () { pollBuild(name); }, 1500);
      })
      .catch(function () {
        newBusy = "";
        if (elNewLog) elNewLog.textContent = "启动失败：连不上后端";
      });
  }

  load();
  loadNew();
  setInterval(pollState, 15000);
})();
