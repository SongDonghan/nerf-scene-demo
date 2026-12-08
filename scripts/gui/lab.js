/* 实验室页：TripoSR 与 Depth Pro 2，两个没进主路径的技术。
   数字全部来自 /api/lab（服务器读产物 JSON 与 results/dp2-*.json），
   前端不解析日志、不算指标——和采集页、评测页同一条规矩。 */
(function () {
  var elRuns = document.getElementById("tsRuns");
  var elAbs = document.getElementById("dpAbs");
  var elVerdict = document.getElementById("dpVerdict");
  var elTag = document.getElementById("dpTag");

  function text(el, s) { if (el) el.textContent = s; }

  /* 优先拿 S 档——文档里那次 120 帧实测就是它；没有就取第一个有 deploy 数的 */
  function pickModel(models) {
    var i;
    for (i = 0; i < models.length; i++) {
      if (/-S$/.test(models[i].model || "") && models[i].deploy != null) return models[i];
    }
    for (i = 0; i < models.length; i++) {
      if (models[i].deploy != null) return models[i];
    }
    return models[0] || null;
  }

  function paint(d) {
    var t = (d && d.triposr) || {};
    if (!t.runs) {
      text(elRuns, "还没跑过，点下面的入口就是第一次");
    } else {
      var bits = "已跑 " + t.runs + " 次，最近 " + (t.latest || "--");
      if (t.seconds) bits += " · " + Math.round(t.seconds) + " s";
      if (t.splats) bits += " · " + t.splats + " 个高斯";
      text(elRuns, bits);
    }

    var dp = (d && d.dp2) || {};
    var m = pickModel(dp.models || []);
    if (!m || m.deploy == null) {
      text(elAbs, "还没有结果（scripts/dp2-eval.py 跑完才有数）");
      text(elVerdict, "未评估");
      return;
    }
    var th = dp.threshold || m.threshold;
    text(elAbs, Number(m.deploy).toFixed(4) + "（" + m.model + " · " + m.frames + " 帧 · 阈值 " + th + " · 参考 splatfacto " + (dp.reference || 0.5005) + "）");
    var wired = m.verdict === "wire";
    text(elVerdict, (wired ? "可接线" : "不接主路径") + (m.note ? "：" + m.note : ""));
    if (elTag) elTag.textContent = wired ? "可接线" : "只做训练期正则";
  }

  fetch("/api/lab", { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(paint)
    .catch(function () {
      text(elRuns, "未连接");
      text(elAbs, "未连接");
      text(elVerdict, "未连接");
    });
})();
