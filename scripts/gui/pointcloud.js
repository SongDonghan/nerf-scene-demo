/* 点云查看器（WebGL1，零依赖）。数据由 scripts/export-pointcloud.py 导出，
   格式见 docs/PRESENTATION.md §1.8：每点 20 字节 = x,y,z float32 | rgb uint8 | 1 字节对齐 | err uint16 | 2 字节对齐。
   对外接口：window.PC.load() / show(bool) / setMode("pred"|"gt"|"both"|"err") / reset() */
(function () {
  "use strict";

  var META = "/results/pointcloud_scene/meta.json";
  var STRIDE = 20;

  /* 一个 canvas 一个实例：评测区的点云与「实时」区块的点云各用各的 WebGL 上下文，
     互不抢 canvas，也就不用跳页签。 */
  function createViewer(canvasId) {
  var S = {
    meta: null,
    mode: "pred",
    yaw: 0.62,
    pitch: 0.18,
    zoom: 0.72,
    dirty: true,
    lost: false,
    raf: 0
  };

  var gl = null;
  var prog = null;
  var uni = {};
  var clouds = { pred: null, gt: null };
  var canvas = null;
  var drag = null;

  function $(id) { return document.getElementById(id); }

  /* ---------------------------------------------------------- 矩阵 */
  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2);
    var nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }

  function lookAt(eye, at, up) {
    var zx = eye[0] - at[0], zy = eye[1] - at[1], zz = eye[2] - at[2];
    var zl = Math.hypot(zx, zy, zz) || 1;
    zx /= zl; zy /= zl; zz /= zl;
    var xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    var xl = Math.hypot(xx, xy, xz) || 1;
    xx /= xl; xy /= xl; xz /= xl;
    var yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1
    ]);
  }

  function mul(a, b) {
    var o = new Float32Array(16);
    for (var i = 0; i < 4; i++) {
      for (var j = 0; j < 4; j++) {
        var s = 0;
        for (var k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k];
        o[i * 4 + j] = s;
      }
    }
    return o;
  }

  /* ---------------------------------------------------------- WebGL */
  var VS = [
    "attribute vec3 aPos;",
    "attribute vec3 aCol;",
    "attribute float aErr;",
    "uniform mat4 uMVP;",
    "uniform int uMode;",
    "uniform float uMaxErr;",
    "uniform float uSize;",
    "uniform float uFade;",
    "uniform vec3 uCenter;",
    "uniform float uRad;",
    "uniform float uTrim;",
    "varying vec3 vCol;",
    "varying float vAlpha;",
    "vec3 ramp(float t) {",
    "  vec3 lo = vec3(0.80, 0.78, 0.73);",
    "  vec3 mid = vec3(0.88, 0.52, 0.28);",
    "  vec3 hi = vec3(0.66, 0.17, 0.08);",
    "  return t < 0.5 ? mix(lo, mid, t * 2.0) : mix(mid, hi, (t - 0.5) * 2.0);",
    "}",
    "void main() {",
    "  gl_Position = uMVP * vec4(aPos, 1.0);",
    "  float w = max(gl_Position.w, 0.001);",
    "  if (uTrim > 0.0 && aErr > uTrim) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vCol = vec3(0.0); vAlpha = 0.0; return; }",
    "  gl_PointSize = clamp(uSize * 3.4 / w, 0.9, 4.0);",
    "  vCol = uMode == 2 ? ramp(clamp(aErr / uMaxErr, 0.0, 1.0)) : aCol;",
    "  float f = uMode == 3 ? w / uFade : distance(aPos, uCenter) / uRad;",
    "  vAlpha = uMode == 2 ? 0.9 : clamp(1.15 - f, 0.05, 1.0);",
    "}"
  ].join("\n");

  var FS = [
    "precision mediump float;",
    "varying vec3 vCol;",
    "varying float vAlpha;",
    "void main() { gl_FragColor = vec4(vCol, vAlpha); }"
  ].join("\n");

  function compile(type, src) {
    var sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh) || "shader");
    }
    return sh;
  }

  function initGL() {
    canvas = $(canvasId);
    if (!canvas) return false;
    gl = canvas.getContext("webgl", { antialias: false, alpha: false, preserveDrawingBuffer: true });
    if (!gl) return false;
    prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    ["aPos", "aCol", "aErr"].forEach(function (n) {
      uni[n] = gl.getAttribLocation(prog, n);
    });
    ["uMVP", "uMode", "uMaxErr", "uSize", "uFade", "uCenter", "uRad", "uTrim"].forEach(function (n) {
      uni[n] = gl.getUniformLocation(prog, n);
    });
    var stage = getComputedStyle(document.documentElement).getPropertyValue("--stage").trim() || "#121215";
  var sc = stage.match(/^#(\w{2})(\w{2})(\w{2})$/);
  gl.clearColor(sc ? parseInt(sc[1], 16) / 255 : 0.07, sc ? parseInt(sc[2], 16) / 255 : 0.07, sc ? parseInt(sc[3], 16) / 255 : 0.08, 1.0);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    return true;
  }

  function attr(loc, size, type, stride, offset, norm) {
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, type, !!norm, stride, offset);
  }

  function bindCloud(c) {
    gl.bindBuffer(gl.ARRAY_BUFFER, c.buf);
    attr(uni.aPos, 3, gl.FLOAT, STRIDE, 0, false);
    attr(uni.aCol, 3, gl.UNSIGNED_BYTE, STRIDE, 12, true);
    attr(uni.aErr, 1, gl.UNSIGNED_SHORT, STRIDE, 16, true);
  }

  function resize() {
    if (!canvas) return;
    var r = canvas.getBoundingClientRect();
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var w = Math.max(1, Math.round(r.width * dpr));
    var h = Math.max(1, Math.round(r.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      S.dirty = true;
    }
  }

  function draw() {
    S.raf = 0;
    if (!canvas || !gl || !S.meta || canvas.hidden) return;
    resize();
    var m = S.meta;
    var c = m.center || [0, 0, 0];
    var R = m.radius || 1;
    var pitch = S.pitch;
    var yaw = S.yaw;
    var d = R * 2.6 * S.zoom;
    var eye = [
      c[0] + d * Math.cos(pitch) * Math.sin(yaw),
      c[1] + d * Math.sin(pitch),
      c[2] + d * Math.cos(pitch) * Math.cos(yaw)
    ];
    var p = perspective(0.8, canvas.width / canvas.height, R * 0.02, R * 30);
    var v = lookAt(eye, c, [0, 1, 0]);
    var mvp = mul(p, v);

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(uni.uMVP, false, mvp);
    gl.uniform1f(uni.uMaxErr, m.max_err || 2);
    gl.uniform1f(uni.uFade, R * 8);
    gl.uniform3fv(uni.uCenter, c);
    gl.uniform1f(uni.uRad, R * 3);

    var mode = S.mode;
    if ((mode === "pred" || mode === "both" || mode === "err") && clouds.pred) {
      bindCloud(clouds.pred);
      gl.uniform1i(uni.uMode, mode === "err" ? 2 : 0);
      gl.uniform1f(uni.uSize, (mode === "err" ? 1.7 : 1.9) * (S.scale || 1));
      gl.uniform1f(uni.uTrim, mode === "pred" ? (S.trim === undefined ? 0.35 : S.trim) : 0.0);
      gl.drawArrays(gl.POINTS, 0, clouds.pred.count);
    }
    if ((mode === "gt" || mode === "both") && clouds.gt) {
      bindCloud(clouds.gt);
      gl.uniform1i(uni.uMode, 3);
      gl.uniform1f(uni.uTrim, 0.0);
      gl.uniform1f(uni.uSize, 1.6 * (S.scale || 1));
      gl.drawArrays(gl.POINTS, 0, clouds.gt.count);
    }
    canvas.style.cursor = drag ? "grabbing" : "grab";
  }

  function want() {
    if (!S.dirty) return;
    S.dirty = false;
    if (!S.raf) S.raf = requestAnimationFrame(draw);
  }

  /* ---------------------------------------------------------- 数据 */
  function fetchBuf(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error(url);
      return r.arrayBuffer();
    });
  }

  function upload(name, buf) {
    var data = new Uint8Array(buf);
    var b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    clouds[name] = { buf: b, count: Math.floor(data.byteLength / STRIDE) };
  }

  /* withGt=false 时只下载预测：真值点云只覆盖合成球场景，
     别的数据集（如 data/ns/360_garden）没有可用真值，硬叠上去就是错的。 */
  function load(withGt) {
    var wantGt = withGt !== false;
    if (S.meta && S.meta._static && S.meta._gt === wantGt) return Promise.resolve(S.meta);
    return fetch(META + "?t=" + Date.now(), { cache: "no-store" }).then(function (r) {
      if (!r.ok) throw new Error("no meta");
      return r.json();
    }).then(function (meta) {
      if (!initGL()) throw new Error("no webgl");
      var gtJob = (wantGt && meta.gt)
        ? fetchBuf("/results/pointcloud_scene/" + meta.gt.file + "?v=" + meta.gt.bytes)
        : Promise.resolve(null);
      return Promise.all([fetchBuf("/results/pointcloud_scene/" + meta.pred.file + "?v=" + meta.pred.bytes),
                          gtJob]).then(function (bufs) {
        upload("pred", bufs[0]);
        if (bufs[1]) upload("gt", bufs[1]);
        else clouds.gt = null;
        meta._static = true;
        meta._gt = !!bufs[1];
        S.meta = meta;
        S.trim = 0.35;
        bindPointer();
        S.dirty = true;
        want();
        return meta;
      });
    }).catch(function () { return null; });
  }

  /* 从任意来源加载（实时页签的每个 checkpoint 各有一份点云）。spec:
     { center:[x,y,z], radius, maxErr, pred:{url,bytes}, gt:{url,bytes} } */
  function loadFrom(spec) {
    if (!spec || !spec.pred) return Promise.resolve(null);
    if (!initGL()) return Promise.resolve(null);
    return Promise.all([fetchBuf(spec.pred.url), spec.gt ? fetchBuf(spec.gt.url) : Promise.resolve(null)])
      .then(function (bufs) {
        upload("pred", bufs[0]);
        if (bufs[1]) upload("gt", bufs[1]);
        else clouds.gt = null;   // 换了检查点/数据集：别把上一份真值留在画布上
        S.meta = { center: spec.center || [0, 0, 0], radius: spec.radius || 4, max_err: spec.maxErr || 4 };
        S.trim = spec.trim === undefined ? 0.35 : spec.trim;
        S.scale = spec.scale || 1;
        bindPointer();
        S.dirty = true;
        want();
        return S.meta;
      }).catch(function () { return null; });
  }

  function show(on) {
    if (!canvas) return;
    canvas.hidden = !on;
    if (on) { S.dirty = true; want(); }
  }

  function setMode(mode) {
    S.mode = (mode !== "pred" && !clouds.gt) ? "pred" : mode;   // 没真值就退回预测
    S.dirty = true;
    want();
  }

  function reset() {
    S.yaw = 0.62; S.pitch = 0.18; S.zoom = 0.72;
    S.dirty = true;
    want();
  }

  function bindPointer() {
    if (canvas.dataset.bound) return;
    canvas.dataset.bound = "1";
    canvas.addEventListener("pointerdown", function (e) {
      drag = { x: e.clientX, y: e.clientY };
      canvas.setPointerCapture(e.pointerId);
      S.dirty = true; want();
    });
    canvas.addEventListener("pointermove", function (e) {
      if (!drag) return;
      S.yaw -= (e.clientX - drag.x) * 0.008;
      S.pitch = Math.max(-1.35, Math.min(1.35, S.pitch + (e.clientY - drag.y) * 0.006));
      drag = { x: e.clientX, y: e.clientY };
      S.dirty = true; want();
    });
    function up(e) {
      if (!drag) return;
      drag = null;
      try { canvas.releasePointerCapture(e.pointerId); } catch (err) { /* noop */ }
      S.dirty = true; want();
    }
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("wheel", function (e) {
      e.preventDefault();
      S.zoom = Math.max(0.35, Math.min(4, S.zoom * Math.exp(e.deltaY * 0.0012)));
      S.dirty = true; want();
    }, { passive: false });
    canvas.addEventListener("dblclick", reset);
    window.addEventListener("resize", function () { S.dirty = true; want(); });
  }

  return {
    load: load,
    loadFrom: loadFrom,
    show: show,
    setMode: setMode,
    reset: reset,
    has: function () { return !!S.meta; },
    hasGt: function () { return !!(clouds.gt && clouds.gt.count); },
    counts: function () {
      return { pred: clouds.pred ? clouds.pred.count : 0, gt: clouds.gt ? clouds.gt.count : 0, maxErr: S.meta ? S.meta.max_err : 0 };
    }
  };
  }

  window.PC = createViewer("pcCanvas");
  window.LPC = createViewer("livePcCanvas");
})();
