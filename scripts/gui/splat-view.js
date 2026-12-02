/* Brush 3DGS 点云查看器工厂：24 字节/点
   x,y,z float32 | r,g,b uint8 + 1 pad | radius float32 | opacity uint8 + 3 pad
   独立页（splat.html）与 GUI 的「实时」区块共用同一份渲染代码。 */
(function () {
  "use strict";

  function createSplatViewer(canvasId, opts) {
    opts = opts || {};
    var canvas = document.getElementById(canvasId);
    var S = { yaw: 0.9, pitch: 0.95, zoom: 1.5 };
    var GL = null, BUF = null, COUNT = 0, META = null, visible = true;

    function compile(gl, type, src) {
      var s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }

    function initGL() {
      var gl = canvas.getContext("webgl", { antialias: true, alpha: false });
      if (!gl) return null;
      var vs = compile(gl, gl.VERTEX_SHADER, [
        "attribute vec3 aPos;",
        "attribute vec4 aCol;",
        "attribute float aRad;",
        "attribute float aOp;",
        "uniform mat4 uView;",
        "uniform mat4 uProj;",
        "varying vec4 vCol;",
        "varying float vA;",
        "void main() {",
        "  vec4 mv = uView * vec4(aPos, 1.0);",
        "  gl_Position = uProj * mv;",
        "  float z = max(-mv.z, 0.05);",
        "  float px = aRad * 800.0 / z;",
        "  gl_PointSize = clamp(px, 1.6, 6.5);",
        "  vCol = aCol;",
        "  vA = clamp(aOp * 1.8, 0.05, 1.0);",
        "}"
      ].join("\n"));
      var fs = compile(gl, gl.FRAGMENT_SHADER, [
        "precision mediump float;",
        "varying vec4 vCol;",
        "varying float vA;",
        "void main() {",
        "  vec2 d = gl_PointCoord - 0.5;",
        "  float m = smoothstep(0.5, 0.18, length(d));",
        "  if (m <= 0.01) discard;",
        "  gl_FragColor = vec4(vCol.rgb, clamp(vA, 0.0, 1.0) * m);",
        "}"
      ].join("\n"));
      var prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      return { gl: gl, prog: prog };
    }

    function mat4Perspective(fov, aspect, near, far) {
      var f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0
      ]);
    }

    function lookAt(eye, center, up) {
      var zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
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

    function draw() {
      if (!GL || !META || !visible) return;
      var gl = GL.gl;
      var w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0.043, 0.043, 0.086, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      var c = META.center, r = META.radius * S.zoom;
      var cp = Math.cos(S.pitch), sp = Math.sin(S.pitch);
      var eye = [c[0] + r * cp * Math.cos(S.yaw), c[1] + r * cp * Math.sin(S.yaw), c[2] + r * sp];
      var proj = mat4Perspective(Math.PI / 4, w / h, Math.max(r * 0.02, 0.01), r * 40);
      var view = lookAt(eye, c, [0, 0, 1]);

      gl.useProgram(GL.prog);
      gl.uniformMatrix4fv(gl.getUniformLocation(GL.prog, "uView"), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(GL.prog, "uProj"), false, proj);
      gl.bindBuffer(gl.ARRAY_BUFFER, BUF);
      function attr(name, size, type, offset, norm) {
        var loc = gl.getAttribLocation(GL.prog, name);
        if (loc < 0) return;
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, type, !!norm, 24, offset);
      }
      attr("aPos", 3, gl.FLOAT, 0, false);
      attr("aCol", 4, gl.UNSIGNED_BYTE, 12, true);
      attr("aRad", 1, gl.FLOAT, 16, false);
      attr("aOp", 1, gl.UNSIGNED_BYTE, 20, true);
      gl.drawArrays(gl.POINTS, 0, COUNT);
    }

    var raf = 0;
    function schedule() {
      if (raf) return;
      raf = requestAnimationFrame(function () { raf = 0; draw(); });
    }

    function bindInput() {
      var dragging = false, lx = 0, ly = 0;
      canvas.addEventListener("pointerdown", function (e) {
        dragging = true; lx = e.clientX; ly = e.clientY;
        canvas.classList.add("drag");
        if (canvas.setPointerCapture) canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener("pointermove", function (e) {
        if (!dragging) return;
        S.yaw -= (e.clientX - lx) * 0.008;
        S.pitch = Math.max(-1.35, Math.min(1.35, S.pitch + (e.clientY - ly) * 0.006));
        lx = e.clientX; ly = e.clientY;
        schedule();
      });
      function up(e) {
        dragging = false; canvas.classList.remove("drag");
        if (canvas.releasePointerCapture && e && e.pointerId !== undefined) {
          try { canvas.releasePointerCapture(e.pointerId); } catch (err) {}
        }
      }
      canvas.addEventListener("pointerup", up);
      canvas.addEventListener("pointercancel", up);
      canvas.addEventListener("wheel", function (e) {
        e.preventDefault();
        S.zoom = Math.max(0.35, Math.min(3.2, S.zoom * (e.deltaY > 0 ? 1.08 : 0.92)));
        schedule();
      }, { passive: false });
      canvas.addEventListener("dblclick", reset);
      window.addEventListener("resize", schedule);
    }

    function reset() { S.yaw = 0.9; S.pitch = 0.95; S.zoom = 1.5; schedule(); }

    function load(url, meta) {
      META = meta;
      if (!GL) {
        GL = initGL();
        if (!GL) return Promise.reject(new Error("这个浏览器拿不到 WebGL 上下文"));
        bindInput();
      }
      return fetch(url, { cache: "no-store" })
        .then(function (r) { return r.arrayBuffer(); })
        .then(function (buf) {
          var data = new Uint8Array(buf);
          COUNT = Math.floor(data.byteLength / 24);
          var gl = GL.gl;
          if (!BUF) BUF = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, BUF);
          gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
          schedule();
          return COUNT;
        });
    }

    return {
      load: load,
      reset: reset,
      has: function () { return !!META; },
      meta: function () { return META; },
      count: function () { return COUNT; },
      show: function (on) {
        visible = !!on;
        if (canvas) canvas.hidden = !on;
        if (on) schedule();
      }
    };
  }

  window.createSplatViewer = createSplatViewer;
})();
