/* silk.js · 纸感动态丝绸背景（零依赖，一个全屏 WebGL 片元着色器）
   三层结构：domain-warp 的 fbm 造出丝缎的褶皱 → 横向拉伸的高频噪声做丝缕 →
   极低速漂移 + 极轻的呼吸。颜色只从 CSS 令牌读（--silk-1/2/3、--bg-0、--ink），
   所以换主题等于换颜色，着色器本身不认识任何具体色值。

   负担控制：0.8 倍分辨率（上限 1600 宽）、30fps 上限、页面不可见即停、
   prefers-reduced-motion 下只画一帧静态、WebGL 不可用直接不挂画布（退回 CSS 渐变）。 */
(() => {
  if (window.__silk) return;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const VERT = "attribute vec2 aPos;void main(){gl_Position=vec4(aPos,0.0,1.0);}";
  const FRAG = [
    "precision highp float;",
    "uniform vec2 uRes; uniform float uTime; uniform vec3 uC1; uniform vec3 uC2; uniform vec3 uC3;",
    "uniform vec3 uBg; uniform float uDark; uniform float uAmp;",
    "float hash(vec2 p){ p = fract(p*vec2(123.34, 456.21)); p += dot(p, p+45.32); return fract(p.x*p.y); }",
    "float noise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);",
    "  float a=hash(i), b=hash(i+vec2(1.,0.)), c=hash(i+vec2(0.,1.)), d=hash(i+vec2(1.,1.));",
    "  return mix(mix(a,b,f.x), mix(c,d,f.x), f.y); }",
    "float fbm(vec2 p){ float v=0.0, a=0.5; mat2 r=mat2(0.8,0.6,-0.6,0.8);",
    "  for(int i=0;i<5;i++){ v+=a*noise(p); p=r*p*2.02; a*=0.5; } return v; }",
    "void main(){",
    "  vec2 uv = gl_FragCoord.xy/uRes;",
    "  float asp = uRes.x/uRes.y;",
    "  vec2 p = vec2(uv.x*asp, uv.y);",
    "  float t = uTime*0.55;",
    // 丝带整体缓慢横向漂移 + 轻微竖向摆动：折棱要真的在走，不是一张会呼吸的静态图
    "  vec2 q = p + vec2(t*0.16, sin(t*0.7 + p.x*1.1)*0.06);",
    // 低频摆幅：决定褶皱在哪儿弯
    "  float warp = fbm(q*vec2(1.1,0.65) + vec2(t*0.06, t*0.03));",
    "  warp += 0.5*fbm(q*vec2(2.3,1.4) - vec2(t*0.05, t*0.02));",
    // 竖向褶皱：三组正弦，折棱受光发亮，是绸缎的主要形态；各自带一点时间相位，免得整体平移
    "  float foldA = sin((q.x*2.6 + warp*2.4 + q.y*0.35 + t*0.35)*3.14159);",
    "  float foldB = sin((q.x*6.4 - warp*1.8 + q.y*0.90 + t*0.55)*3.14159);",
    "  float foldC = sin((q.x*13.0 + warp*3.2 - q.y*0.50 + t*0.85)*3.14159);",
    "  float sheen = pow(max(foldA,0.0),2.6)*0.62 + pow(max(foldB,0.0),4.0)*0.26 + pow(max(foldC,0.0),6.0)*0.12;",
    // 丝缕：极细的纬线，只让亮部微微起伏，不参与造型；沿竖向往上流
    "  float threads = fbm(vec2(q.x*3.0, (q.y + t*0.10)*120.0));",
    "  sheen *= 0.88 + 0.24*threads;",
    // 沿高度缓慢推移，避免整屏一个亮度
    "  sheen *= 0.85 + 0.30*smoothstep(0.0, 1.0, uv.y);",
    "  vec3 col = mix(uC1, uC2, smoothstep(0.10, 0.72, sheen));",
    "  col = mix(col, uC3, smoothstep(0.62, 1.0, sheen)*0.75);",
    "  col = mix(uBg, col, clamp(sheen*uAmp, 0.0, 1.0));",
    "  float grad = smoothstep(0.0, 1.1, uv.y);",
    "  col *= mix(0.94, 1.0, grad);",
    "  float vig = smoothstep(1.30, 0.20, length(uv - vec2(0.5,0.55)));",
    "  col = mix(col*0.97, col, vig);",
    "  gl_FragColor = vec4(col, 1.0);",
    "}",
  ].join("\n");

  const css = getComputedStyle(document.documentElement);
  const rgb = (v) => {
    const s = (v || "").trim();
    let m = s.match(/^#([0-9a-f]{6})$/i);
    if (m) return [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16) / 255);
    m = s.match(/(\d+(?:\.\d+)?)\D+(\d+(?:\.\d+)?)\D+(\d+(?:\.\d+)?)/);
    return m ? [+m[1] / 255, +m[2] / 255, +m[3] / 255] : null;
  };
  const token = (name, fallback) => rgb(css.getPropertyValue(name)) || fallback;

  const canvas = document.createElement("canvas");
  canvas.id = "silk";
  canvas.setAttribute("aria-hidden", "true");
  const gl = canvas.getContext("webgl", { antialias: false, alpha: false, premultipliedAlpha: false, powerPreference: "low-power" });
  if (!gl) { document.documentElement.setAttribute("data-silk", "off"); return; }

  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null; };
  const vs = sh(gl.VERTEX_SHADER, VERT), fs = sh(gl.FRAGMENT_SHADER, FRAG);
  if (!vs || !fs) { document.documentElement.setAttribute("data-silk", "off"); return; }
  const prog = gl.createProgram();
  gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { document.documentElement.setAttribute("data-silk", "off"); return; }
  gl.useProgram(prog);

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const aPos = gl.getAttribLocation(prog, "aPos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

  const U = {
    res: gl.getUniformLocation(prog, "uRes"),
    time: gl.getUniformLocation(prog, "uTime"),
    c1: gl.getUniformLocation(prog, "uC1"),
    c2: gl.getUniformLocation(prog, "uC2"),
    c3: gl.getUniformLocation(prog, "uC3"),
    bg: gl.getUniformLocation(prog, "uBg"),
    dark: gl.getUniformLocation(prog, "uDark"),
    amp: gl.getUniformLocation(prog, "uAmp"),
  };

  let themeKey = "";
  function palette() {
    themeKey = document.documentElement.getAttribute("data-bloom") + "/" + document.documentElement.getAttribute("data-mode");
    const st = getComputedStyle(document.documentElement);
    const dark = document.documentElement.getAttribute("data-mode") === "dark";
    gl.uniform3fv(U.c1, token("--silk-1", [0.42, 0.55, 0.78]));
    gl.uniform3fv(U.c2, token("--silk-2", [0.62, 0.45, 0.72]));
    gl.uniform3fv(U.c3, token("--silk-3", [0.80, 0.60, 0.62]));
    gl.uniform3fv(U.bg, token("--bg-0", dark ? [0.08, 0.05, 0.08] : [0.95, 0.95, 0.96]));
    gl.uniform1f(U.dark, dark ? 1 : 0);
    // 暗底上丝绸要压暗才不抢内容；亮底上要淡
    // 亮底压到 0.36：内容面上的文字要压得住，绸面只在边角出现
    gl.uniform1f(U.amp, dark ? 0.42 : 0.36);
    document.documentElement.setAttribute("data-silk", "on");
  }

  function resize() {
    const w = Math.min(1600, Math.max(640, Math.round(innerWidth * 0.8)));
    const h = Math.round((w * innerHeight) / Math.max(1, innerWidth));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h); }
    gl.uniform2f(U.res, w, h);
  }

  function draw(t) {
    gl.uniform1f(U.time, t);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  const start = performance.now();
  let raf = 0, last = 0, running = false;
  function frame(now) {
    raf = requestAnimationFrame(frame);
    if (now - last < 33) return; // 30fps 上限
    last = now;
    draw((now - start) / 1000);
  }
  function play() { if (running || reduce.matches) return; running = true; last = 0; raf = requestAnimationFrame(frame); }
  function stop() { running = false; cancelAnimationFrame(raf); raf = 0; }
  function once() { stop(); const c = document.documentElement.getAttribute("data-bloom") + "/" + document.documentElement.getAttribute("data-mode"); if (c !== themeKey) palette(); draw(12.0); }

  document.documentElement.removeAttribute("data-silk");
  document.body.insertBefore(canvas, document.body.firstChild);
  resize(); palette(); once();

  addEventListener("resize", () => { resize(); if (!running) once(); }, { passive: true });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); else { once(); play(); } });
  reduce.addEventListener("change", () => { if (reduce.matches) once(); else play(); });
  new MutationObserver(() => { palette(); if (!running) once(); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ["data-bloom", "data-mode"] });
  // 主题切换面板打开时重算一次颜色（切主题会同时改 attributes，这里只兜底）
  addEventListener("dsh:theme", () => { palette(); if (!running) once(); });

  window.__silk = { replot: () => { palette(); once(); } };
  if (!reduce.matches) play();
})();
