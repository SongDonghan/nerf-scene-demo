/* theme.js · Bloom 15 色主题切换 + 明暗模式（零依赖）
   约定：<html data-bloom="key" data-mode="light|dark">，令牌值全部在 themes.css，
   这里只做三件事：① 尽早落属性（避免闪白）② 顶栏注入切换按钮与面板 ③ localStorage 记住选择。
   文案照抄 Bloom 的切换方案：色名两字 + 一句出处诗，色块上用单字印记。 */
(() => {
  if (window.__bloom) return;
  const THEMES = [
    { key: "mist", zh: "黛蓝", glyph: "黛", poem: "山色有无中" },
    { key: "cinnabar", zh: "朱砂", glyph: "朱", poem: "日出江花红胜火" },
    { key: "petal", zh: "桃夭", glyph: "桃", poem: "灼灼其华" },
    { key: "ripple", zh: "天青", glyph: "天", poem: "雨过天青云破处" },
    { key: "sage", zh: "竹青", glyph: "竹", poem: "绿竹猗猗" },
    { key: "stone", zh: "赭石", glyph: "赭", poem: "秋山敛余照" },
    { key: "lapis", zh: "青金", glyph: "金", poem: "碧海青天夜夜心" },
    { key: "amber", zh: "琥珀", glyph: "琥", poem: "玉碗盛来琥珀光" },
    { key: "aurora", zh: "落霞", glyph: "霞", poem: "落霞与孤鹜齐飞" },
    { key: "lavender", zh: "青莲", glyph: "莲", poem: "清水出芙蓉" },
    { key: "mint", zh: "草色", glyph: "草", poem: "草色遥看近却无" },
    { key: "tangerine", zh: "橙黄", glyph: "橙", poem: "最是橙黄橘绿时" },
    { key: "silverrose", zh: "银红", glyph: "银", poem: "银烛秋光冷画屏" },
    { key: "dawn", zh: "粉霞", glyph: "晓", poem: "晓看红湿处" },
    { key: "osmanthus", zh: "轻黄", glyph: "桂", poem: "暗淡轻黄体性柔" },
  ];
  const KEYS = THEMES.map((t) => t.key);
  const root = document.documentElement;
  const read = (k, d) => { try { const v = localStorage.getItem(k); return v || d; } catch (e) { return d; } };
  const write = (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} };

  // ① 立刻落属性（本脚本放在 body 末尾，仍早于首帧绘制之后的交互）
  let theme = read("bloom-theme", "dawn");
  let mode = read("bloom-mode", "dark");
  if (!KEYS.includes(theme)) theme = "dawn";
  if (mode !== "light" && mode !== "dark") mode = "dark";
  const apply = () => {
    root.setAttribute("data-bloom", theme);
    root.setAttribute("data-mode", mode);
    write("bloom-theme", theme);
    write("bloom-mode", mode);
    dispatchEvent(new Event("dsh:theme"));
  };
  apply();

  // 每套主题在两种模式下的主色各读一次（--accent），给面板的色块与色名用。
  // 这里会在 <html> 上快速扫过 30 个组合；此刻 silk.js 还没加载，不会惊动它的
  // MutationObserver，扫完立刻还原成用户选的那套。
  const ACCENT = {};
  (() => {
    THEMES.forEach((t) => {
      ACCENT[t.key] = {};
      ["light", "dark"].forEach((m) => {
        root.setAttribute("data-bloom", t.key);
        root.setAttribute("data-mode", m);
        ACCENT[t.key][m] = getComputedStyle(root).getPropertyValue("--accent").trim() || "#888888";
      });
    });
    root.setAttribute("data-bloom", theme);
    root.setAttribute("data-mode", mode);
  })();

  // 旧的流光色块由丝绸着色器接管，节点直接摘掉，省掉两层 CSS 动画
  document.querySelectorAll(".aurora").forEach((n) => n.remove());

  const build = () => {
    const host = document.querySelector(".topright");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "themeBtn";
    btn.id = "themeBtn";
    btn.setAttribute("aria-haspopup", "dialog");
    btn.setAttribute("aria-expanded", "false");
    btn.innerHTML = '<i class="themeGlyph" aria-hidden="true"></i><span class="themeName"></span><span class="themeMode" aria-hidden="true"></span>';
    const panel = document.createElement("div");
    panel.className = "themePanel";
    panel.id = "themePanel";
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "Bloom 配色");
    panel.hidden = true;
    panel.innerHTML =
      '<div class="tpHead"><b>配色</b><span class="tpSub">Bloom · 15 色莫兰迪</span></div>' +
      '<div class="tpMode" role="radiogroup" aria-label="明暗模式">' +
      '<button type="button" class="tpModeBtn" data-mode="light" role="radio">浅色</button>' +
      '<button type="button" class="tpModeBtn" data-mode="dark" role="radio">深色</button></div>' +
      '<div class="tpGrid"></div>' +
      '<p class="tpHint">色值取自 dsh-bloom-theme 的 OKLCH 色板</p>';
    if (host) host.insertBefore(btn, host.firstChild);
    else { document.body.appendChild(btn); btn.classList.add("themeBtnFloat"); }
    document.body.appendChild(panel);
    const grid = panel.querySelector(".tpGrid");
    THEMES.forEach((t) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tpItem";
      b.dataset.theme = t.key;
      b.setAttribute("role", "option");
      b.innerHTML = '<i class="tpSwatch" aria-hidden="true"></i><span class="tpBody"><b>' + t.zh + '</b><em>' + t.poem + "</em></span>";
      b.addEventListener("click", () => { theme = t.key; apply(); sync(); });
      grid.appendChild(b);
    });
    panel.querySelectorAll(".tpModeBtn").forEach((b) => b.addEventListener("click", () => { mode = b.dataset.mode; apply(); sync(); }));

    const cur = () => THEMES.find((t) => t.key === theme) || THEMES[0];
    function sync() {
      const t = cur();
      btn.querySelector(".themeName").textContent = t.zh;
      btn.querySelector(".themeMode").textContent = mode === "dark" ? "深" : "浅";
      btn.setAttribute("aria-label", "配色：" + t.zh + "（" + (mode === "dark" ? "深色" : "浅色") + "），点击更换");
      panel.querySelectorAll(".tpItem").forEach((b) => {
        const on = b.dataset.theme === theme;
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
        // 色块与色名都用「该主题在当前明暗下的主色」，切明暗会一起变
        const c = (ACCENT[b.dataset.theme] || {})[mode];
        if (c) b.style.setProperty("--tp-accent", c);
      });
      panel.querySelectorAll(".tpModeBtn").forEach((b) => {
        const on = b.dataset.mode === mode;
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-checked", on ? "true" : "false");
      });
      panel.dataset.mode = mode;
    }
    function open() {
      panel.hidden = false;
      btn.setAttribute("aria-expanded", "true");
      document.body.classList.add("themeOpen");
      const first = panel.querySelector(".tpItem.is-on") || panel.querySelector(".tpItem");
      first && first.focus({ preventScroll: true });
    }
    function close(focusBack) {
      panel.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      document.body.classList.remove("themeOpen");
      if (focusBack) btn.focus({ preventScroll: true });
    }
    btn.addEventListener("click", (e) => { e.stopPropagation(); panel.hidden ? open() : close(true); });
    panel.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.stopPropagation(); close(true); return; }
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft" && e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      const items = [...panel.querySelectorAll(".tpItem")];
      const i = items.indexOf(document.activeElement);
      if (i < 0) return;
      e.preventDefault();
      const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
      items[(i + d + items.length) % items.length].focus({ preventScroll: true });
    });
    document.addEventListener("pointerdown", (e) => { if (!panel.hidden && !panel.contains(e.target) && !btn.contains(e.target)) close(false); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) close(true); });
    sync();
    window.__bloom = { themes: KEYS, get: () => ({ theme, mode }), set: (k, m) => { if (KEYS.includes(k)) theme = k; if (m === "light" || m === "dark") mode = m; apply(); sync(); } };
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
