// 人物动作播放页：加载 data/anny/*.glb（Anny 骨架 + Mixamo 重定向动作），用 three.js 直接播。
// 没有构建步骤：importmap 把 "three" 指到 /vendor/three/three.module.js（见 char.html）。
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const CLIPS = {
  dance_hiphop: { label: "舞蹈" },
  walk: { label: "走路" },
  idle_fight: { label: "待机" },
};

// 人物工作台默认放 data/anny 根目录那套（person2）。新建页会带 ?person=<名字> 过来，
// 那套产物在 data/anny/<名字>/ 下，且只有 fit 与 fit_tex 两档（没有裸模），所以锁死贴图版。
const QS = new URLSearchParams(location.search);
const PERSON = QS.get("person") || "person2";
const PERSON_DIR = PERSON === "person2" ? "" : PERSON + "/";
// 只有网格、还没建成人的数据集（比如只把手机扫描头装上去的 head1）走单独的头部预览：
// 这类目录里没有 rig、没有动作片，播不了动作，但头本身是可以转着看的。
const HEAD = QS.get("head") || "";
const HEAD_FILES = ["head.glb", "scan-head.glb", "preview-fit.glb"];

const stage = document.getElementById("chrStage");
const elClipName = document.getElementById("chrClipName");
const elMeta = document.getElementById("chrMeta");
const elClips = document.getElementById("chrClips");
const elBody = document.getElementById("chrBody");
const elSpeed = document.getElementById("chrSpeed");
const elPlay = document.getElementById("chrPlay");
const elGrid = document.getElementById("chrGrid");
const elSkel = document.getElementById("chrSkel");

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
stage.insertBefore(renderer.domElement, stage.firstChild);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 100);
camera.position.set(1.55, 1.35, 1.95);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.92, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 0.8;
controls.maxDistance = 6;
controls.maxPolarAngle = Math.PI * 0.52;

scene.add(new THREE.HemisphereLight(0xcfd8ff, 0x20222e, 1.6));
scene.add(new THREE.AmbientLight(0xffffff, 0.45));
const key = new THREE.DirectionalLight(0xfff3e0, 2.4);
key.position.set(2.4, 3.6, 2.2);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024);
// 贴图模型有 8 万个分裂顶点，默认偏置会在身上撒一片 shadow acne 点子
key.shadow.bias = -0.0006;
key.shadow.normalBias = 0.02;
key.shadow.camera.near = 0.5;
key.shadow.camera.far = 12;
key.shadow.camera.left = -1.6;
key.shadow.camera.right = 1.6;
key.shadow.camera.top = 2.4;
key.shadow.camera.bottom = -0.4;
scene.add(key);
const rim = new THREE.DirectionalLight(0x8fb6ff, 1.2);
rim.position.set(-2.6, 2.0, -2.4);
scene.add(rim);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(3.2, 64),
  new THREE.ShadowMaterial({ opacity: 0.34 })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const grid = new THREE.GridHelper(4.4, 22, 0x3a3f55, 0x262a3a);
grid.material.transparent = true;
grid.material.opacity = 0.55;
scene.add(grid);

let skeletonHelper = null;
let model = null;
let mixer = null;
let action = null;
let current = "dance_hiphop";
let body = PERSON === "person2" ? "std" : "tex";
let playing = true;
const cache = new Map();

// 按模型包围盒把相机摆到能装下整个人：竖着算距离，再留 15% 余量
function frameModel() {
  const box = new THREE.Box3().setFromObject(model);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const height = Math.max(size.y, 0.5);
  const vFov = (camera.fov * Math.PI) / 180;
  const dist = (height / 2 / Math.tan(vFov / 2)) * 1.35;
  const target = new THREE.Vector3(center.x, box.min.y + height * 0.52, center.z);
  controls.target.copy(target);
  camera.position.set(target.x + dist * 0.42, target.y + height * 0.1, target.z + dist * 0.9);
  controls.minDistance = dist * 0.35;
  controls.maxDistance = dist * 3.2;
  controls.update();
}

function setMeta() {
  if (!action) return;
  const clip = action.getClip();
  elMeta.textContent = (CLIPS[current] ? CLIPS[current].label : clip.name) +
    " · " + clip.duration.toFixed(2) + "s · " + Math.round(clip.tracks.length ? 30 : 30) + "fps";
}

function playClip(name) {
  current = name;
  elClipName.textContent = CLIPS[name].label;
  // 动作切换是分段页签（.seg.dock）：选中态用 is-on + aria-selected，
  // dock.js 的 MutationObserver 盯着这两个属性，胶囊会跟着滑过去
  for (const b of elClips.querySelectorAll("[data-clip]")) {
    const on = b.dataset.clip === name;
    b.classList.toggle("is-on", on);
    b.setAttribute("aria-selected", String(on));
  }
}

// 体型两版：标准（Anny 默认胖瘦）与本人（fit-person2.json 解出来的 phenotype）。
// 文件名规则 *_fit.glb，两条都带着同一套 104 骨，切过去动作不中断。
function urlFor(name) {
  const suffix = body === "fit" ? "_fit" : body === "tex" ? "_fit_tex" : "";
  return "/anny/" + PERSON_DIR + name + suffix + ".glb";
}

async function load(name) {
  const info = CLIPS[name];
  playClip(name);
  elMeta.textContent = "加载中…";
  const key = name + "@" + body;
  if (!cache.has(key)) {
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(urlFor(name));
    cache.set(key, gltf);
  }
  const gltf = cache.get(key);
  if (model) {
    scene.remove(model);
    if (skeletonHelper) {
      scene.remove(skeletonHelper);
      skeletonHelper = null;
    }
    model.traverse((o) => {
      if (o.isSkinnedMesh) o.material.dispose();
    });
  }
  model = gltf.scene;
  model.traverse((o) => {
    if (o.isMesh || o.isSkinnedMesh) {
      o.castShadow = true;
      // 身体不吃自己的影子：8 万个分裂顶点会让深度图自遮挡，在皮肤上撒一片点子
      o.receiveShadow = false;
      o.frustumCulled = false;
    }
  });
  scene.add(model);

  // 顶栏那句「Anny 骨架 · N 骨」直接读蒙皮骨架的真实骨数，别写死
  let boneCount = 0;
  model.traverse((o) => {
    if (!boneCount && o.isSkinnedMesh && o.skeleton) boneCount = o.skeleton.bones.length;
  });
  const elHead = document.getElementById("chrHeadMeta");
  if (elHead) {
    elHead.textContent = "Anny 骨架 · " + (boneCount ? boneCount + " 骨" : "104 骨") +
      (body === "fit" ? " · 按本人量测" : body === "tex" ? " · 按本人量测 · 照片贴脸" : "") + " · 30 fps";
  }

  skeletonHelper = new THREE.SkeletonHelper(model);
  skeletonHelper.visible = elSkel.getAttribute("aria-pressed") === "true";
  skeletonHelper.material.linewidth = 1;
  scene.add(skeletonHelper);

  // 模型在 Blender 里脚底是 z=0 偏下，落到 y=0 才不会插进地面
  const restBox = new THREE.Box3().setFromObject(model);
  model.position.y -= restBox.min.y;
  frameModel();
  mixer = new THREE.AnimationMixer(model);
  const clip = gltf.animations[0];
  action = mixer.clipAction(clip);
  action.reset();
  action.setLoop(THREE.LoopRepeat, Infinity);
  action.timeScale = Number(elSpeed.value) || 1;
  action.play();
  setMeta();
}

elClips.addEventListener("click", (ev) => {
  const btn = ev.target.closest("[data-clip]");
  if (!btn) return;
  const name = btn.dataset.clip;
  if (name === current) return;
  load(name).catch((err) => {
    elMeta.textContent = "加载失败：" + err.message;
  });
});

elBody.addEventListener("click", (ev) => {
  const btn = ev.target.closest("[data-body]");
  if (!btn || btn.dataset.body === body) return;
  body = btn.dataset.body;
  for (const b of elBody.querySelectorAll("[data-body]")) {
    const on = b.dataset.body === body;
    b.classList.toggle("is-on", on);
    b.setAttribute("aria-selected", String(on));
  }
  load(current).catch((err) => {
    elMeta.textContent = "加载失败：" + err.message;
  });
});

// 骨架 / 重定向 / 评测三页的数字都取 person2 那一份（rig-rest.npz、iou-person2.json、
// face-score.json），换个人看这些页就是错的数据，干脆先藏掉。
if (PERSON !== "person2") {
  for (const tab of document.querySelectorAll("[data-ptab]")) {
    if (tab.dataset.ptab !== "clips" && tab.dataset.ptab !== "new") tab.hidden = true;
  }
  if (location.hash === "#rig" || location.hash === "#retarget" || location.hash === "#eval") {
    location.hash = "clips";
  }
}

// 别人物的产物只有 fit / fit_tex 两档：把标准体型的按钮禁掉，并把高亮落到「贴图」上，
// 否则点过去就是一个 404。
if (PERSON !== "person2") {
  for (const b of elBody.querySelectorAll("[data-body]")) {
    const on = b.dataset.body === "tex";
    b.classList.toggle("is-on", on);
    b.setAttribute("aria-selected", String(on));
    if (!on) {
      b.disabled = true;
      b.title = "这套产物只有本人 + 贴图版";
    }
  }
}

elSpeed.addEventListener("input", () => {
  const v = Math.max(0.2, Math.min(2, Number(elSpeed.value) || 1));
  if (action) action.timeScale = v;
});

elPlay.addEventListener("click", () => {
  if (!action) return;
  playing = !playing;
  action.paused = !playing;
  elPlay.textContent = playing ? "暂停" : "播放";
  elPlay.classList.toggle("solid", playing);
  elPlay.setAttribute("aria-pressed", String(playing));
});

elGrid.addEventListener("click", () => {
  grid.visible = !grid.visible;
  elGrid.textContent = grid.visible ? "隐藏" : "显示";
  elGrid.setAttribute("aria-pressed", String(grid.visible));
});

elSkel.addEventListener("click", () => {
  if (!skeletonHelper) return;
  skeletonHelper.visible = !skeletonHelper.visible;
  elSkel.textContent = skeletonHelper.visible ? "隐藏" : "显示";
  elSkel.setAttribute("aria-pressed", String(skeletonHelper.visible));
});

function resize() {
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
if (window.ResizeObserver) new ResizeObserver(resize).observe(stage);
// 从骨架/重定向页签切回来时舞台刚从 display:none 变回有尺寸，补一次重算
document.addEventListener("pane:show", () => { setTimeout(resize, 40); });

const clock = new THREE.Clock();
function tick() {
  const dt = clock.getDelta();
  if (mixer) mixer.update(dt);
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(tick);
}

resize();
// 先问后端这个人到底建成了没有：head1 这种只重建了扫描头的数据集，data/anny/head1/
// 下只有 head.glb / preview-fit.glb，没有 *_fit_tex.glb，直接 load 会甩一句
// 「fetch ... 404」。没有 rig 的就地给出可操作的提示，别让人对着黑画布猜。
// 头部预览：一个静态网格 + 轨道相机，动作/体型/速度/播放这些控件全部藏掉。
function enterHeadMode() {
  document.body.classList.add("headMode");
  const title = document.querySelector("#pane-clips .evalhead h2");
  if (title) title.textContent = "头部预览";
  const count = document.getElementById("charClipCount");
  if (count) count.textContent = "—";
  const hide = [];
  for (const el of [elClips, elBody, elSpeed, elPlay, elSkel]) {
    if (el && el.parentElement) hide.push(el.parentElement);
  }
  for (const g of hide) g.style.display = "none";
  elMeta.textContent = "加载中…";
  const loader = new GLTFLoader();
  const tryNext = (i) => {
    if (i >= HEAD_FILES.length) {
      elMeta.textContent = "「" + HEAD + "」目录里没有可预览的头部网格（找过 " +
        HEAD_FILES.join(" / ") + "）";
      return;
    }
    loader.loadAsync("/anny/" + HEAD + "/" + HEAD_FILES[i])
      .then((gltf) => {
        model = gltf.scene;
        let tris = 0;
        let vtx = 0;
        model.traverse((o) => {
          if (!o.isMesh) return;
          o.castShadow = true;
          o.receiveShadow = false;
          o.frustumCulled = false;
          // 扫描网格是双面材质，three 侧也放宽，免得局部法线朝内看成一个个洞
          if (o.material) o.material.side = THREE.DoubleSide;
          const g = o.geometry;
          vtx += g.attributes.position ? g.attributes.position.count : 0;
          tris += g.index ? g.index.count / 3 : (g.attributes.position ? g.attributes.position.count / 3 : 0);
        });
        scene.add(model);
        frameModel();
        // 扫描头导出时脸朝 +Z，默认相机在 +X+Z 会看到后脑 3/4；预览就直接摆到正脸
        const box = new THREE.Box3().setFromObject(model);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        const dist = Math.max(size.y, 0.2) * 1.9;
        controls.target.set(center.x, center.y, center.z);
        camera.position.set(center.x, center.y + size.y * 0.05, center.z + dist);
        controls.update();
        const elHead = document.getElementById("chrHeadMeta");
        if (elHead) elHead.textContent = "扫描头预览 · 顶点色";
        elMeta.textContent = HEAD + " · " + HEAD_FILES[i] + " · " +
          vtx.toLocaleString("en-US") + " 顶点 · " + Math.round(tris).toLocaleString("en-US") + " 面";
      })
      .catch(() => tryNext(i + 1));
  };
  tryNext(0);
}

function bootPeek() {
  fetch("/api/char/datasets", { cache: "no-store" })
    .then((r) => r.json())
    .then((d) => {
      const row = (d.datasets || []).find((x) => x.name === PERSON);
      if (row && row.person) {
        load("dance_hiphop").catch((err) => {
          elMeta.textContent = "加载失败：" + err.message;
        });
        return;
      }
      elMeta.textContent = "「" + PERSON + "」还没有人物模型（缺骨架）：到「新建」页点「生成」，" +
        "或先跑 scripts/person-build.py --name " + PERSON;
      for (const b of document.querySelectorAll("[data-body], [data-clip], #chrPlay")) b.disabled = true;
    })
    .catch(() => {
      // 后端没起来（比如只开了静态服务）时退回老行为，至少能试一把
      load("dance_hiphop").catch((err) => {
        elMeta.textContent = "加载失败：" + err.message;
      });
    });
}
if (HEAD) enterHeadMode();
else bootPeek();
tick();