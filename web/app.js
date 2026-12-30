import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import loadMujoco from "mujoco";
import { LiftSim, SIM_FILES, ASSET_FILES } from "./sim.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage");

// ------------------------------------------------------------------ loading
async function fetchAll(onProgress) {
  const files = {};
  const names = [...SIM_FILES, ...ASSET_FILES];
  let done = 0;
  await Promise.all(names.map(async (name) => {
    const res = await fetch(`sim/${name}`);
    if (!res.ok) throw new Error(`sim/${name}: ${res.status}`);
    files[name] = name.endsWith(".xml") || name.endsWith(".json")
      ? await res.text()
      : name.endsWith(".bin") ? await res.arrayBuffer() : new Uint8Array(await res.arrayBuffer());
    onProgress(++done / names.length);
  }));
  return files;
}

function setLoad(frac, text) {
  $("load-bar").style.width = `${Math.round(frac * 100)}%`;
  if (text) $("load-text").textContent = text;
}

let mujoco, files;
try {
  setLoad(0.05, "Loading MuJoCo (WebAssembly)…");
  const [mj, f] = await Promise.all([
    loadMujoco(),
    fetchAll((p) => setLoad(0.1 + 0.8 * p, "Loading arm model and policy…")),
  ]);
  mujoco = mj; files = f;
} catch (err) {
  $("load-text").textContent = `Could not load the simulation: ${err.message}`;
  throw err;
}
const sim = new LiftSim(mujoco, files);
const cfg = sim.cfg;
const model = sim.model;

// ------------------------------------------------------------------ scene
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
stage.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xeef0f2);
const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 10);
camera.up.set(0, 0, 1);
camera.position.set(0.38, -0.66, 0.30);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, -0.12, 0.06);
controls.enableDamping = true;
controls.minDistance = 0.2;
controls.maxDistance = 1.8;
controls.maxPolarAngle = Math.PI * 0.49;

scene.add(new THREE.HemisphereLight(0xffffff, 0xb9b4aa, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 2.2);
key.position.set(0.5, -0.4, 1.2);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -0.4, right: 0.4, top: 0.4, bottom: -0.4, near: 0.1, far: 3 });
key.shadow.bias = -0.0005;
scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.6);
fill.position.set(-0.6, 0.5, 0.8);
scene.add(fill);

const matName = (i) => (i >= 0 ? mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL.value, i) : null);
const geomName = (i) => mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM.value, i) || "";
const MESH = mujoco.mjtGeom.mjGEOM_MESH.value;
const BOX = mujoco.mjtGeom.mjGEOM_BOX.value;
const PLANE = mujoco.mjtGeom.mjGEOM_PLANE.value;

const materials = {
  white: new THREE.MeshStandardMaterial({ color: 0xf1efe9, roughness: 0.55 }),
  black: new THREE.MeshStandardMaterial({ color: 0x2b2c30, roughness: 0.45 }),
  cube: new THREE.MeshStandardMaterial({ color: 0xd9412f, roughness: 0.5 }),
};
const texLoader = new THREE.TextureLoader();
function markerMaterial(k) {
  const blob = new Blob([files[`assets/id${k}.png`]], { type: "image/png" });
  const tex = texLoader.load(URL.createObjectURL(blob));
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.NearestFilter;
  return new THREE.MeshStandardMaterial({ map: tex, roughness: 0.8, polygonOffset: true, polygonOffsetFactor: -2 });
}

function meshGeometry(mid) {
  const va = model.mesh_vertadr[mid], vn = model.mesh_vertnum[mid];
  const fa = model.mesh_faceadr[mid], fn = model.mesh_facenum[mid];
  const vert = model.mesh_vert, face = model.mesh_face;
  const pos = new Float32Array(fn * 9);
  const hasUV = model.mesh_texcoordnum[mid] > 0;
  const uv = hasUV ? new Float32Array(fn * 6) : null;
  const ta = model.mesh_texcoordadr[mid];
  const tc = hasUV ? model.mesh_texcoord : null, ftc = hasUV ? model.mesh_facetexcoord : null;
  for (let f = 0; f < fn; f++) {
    for (let c = 0; c < 3; c++) {
      const v = va + face[3 * (fa + f) + c];
      pos.set([vert[3 * v], vert[3 * v + 1], vert[3 * v + 2]], 9 * f + 3 * c);
      if (hasUV) {
        const t = ta + ftc[3 * (fa + f) + c];
        uv.set([tc[2 * t], 1 - tc[2 * t + 1]], 6 * f + 2 * c);
      }
    }
  }
  void vn;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  if (hasUV) g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.computeVertexNormals();
  return g;
}

const drawn = [];   // [geom id, Object3D]
for (let g = 0; g < model.ngeom; g++) {
  const type = model.geom_type[g], group = model.geom_group[g];
  const name = geomName(g), mat = matName(model.geom_matid[g]);
  let obj = null;
  if (type === MESH && (group === 1 || group === 2)) {
    const m = mat?.startsWith("aruco") ? markerMaterial(Number(mat[5])) : materials[mat] || materials.white;
    obj = new THREE.Mesh(meshGeometry(model.geom_dataid[g]), m);
    obj.castShadow = !mat?.startsWith("aruco");
  } else if (type === BOX && name === "cube") {
    const s = model.geom_size;
    obj = new THREE.Mesh(new THREE.BoxGeometry(2 * s[3 * g], 2 * s[3 * g + 1], 2 * s[3 * g + 2]), materials.cube);
    obj.castShadow = true;
  } else if (type === PLANE) {
    obj = makeTable();
  }
  if (!obj) continue;
  obj.matrixAutoUpdate = false;
  scene.add(obj);
  drawn.push([g, obj]);
}

function makeTable() {
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const x = c.getContext("2d");
  x.fillStyle = "#d9d6cf"; x.fillRect(0, 0, 512, 512);
  x.strokeStyle = "rgba(0,0,0,0.07)"; x.lineWidth = 2;
  for (let i = 0; i <= 512; i += 64) {
    x.beginPath(); x.moveTo(i, 0); x.lineTo(i, 512); x.stroke();
    x.beginPath(); x.moveTo(0, i); x.lineTo(512, i); x.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 8);      // 5 cm squares on a 2.4 m table
  tex.colorSpace = THREE.SRGBColorSpace;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2.4, 2.4),
    new THREE.MeshStandardMaterial({ map: tex, roughness: 0.9 }));
  mesh.receiveShadow = true;
  mesh.userData.table = true;
  return mesh;
}

const tmp = new THREE.Matrix4();
function syncPoses() {
  const xp = sim.data.geom_xpos, xm = sim.data.geom_xmat;
  for (const [g, obj] of drawn) {
    const p = 3 * g, r = 9 * g;
    tmp.set(xm[r], xm[r + 1], xm[r + 2], xp[p],
      xm[r + 3], xm[r + 4], xm[r + 5], xp[p + 1],
      xm[r + 6], xm[r + 7], xm[r + 8], xp[p + 2],
      0, 0, 0, 1);
    obj.matrix.copy(tmp);
    obj.matrixWorldNeedsUpdate = true;
  }
}

// ---- table overlay: training spawn region and benchmark positions
const tableZ = model.geom_pos[3 * sim.tableGid + 2];
{
  const [r0, r1] = cfg.spawn_radius, [a0, a1] = cfg.spawn_angle;
  const region = new THREE.Mesh(
    new THREE.RingGeometry(r0, r1, 48, 1, a0, a1 - a0),
    new THREE.MeshBasicMaterial({ color: 0x2f6fde, transparent: true, opacity: 0.14, depthWrite: false }));
  region.position.z = tableZ + 0.0004;
  scene.add(region);
  const colors = { good: 0x2e8b57, mid: 0xd89b26, bad: 0xc0392b };
  for (const cell of cfg.benchmark.grid) {
    const n = cell.trials.filter((t) => t.success).length;
    const kind = n === cell.trials.length ? "good" : n >= cell.trials.length / 2 ? "mid" : "bad";
    const dot = new THREE.Mesh(new THREE.CircleGeometry(0.0035, 16),
      new THREE.MeshBasicMaterial({ color: colors[kind], depthWrite: false }));
    dot.position.set(cell.x, cell.y, tableZ + 0.0006);
    scene.add(dot);
  }
  const { successes, trials } = cfg.benchmark;
  $("rate").textContent = `${(100 * successes / trials).toFixed(1)}%`;
}

// ghost cube that follows the pointer over the table
const ghost = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.03, 0.03),
  new THREE.MeshBasicMaterial({ color: 0xd9412f, transparent: true, opacity: 0.3, depthWrite: false }));
ghost.visible = false;
scene.add(ghost);

// ------------------------------------------------------------------ run loop
const R_MIN = 0.12, R_MAX = 0.33;
let speed = 1;
let running = false;
let substepsLeft = 0;
let acc = 0;
let lastCube = null;
let history = [];
let session = { runs: 0, lifts: 0 };
let counted = false;

function clampPlacement(x, y) {
  const r = Math.hypot(x, y);
  const k = Math.min(Math.max(r, R_MIN), R_MAX) / (r || 1);
  return [x * k, y * k];
}

function start(x, y, yawDeg = Number($("yaw").value)) {
  [x, y] = clampPlacement(x, y);
  lastCube = [x, y, (yawDeg * Math.PI) / 180];
  sim.reset({ cube: lastCube });
  history = [0];
  substepsLeft = 0;
  acc = 0;
  running = true;
  counted = false;
  $("hint").classList.add("faded");
  syncPoses();
  updateHud();
}

function randomSpot() {
  const [r0, r1] = cfg.spawn_radius, [a0, a1] = cfg.spawn_angle;
  const r = r0 + Math.random() * (r1 - r0), a = a0 + Math.random() * (a1 - a0);
  $("yaw").value = Math.round(-45 + Math.random() * 90);
  $("yaw-out").textContent = `${$("yaw").value}°`;
  start(r * Math.cos(a), r * Math.sin(a));
}

const physicsDt = model.opt.timestep;
function advance(dtSeconds) {
  if (!running) return;
  acc += dtSeconds * speed;
  let budget = 400;   // substeps per frame, so a background tab can't stall on return
  while (acc >= physicsDt && budget-- > 0) {
    if (substepsLeft === 0) {
      if (sim.done) { finish(); return; }
      sim.stepBegin(sim.policy.act(sim.obs()));
      substepsLeft = cfg.n_substeps;
    }
    sim.substep();
    acc -= physicsDt;
    if (--substepsLeft === 0) {
      sim.stepEnd();
      history.push(sim.info.height * 1000);
      if (sim.done) { finish(); return; }
    }
  }
  if (budget <= 0) acc = 0;
}

function finish() {
  running = false;
  if (!counted) {
    counted = true;
    session.runs += 1;
    if (sim.everSuccess) session.lifts += 1;
    $("session").textContent = `${session.lifts} / ${session.runs}`;
  }
  updateHud();
}

function phase() {
  const h = sim.info.height * 1000;
  if (sim.everSuccess) return ["Held lift", "ok"];
  if (sim.done) return [h > 20 ? "Dropped" : "Missed", "bad"];
  if (!running && sim.t === 0) return ["Ready", ""];
  if (sim.info.grasped) return [h > 5 ? "Lifting" : "Grasping", "live"];
  return ["Reaching", "live"];
}

function updateHud() {
  const [label, cls] = phase();
  const pill = $("phase");
  pill.textContent = label;
  pill.className = `pill ${cls}`;
  const h = Math.max(0, sim.info.height * 1000);
  $("readout").textContent = `${(sim.t / cfg.control_hz).toFixed(2)} s · cube +${h.toFixed(0)} mm`;
  if (lastCube) {
    const [x, y, yaw] = lastCube;
    $("facts").innerHTML = `
      <dt>Cube distance</dt><dd>${(Math.hypot(x, y) * 100).toFixed(1)} cm</dd>
      <dt>Cube bearing</dt><dd>${((Math.atan2(y, x) + Math.PI / 2) * 180 / Math.PI).toFixed(1)}° off centre</dd>
      <dt>Cube yaw</dt><dd>${(yaw * 180 / Math.PI).toFixed(0)}°</dd>
      <dt>Command delay</dt><dd>${sim.delay * 50} ms</dd>
      <dt>Control steps</dt><dd>${sim.t} of ${cfg.max_steps}</dd>`;
  }
  drawChart();
}

function drawChart() {
  const W = 600, H = 110, pad = 6, top = 130;   // mm at the top of the chart
  const y = (mm) => H - pad - (Math.max(-5, Math.min(top, mm)) / top) * (H - 2 * pad);
  const x = (i) => (i / cfg.max_steps) * W;
  const target = cfg.lift_height * 1000;
  const pts = history.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  $("chart").innerHTML = `
    <line x1="0" x2="${W}" y1="${y(target)}" y2="${y(target)}" class="target"/>
    <text x="${W - 4}" y="${y(target) - 4}" class="label" text-anchor="end">80 mm target</text>
    <line x1="0" x2="${W}" y1="${y(0)}" y2="${y(0)}" class="base"/>
    <polyline points="${pts}" class="trace ${sim.everSuccess ? "ok" : ""}"/>
    <text x="4" y="14" class="label">cube height</text>`;
}

// ------------------------------------------------------------------ input
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
const tablePlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -tableZ);
function tablePoint(ev) {
  const rect = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const p = new THREE.Vector3();
  return raycaster.ray.intersectPlane(tablePlane, p) ? p : null;
}
let down = null;
renderer.domElement.addEventListener("pointerdown", (ev) => { down = [ev.clientX, ev.clientY]; });
renderer.domElement.addEventListener("pointerup", (ev) => {
  if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 5) return;
  const p = tablePoint(ev);
  if (p) start(p.x, p.y);
});
renderer.domElement.addEventListener("pointermove", (ev) => {
  const p = tablePoint(ev);
  ghost.visible = !!p && !running;
  if (p) {
    const [x, y] = clampPlacement(p.x, p.y);
    ghost.position.set(x, y, tableZ + 0.015);
    ghost.rotation.z = (Number($("yaw").value) * Math.PI) / 180;
  }
});
renderer.domElement.addEventListener("pointerleave", () => { ghost.visible = false; });

$("random").addEventListener("click", randomSpot);
$("again").addEventListener("click", () => lastCube && start(lastCube[0], lastCube[1]));
$("yaw").addEventListener("input", () => { $("yaw-out").textContent = `${$("yaw").value}°`; });
$("speed").addEventListener("change", () => { speed = Number($("speed").value); });

function resize() {
  const { width, height } = stage.getBoundingClientRect();
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(stage);
resize();

// benchmark heatmap: rows are distance from the base, columns bearing
{
  const grid = cfg.benchmark.grid;
  const radii = [...new Set(grid.map((c) => c.r.toFixed(4)))].sort();
  const thetas = [...new Set(grid.map((c) => c.theta.toFixed(4)))].sort((a, b) => b - a);
  const el = $("heatmap");
  const head = document.createElement("div");
  head.className = "hm-head";
  head.innerHTML = `<span>far</span><span>${grid[0].trials.length} yaws per cell</span>`;
  el.append(head);
  const table = document.createElement("div");
  table.className = "hm-grid";
  for (const r of [...radii].reverse()) {
    for (const t of thetas) {
      const cell = grid.find((c) => c.r.toFixed(4) === r && c.theta.toFixed(4) === t);
      const n = cell.trials.filter((x) => x.success).length;
      const b = document.createElement("button");
      b.type = "button";
      b.className = "hm-cell";
      const p = n / cell.trials.length;
      b.classList.add(p === 1 ? "l3" : p >= 2 / 3 ? "l2" : p >= 0.5 ? "l1" : "l0");
      b.textContent = `${n}/${cell.trials.length}`;
      b.title = `${(cell.r * 100).toFixed(1)} cm from the base, ${((cell.theta + Math.PI / 2) * 180 / Math.PI).toFixed(1)}° off centre`;
      b.addEventListener("click", () => {
        start(cell.x, cell.y);
        stage.scrollIntoView({ behavior: "smooth", block: "center" });
      });
      table.append(b);
    }
  }
  el.append(table);
  const foot = document.createElement("div");
  foot.className = "hm-head";
  foot.innerHTML = `<span>near · arm base below</span><span>${cfg.benchmark.successes} of ${cfg.benchmark.trials} lifted</span>`;
  el.append(foot);
}

// hardware video: shown only when the file is deployed
fetch("media/hardware.mp4", { method: "HEAD" }).then((r) => {
  if (r.ok && (r.headers.get("content-type") || "").startsWith("video")) $("hardware").hidden = false;
}).catch(() => {});

// ------------------------------------------------------------------ go
$("loading").remove();
const centre = cfg.benchmark.grid[12];
start(centre.x, centre.y, 0);
// ?at=N fast-forwards N control steps (for screenshots and debugging).
const at = Number(new URLSearchParams(location.search).get("at")) || 0;
for (let i = 0; i < at && !sim.done; i++) { sim.tick(); history.push(sim.info.height * 1000); }
if (at) { running = !sim.done; if (sim.done) finish(); }

let last = performance.now();
let hudTimer = 0;
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  advance(dt);
  syncPoses();
  hudTimer += dt;
  if (hudTimer > 0.1 || !running) { updateHud(); hudTimer = 0; }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
window.__so101 = { sim, start };
