// Live port of SO101LiftEnv (benchmark settings) and CB's actor network.
// Shared by the page (app.js) and the port check (test_port.js).
//
// Mirrors so101_lift/sim/lift_env.py with DR off, zero load, floor_clamp on and
// the privileged cube estimate latched at reset. The plant (fitted gains,
// friction, deploy joint limits, lowered table) is baked into sim/scene.xml by
// scripts/web/export_demo.py, so only the control loop lives here.

export const SIM_FILES = [
  "scene.xml", "config.json", "policy.json", "policy.bin",
];

const MESHES = [
  "Base", "Base_Motor", "Fixed_Jaw", "Fixed_Jaw_Collision_1", "Fixed_Jaw_Collision_2",
  "Fixed_Jaw_Motor", "Lower_Arm", "Lower_Arm_Motor", "Moving_Jaw", "Moving_Jaw_Collision_1",
  "Moving_Jaw_Collision_2", "Moving_Jaw_Collision_3", "Rotation_Pitch", "Rotation_Pitch_Motor",
  "Upper_Arm", "Upper_Arm_Motor", "Wrist_Pitch_Roll", "Wrist_Pitch_Roll_Motor",
];
export const ASSET_FILES = [
  ...MESHES.map((m) => `assets/${m}.stl`),
  ...[0, 1, 2, 3, 4, 5].map((k) => `assets/id${k}.png`),
];

// ---------------------------------------------------------------- policy
export class Policy {
  constructor(meta, buffer) {
    const f = new Float32Array(buffer);
    let o = 0;
    this.layers = meta.layers.map(({ out, inp }) => {
      const W = f.subarray(o, o + out * inp); o += out * inp;
      const b = f.subarray(o, o + out); o += out;
      return { W, b, out, inp, y: new Float32Array(out) };
    });
    this.mean = Float32Array.from(meta.obs_mean);
    this.std = Float32Array.from(meta.obs_var, (v) => Math.sqrt(v + meta.epsilon));
    this.clip = meta.clip_obs;
    this.x = new Float32Array(meta.layers[0].inp);
  }

  // Deterministic action: the Gaussian mean, clipped to the action box.
  act(obs) {
    const x = this.x;
    for (let i = 0; i < x.length; i++) {
      const z = (obs[i] - this.mean[i]) / this.std[i];
      x[i] = Math.max(-this.clip, Math.min(this.clip, z));
    }
    let h = x;
    this.layers.forEach((L, li) => {
      const last = li === this.layers.length - 1;
      for (let r = 0; r < L.out; r++) {
        let s = L.b[r];
        const row = r * L.inp;
        for (let c = 0; c < L.inp; c++) s += L.W[row + c] * h[c];
        L.y[r] = last ? s : Math.tanh(s);
      }
      h = L.y;
    });
    return Array.from(h, (v) => Math.max(-1, Math.min(1, v)));
  }
}

// ---------------------------------------------------------------- env
export class LiftSim {
  // files: { "scene.xml": string, "config.json": string, "policy.json": string,
  //          "policy.bin": ArrayBuffer, "assets/...": Uint8Array }
  constructor(mujoco, files) {
    this.mj = mujoco;
    const FS = mujoco.FS;
    try { FS.mkdir("/so101"); } catch { /* exists */ }
    try { FS.mkdir("/so101/assets"); } catch { /* exists */ }
    for (const p of ASSET_FILES) FS.writeFile(`/so101/${p}`, files[p]);
    FS.writeFile("/so101/scene.xml", files["scene.xml"]);

    this.cfg = JSON.parse(files["config.json"]);
    this.policy = new Policy(JSON.parse(files["policy.json"]), files["policy.bin"]);
    this.model = mujoco.MjModel.from_xml_path("/so101/scene.xml");
    this.data = new mujoco.MjData(this.model);
    this.scratch = new mujoco.MjData(this.model);
    this.forceBuf = new mujoco.DoubleBuffer(6);

    const m = this.model;
    const OBJ = mujoco.mjtObj;
    const id = (type, name) => {
      const i = mujoco.mj_name2id(m, type.value, name);
      if (i < 0) throw new Error(`missing ${name}`);
      return i;
    };
    const jid = this.cfg.joints.map((n) => id(OBJ.mjOBJ_JOINT, n));
    this.aid = this.cfg.joints.map((n) => id(OBJ.mjOBJ_ACTUATOR, n));
    this.qadr = jid.map((j) => m.jnt_qposadr[j]);
    this.dadr = jid.map((j) => m.jnt_dofadr[j]);
    this.cubeGid = id(OBJ.mjOBJ_GEOM, "cube");
    this.tableGid = id(OBJ.mjOBJ_GEOM, "table");
    this.fixedPads = [1, 2, 3, 4].map((i) => id(OBJ.mjOBJ_GEOM, `fixed_jaw_pad_${i}`));
    this.movingPads = [1, 2, 3, 4].map((i) => id(OBJ.mjOBJ_GEOM, `moving_jaw_pad_${i}`));
    this.cubeBid = id(OBJ.mjOBJ_BODY, "cube");
    this.cubeQadr = m.jnt_qposadr[id(OBJ.mjOBJ_JOINT, "cube_free")];
    this.geomBody = Int32Array.from(m.geom_bodyid);
    this.baseGeoms = new Set();
    for (let g = 0; g < m.ngeom; g++) {
      const b = this.geomBody[g];
      const name = (mujoco.mj_id2name(m, OBJ.mjOBJ_BODY.value, b) || "").toLowerCase();
      if (["base", "rotation_pitch", "world"].includes(name)) this.baseGeoms.add(g);
    }
    this.jlim = this.cfg.jlim;
    this.done = true;
  }

  // ---- helpers
  clampJ(q) { return q.map((v, k) => Math.max(this.jlim[k][0], Math.min(this.jlim[k][1], v))); }

  cubePos() {
    const x = this.data.xpos, b = 3 * this.cubeBid;
    return [x[b], x[b + 1], x[b + 2]];
  }

  cubeYaw() {
    const R = this.data.xmat, b = 9 * this.cubeBid;
    const yaw = Math.atan2(R[b + 3], R[b]);
    const p = Math.PI;
    return ((((yaw + p / 4) % (p / 2)) + p / 2) % (p / 2)) - p / 4;   // Python-style modulo
  }

  padMid(d) {
    const x = d.geom_xpos, a = 3 * this.fixedPads[2], c = 3 * this.movingPads[2];
    return [0.5 * (x[a] + x[c]), 0.5 * (x[a + 1] + x[c + 1]), 0.5 * (x[a + 2] + x[c + 2])];
  }

  // ---- gym API
  // cube: [x, y, yaw]; q0 and delay default to the env's random draws.
  reset({ cube, q0 = null, delay = null, rng = Math.random } = {}) {
    const { mj, model: m, data: d, cfg } = this;
    mj.mj_resetData(m, d);
    if (!q0) {
      const g = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
      q0 = this.clampJ(cfg.home.map((h) => h + cfg.home_noise * g()));
    }
    if (delay === null) {
      const [lo, hi] = cfg.action_delay_steps;
      delay = lo + Math.floor(rng() * (hi - lo + 1));
    }
    const qpos = d.qpos, ctrl = d.ctrl;
    this.qadr.forEach((a, k) => { qpos[a] = q0[k]; });
    this.aid.forEach((a, k) => { ctrl[a] = q0[k]; });
    this.target = q0.slice();
    const [x, y, yaw] = cube, s = this.cubeQadr;
    const pose = [x, y, cfg.cube_z, Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)];
    pose.forEach((v, i) => { qpos[s + i] = v; });
    mj.mj_forward(m, d);
    this.t = 0;
    this.hold = 0;
    this.everSuccess = false;
    this.delay = delay;
    this.queue = Array.from({ length: delay }, () => q0.slice());
    this.z0 = this.cubePos()[2];
    this.cubeEst = this.cubePos();
    this.yawEst = this.cubeYaw();
    this.done = false;
    this.info = { height: 0, grasped: false, success: false };
    return this.obs();
  }

  obs() {
    const d = this.data, qpos = d.qpos, qvel = d.qvel;
    const q = this.qadr.map((a) => qpos[a]);
    const qd = this.dadr.map((a) => qvel[a] * this.cfg.qd_scale);
    const ee = this.padMid(d);
    const c = this.cubeEst;
    const [lo, hi] = this.jlim[5];
    return Float64Array.from([
      ...q, ...qd, 0, 0, 0, 0, 0, 0, ...ee, ...c,
      c[0] - ee[0], c[1] - ee[1], c[2] - ee[2],
      (q[5] - lo) / (hi - lo), Math.sin(this.yawEst), Math.cos(this.yawEst),
    ]);
  }

  // Would commanding joint pose q self-collide or plunge a link into the table?
  targetBlocked(q) {
    const { mj, model: m, scratch: d } = this;
    const qpos = d.qpos;
    this.qadr.forEach((a, k) => { qpos[a] = q[k]; });
    mj.mj_forward(m, d);
    const pen = this.cfg.floor_pen_m;
    const con = d.contact;
    try {
      for (let i = 0, n = d.ncon; i < n; i++) {
        const c = con.get(i);
        const g1 = c.geom1, g2 = c.geom2, dist = c.dist;
        c.delete();
        if (g1 === this.cubeGid || g2 === this.cubeGid) continue;
        if (g1 === this.tableGid || g2 === this.tableGid) {
          const other = g1 === this.tableGid ? g2 : g1;
          if (this.baseGeoms.has(other)) continue;
          if (dist < -pen) return true;
          continue;
        }
        if (dist < 0.003 && this.geomBody[g1] !== this.geomBody[g2]) return true;
      }
    } finally { con.delete(); }
    return false;
  }

  guardedTarget(delta) {
    const step = (dl) => this.clampJ(this.target.map((v, k) => v + dl[k]));
    const cand = step(delta);
    if (!this.targetBlocked(cand)) return cand;
    const arm = delta.slice();
    for (const f of [0.66, 0.33]) {
      for (let k = 0; k < 5; k++) arm[k] = delta[k] * f;
      const trial = step(arm);
      if (!this.targetBlocked(trial)) return trial;
    }
    for (let k = 0; k < 5; k++) arm[k] = 0;
    return step(arm);
  }

  graspState() {
    const { mj, model: m, data: d, cfg } = this;
    const fn = [0, 0, 0], mn = [0, 0, 0];
    let ff = 0, mf = 0;
    const con = d.contact;
    try {
      for (let i = 0, n = d.ncon; i < n; i++) {
        const c = con.get(i);
        const g1 = c.geom1, g2 = c.geom2;
        const frame = Array.from(c.frame).slice(0, 3);
        c.delete();
        if (g1 !== this.cubeGid && g2 !== this.cubeGid) continue;
        const other = g1 === this.cubeGid ? g2 : g1;
        const fixed = this.fixedPads.includes(other);
        if (!fixed && !this.movingPads.includes(other)) continue;
        mj.mj_contactForce(m, d, i, this.forceBuf);
        const f = this.forceBuf.GetView()[0];
        if (f <= 0) continue;
        const sgn = g1 === this.cubeGid ? -1 : 1;
        const acc = fixed ? fn : mn;
        for (let k = 0; k < 3; k++) acc[k] += f * sgn * frame[k];
        if (fixed) ff += f; else mf += f;
      }
    } finally { con.delete(); }
    const thr = cfg.grasp_force_threshold;
    if (ff < thr || mf < thr) return false;
    const na = Math.hypot(...fn) || 1e-9, nb = Math.hypot(...mn) || 1e-9;
    const dot = (fn[0] * mn[0] + fn[1] * mn[1] + fn[2] * mn[2]) / (na * nb);
    return dot <= -cfg.grasp_opposing_normal_threshold;
  }

  // A control step is split so a renderer can spread the substeps over frames:
  // stepBegin(action) sets the command, substep() advances physics once
  // (cfg.n_substeps times per step), stepEnd() scores the result.
  stepBegin(action) {
    const { data: d, cfg } = this;
    const a = action.map((v) => Math.max(-1, Math.min(1, v)));
    const delta = a.map((v, k) => {
      const dl = v * cfg.max_delta_rad;
      return Math.abs(dl) < cfg.backlash_rad[k] ? 0 : dl;
    });
    this.target = this.guardedTarget(delta);
    this.queue.push(this.target.slice());
    const cmd = this.queue.shift();
    const ctrl = d.ctrl;
    this.aid.forEach((id, k) => { ctrl[id] = cmd[k]; });
  }

  substep() { this.mj.mj_step(this.model, this.data); }

  stepEnd() {
    const { cfg } = this;
    this.t += 1;
    const cube = this.cubePos();
    const height = cube[2] - this.z0;
    const grasped = this.graspState();
    const success = grasped && height > cfg.lift_height;
    this.hold = success ? this.hold + 1 : 0;
    let terminated = this.hold >= cfg.success_hold_steps;
    if (terminated) this.everSuccess = true;
    if (Math.hypot(cube[0], cube[1]) > 0.42 || cube[2] < -0.05) terminated = true;
    const truncated = this.t >= cfg.max_steps;
    this.done = terminated || truncated;
    this.info = { height, grasped, success: this.everSuccess };
    return this.obs();
  }

  step(action) {
    this.stepBegin(action);
    for (let i = 0; i < this.cfg.n_substeps; i++) this.substep();
    return this.stepEnd();
  }

  // One control step of the learned policy.
  tick() {
    return this.step(this.policy.act(this.obs()));
  }
}
