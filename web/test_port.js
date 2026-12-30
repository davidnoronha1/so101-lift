// Check the JS port against rollouts recorded in Python (sim/reference.json).
//   bun web/test_port.js <path to @mujoco/mujoco package dir>
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { LiftSim, SIM_FILES, ASSET_FILES } from "./sim.js";

const pkg = process.argv[2];
const loadMujoco = (await import(join(pkg, "mujoco.js"))).default;
const mujoco = await loadMujoco();
const dir = join(import.meta.dir, "sim");
const files = {};
for (const f of SIM_FILES) files[f] = f.endsWith(".bin") ? readFileSync(join(dir, f)).buffer : readFileSync(join(dir, f), "utf8");
for (const f of ASSET_FILES) files[f] = new Uint8Array(readFileSync(join(dir, f)));
const sim = new LiftSim(mujoco, files);
const refs = JSON.parse(readFileSync(join(dir, "reference.json"), "utf8"));

const maxAbs = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const yawOf = (q) => 2 * Math.atan2(q[6], q[3]);
let ok = true;
for (const [i, r] of refs.entries()) {
  const cube = [r.cube[0], r.cube[1], yawOf(r.cube)];
  // 1. observation and action at reset
  const o0 = sim.reset({ cube, q0: r.q0, delay: r.delay });
  const eObs = maxAbs(Array.from(o0), r.obs[0]);
  const eAct = maxAbs(sim.policy.act(r.obs[0]), r.actions[0]);
  // 2. open loop: Python's actions through the JS step -> plant + guard + delay
  sim.reset({ cube, q0: r.q0, delay: r.delay });
  let eQ = 0, eQ20 = 0;
  r.actions.forEach((a, t) => {
    sim.step(a);
    const e = maxAbs(Array.from(sim.data.qpos), r.qpos[t]);
    eQ = Math.max(eQ, e);
    if (t < 20) eQ20 = Math.max(eQ20, e);
  });
  // 3. closed loop: JS policy drives the JS sim
  sim.reset({ cube, q0: r.q0, delay: r.delay });
  while (!sim.done) sim.tick();
  const lift = sim.info.height * 1000;
  console.log(`trial ${i}: obs ${eObs.toExponential(1)} act ${eAct.toExponential(1)} ` +
    `qpos(20 steps) ${eQ20.toExponential(1)} qpos(all) ${eQ.toExponential(1)} | ` +
    `py ${r.success ? "lift" : "fail"} ${r.lift_mm.toFixed(0)}mm/${r.steps} js ${sim.everSuccess ? "lift" : "fail"} ${lift.toFixed(0)}mm/${sim.t}`);
  if (eObs > 1e-4 || eAct > 1e-3) ok = false;
}
console.log(ok ? "PORT OK" : "PORT MISMATCH");
