"""Sanity checks of the Brownian noise added to NanoEnv (run from the repo root: python check_noise.py).

 1. noise off  -> bit-identical to the original environment (same obs, rewards, flags) on random actions
 2. the noise generator is separate from the world's: same world/start/goal whatever noise_seed / D
 3. rotational diffusion: Var(heading kick per step) = 2 D_rot dt
 4. translational diffusion: Var(displacement per step, per axis) = 2 D_trans dt  (free space, v = 0)
 5. reproducibility: same noise_seed -> same trajectory; different noise_seed -> different one
 6. heading_obs: "true" shows the real heading; "dead_reckoning" shows the integral of the commanded turns,
    drifts from the real one, and the PHYSICS is identical in both variants (same actions -> same trajectory)
"""
import sys, os, json, subprocess, importlib, numpy as np
from nanogoal_rl import env as E

# Check 1 needs the ORIGINAL (noise-free) env.py: given as the first argument, else taken from git HEAD
# (so run it BEFORE committing the noise patch, or pass the path of the old file).
_orig_path = os.path.join(os.path.dirname(E.__file__), "_env_orig.py")
O = None
try:
    src = open(sys.argv[1]).read() if len(sys.argv) > 1 else subprocess.check_output(
        ["git", "show", "HEAD:nanogoal_rl/env.py"], stderr=subprocess.DEVNULL).decode()
    if "heading_obs" not in src:                      # HEAD already contains the patch -> nothing to compare with
        open(_orig_path, "w").write(src)
        O = importlib.import_module("nanogoal_rl._env_orig")
except Exception:
    O = None
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

HARD = json.load(open("seeds.json"))["hard"]   # only the seeds of seeds.json are guaranteed to give a valid episode
SEEDS = [183, 1296, 4242, 6568]
rng = np.random.default_rng(0)
acts = rng.uniform(-1, 1, size=(300, 2)).astype(np.float32)

# 1 ------------------------------------------------------------------------------------------
if O is not None:
    same = True
    for s in SEEDS:
        a, b = E.NanoEnv(), O.NanoEnv()
        oa, _ = a.reset(seed=s); ob, _ = b.reset(seed=s)
        for t in range(300):
            ra = a.step(acts[t]); rb = b.step(acts[t])
            for k in oa: same &= np.array_equal(ra[0][k], rb[0][k])
            same &= (ra[1] == rb[1]) and (ra[2] == rb[2]) and (ra[3] == rb[3])
            if ra[2] or ra[3]: break
    check("1. noise off == original env (obs, reward, flags)", same)
else:
    print("SKIP 1 (no original env.py: pass its path as argument, or run it before committing the patch)")

# 2 ------------------------------------------------------------------------------------------
w = []
for kw in [dict(), dict(D_trans=0.5, D_rot=1.0), dict(D_rot=2.0, heading_obs="dead_reckoning")]:
    e = E.NanoEnv(**kw); e.reset(seed=1296, options={"noise_seed": 5})
    w.append((e._agent_location.copy(), e._target_location.copy(), e._vessel_topology.copy(), e._orientation))
check("2. world/start/goal independent of the noise settings",
      all(np.array_equal(w[0][i], w[j][i]) for j in (1, 2) for i in range(4)))

# 3 + 4 --------------------------------------------------------------------------------------
dt = 0.05
for D_rot in (0.2, 1.0):
    e = E.NanoEnv(D_rot=D_rot, noise_seed=1); e.reset(seed=4242)
    kicks = []
    e._velocity = 0.0
    for _ in range(4000):
        th0 = e._orientation
        e.step(np.array([-1.0, 0.0], dtype=np.float32))   # dv=-1 keeps v at 0, dtheta = 0 -> only the kick moves the heading
        kicks.append((e._orientation - th0 + np.pi) % (2 * np.pi) - np.pi)
        if e._time > 1e3: break
    v = np.var(kicks); check(f"3. Var(heading kick) = 2 D_rot dt  (D_rot={D_rot})", abs(v / (2 * D_rot * dt) - 1) < 0.07, f"{v:.5f} vs {2*D_rot*dt:.5f}")
for D_t in (0.05, 0.5):
    steps = []
    for ep in range(30):
        e = E.NanoEnv(D_trans=D_t); e.reset(seed=HARD[ep], options={"noise_seed": ep})
        e._vessel_topology[:] = 0                 # free space: no wall interferes with the diffusion
        e._velocity = 0.0
        for _ in range(60):
            p0 = e._agent_location.copy()
            e.step(np.array([-1.0, 0.0], dtype=np.float32))
            steps.append(e._agent_location - p0 - 0.5 * np.array([1.4, 1.1]) * dt)   # remove the deterministic blood drift
    steps = np.array(steps); v = steps.var(axis=0)
    check(f"4. Var(displacement/axis) = 2 D_trans dt  (D_trans={D_t})", np.all(np.abs(v / (2 * D_t * dt) - 1) < 0.1), f"{v.round(5)} vs {2*D_t*dt:.5f}")

# 5 + 6 --------------------------------------------------------------------------------------
def run(seed, noise_seed, **kw):
    e = E.NanoEnv(D_trans=0.1, D_rot=0.8, **kw); e.reset(seed=seed, options={"noise_seed": noise_seed})
    pos, obs_h, true_h = [], [], []
    for t in range(200):
        o, r, te, tr, info = e.step(acts[t]); pos.append(e._agent_location.copy())
        obs_h.append(np.arctan2(o["mvt"][1], -o["mvt"][2])); true_h.append(e._orientation)
        if te or tr: break
    return np.array(pos), np.array(obs_h), np.array(true_h)
p1, *_ = run(1296, 7); p2, *_ = run(1296, 7); p3, *_ = run(1296, 8)
n = min(len(p1), len(p2), len(p3))
check("5. same noise_seed -> same trajectory", np.array_equal(p1[:n], p2[:n]))
check("5. other noise_seed -> other trajectory", not np.allclose(p1[:n], p3[:n]))
pa, oa, ta = run(1296, 7, heading_obs="true")
pb, ob, tb = run(1296, 7, heading_obs="dead_reckoning")
n = min(len(pa), len(pb))
check("6. physics identical in both variants (same actions, same noise)", np.allclose(pa[:n], pb[:n]) and np.allclose(ta[:n], tb[:n]))
wrapd = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
check("6. heading_obs='true': observed heading == real heading", np.allclose(wrapd(oa[:n] - ta[:n]), 0, atol=1e-5))
err = np.abs(wrapd(ob[:n] - tb[:n]))
check("6. heading_obs='dead_reckoning': observed heading drifts from the real one", err[-1] > 0.05 and err[0] < 0.6, f"|err| first {err[0]:.3f}, last {err[-1]:.3f} rad")
e0 = E.NanoEnv(D_trans=0.1, heading_obs="dead_reckoning"); e0.reset(seed=1296)
errs = [abs(e0.step(acts[t])[4]["heading_error"]) for t in range(100)]
check("6. dead_reckoning without rotational noise: no drift", max(errs) < 1e-5, f"max {max(errs):.1e}")
if os.path.exists(_orig_path):
    os.remove(_orig_path)
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED"); sys.exit(0 if ok else 1)
