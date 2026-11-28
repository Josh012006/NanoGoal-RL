# Evaluates policies and classical controllers on the same test seeds, with or without Brownian noise.
#
#   python eval_agents.py --agents greedy potential bug2 run_tumble oracle rl:models/ppo_lstm_hard.zip \
#          --split hard --n 500 --D_rot 0.5 --heading_obs dead_reckoning --noise_seeds 3 --workers 2
#
# An agent is either one of nanogoal_rl.baselines.BASELINES or "rl:<path to a RecurrentPPO .zip>" (deterministic).
# The test seeds are the held-out ones of eval.py / replay (same 99999 / 77777 construction), shuffled with 24680.
# Each (world seed, noise seed k) is played by every agent: the noise stream is the same, so agents are paired.
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--agents", nargs="+", required=True)
p.add_argument("--split", choices=["easy", "medium", "hard"], default="hard")
p.add_argument("--n", type=int, default=500, help="number of test world seeds (first n of the shuffled test set)")
p.add_argument("--D_trans", type=float, default=0.0, help="translational diffusion (cells^2/s)")
p.add_argument("--D_rot", type=float, default=0.0, help="rotational diffusion (rad^2/s)")
p.add_argument("--heading_obs", choices=["true", "dead_reckoning"], default="true")
p.add_argument("--noise_seeds", type=int, default=1, help="noise realisations per world seed (noise_seed = 0..k-1)")
p.add_argument("--workers", type=int, default=2)
p.add_argument("--out", default=None, help="JSON file for the per-episode results (default results/agents/<auto name>.json)")
args = p.parse_args()


def test_seeds(split):
    """The held-out seeds of eval.py (same constructions and RNG order), in the shuffled order used by replay."""
    allseeds = json.load(open("seeds.json"))
    loader = np.random.default_rng(99999)
    def sample(lst, pct):
        arr = np.array(lst); k = max(1, int(len(arr) * pct)); idx = loader.choice(len(arr), size=k, replace=False)
        return set(arr[idx].tolist())
    train = {"easy": sample(allseeds["easy"], .40), "medium": sample(allseeds["medium"], .60), "hard": sample(allseeds["hard"], .60)}
    trng = np.random.default_rng(77777)
    tests = {}
    for cat in ("easy", "medium", "hard"):
        cand = np.array([s for s in allseeds[cat] if s not in train[cat]])
        k = min(500, len(cand)); tests[cat] = cand[trng.choice(len(cand), size=k, replace=False)].tolist()
    return [int(s) for s in np.random.default_rng(24680).permutation(tests[split])]


_ENV = None; _AGENTS = {}
def _init(cfg):
    global _ENV, _CFG
    import torch; torch.set_num_threads(1)
    from nanogoal_rl import env as E
    _CFG = cfg
    _ENV = E.NanoEnv(D_trans=cfg["D_trans"], D_rot=cfg["D_rot"], heading_obs=cfg["heading_obs"])

def _agent(spec):
    if spec not in _AGENTS:
        if spec.startswith("rl:"):
            from sb3_contrib import RecurrentPPO
            _AGENTS[spec] = ("rl", RecurrentPPO.load(spec[3:], env=_ENV, device="cpu"))
        else:
            from nanogoal_rl.baselines import make_controller
            _AGENTS[spec] = ("ctrl", make_controller(spec))
    return _AGENTS[spec]

def _episode(task):
    spec, seed, k = task
    kind, a = _agent(spec)
    obs, info = _ENV.reset(seed=seed, options={"noise_seed": k})
    state, start = None, np.ones((1,), dtype=bool)
    if kind == "ctrl":
        a.reset(_ENV, obs, seed=k)
    term = trunc = False; steps = 0
    while not (term or trunc):
        if kind == "rl":
            act, state = a.predict(obs, state=state, episode_start=start, deterministic=True)
            start = np.zeros((1,), dtype=bool)
        else:
            act = a.act(obs)
        obs, r, term, trunc, info = _ENV.step(act); steps += 1
    return dict(agent=spec, seed=seed, noise_seed=k, success=bool(info["is_success"]), steps=steps,
                distance=float(info["distance"]), wall_touch_steps=int(info["wall_touch_steps"]),
                heading_error=float(info["heading_error"]))

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    ph = k / n; d = 1 + z * z / n; c = ph + z * z / (2 * n); h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


if __name__ == "__main__":
    seeds = test_seeds(args.split)[: args.n]
    cfg = dict(D_trans=args.D_trans, D_rot=args.D_rot, heading_obs=args.heading_obs)
    ks = range(args.noise_seeds if (args.D_trans > 0 or args.D_rot > 0) else 1)
    tasks = [(a, s, k) for a in args.agents for s in seeds for k in ks]
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(_episode, tasks, chunksize=4)):
            res.append(r)
            if (i + 1) % 250 == 0: print(f"  {i + 1}/{len(tasks)} episodes, {time.time() - t0:.0f}s", flush=True)
    tag = f"{args.split}_n{args.n}_Dt{args.D_trans}_Dr{args.D_rot}_{args.heading_obs}"
    out = args.out or f"results/agents/{tag}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(dict(config=dict(vars(args)), episodes=res), open(out, "w"))
    print(f"\n{args.split} | D_trans={args.D_trans} D_rot={args.D_rot} heading_obs={args.heading_obs} | {len(seeds)} seeds x {len(list(ks))} noise seed(s)")
    for a in args.agents:
        e = [r for r in res if r["agent"] == a]; k = sum(r["success"] for r in e); lo, hi = wilson(k, len(e))
        print(f"  {a:42s} success {k / len(e):6.1%}  [95% CI {lo:.1%}, {hi:.1%}]  mean steps {np.mean([r['steps'] for r in e]):5.0f}  wall-touch steps {np.mean([r['wall_touch_steps'] for r in e]):5.1f}")
    print(f"saved {out}  ({time.time() - t0:.0f}s)")
