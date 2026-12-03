import argparse
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .config import CURRICULUM, DT, LAYERS, RUN_DIR, VAL_LOGS
from .data import prepare
from .evaluate import evaluate
from .model import gather, init_params, make_rollout, save


def rollout_loss(Ss, Ps, Sr, Pr):
    e = Ss - Sr
    e_psi = Ps[..., 2] - Pr[..., 2]
    e_pos2 = (Ps[..., 0] - Pr[..., 0]) ** 2 + (Ps[..., 1] - Pr[..., 1]) ** 2
    per = (e[..., 0] ** 2 + e[..., 1] ** 2 + 25 * e[..., 2] ** 2 + 0.01 * jnp.sum(e[..., 3:] ** 2, -1)
           + 25 * e_psi ** 2 + 0.25 * e_pos2)
    return jnp.mean(per)


def make_loss(norm, H: int):
    rollout = jax.vmap(make_rollout(norm, H), in_axes=(None, 0, 0, 0))
    d_sd = jnp.asarray(norm["d_sd"])

    def loss(params, arrays, idx):
        s0, p0, u_win, Sr, Pr = gather(arrays, idx, H)
        Ss, Ps = rollout(params, s0, p0, u_win)
        if H == 1:
            return jnp.mean(((Ss[:, 0] - Sr[:, 0]) / d_sd) ** 2)
        return rollout_loss(Ss, Ps, Sr, Pr)

    return loss


def adam(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    m, v, t = state
    t = t + 1
    m = jax.tree.map(lambda a, g: b1 * a + (1 - b1) * g, m, grads)
    v = jax.tree.map(lambda a, g: b2 * a + (1 - b2) * g * g, v, grads)
    params = jax.tree.map(lambda p, a, b: p - lr * (a / (1 - b1 ** t)) / (jnp.sqrt(b / (1 - b2 ** t)) + eps),
                          params, m, v)
    return params, (m, v, t)


def clip_grads(g, max_norm=1.0):
    n = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree.leaves(g)))
    return jax.tree.map(lambda x: x * jnp.minimum(1.0, max_norm / (n + 1e-9)), g), n


def train(run_dir: Path, curriculum, seed: int = 0) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / "train.log", "w")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    data = prepare()
    norm = data.norm
    n_params = sum(a * b + b for a, b in zip(LAYERS[:-1], LAYERS[1:]))
    log(f"{len(data.train.S)} train samples ({len(data.train.S) * DT / 60:.1f} min incl. mirrored), "
        f"{len(data.val.S)} val samples ({', '.join(VAL_LOGS)}), layers {LAYERS}, {n_params} params")
    tr = tuple(map(jnp.asarray, (data.train.S, data.train.U, data.train.P)))
    va = tuple(map(jnp.asarray, (data.val.S, data.val.U, data.val.P)))

    params = init_params(jax.random.PRNGKey(seed))
    opt = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params), 0)
    rng = np.random.default_rng(seed)
    t_start = time.time()

    for H, iters, batch, lr0 in curriculum:
        loss = make_loss(norm, H)

        @jax.jit
        def update(params, opt, idx, lr):
            l, g = jax.value_and_grad(loss)(params, tr, idx)
            g, gn = clip_grads(g)
            ok = jnp.isfinite(l) & jnp.isfinite(gn)
            p2, o2 = adam(params, g, opt, lr)
            params = jax.tree.map(lambda a, b: jnp.where(ok, a, b), p2, params)
            opt = jax.tree.map(lambda a, b: jnp.where(ok, a, b), o2, opt)
            return params, opt, l, gn

        val_loss = jax.jit(loss)
        starts = data.train.starts(H, vmin=0.0)
        vstarts = jnp.asarray(data.val.starts(H, stride=max(1, H // 2), vmin=0.0))
        log(f"phase H={H} ({H * DT:.2f} s): {iters} iters, batch {batch}, {len(starts)} windows")
        t0, losses, best = time.time(), [], (float("inf"), params)
        for it in range(1, iters + 1):
            lr = lr0 * 0.5 * (1 + math.cos(math.pi * it / iters))
            params, opt, l, gn = update(params, opt, jnp.asarray(rng.choice(starts, batch)), lr)
            losses.append(float(l))
            if it == 1 or it % max(1, iters // 10) == 0:
                vl = float(val_loss(params, va, vstarts))
                if vl < best[0]:
                    best = (vl, params)
                log(f"  H={H:3d} it {it:5d}/{iters}  train {np.mean(losses[-100:]):.4f}  val {vl:.4f}  "
                    f"|g| {float(gn):.2f}  {(time.time() - t0) / it * 1000:.0f} ms/it  {time.time() - t_start:.0f}s")
        params = best[1]
        save(run_dir / "mlp.pkl", params, norm)
        log(f"phase H={H} done, best val {best[0]:.4f}")

    evaluate(data.logs, params, norm, log)
    log_file.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="20 iterations per phase")
    args = ap.parse_args()
    curriculum = [(h, 20, b, lr) for h, _, b, lr in CURRICULUM] if args.smoke else CURRICULUM
    train(args.run_dir, curriculum, args.seed)


if __name__ == "__main__":
    main()
