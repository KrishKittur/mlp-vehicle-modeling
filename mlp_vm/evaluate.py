import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .config import DT, RUN_DIR, VAL_LOGS
from .data import Dataset, prepare
from .model import gather, load, make_rollout


def evaluate(logs: dict, params, norm, log=print) -> None:
    for name in VAL_LOGS:
        ds = Dataset([logs[name]])
        arrays = tuple(map(jnp.asarray, (ds.S, ds.U, ds.P)))
        for secs in (2, 5, 10):
            H = int(secs / DT)
            k = ds.starts(H, stride=H)
            s0, p0, u_win, Sr, Pr = gather(arrays, jnp.asarray(k), H)
            Ss, Ps = jax.jit(jax.vmap(make_rollout(norm, H), in_axes=(None, 0, 0, 0)))(params, s0, p0, u_win)
            Ss, Ps, Sr, Pr = map(np.asarray, (Ss, Ps, Sr, Pr))
            err = np.hypot(Ps[:, -1, 0] - Pr[:, -1, 0], Ps[:, -1, 1] - Pr[:, -1, 1])
            err = np.where(np.isfinite(err), err, 999.0)
            speed = np.sqrt(np.mean((Ss[..., 0] - Sr[..., 0]) ** 2))
            yaw = np.sqrt(np.mean((Ss[..., 2] - Sr[..., 2]) ** 2))
            log(f"{name} {secs:2d}s windows (n={len(k)}): position error {err.mean():.2f} m "
                f"(p90 {np.percentile(err, 90):.2f}), speed rms {speed:.2f} m/s, yaw rms {yaw:.3f} rad/s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=RUN_DIR / "mlp.pkl")
    args = ap.parse_args()
    params, norm = load(args.model)
    evaluate(prepare().logs, params, norm)


if __name__ == "__main__":
    main()
