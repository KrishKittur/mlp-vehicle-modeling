import math
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .config import (DT, HIST, KIN_STEER_GAIN, LAUNCH_BRAKE_MAX, LAUNCH_TORQUE_NM, LAYERS, N_S, N_U, V_KIN,
                     WHEELBASE)


def init_params(key) -> list:
    params = []
    for i, (fan_in, fan_out) in enumerate(zip(LAYERS[:-1], LAYERS[1:])):
        key, k = jax.random.split(key)
        scale = math.sqrt(2.0 / fan_in) if i < len(LAYERS) - 2 else 0.01
        params.append((jax.random.normal(k, (fan_in, fan_out)) * scale, jnp.zeros(fan_out)))
    return params


def mlp(params, x):
    for W, b in params[:-1]:
        x = jax.nn.silu(x @ W + b)
    W, b = params[-1]
    return x @ W + b


def make_step(norm):
    s_mu, s_sd, u_mu, u_sd, d_sd = (jnp.asarray(norm[k]) for k in ("s_mu", "s_sd", "u_mu", "u_sd", "d_sd"))

    def step(params, s, p, u_hist):
        # Anchor the prediction so a parked car with no input has exactly zero state change.
        u_rest = jnp.zeros(N_U).at[7].set(u_hist[-1, 7])
        feat_rest = jnp.concatenate([-s_mu / s_sd, jnp.tile((u_rest - u_mu) / u_sd, HIST)])
        feat = jnp.concatenate([(s - s_mu) / s_sd, ((u_hist - u_mu) / u_sd).reshape(-1)])
        s2 = s + (mlp(params, feat) - mlp(params, feat_rest)) * d_sd

        u = u_hist[-1]
        s2 = s2.at[0].set(jnp.maximum(s2[0], 0.0)).at[3:].set(jnp.maximum(s2[3:], 0.0))

        w = jnp.clip(s2[0] / V_KIN, 0.0, 1.0)
        om_kin = s2[0] * jnp.tan(jnp.radians(u[4] * KIN_STEER_GAIN)) / WHEELBASE
        s2 = s2.at[1].set(w * s2[1]).at[2].set(w * s2[2] + (1 - w) * om_kin)

        at_rest = (s[0] < 0.05) & (jnp.max(s[3:]) < 0.5)
        launch = ((jnp.mean(jnp.sum(u_hist[-5:, 0:4], 1)) > LAUNCH_TORQUE_NM)
                  & (jnp.max(u_hist[-5:, 5:7]) < LAUNCH_BRAKE_MAX))
        s2 = jnp.where(at_rest & ~launch, jnp.zeros_like(s2), s2)

        vx, vy, om = 0.5 * (s[0] + s2[0]), 0.5 * (s[1] + s2[1]), 0.5 * (s[2] + s2[2])
        psi_m = p[2] + 0.5 * om * DT
        c, sn = jnp.cos(psi_m), jnp.sin(psi_m)
        p2 = jnp.array([p[0] + (c * vx - sn * vy) * DT, p[1] + (sn * vx + c * vy) * DT, p[2] + om * DT])
        return s2, p2

    return step


def make_rollout(norm, H: int):
    step = make_step(norm)

    def rollout(params, s0, p0, u_win):
        def body(carry, h):
            s, p = step(params, *carry, jax.lax.dynamic_slice_in_dim(u_win, h, HIST))
            return (s, p), (s, p)

        _, (Ss, Ps) = jax.lax.scan(body, (s0, p0), jnp.arange(H))
        return Ss, Ps

    return rollout


def gather(arrays, idx, H: int):
    S, U, P = arrays
    u_win = U[idx[:, None] - (HIST - 1) + jnp.arange(HIST - 1 + H)[None]]
    future = idx[:, None] + 1 + jnp.arange(H)[None]
    return S[idx], P[idx], u_win, S[future], P[future]


def save(path: Path, params, norm) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dict(params=jax.tree.map(np.asarray, params), norm=norm, layers=LAYERS, hist=HIST, dt=DT), f)


def load(path: Path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return jax.tree.map(jnp.asarray, d["params"]), d["norm"]
