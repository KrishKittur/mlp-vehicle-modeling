from dataclasses import dataclass

import numpy as np

from .config import (BRAKE_ZERO, COL_TO_WHEEL, DS, GEAR, HIST, RPM_TO_RAD_S, UNDERSTEER_B, VAL_LOGS,
                     WHEELBASE, YAW_LAG)
from .extract import C_ARPM, C_ATQ, C_BRK, C_COL, C_OM, C_PSI, C_VX, C_VY, C_X, C_Y, load_logs

MIRROR_WHEELS = [1, 0, 3, 2]


def session_calibration(steer: np.ndarray, v: np.ndarray, om: np.ndarray) -> tuple[float, float]:
    """Per-log steering zero and grip gain, from steady-state yaw response at 250 Hz."""
    straight = (v > 4) & (np.abs(om) < 0.4)
    zero = float(np.median(steer[straight] - np.degrees(om[straight] * WHEELBASE / v[straight])))
    s = np.roll(steer - zero, YAW_LAG)
    m = v > 4
    m[:YAW_LAG] = False
    X = v[m] * np.tan(np.radians(s[m])) / WHEELBASE / (1 + UNDERSTEER_B * v[m] ** 2)
    grip = float((X @ om[m]) / (X @ X)) if m.sum() > 100 else 1.0
    return zero, grip


def to_50hz(D: np.ndarray) -> dict:
    steer = D[:, C_COL] * COL_TO_WHEEL
    zero, grip = session_calibration(steer, np.hypot(D[:, C_VX], D[:, C_VY]), D[:, C_OM])
    n = len(D) // DS
    R = D[:n * DS].reshape(n, DS, -1)
    first = R[:, 0]
    S = np.concatenate([first[:, [C_VX, C_VY, C_OM]], first[:, C_ARPM] * RPM_TO_RAD_S / GEAR], 1)
    brake = np.maximum(R[:, :, C_BRK] - np.array(BRAKE_ZERO), 0).mean(1)
    st = (R[:, :, C_COL] * COL_TO_WHEEL).mean(1) - zero
    U = np.concatenate([R[:, :, C_ATQ].mean(1), st[:, None], brake, np.full((n, 1), grip)], 1)
    P = first[:, [C_X, C_Y, C_PSI]]
    return dict(S=S.astype(np.float32), U=U.astype(np.float32), P=P.astype(np.float32), zero=zero, grip=grip)


def mirror(d: dict) -> dict:
    S, U, P = d["S"].copy(), d["U"].copy(), d["P"].copy()
    S[:, 1:3] *= -1
    S[:, 3:7] = S[:, 3:7][:, MIRROR_WHEELS]
    U[:, 0:4] = U[:, 0:4][:, MIRROR_WHEELS]
    U[:, 4] *= -1
    P[:, 1:3] *= -1
    return dict(S=S, U=U, P=P, zero=-d["zero"], grip=d["grip"])


class Dataset:
    def __init__(self, logs: list[dict]) -> None:
        self.S = np.concatenate([d["S"] for d in logs])
        self.U = np.concatenate([d["U"] for d in logs])
        self.P = np.concatenate([d["P"] for d in logs])
        self.bounds = []
        start = 0
        for d in logs:
            self.bounds.append((start, start + len(d["S"])))
            start += len(d["S"])

    def starts(self, H: int, stride: int = 1, vmin: float = 1.0) -> np.ndarray:
        out = []
        for a, b in self.bounds:
            k = np.arange(a + HIST - 1, b - H - 1, stride)
            out.append(k[np.hypot(self.S[k, 0], self.S[k, 1]) > vmin])
        return np.concatenate(out)


@dataclass
class Data:
    logs: dict[str, dict]
    train: Dataset
    val: Dataset
    norm: dict


def prepare() -> Data:
    logs = {name: to_50hz(D) for name, D in load_logs().items()}
    train_logs = [d for name, d in logs.items() if name not in VAL_LOGS]
    train = Dataset(train_logs + [mirror(d) for d in train_logs])
    val = Dataset([logs[name] for name in VAL_LOGS])
    k = train.starts(1, vmin=0.0)
    delta = train.S[k + 1] - train.S[k]
    norm = dict(s_mu=train.S.mean(0), s_sd=train.S.std(0) + 1e-3, u_mu=train.U.mean(0), u_sd=train.U.std(0) + 1e-3,
                d_mu=delta.mean(0), d_sd=delta.std(0) + 1e-4)
    return Data(logs, train, val, norm)
