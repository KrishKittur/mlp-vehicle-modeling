import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .config import BRAKE_ZERO, CACHE_DIR, CAN_TAG, DT_RAW, GSS_POS_X_M, MCAP_DIR

C_RPM, C_TLIM, C_STEER = slice(0, 4), slice(4, 8), 8
C_X, C_Y, C_PSI, C_VX, C_VY, C_OM = 9, 10, 11, 12, 13, 14
C_ATQ, C_ARPM, C_BRK, C_COL = slice(15, 19), slice(19, 23), slice(23, 25), 25

INVERTERS = {"inv1": 0, "inv2": 1, "inv3": 2, "inv4": 3}
TOPICS = ([f"{k}_control_input" for k in INVERTERS] + [f"{k}_dynamics" for k in INVERTERS]
          + ["SteeringEstimator", "OMSData", "brake_pressure"])


def extract(path: str) -> np.ndarray:
    """Resample one log to a 250 Hz table, with pose dead-reckoned from the OMS sensor."""
    from mcap.reader import make_reader

    from .proto import load_can, load_proto

    can = load_can(CAN_TAG).hytech_pb2
    msgs = load_proto().hytech_msgs_pb2
    rpm, tlim, atq, arpm = [0] * 4, [0.0] * 4, [0.0] * 4, [0] * 4
    steer = col = 0.0
    brake = list(BRAKE_ZERO)
    x = y = psi = vx = vy = om = bias = 0.0
    last = tick = None
    period = int(DT_RAW * 1e9)
    rows = []
    with open(path, "rb") as f:
        for _, ch, m in make_reader(f).iter_messages(topics=TOPICS, log_time_order=True):
            topic = ch.topic
            if topic == "brake_pressure":
                e = can.brake_pressure()
                e.ParseFromString(m.data)
                brake = [e.brake_pressure_1, e.brake_pressure_2]
            elif topic == "SteeringEstimator":
                e = msgs.SteeringEstimator()
                e.ParseFromString(m.data)
                steer, col = e.steering_angle_deg, e.column_angle_deg
            elif topic == "OMSData":
                e = msgs.OMSData()
                e.ParseFromString(m.data)
                rate = math.radians(e.rate_hor_deg_s.z)
                dt = 0 if last is None else (m.log_time - last) / 1e9
                last = m.log_time
                if e.status.standstill:
                    bias += 0.01 * (rate - bias)
                    vx = vy = om = 0.0
                else:
                    om = rate - bias
                    vx = e.motion.vel_x_kmh / 3.6
                    vy = e.motion.vel_y_kmh / 3.6 - om * GSS_POS_X_M
                    psi += om * dt
                    x += (math.cos(psi) * vx - math.sin(psi) * vy) * dt
                    y += (math.sin(psi) * vx + math.cos(psi) * vy) * dt
            elif topic.endswith("_control_input"):
                e = can.inv1_control_input()
                e.ParseFromString(m.data)
                i = INVERTERS[topic[:4]]
                rpm[i], tlim[i] = e.speed_setpoint_rpm, e.positive_torque_limit
            else:
                e = can.inv1_dynamics()
                e.ParseFromString(m.data)
                i = INVERTERS[topic[:4]]
                atq[i], arpm[i] = e.actual_torque_nm, e.actual_speed_rpm
            if tick is None:
                tick = m.log_time
            while m.log_time >= tick:
                rows.append([*rpm, *tlim, steer, x, y, psi, vx, vy, om, *atq, *arpm, *brake, col])
                tick += period
    return np.array(rows, np.float64)


def load_logs(mcap_dir: Path = MCAP_DIR) -> dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(mcap_dir.glob("*.mcap"))
    if not paths:
        raise FileNotFoundError(f"no .mcap files in {mcap_dir} (set MLP_MCAP_DIR)")
    cached = {p: CACHE_DIR / f"{p.stem}_{p.stat().st_size}_v2.npy" for p in paths}
    todo = [p for p in paths if not cached[p].exists()]
    if todo:
        print(f"extracting {len(todo)} logs to {CACHE_DIR}", flush=True)
        with ProcessPoolExecutor(len(todo)) as ex:
            for p, arr in zip(todo, ex.map(extract, map(str, todo))):
                np.save(cached[p], arr)
    return {p.stem.replace("_stripped", ""): np.load(cached[p]) for p in paths}
