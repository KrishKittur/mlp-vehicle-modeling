import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MCAP_DIR = Path(os.environ.get("MLP_MCAP_DIR", ROOT.parent / "vehicle_modeling" / "mcaps"))
CACHE_DIR = Path.home() / ".cache" / "hytech_mlp"
RUN_DIR = ROOT / "runs"
VAL_LOGS = ("41_recovered_2",)
CAN_TAG = 268

DT_RAW = 0.004
DS = 5
DT = DT_RAW * DS
HIST = 15
N_S, N_U = 7, 8
LAYERS = (N_S + HIST * N_U, 128, 128, 128, 128, N_S)

GEAR = 11.83
RPM_TO_RAD_S = 2 * math.pi / 60
GSS_POS_X_M = -1.108
BRAKE_ZERO = (433.5, 396.5)
WHEELBASE = 1.53
COL_TO_WHEEL = 0.2304
KIN_STEER_GAIN = 0.8755
YAW_LAG = 15
UNDERSTEER_B = 0.0025

LAUNCH_TORQUE_NM = 2.0
LAUNCH_BRAKE_MAX = 5.0
V_KIN = 1.0

# (horizon steps, iterations, batch size, learning rate)
CURRICULUM = [
    (1, 4000, 1024, 1e-3),
    (25, 3000, 256, 5e-4),
    (100, 3000, 128, 3e-4),
    (250, 2000, 64, 1.5e-4),
]
