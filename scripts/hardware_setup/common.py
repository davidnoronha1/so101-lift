"""Factory ranges and raw-tick helpers for bringing up either arm."""
import time

from so101_lift import so101_calib as C

MOTOR_IDS = dict(zip(C.NAMES, C.MOTOR_IDS))
JOINT_ORDER = C.NAMES
FOLLOWER_RANGES = {name: (int(lo), int(hi)) for name, lo, hi in zip(C.NAMES, C.TICK_LO, C.TICK_HI)}
LEADER_RANGES = {name: (int(lo), int(hi)) for name, lo, hi in zip(C.NAMES, C.LEADER_TICK_LO, C.LEADER_TICK_HI)}


def midpoints(ranges: dict) -> dict:
    return {name: round((lo + hi) / 2.0) for name, (lo, hi) in ranges.items()}


def read_raw(bus) -> dict:
    return bus.sync_read("Present_Position", normalize=False)


def wait_for_settle(bus, targets: dict, timeout=5.0, tol=15):
    """Poll until present position is close to target or timeout elapses."""
    start = time.time()
    while time.time() - start < timeout:
        raw = read_raw(bus)
        if all(abs(raw.get(name, 1e9) - t) <= tol for name, t in targets.items()):
            return True
        time.sleep(0.1)
    return False
