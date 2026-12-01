"""Terminal stop key and deployment run logs."""
from __future__ import annotations

import datetime
import json
import logging
import os
import select
import sys
import termios
import tty


class StopKey:
    """Non-blocking SPACE/q watch on the controlling terminal, for an e-stop.

    Puts the tty in cbreak mode so a single keypress is readable without Enter,
    and polls with a zero timeout so the 20 Hz control loop never blocks on it.
    `pressed()` returns True once SPACE or q has been hit. A no-op (always False)
    when stdin is not a tty -- piped, nohup, or launched by a harness -- so the
    --live window's own key handling stays the stop path there. Ctrl-C still
    aborts: cbreak leaves signal characters enabled.
    """

    def __init__(self):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self._old = None

    def __enter__(self):
        if self.fd is not None:
            self._old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def pressed(self) -> bool:
        if self.fd is None:
            return False
        hit = False
        while select.select([self.fd], [], [], 0)[0]:
            if os.read(self.fd, 1) in (b" ", b"q"):
                hit = True
        return hit

    def __exit__(self, *exc):
        if self.fd is not None and self._old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._old)


def setup_run_log(args):
    """Open logs/deploy/deploy-<TIMESTAMP>.log and record the run's config.

    Returns (logger, path). Per-tick records are JSON after a `tick ` prefix so
    the file greps cleanly (`grep '^.* tick ' | sed 's/.*tick //' | jq`), while
    setup/latch/home/stop events are plain text on their own lines.
    """
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("logs", "deploy")
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"deploy-{ts}.log")
    log = logging.getLogger("deploy")
    log.handlers.clear()               # fresh handler per run (own file)
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = logging.FileHandler(path)
    fh.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s",
                                      datefmt="%H:%M:%S"))
    log.addHandler(fh)
    log.info("deploy start %s", ts)
    log.info("args %s", json.dumps({k: (v if isinstance(v, (int, float, bool, type(None)))
                                        else str(v)) for k, v in vars(args).items()}))
    return log, path
