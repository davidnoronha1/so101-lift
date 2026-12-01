"""Location of the arm and table model shared by simulation and hardware."""
from pathlib import Path

SCENE_PATH = str(Path(__file__).resolve().parents[2] / "scenes" / "scene_lift.xml")
