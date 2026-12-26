from pathlib import Path
from v20.common import read

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/lab22"
NAMES = sorted(f.stem for f in CFG.glob("v22*.yaml"))


def config(name):
    if name not in NAMES + ["v23"]:
        raise ValueError(name)
    return read(CFG / (name + ".yaml"))
