"""Shared paths, local settings, and temporary Windows sleep protection."""
import ctypes
import json
import os
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent
os.environ["YOLO_CONFIG_DIR"] = str(HERE / ".ultralytics")
os.environ["MPLCONFIGDIR"] = str(HERE / ".matplotlib")
os.environ["YOLO_OFFLINE"] = "true"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def configure():
    from ultralytics import settings
    settings.update({k: False for k in ("sync", "hub", "wandb", "mlflow", "comet") if k in settings})


@contextmanager
def keep_awake():
    if os.name != "nt":
        yield
        return
    call = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    call.argtypes = [ctypes.c_uint32]
    call.restype = ctypes.c_uint32
    if not call(0x80000001):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        call(0x80000000)
