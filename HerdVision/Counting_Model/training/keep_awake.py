"""Hold a Windows idle-sleep request only for the lifetime of training."""
import argparse
import ctypes
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def keep_awake():
    if os.name != 'nt':
        yield
        return
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    execution_state = kernel.SetThreadExecutionState
    execution_state.argtypes = [ctypes.c_uint32]
    execution_state.restype = ctypes.c_uint32
    continuous = 0x80000000
    system_required = 0x00000001
    if not execution_state(continuous | system_required):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        execution_state(continuous)


def main():
    import psutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--created', type=float, required=True)
    args = parser.parse_args()
    target = psutil.Process(args.pid)
    if abs(target.create_time() - args.created) > 0.01:
        raise RuntimeError('Training process identity changed')
    if not any(Path(part).name == 'train_goats.py' for part in target.cmdline()):
        raise RuntimeError('Target process is not the goat trainer')
    with keep_awake():
        print(f'Idle-sleep prevention active: helper PID {os.getpid()}, training PID {target.pid}.', flush=True)
        print('Request is released when training exits. Keep AC power connected and the lid open; explicit Sleep still applies.', flush=True)
        while target.is_running():
            try:
                target.wait(timeout=10)
                break
            except psutil.TimeoutExpired:
                pass
    print('Training ended; idle-sleep request released.', flush=True)


if __name__ == '__main__':
    main()
