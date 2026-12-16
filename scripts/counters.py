"""Linux x86-64 perf_event_open counters for a child and its worker threads."""
import argparse
import ctypes
import json
import os
import platform
import struct
import sys

EVENTS = ("cycles", "instructions", "cache_references", "cache_misses")


def attach(pid, event):
    # Linux perf_event_attr, PERF_TYPE_HARDWARE. Count user mode only, inherit
    # across threads and start at exec. Request time_enabled and time_running.
    attr = (ctypes.c_uint64 * 16)()
    attr[0] = ctypes.sizeof(attr) << 32
    attr[1] = event
    attr[4] = 3
    attr[5] = 1 | 2 | (1 << 5) | (1 << 6) | (1 << 12)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(298, ctypes.byref(attr), pid, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return fd


def measure(cmd):
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(write)
        try:
            if os.read(read, 1) == b"x":
                os.dup2(sys.stderr.fileno(), 1)
                os.execvp(cmd[0], cmd)
        finally:
            os._exit(127)
    os.close(read)
    counters = {}
    try:
        try:
            for event, name in enumerate(EVENTS):
                counters[name] = attach(pid, event)
            os.write(write, b"x")
        finally:
            os.close(write)
            _, status = os.waitpid(pid, 0)
        if status:
            raise RuntimeError("workload failed")
        result = {}
        for name, fd in counters.items():
            value, enabled, running = struct.unpack("QQQ", os.read(fd, 24))
            if not running or not enabled or not value:
                raise RuntimeError(f"counter {name} unavailable or zero")
            result[name] = round(value * enabled / running)
            result[name + "_coverage"] = round(running / enabled, 4)
        return result
    finally:
        for fd in counters.values():
            os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or ctypes.sizeof(ctypes.c_void_p) != 8 or not args.command):
        parser.error("requires Linux x86-64 and a command")
    print(json.dumps(measure(args.command)))
