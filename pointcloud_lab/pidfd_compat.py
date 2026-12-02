"""Linux pidfd compatibility and a preflight limited to disposable child processes."""
import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import select
import signal
import subprocess
import sys
import time


# Linux x86-64 and arm64 UAPI tables. Other ABIs can still use native or libc
# entry points. Kernel release and these numbers never substitute for a probe.
SYSCALLS = {"x86_64": (434, 424), "aarch64": (434, 424)}

# The test child is owned by the probe helper. If a seccomp rule kills that
# helper while its child is stopped, the kernel disposes of the test child.
PROBE_CHILD = """import ctypes, os, signal, sys
parent = int(sys.argv[1])
if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed on the test child")
if os.getppid() != parent:
    raise SystemExit(3)
print("ready", flush=True)
sys.stdin.buffer.read(1)
"""


def _ctypes_call(function, result_type, arguments):
    function.restype = result_type
    function.argtypes = arguments

    def checked(*values):
        ctypes.set_errno(0)
        result = function(*values)
        if result == -1:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number))
        return result

    return checked


def _interfaces():
    libc_error = None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError as error:
        libc, libc_error = None, str(error)
    numbers = SYSCALLS.get(platform.machine()) if ctypes.sizeof(ctypes.c_void_p) == 8 else None
    native_open = getattr(os, "pidfd_open", None)
    native_send = getattr(signal, "pidfd_send_signal", None)
    libc_open = getattr(libc, "pidfd_open", None)
    libc_send = getattr(libc, "pidfd_send_signal", None)
    raw = getattr(libc, "syscall", None) if numbers else None
    signals = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    if native_open:
        opener, open_backend = native_open, "python"
    elif libc_open:
        opener, open_backend = _ctypes_call(libc_open, ctypes.c_int, [ctypes.c_int, ctypes.c_uint]), "libc"
    elif raw:
        syscall = _ctypes_call(raw, ctypes.c_long, [ctypes.c_long])
        def opener(pid, flags):
            return syscall(numbers[0], ctypes.c_int(pid), ctypes.c_uint(flags))
        open_backend = "syscall"
    else:
        opener, open_backend = None, None
    if native_send:
        sender, send_backend = native_send, "python"
    elif libc_send:
        sender, send_backend = _ctypes_call(libc_send, ctypes.c_int, signals), "libc"
    elif raw:
        syscall = _ctypes_call(raw, ctypes.c_long, [ctypes.c_long])
        def sender(fd, sig, _info, flags):
            return syscall(numbers[1], ctypes.c_int(fd), ctypes.c_int(sig), ctypes.c_void_p(), ctypes.c_uint(flags))
        send_backend = "syscall"
    else:
        sender, send_backend = None, None

    evidence = {"pidfd_open": {"python": bool(native_open), "libc": bool(libc_open), "backend": open_backend},
                "pidfd_send_signal": {"python": bool(native_send), "libc": bool(libc_send), "backend": send_backend},
                "raw_syscall_by_abi": bool(raw)}
    if libc_error:
        evidence["libc_probe_error"] = libc_error
    return opener, sender, evidence


def open_fd(pid):
    opener, _, _ = _interfaces()
    if opener is None:
        raise OSError(errno.ENOSYS, "No reviewed pidfd_open interface")
    return opener(pid, 0)


def send_fd(fd, sig):
    _, sender, _ = _interfaces()
    if sender is None:
        raise OSError(errno.ENOSYS, "No reviewed pidfd_send_signal interface")
    sender(fd, sig, None, 0)


def exited(fd, timeout_ms=0):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    for _, events in poll.poll(timeout_ms):
        if events & (select.POLLERR | select.POLLNVAL):
            raise OSError(errno.EBADF, "Invalid pidfd poll")
        if events & (select.POLLIN | select.POLLHUP):
            return True
    return False


def _wait_child_state(pid, flags, predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        observed, status = os.waitpid(pid, flags | os.WNOHANG)
        if observed and predicate(status):
            return
        if observed and (os.WIFEXITED(status) or os.WIFSIGNALED(status)):
            raise RuntimeError("Disposable child exited before the expected signal state")
        time.sleep(.02)
    raise TimeoutError("Disposable child did not reach the expected signal state")


def _environment():
    policy = {}
    if sys.platform == "linux":
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                field, _, value = line.partition(":")
                if field in {"Seccomp", "Seccomp_filters", "NoNewPrivs"}:
                    policy[field] = value.strip()
        except OSError:
            pass
    return {"python": platform.python_version(), "platform": sys.platform,
            "kernel": platform.release(), "architecture": platform.machine(),
            "process_policy": policy}


def _failure(error, policy=None):
    number = getattr(error, "errno", None)
    causes = {
        errno.ENOSYS: "syscall_unavailable_or_filtered",
        errno.EPERM: "permission_or_process_policy",
        errno.EACCES: "permission_or_process_policy",
        errno.EINVAL: "unexpected_syscall_or_flags",
    }
    if policy and policy.get("Seccomp") == "0":
        causes[errno.ENOSYS] = "kernel_syscall_unavailable_no_seccomp"
    return {"reason": causes.get(number, "probe_failed"), "errno": number,
            "errno_name": errno.errorcode.get(number), "detail": str(error)}


def _probe_worker():
    result = {"status": "blocked", **_environment()}
    if sys.platform != "linux":
        return {**result, "reason": "requires_linux"}
    stage = "select_interfaces"
    try:
        opener, sender, result["interfaces"] = _interfaces()
        if opener is None or sender is None:
            return {**result, "reason": "no_reviewed_userspace_interface"}
        checks = []
        for terminal_signal in (signal.SIGTERM, signal.SIGKILL):
            stage = "start_disposable_child"
            with subprocess.Popen([sys.executable, "-c", PROBE_CHILD, str(os.getpid())],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
                try:
                    ready = select.poll()
                    ready.register(child.stdout, select.POLLIN)
                    if not ready.poll(3000) or child.stdout.readline() != b"ready\n":
                        raise RuntimeError("Disposable child was not ready")
                    stage = "pidfd_open"
                    fd = opener(child.pid, 0)
                    try:
                        stage = "poll_live"
                        if exited(fd):
                            raise RuntimeError("pidfd was readable before the child exited")
                        stage = "pidfd_send_signal(0)"
                        sender(fd, 0, None, 0)
                        if terminal_signal == signal.SIGTERM:
                            stage = "pidfd_send_signal(SIGSTOP)/waitpid"
                            sender(fd, signal.SIGSTOP, None, 0)
                            _wait_child_state(child.pid, os.WUNTRACED, os.WIFSTOPPED)
                            stage = "pidfd_send_signal(SIGCONT)/waitpid"
                            sender(fd, signal.SIGCONT, None, 0)
                            _wait_child_state(child.pid, os.WCONTINUED, os.WIFCONTINUED)
                        stage = f"pidfd_send_signal({terminal_signal.name})"
                        sender(fd, terminal_signal, None, 0)
                        stage = "poll_exit/wait"
                        if not exited(fd, 3000) or child.wait(timeout=3) != -terminal_signal:
                            raise RuntimeError("Disposable child did not exit from the expected signal")
                        if not exited(fd):
                            raise RuntimeError("Reaped child pidfd is not readable")
                        checks.append(terminal_signal.name)
                    finally:
                        os.close(fd)
                finally:
                    # This is the probe's own unreaped child, never a queue PID.
                    # Cleanup also works when the host denies the pidfd syscall.
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=3)
        return {**result, "status": "ok", "checks": ["open", "signal_0", "stop", "continue", *checks, "poll", "wait"]}
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        return {**result, "stage": stage, **_failure(error, result["process_policy"])}


def probe():
    """Isolate capability discovery in case the syscall filter raises SIGSYS."""
    try:
        child = subprocess.run([sys.executable, "-m", "pointcloud_lab.pidfd_compat", "--probe-worker"],
                               capture_output=True, text=True, timeout=20, check=False)
        if child.returncode == 0:
            report = json.loads(child.stdout)
            if report["status"] != "ok" and child.stderr.strip():
                report["probe_stderr"] = child.stderr.strip()[-1500:]
            return report
        trap = child.returncode == -getattr(signal, "SIGSYS", 0)
        return {"status": "blocked", **_environment(),
                "reason": "syscall_filter_sigsys" if trap else "probe_process_failed",
                "exit_code": child.returncode, "detail": child.stderr.strip()[-1500:]}
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {"status": "blocked", **_environment(), **_failure(error)}


def require_pidfd():
    report = probe()
    if report["status"] != "ok":
        raise RuntimeError("Safe pidfd preflight blocked: " + json.dumps(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    report = _probe_worker() if args.probe_worker else probe()
    print(json.dumps(report, indent=2))
    if not args.probe_worker and report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
