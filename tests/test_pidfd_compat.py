from contextlib import ExitStack
import ctypes
import errno
import os
import signal
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pointcloud_lab import pidfd_compat, queue_resources


class PidfdCompatibilityTests(unittest.TestCase):
    def _interfaces(self, *, native_open=None, native_send=None, libc=None, machine="x86_64"):
        with patch.object(os, "pidfd_open", native_open, create=True), patch.object(
                signal, "pidfd_send_signal", native_send, create=True), patch.object(
                pidfd_compat.ctypes, "CDLL", return_value=libc or SimpleNamespace()), patch.object(
                pidfd_compat.platform, "machine", return_value=machine):
            return pidfd_compat._interfaces()

    def test_native_and_libc_selected_independently(self):
        opened = Mock(return_value=7)
        libc = SimpleNamespace(pidfd_open=Mock(return_value=8), pidfd_send_signal=Mock(return_value=0))
        opener, sender, report = self._interfaces(native_open=opened, libc=libc)
        self.assertEqual(opener(100, 0), 7)
        sender(7, 19, None, 0)
        self.assertEqual(report["pidfd_open"], {"python": True, "libc": True, "backend": "python"})
        self.assertEqual(report["pidfd_send_signal"]["backend"], "libc")
        libc.pidfd_open.assert_not_called()
        libc.pidfd_send_signal.assert_called_once_with(7, 19, None, 0)

    @unittest.skipUnless(ctypes.sizeof(ctypes.c_void_p) == 8, "raw syscall compatibility covers reviewed 64-bit ABIs")
    def test_raw_syscall_only_with_known_abi_and_reports_permission_error(self):
        raw = Mock(return_value=43)
        libc = SimpleNamespace(syscall=raw)
        opener, sender, report = self._interfaces(libc=libc)
        self.assertEqual(opener(111, 0), 43)
        sender(43, 9, None, 0)
        open_args, signal_args = [call.args for call in raw.call_args_list]
        self.assertEqual((open_args[0], open_args[1].value), (434, 111))
        self.assertEqual((signal_args[0], signal_args[1].value, signal_args[2].value, signal_args[3].value),
                         (424, 43, 9, None))
        self.assertEqual(report["pidfd_open"]["backend"], "syscall")

        def denied(*_args):
            ctypes.set_errno(errno.EPERM)
            return -1

        raw.side_effect = denied
        with self.assertRaises(PermissionError):
            opener(111, 0)
        self.assertIsNone(self._interfaces(libc=libc, machine="unreviewed")[0])

    def test_native_errors_are_not_retried_through_alternate_interfaces(self):
        denial = Mock(side_effect=PermissionError(errno.EPERM, "policy"))
        libc = SimpleNamespace(pidfd_open=Mock(), syscall=Mock())
        opener, _, _ = self._interfaces(native_open=denial, libc=libc)
        with self.assertRaises(PermissionError):
            opener(123, 0)
        libc.pidfd_open.assert_not_called()
        libc.syscall.assert_not_called()

    def test_errno_and_sigsys_classification(self):
        self.assertEqual(pidfd_compat._failure(OSError(errno.ENOSYS, "unknown"))["reason"],
                         "syscall_unavailable_or_filtered")
        self.assertEqual(pidfd_compat._failure(OSError(errno.ENOSYS, "unknown"), {"Seccomp": "0"})["reason"],
                         "kernel_syscall_unavailable_no_seccomp")
        with patch.object(pidfd_compat, "_environment", return_value={}), patch.object(
                signal, "SIGSYS", 31, create=True), patch.object(
                pidfd_compat.subprocess, "run", return_value=SimpleNamespace(returncode=-31, stderr="")):
            self.assertEqual(pidfd_compat.probe()["reason"], "syscall_filter_sigsys")

    def test_identity_rechecked_after_open_and_fd_closed_on_failure(self):
        read_fd, write_fd = os.pipe()
        try:
            with patch.object(queue_resources, "proc_identity", side_effect=[["boot", "7"], ["boot", "8"]]), patch.object(
                    pidfd_compat, "open_fd", return_value=read_fd):
                with self.assertRaisesRegex(RuntimeError, "changed while opening"), ExitStack() as stack:
                    queue_resources.open_pid(stack, 121, ["boot", "7"])
            with self.assertRaises(OSError):
                os.fstat(read_fd)
        finally:
            os.close(write_fd)

    def test_send_suppresses_only_a_disappeared_process(self):
        with patch.object(queue_resources, "alive_fd", return_value=True), patch.object(
                pidfd_compat, "send_fd", side_effect=[ProcessLookupError(errno.ESRCH, "gone"),
                                                      PermissionError(errno.EPERM, "denied")]):
            queue_resources.send(99, signal.SIGTERM)
            with self.assertRaises(PermissionError):
                queue_resources.send(99, signal.SIGTERM)

    def test_poll_does_not_report_invalid_fds_as_exited(self):
        fake = Mock()
        fake.poll.side_effect = [[(7, 32)], [(7, 1)], []]
        with patch.multiple(pidfd_compat.select, poll=Mock(return_value=fake), POLLIN=1, POLLERR=8,
                            POLLHUP=16, POLLNVAL=32, create=True):
            with self.assertRaisesRegex(OSError, "Invalid pidfd"):
                pidfd_compat.exited(7)
            self.assertTrue(pidfd_compat.exited(7))
            self.assertFalse(pidfd_compat.exited(7))

    @unittest.skipUnless(sys.platform == "linux", "kernel pidfd preflight requires Linux")
    def test_real_disposable_child_preflight_when_permitted(self):
        result = pidfd_compat.probe()
        if result["status"] != "ok":
            self.skipTest(str(result))
        self.assertIn("SIGKILL", result["checks"])
        self.assertIn("stop", result["checks"])
