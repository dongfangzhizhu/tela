"""Windows Job Object helper: ties child processes to the backend lifetime.

Closing the backend (cleanly, via Ctrl+C, or even killed / console window closed) closes the job handle and
the OS terminates every process still assigned to it, so no orphan tela.exe / node.exe is left behind.
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys

log = logging.getLogger("workbench.job")

_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JobObjectExtendedLimitInformation = 9
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


if sys.platform == "win32":
    from ctypes import wintypes

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class ProcessJob:
    """Best-effort job object. All failures degrade to no-op (explicit stop() still runs in finally)."""

    def __init__(self) -> None:
        self._handle = None
        self._kernel32 = None
        if sys.platform != "win32":
            return
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            handle = k32.CreateJobObjectW(None, None)
            if not handle:
                log.warning("CreateJobObject failed: %s", ctypes.get_last_error())
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(
                handle,
                _JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                log.warning("SetInformationJobObject failed: %s", ctypes.get_last_error())
                k32.CloseHandle(handle)
                return
            self._handle = handle
            self._kernel32 = k32
        except Exception as exc:  # noqa: BLE001 - never break startup because of job setup
            log.warning("job object setup skipped: %s", exc)

    def assign(self, proc: subprocess.Popen) -> bool:
        if not self._handle or not self._kernel32:
            return False
        try:
            access = _PROCESS_TERMINATE | _PROCESS_SET_QUOTA | _PROCESS_QUERY_LIMITED_INFORMATION
            hproc = self._kernel32.OpenProcess(access, False, int(proc.pid))
            if not hproc:
                log.warning("OpenProcess(%s) failed for job assignment", proc.pid)
                return False
            try:
                ok = bool(self._kernel32.AssignProcessToJobObject(self._handle, hproc))
                if not ok:
                    log.warning("AssignProcessToJobObject(%s) failed: %s", proc.pid, ctypes.get_last_error())
                return ok
            finally:
                self._kernel32.CloseHandle(hproc)
        except Exception as exc:  # noqa: BLE001
            log.warning("job assign failed: %s", exc)
            return False

    def close(self) -> None:
        if self._handle and self._kernel32:
            try:
                self._kernel32.CloseHandle(self._handle)
            except Exception:  # noqa: BLE001
                pass
        self._handle = None
        self._kernel32 = None
