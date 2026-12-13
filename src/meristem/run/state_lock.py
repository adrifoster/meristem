"""Process locks for updates to a run on the local machine."""

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
from threading import local

_held_runs = local()
_WAIT_ACQUIRED = 0x00000000
_WAIT_ABANDONED = 0x00000080
_WAIT_TIMEOUT = 0x00000102


@contextmanager
def lock_run(root: Path) -> Iterator[None]:
    """Lock a run without leaving a file in the directory clean can remove."""
    key = (os.getpid(), root)
    held = getattr(_held_runs, "keys", None)
    if held is None:
        held = _held_runs.keys = set()
    if key in held:
        raise RuntimeError(f"This thread is already updating run {root}")

    held.add(key)
    try:
        acquire = _windows_lock if os.name == "nt" else _posix_lock
        with acquire(root):
            yield
    finally:
        held.remove(key)


@contextmanager
def _posix_lock(root: Path) -> Iterator[None]:
    import fcntl  # pylint: disable=import-outside-toplevel

    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        # A waiter may have opened the old directory before another command
        # cleaned it. Never load a replacement directory while locking the old one.
        if not os.path.samestat(os.fstat(fd), root.stat()):
            raise FileNotFoundError(f"Run directory changed while waiting: {root}")
        yield
    finally:
        os.close(fd)


@contextmanager
def _windows_lock(root: Path) -> Iterator[None]:
    # The named mutex survives JSON replacement without impeding directory removal.
    # Import the Windows bindings only on Windows.
    # pylint: disable=import-outside-toplevel
    import ctypes
    from ctypes import wintypes
    from hashlib import sha256

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
    kernel.ReleaseMutex.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL

    key = sha256(os.fsencode(os.path.normcase(root.resolve()))).hexdigest()
    handle = kernel.CreateMutexW(None, False, rf"Global\meristem-run-{key}")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        while True:
            result = kernel.WaitForSingleObject(handle, 250)
            if result != _WAIT_TIMEOUT:  # a short wait keeps Ctrl+C responsive
                break
        if result not in (_WAIT_ACQUIRED, _WAIT_ABANDONED):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            if not kernel.ReleaseMutex(handle):
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)
