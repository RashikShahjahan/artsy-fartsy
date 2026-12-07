"""Process ownership for local generation and training outputs."""
from contextlib import contextmanager
import fcntl
import os


class LockUnavailable(RuntimeError):
    """An active owner or a legacy marker prevents acquiring a workflow lock."""


@contextmanager
def exclusive_lock(fd, conflict):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise conflict from error
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def directory_lock(path, description):
    """Lock a persistent directory at the old O_EXCL marker path.

    Old writers refuse the directory at that path, and regular legacy markers
    are preserved. Never unlink an advisory lock path in normal operation:
    a replacement could be locked while another process holds the old inode.
    """
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    conflict = LockUnavailable(f'{description} is locked: {path}')
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except NotADirectoryError as error:
        raise LockUnavailable(
            f'{conflict}. Verify the legacy process has stopped before removing its lock marker.'
        ) from error
    try:
        with exclusive_lock(fd, conflict):
            yield
    finally:
        os.close(fd)
