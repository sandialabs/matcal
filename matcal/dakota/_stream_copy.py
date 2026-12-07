"""
Copy a pipe to standard output and a log file until the pipe closes.

MatCal's Dakota studies run this as a separate process (see
``dakota_studies._tee_process_stdout``) to copy the solvers' standard output
to ``dakota_stdout.log``. A reader thread in the study process would deadlock:
while Dakota's compiled code runs it holds Python's global interpreter lock,
so a thread could not drain the pipe, and a solver that prints more than the
pipe holds between two evaluations would block forever.

Only the standard library is imported, so the process starts quickly::

    python _stream_copy.py <log file>   # copies stdin to stdout and the log
"""

import os
import sys
from collections.abc import Callable
from typing import BinaryIO

CHUNK_SIZE = 65536


def write_all(file_descriptor: int, data: bytes) -> None:
    """Write all of ``data``; ``os.write`` may write only part of it."""
    while data:
        data = data[os.write(file_descriptor, data) :]


def try_write(write: Callable[..., object], *arguments: object) -> bool:
    """:return: True if ``write(*arguments)`` succeeded, False if it failed."""
    try:
        write(*arguments)
    except (OSError, ValueError):
        return False
    return True


def close_quietly(file_descriptor: int) -> None:
    """Close ``file_descriptor``, ignoring a descriptor that is already closed."""
    try:
        os.close(file_descriptor)
    except OSError:
        pass


def copy_stream(read_fd: int, output_fd: int, log_file: BinaryIO) -> None:
    """
    Copy the pipe to the original standard output and the log until the pipe
    closes. A destination that fails is dropped, but the pipe is always
    drained so the solver can never block on a full pipe. Closes ``read_fd``
    and ``output_fd`` when done.
    """
    terminal_ok, log_ok = True, True
    chunk = os.read(read_fd, CHUNK_SIZE)
    while chunk:
        terminal_ok = terminal_ok and try_write(write_all, output_fd, chunk)
        log_ok = log_ok and try_write(log_file.write, chunk)
        chunk = os.read(read_fd, CHUNK_SIZE)
    close_quietly(read_fd)
    close_quietly(output_fd)


def main(arguments: list[str]) -> None:
    """Copy standard input to standard output and the log file ``arguments[0]``."""
    # Unbuffered, so the log is complete up to the last chunk read even if
    # MatCal reads it while this process is still waiting for the pipe to close.
    with open(arguments[0], "wb", buffering=0) as log_file:
        copy_stream(sys.stdin.fileno(), sys.stdout.fileno(), log_file)


if __name__ == "__main__":
    main(sys.argv[1:])
