"""Exit codes and the one error type the command line turns into a message."""

EXIT_OK = 0
EXIT_TARGET_MISSED = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


class StaffplanError(Exception):
    """An expected failure: bad input, a missing file, a value out of range.

    The command line prints the message as one line on stderr and exits with
    code 2. Nothing in the package raises this for a bug.
    """
