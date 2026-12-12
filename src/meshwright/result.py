# SPDX-License-Identifier: Apache-2.0
"""Status levels and the exit-code contract shared by every command.

====  =========================================================
code  meaning
====  =========================================================
0     ok / pass / warn: the command did its job (read warnings)
1     error: the tool or Blender failed; retrying as-is won't help
2     blocked: a pre-check or gate refused the input; fix the input
3     not needed: nothing to do
124   timeout: the process group was killed
====  =========================================================
"""

STATUSES = ("ok", "pass", "warn", "blocked", "error", "timeout")
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_BLOCKED = 2
EXIT_NOT_NEEDED = 3
EXIT_TIMEOUT = 124


def status_to_exit_code(status, *, not_needed=False):
    if not_needed:
        return EXIT_NOT_NEEDED
    if status in ("ok", "pass", "warn"):
        return EXIT_OK
    if status == "blocked":
        return EXIT_BLOCKED
    if status == "timeout":
        return EXIT_TIMEOUT
    return EXIT_ERROR
