# SPDX-License-Identifier: Apache-2.0
"""Error type shared by every layer.

``CheckError`` carries a stable machine-readable ``code`` (for agents and scripts)
and a ``status`` that maps to an exit code via :mod:`meshwright.result`.
"""


class CheckError(Exception):
    def __init__(self, code, detail, status="incomplete"):
        super().__init__(str(detail))
        self.code = code
        self.status = status
