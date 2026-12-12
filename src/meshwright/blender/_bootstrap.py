# SPDX-License-Identifier: Apache-2.0
"""Runs first inside Blender (``--python _bootstrap.py --python your_script.py``).

Makes ``import meshwright`` work in Blender's bundled Python without adding the
host environment's site-packages to ``sys.path`` (that would shadow Blender's own
NumPy with a build for a different interpreter). Only the meshwright package is
registered; an optional deps directory is *appended* to ``sys.path``.
"""

import importlib.util
import os
import sys
from pathlib import Path


def _register_package():
    if "meshwright" in sys.modules:
        return
    package_dir = Path(os.environ.get("MESHWRIGHT_PACKAGE_DIR") or Path(__file__).resolve().parents[1])
    spec = importlib.util.spec_from_file_location(
        "meshwright", package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load meshwright from {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["meshwright"] = module
    spec.loader.exec_module(module)


_register_package()
_deps = os.environ.get("MESHWRIGHT_BLENDER_DEPS", "").strip()
if _deps and _deps not in sys.path:
    sys.path.append(_deps)
