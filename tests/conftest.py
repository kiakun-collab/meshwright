# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "fixtures"))

DATA = TESTS / "data"
PACKED = DATA / "packed.glb"
HUMANOID = DATA / "humanoid.glb"
