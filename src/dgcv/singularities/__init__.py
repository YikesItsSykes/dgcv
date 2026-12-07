"""
package: dgcv - Differential Geometry with Complex Variables

sub-package: dgcv.singularities

---
Author (of this sub-package): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

# -----------------------------------------------------------------------------
# imports and broadcasting
# -----------------------------------------------------------------------------
from ._inspection import detect_singularities, known_singularities
from ._summary import singularities_summary

__all__ = ["known_singularities", "detect_singularities", "singularities_summary"]
