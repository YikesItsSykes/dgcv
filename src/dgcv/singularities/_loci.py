"""
package: dgcv - Differential Geometry with Complex Variables

module: dgcv.singularities._loci

---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import numbers
import operator

from .._aux._backends._engine import engine_capability
from .._aux._backends._polynomials import _factor_key, expr_union_primitives
from .._aux._backends._symbolic_router import get_free_symbols, is_builtin_scalar


def _vanishing_part(factor):
    if is_builtin_scalar(factor):
        atom = getattr(factor, "base", None)
        head = type(atom).__name__
        if head in ("Power", "Radical"):
            base = atom.args[0]
            if isinstance(base, tuple):
                return type(factor)(base)
            return base
        if head == "ElementaryFunction" and getattr(atom, "name", None) == "exp":
            return None
        return factor
    if getattr(factor, "is_Pow", False):
        return factor.base
    if getattr(getattr(factor, "func", None), "__name__", None) == "exp":
        return None
    head = getattr(factor, "operator", None)
    if callable(head):
        head = head()
        if head is operator.pow:
            return factor.operands()[0]
        if str(head) == "exp":
            return None
    return factor


def _refined(factor):
    capability = engine_capability("primitive_factors")
    if capability is None or not is_builtin_scalar(factor):
        return [factor]
    return capability(factor, try_hard=True) or [factor]


def singular_factors(divisors, try_hard=False):
    pending = [d for d in divisors if not isinstance(d, numbers.Number)]
    out, seen = [], set()
    for _ in range(4):
        if not pending:
            break
        unwrapped = []
        for factor in expr_union_primitives(pending, process_rationals=True):
            part = _vanishing_part(factor)
            if part is None or isinstance(part, numbers.Number):
                continue
            if not get_free_symbols(part):
                continue
            if part is not factor:
                unwrapped.append(part)
                continue
            for piece in _refined(part) if try_hard else [part]:
                key = _factor_key(piece)
                if key not in seen:
                    seen.add(key)
                    out.append(piece)
        pending = unwrapped
    return out
