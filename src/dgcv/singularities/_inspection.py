"""
package: dgcv - Differential Geometry with Complex Variables

module: dgcv.singularities._inspection

---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from .._aux._backends._polynomials import _factor_key
from .._aux._backends._symbolic_router import get_free_symbols


def _locus_groups(record):
    if isinstance(record, dict):
        return list(record.values())
    if isinstance(record, (list, tuple, set, frozenset)):
        return [record]
    return []


def _registered_parameters(obj):
    for name in ("_parameters", "parameters"):
        parameters = getattr(obj, name, None)
        if isinstance(parameters, (list, tuple, set, frozenset)):
            return set(parameters)
    return set()


def _depends_on_parameters_only(locus, parameters):
    conditions = locus if isinstance(locus, tuple) else (locus,)
    return all(set(get_free_symbols(c)) <= parameters for c in conditions)


def _distinct_loci(groups, parameters=None):
    out, seen = [], set()
    for loci in groups:
        if not isinstance(loci, (list, tuple, set, frozenset)):
            continue
        for locus in loci:
            if isinstance(locus, (list, tuple)):
                locus = tuple(locus)
                if len(locus) == 1:
                    locus = locus[0]
            if isinstance(locus, tuple):
                key = tuple(sorted(_factor_key(condition) for condition in locus))
            else:
                key = _factor_key(locus)
            if key in seen:
                continue
            seen.add(key)
            if parameters is None or _depends_on_parameters_only(locus, parameters):
                out.append(locus)
    return out


def known_singularities(obj, verbose=False, parameters_only=False):
    record = getattr(obj, "_singularities", None)
    parameters = _registered_parameters(obj) if parameters_only else None
    if not verbose:
        return _distinct_loci(_locus_groups(record), parameters)
    if isinstance(record, dict):
        return {
            source: _distinct_loci([loci], parameters)
            for source, loci in record.items()
        }
    return {"unspecified": _distinct_loci(_locus_groups(record), parameters)}


def detect_singularities(
    obj, comprehensive=False, verbose=False, parameters_only=False
):
    detect = getattr(obj, "_detect_singularities", None)
    if callable(detect):
        detect(comprehensive=comprehensive)
    return known_singularities(obj, verbose=verbose, parameters_only=parameters_only)
