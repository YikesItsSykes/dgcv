"""
package: dgcv - Differential Geometry with Complex Variables

module: dgcv._aux._utilities._in_development.py


---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/

Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

import importlib


class FeatureInDevelopment(NotImplementedError):
    pass


def _imported(module):
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as missing:
        if missing.name != module:
            raise
        return None


def _table(name):
    garden = _imported("dgcv._garden")
    return {} if garden is None else getattr(garden, name)


def in_development(key, feature, meanwhile=None):
    entry = _table("FEATURES").get(key)
    found = None if entry is None else _imported(entry[0])
    if found is None:
        text = f"{feature} is in development and not yet in this version of dgcv."
        if meanwhile:
            text = f"{text} {meanwhile}"
        raise FeatureInDevelopment(text)
    return getattr(found, entry[1])


def garden_exports():
    out = {}
    for name, (module, attribute) in _table("EXPORTS").items():
        found = _imported(module)
        if found is not None:
            out[name] = getattr(found, attribute)
    return out


def garden_capabilities():
    return {
        name: _deferred(module, attribute)
        for name, (module, attribute) in _table("CAPABILITIES").items()
    }


def _deferred(module, attribute):
    def call(*args, **kwargs):
        return getattr(importlib.import_module(module), attribute)(*args, **kwargs)

    return call
