"""
package: dgcv - Differential Geometry with Complex Variables

module: dgcv.singularities._summary

---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import html
import uuid

from .._aux._utilities._config import latex_in_html
from .._aux._utilities._styles import get_style
from .._aux.printing._tables import panel_view
from .._aux.printing.printing._dgcv_display import LaTeX, show
from ..eds.pde._panels import (
    _corners,
    _header_block,
    _HTMLWrapper,
    _stack,
    summary_options,
)
from ._inspection import detect_singularities, known_singularities


def _source_label(obj, source):
    labels = getattr(obj, "_singularity_source_labels", None)
    if isinstance(labels, dict) and source in labels:
        return labels[source]
    return str(source).replace("_", " ")


def _locus_text(locus, use_latex, plain):
    conditions = locus if isinstance(locus, tuple) else (locus,)
    if plain:
        return ", ".join(f"{condition} = 0" for condition in conditions)
    if use_latex:
        return "$" + ",\\ ".join(f"{LaTeX(c)} = 0" for c in conditions) + "$"
    return html.escape(", ".join(f"{condition} = 0" for condition in conditions))


def _sections(obj, use_latex, plain, parameters_only=False):
    by_source = known_singularities(obj, verbose=True, parameters_only=parameters_only)
    sections = [
        (
            f"Singularities from {_source_label(obj, source)}",
            [_locus_text(locus, use_latex, plain) for locus in loci],
        )
        for source, loci in by_source.items()
        if loci
    ]
    if not sections and not parameters_only:
        sections = [("Singularities", ["None recorded."])]
    parameter_only = [
        _locus_text(locus, use_latex, plain)
        for locus in known_singularities(obj, parameters_only=True)
    ]
    if parameter_only:
        return [("Parameter-only singularities", parameter_only)] + sections
    if parameters_only:
        return [("Parameter-only singularities", ["None recorded."])]
    return sections


def _plain(sections):
    width = max(len(f" {title} ") for title, _ in sections)
    lines = []
    for title, items in sections:
        if lines:
            lines.append("")
        lines.append(_header_block(title, width))
        lines += [f"• {item}" for item in items]
    return "\n".join(lines)


def _rich(sections, use_latex, style_key, extra_support):
    theme_vars, theme_data = get_style(style_key, return_theme_data=True)
    custom = theme_data.custom_css_vars
    radius = int(custom.get("--dgcv-border-radius", "12px").replace("px", ""))
    blocks = [
        panel_view(
            header=title,
            itemized_text=items,
            theme_css_vars="",
            extra_css="",
            slim=True,
            use_latex=use_latex,
            plaque_fill="--plaque-fill" in custom,
            plaque_border="--plaque-border" in custom,
            plaque_content=True,
            **_corners(i, len(sections), radius),
        ).to_html()
        for i, (title, items) in enumerate(sections)
    ]
    container_id = f"dgcv-singularities-summary-{uuid.uuid4().hex[:8]}"
    return latex_in_html(
        _HTMLWrapper(_stack(blocks, container_id, theme_vars, theme_data)),
        extra_support_for_math_in_tables=extra_support,
    )


def singularities_summary(
    obj,
    detect=True,
    comprehensive=False,
    parameters_only=False,
    *,
    theme=None,
    use_latex=None,
    plain_text=None,
    return_displayable=False,
    **kwargs,
):
    if detect:
        detect_singularities(obj, comprehensive=comprehensive)
    plain_text, use_latex, style_key, extra_support = summary_options(
        theme, use_latex, plain_text, kwargs
    )
    sections = _sections(obj, use_latex, plain_text, parameters_only)
    if plain_text:
        out = _plain(sections)
        if return_displayable:
            return out
        print(out)
        return
    out = _rich(sections, use_latex, style_key, extra_support)
    if return_displayable:
        return out
    show(out)
