"""
package: dgcv - Differential Geometry with Complex Variables

sub-package: dgcv.eds - Exterior Differential Systems

module: dgcv.eds.operations

---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

from .._aux._backends._symbolic_router import (
    _scalar_is_zero,
    is_zero_knowing_zero_is_expected,
)
from .._aux._backends._symbolic_router import conjugate as _routed_conjugate
from .._aux._backends._types_and_constants import _disposable_symbols
from .._aux._utilities._config import dgcv_warning
from .._aux._vmf._safeguards import (
    create_key,
    creator_label_check_enabled,
    get_dgcv_category,
    validate_creator_labels,
    validate_label,
)
from . import _bridges
from ._calculus import extDer
from ._coframes import abstract_coframe
from ._creators import (
    _DFFactory,
    _pair_registered_forms,
    _register_coframe,
    _register_frame,
    _register_primary,
)
from ._forms import (
    abstract_differential_form,
    abstract_differential_form_atom,
    abstract_differential_form_monomial,
)
from ._vectors import abstract_frame

_form_types = (
    abstract_differential_form,
    abstract_differential_form_monomial,
    abstract_differential_form_atom,
)


def _combined(row, forms):
    terms = [c * form for c, form in zip(row, forms) if not _scalar_is_zero(c)]
    return sum(terms[1:], terms[0]) if terms else abstract_differential_form([])


def _row(form, forms):
    if not hasattr(form, "coefficient"):
        return [0] * len(forms)
    return [form.coefficient(old) for old in forms]


def _conjugated(original, value):
    if not hasattr(value, "coefficient"):
        return _routed_conjugate(value)
    conj = original.conj_rules
    row = _row(value, original.forms)
    return _combined(
        [_routed_conjugate(c) for c in row],
        [original.forms[conj[k]] for k in range(len(row))],
    )


def _closed_rules(original, rules):
    forms = original.forms
    conj = original.conj_rules
    out = dict(rules)
    settled = set()
    for index, form in enumerate(forms):
        partner = conj[index]
        if partner == index:
            continue
        if form not in rules:
            if forms[partner] not in rules:
                settled.add(frozenset((index, partner)))
            continue
        if forms[partner] in rules:
            continue
        out[forms[partner]] = _conjugated(original, rules[form])
        settled.add(frozenset((index, partner)))
    return out, settled


def _conjugate_rows(original, first, second):
    conj = original.conj_rules
    return all(
        is_zero_knowing_zero_is_expected(_routed_conjugate(c) - second[conj[k]])
        for k, c in enumerate(first)
    )


def _carried_pairs(original, new_basis, settled, caller):
    kept = {}
    rows = {}
    for i, j in original.min_conj_rules.items():
        if frozenset((i, j)) not in settled:
            for index in (i, j):
                if index not in rows:
                    rows[index] = _row(new_basis[index], original.forms)
            if not _conjugate_rows(original, rows[i], rows[j]):
                dgcv_warning(
                    f"`{caller}`: the conjugate pairing of {original.forms[i]} and {original.forms[j]} was not "
                    "carried over because their new forms could not be verified to be conjugates."
                )
                continue
        kept[i] = j
    return kept


def transform_coframe(
    original_coframe: abstract_coframe,
    transformations: list | tuple | dict,
    new_coframe_basis=None,
    new_coframe_labels=None,
    min_conj_rules=None,
    label=None,
    frame_labels=None,
    frame_label=None,
    with_conjugates=True,
    register_in_vmf=False,
    _caller="transform_coframe",
):
    original_basis = original_coframe.forms
    dimension = len(original_basis)
    register = register_in_vmf is True
    if label is not None and not register:
        dgcv_warning(
            "`transform_coframe` received `label` without `register_in_vmf=True`, so the new coframe was not "
            "registered."
        )
        label = None
    if register and label is None:
        label = "CF_" + create_key()
    if frame_labels is not None:
        frame_labels = [str(name) for name in frame_labels]
        if len(frame_labels) != dimension:
            raise ValueError(
                f"the dual frame needs {dimension} labels; received {len(frame_labels)}"
            )
        if register:
            if frame_label is None:
                frame_label = f"{label}_frame"
            validate_creator_labels("eds_frames", (frame_label,), frame_labels)
    if (
        new_coframe_labels is None
        and isinstance(new_coframe_basis, (list, tuple))
        and new_coframe_basis
        and all(isinstance(term, str) for term in new_coframe_basis)
    ):
        new_coframe_labels, new_coframe_basis = new_coframe_basis, None
    minted = False
    if new_coframe_basis is None:
        if new_coframe_labels is None:
            new_coframe_basis = list(original_basis)
        elif (
            isinstance(new_coframe_labels, (list, tuple))
            and all(isinstance(term, str) for term in new_coframe_labels)
            and len(new_coframe_labels) == dimension
        ):
            minted = True
        else:
            raise ValueError(
                "`transform_coframe` must either be given a list of DF objects for `new_coframe_basis` or a list of string labels for `new_coframe_labels` from which to create a new basis."
            )
    elif len(new_coframe_basis) != dimension:
        raise ValueError(
            f"If provided, the `new_coframe_basis` list given to `transform_coframe` must match the original coframe's basis size. In this case the list had length {len(new_coframe_basis)} while {dimension} was expected."
        )

    close = with_conjugates and min_conj_rules is None
    settled = set()
    if (
        isinstance(transformations, (list, tuple))
        and all(isinstance(term, (list, tuple)) for term in transformations)
        and all(len(term) == 2 for term in transformations)
    ):
        transformations = {term[0]: term[1] for term in transformations}
    if isinstance(transformations, dict):
        if close:
            transformations, settled = _closed_rules(original_coframe, transformations)
        new_basis = tuple([df.subs(transformations) for df in original_basis])
    elif get_dgcv_category(transformations) == "array" and len(getattr(transformations, "shape", ())) == 2:
        size = transformations.shape[0]
        if transformations.shape[1] != size or size > dimension:
            raise ValueError(
                "A matrix given to `transform_coframe` must be square and no larger than the coframe."
            )
        rules = {
            original_basis[i]: _combined(
                [transformations[i, j] for j in range(size)], original_basis[:size]
            )
            for i in range(size)
        }
        if close:
            rules, settled = _closed_rules(original_coframe, rules)
        new_basis = tuple(rules.get(form, form) for form in original_basis)
    elif (
        isinstance(transformations, (list, tuple))
        and all(isinstance(term, _form_types) for term in transformations)
        and len(transformations) == dimension
    ):
        new_basis = tuple(transformations)
    else:
        raise TypeError(
            f"transformation rules given to `transform_coframe` must be either a dictionary (or dict-like list of pairs) whose keys belong to the old coframe basis and whose values are the new DF they transform to, or a list of new DF with proper length expressed in terms of the old basis, or a square `matrix_dgcv` no larger than the coframe: not {transformations}"
        )
    if min_conj_rules is None:
        min_conj_rules = (
            _carried_pairs(original_coframe, new_basis, settled, _caller) if close else {}
        )
    if minted:
        if register:
            paired = {}
            if creator_label_check_enabled():
                paired = min_conj_rules
            partnered = set(paired) | set(paired.values())
            new_coframe_basis = [
                _DFFactory(term, 1, return_obj=True, mint_conjugate=index not in partnered)[
                    "original"
                ]
                for index, term in enumerate(new_coframe_labels)
            ]
            for i, j in paired.items():
                _pair_registered_forms(new_coframe_basis[i], new_coframe_basis[j])
        else:
            new_coframe_basis = [
                abstract_differential_form_atom(1, 1, label=term) for term in new_coframe_labels
            ]
    new_basis_squares = []
    new_basis_squares_labels = []
    for j, el1 in enumerate(new_basis):
        el1Alt = new_coframe_basis[j]
        for k, el2 in enumerate(new_basis[j + 1 :]):
            el2Alt = new_coframe_basis[j + 1 :][k]
            new_basis_squares += [el1 * el2]
            new_basis_squares_labels += [el1Alt * el2Alt]
    varLabel = create_key(prefix="coeff")
    cVars = _disposable_symbols(varLabel, len(new_basis_squares))
    new_structure_eqns = dict()
    if new_basis_squares:
        general_elem = sum(
            [j * k for j, k in zip(cVars[1:], new_basis_squares[1:])],
            cVars[0] * new_basis_squares[0],
        )
        general_elem_new_basis = sum(
            [j * k for j, k in zip(cVars[1:], new_basis_squares_labels[1:])],
            cVars[0] * new_basis_squares_labels[0],
        )

    for df_atom, df in zip(new_coframe_basis, new_basis):
        from ..core.solvers import solve_dgcv

        if not new_basis_squares:
            new_structure_eqns[df_atom] = abstract_differential_form([])
            continue
        new_extD = extDer(df, original_coframe)
        eqns = [new_extD - general_elem]
        solution = solve_dgcv(
            eqns,
            cVars,
            method="linsolve",
            pass_to_symbolic_engine=False,
            simplify_pivots=True,
            simplify_result=False,
        )
        if len(solution) > 1:
            raise ValueError("The given coframe transformation rule is not invertible")
        if len(solution) < 1:
            raise ValueError(
                "Unable to compute new coframe structure equations w.r.t. given transformation rule"
            )
        value = general_elem_new_basis.subs(solution[0])
        if not isinstance(value, abstract_differential_form):
            value = abstract_differential_form([value] if not _scalar_is_zero(value) else [])
        new_structure_eqns |= {df_atom: value}

    frame, coordinate_forms, parameters = _bridges.transformed_slots(
        original_coframe, new_basis
    )
    if coordinate_forms is not None:
        potentials = _bridges.coordinate_potentials(new_coframe_basis, coordinate_forms, parameters)
        potential_index = None
    else:
        potentials, potential_index = _bridges.transformed_potentials(
            original_coframe, new_coframe_basis, new_basis
        )
    new_coframe = abstract_coframe(
        new_coframe_basis,
        new_structure_eqns,
        min_conj_rules=min_conj_rules,
        frame=frame,
        coordinate_forms=coordinate_forms,
        parameters=parameters,
        potentials=potentials,
        potential_index=potential_index,
    )
    if register:
        label = validate_label(label)
        _register_coframe(
            label, new_coframe, [form.label for form in new_coframe_basis], [], None
        )
        _register_primary(new_coframe, only_unset=True)
        if frame_labels is not None:
            frame_label = validate_label(frame_label)
            frame = abstract_frame(new_coframe, frame_labels, frame_label)
            new_coframe._abstract_frame = frame
            _register_frame(frame_label, frame, frame_labels)
    else:
        if minted and creator_label_check_enabled():
            new_coframe._own()
        if frame_labels is not None:
            new_coframe._abstract_frame = abstract_frame(new_coframe, frame_labels, frame_label)
    return new_coframe
