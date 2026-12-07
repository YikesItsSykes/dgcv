"""
package: dgcv - Differential Geometry with Complex Variables

sub-package: dgcv.eds - Exterior Differential Systems

module: dgcv.eds._g_structures

---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

from dataclasses import dataclass
from fractions import Fraction

from .._aux._backends._calculus import diff as _routed_diff
from .._aux._backends._symbolic_router import (
    _scalar_is_zero,
    get_free_symbols,
    is_zero_knowing_zero_is_expected,
)
from .._aux._backends._symbolic_router import conjugate as _routed_conjugate
from .._aux._backends._symbolic_router import simplify as _routed_simplify
from .._aux._backends._symbolic_router import subs as _routed_subs
from .._aux._backends._types_and_constants import rational
from .._aux._utilities._config import dgcv_warning, get_variable_registry
from .._aux._vmf._safeguards import (
    available_labels,
    create_key,
    creator_label_check_enabled,
    validate_creator_labels,
    validate_label,
)
from .._aux._vmf.vmf import clearVar
from .._aux.printing.printing._eds import conjugation_prefix
from ..core.arrays import matrix_dgcv
from ..core.solvers import solve_dgcv
from . import _bridges
from ._atoms import zero_form_atom
from ._coframes import abstract_coframe
from ._creators import (
    _coframe_label_of,
    _DFFactory,
    _pair_registered_forms,
    _prefix_labels,
    _register_coframe,
    _register_primary,
    _zeroFormFactory,
)
from ._forms import abstract_differential_form, abstract_differential_form_atom
from .eds_operations import (
    _carried_pairs,
    _closed_rules,
    _combined,
    _conjugate_rows,
    _row,
)
from .eds_representations import DF_representation

_NAME = "lift_coframe_to_G_structure"
_SHAPE_TEXT = "The structure group must be a square matrix no larger than the coframe."
_GROUP_TEXT = "The supplied structure group does not appear to be a group."
_INDEPENDENCE_TEXT = "The variables of the supplied structure group are not independent."
_IDENTITY_TEXT = "Could not find the identity of the supplied structure group; pass `identity=`."


@dataclass(frozen=True)
class G_structure_data:
    vertical_forms: tuple
    vertical_form_matrix: object
    generators: dict
    structure_constants: dict
    coefficients: dict
    group_variables: dict


def _as_matrix(value, dimension):
    if not isinstance(value, matrix_dgcv):
        try:
            value = matrix_dgcv(value)
        except Exception:
            raise TypeError(_SHAPE_TEXT) from None
    shape = value.shape
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] > dimension:
        raise ValueError(_SHAPE_TEXT)
    return value


def _entries(matrix):
    return [[matrix[i, j] for j in range(matrix.ncols)] for i in range(matrix.nrows)]


def _flat(matrix):
    return [matrix[i, j] for i in range(matrix.nrows) for j in range(matrix.ncols)]


def _columns(vectors):
    return matrix_dgcv([[vector[p] for vector in vectors] for p in range(len(vectors[0]))])


def _names(value):
    return {str(symbol) for symbol in get_free_symbols(value) or ()}


def _completed(coframe, matrix, with_conjugates):
    forms = coframe.forms
    size = matrix.shape[0]
    rules = {
        forms[i]: _combined([matrix[i, j] for j in range(size)], forms[:size])
        for i in range(size)
    }
    settled = set()
    if with_conjugates:
        rules, settled = _closed_rules(coframe, rules)
    basis = tuple(rules.get(form, form) for form in forms)
    return basis, settled, [_row(new, forms) for new in basis]


def _real_forms(coframe, basis, rows):
    conj = coframe.conj_rules
    return {
        k
        for k, form in enumerate(coframe.forms)
        if "real" in form._markers
        and conj[k] == k
        and (basis[k] is form or _conjugate_rows(coframe, rows[k], rows[k]))
    }


def _group_variables(rows, coframe, with_conjugates):
    found = {}
    for row in rows:
        for entry in row:
            for symbol in sorted(get_free_symbols(entry) or (), key=str):
                if str(symbol) not in found and not _bridges._is_parameter(symbol, coframe):
                    found[str(symbol)] = symbol
    bars = {name: str(_routed_conjugate(symbol)) for name, symbol in found.items()}
    partners = {}
    primaries = []
    for name in found:
        if name in partners.values():
            continue
        primaries.append(name)
        if with_conjugates and bars[name] != name and bars[name] in found:
            partners[name] = bars[name]
    ordered = primaries + [partners[name] for name in primaries if name in partners]
    pairs = {ordered.index(name): ordered.index(bar) for name, bar in partners.items()}
    real = {index for index, name in enumerate(ordered) if bars[name] == name}
    return [found[name] for name in ordered], ordered, [bars[name] for name in ordered], pairs, real


def _tidy(value):
    value = _routed_simplify(value)
    if isinstance(value, Fraction) and value.denominator == 1:
        return value.numerator
    return value


def _reciprocal(value):
    if isinstance(value, Fraction):
        return rational(value.denominator, value.numerator)
    if isinstance(value, int):
        return rational(1, value)
    return 1 / value


def _at(value, point):
    if not point:
        return value
    return _routed_simplify(_routed_subs(value, point))


def _solved(equations, unknowns):
    try:
        return solve_dgcv(equations, unknowns)
    except Exception:
        return []


def _determined(solutions, unknowns, allowed):
    for solution in solutions:
        solved = {str(key): value for key, value in solution.items()}
        if all(str(v) in solved and _names(solved[str(v)]) <= allowed for v in unknowns):
            return {v: solved[str(v)] for v in unknowns}
    return None


def _stepwise(equations, unknowns, allowed):
    remaining = {str(v): v for v in unknowns}
    found = {}
    while remaining:
        for equation in equations:
            equation = _at(equation, found)
            free = _names(equation) & set(remaining)
            if len(free) != 1:
                continue
            v = remaining[free.pop()]
            step = _determined(_solved([equation], [v]), [v], allowed)
            if step is not None:
                break
        else:
            return None
        found.update(step)
        del remaining[str(v)]
    if all(is_zero_knowing_zero_is_expected(_at(equation, found)) for equation in equations):
        return found
    return None


def _base_point(rows, variables, names, bars, identity):
    values = {str(key): value for key, value in dict(identity or {}).items()}
    for name, bar in zip(names, bars):
        if name not in values and bar in values:
            values[name] = _routed_conjugate(values[bar])
    point = {v: values[name] for v, name in zip(variables, names) if name in values}
    unknowns = [v for v, name in zip(variables, names) if name not in values]
    if not unknowns:
        return point
    wanted = {str(v) for v in unknowns}
    equations = []
    allowed = set()
    for i, row in enumerate(rows):
        for j, entry in enumerate(row):
            equation = _at(entry, point) - (1 if i == j else 0)
            free = _names(equation)
            if free & wanted:
                equations.append(equation)
                allowed |= free - wanted
            elif not is_zero_knowing_zero_is_expected(equation):
                raise ValueError(_IDENTITY_TEXT)
    found = _determined(_solved(equations, unknowns), unknowns, allowed)
    if found is None:
        found = _stepwise(equations, unknowns, allowed)
    if found is None:
        raise ValueError(_IDENTITY_TEXT)
    point.update(found)
    return point


def _evaluated(rows, point):
    return [[_at(entry, point) for entry in row] for row in rows]


def _is_identity(rows):
    return all(
        _scalar_is_zero(_tidy(entry - (1 if i == j else 0)))
        for i, row in enumerate(rows)
        for j, entry in enumerate(row)
    )


def _generators(rows, variables, point, base_inverse):
    out = []
    for v in variables:
        derivative = [[_routed_diff(entry, v) for entry in row] for row in rows]
        derivative = matrix_dgcv(
            [[0 if _scalar_is_zero(entry) else _at(entry, point) for entry in row] for row in derivative]
        )
        if base_inverse is not None:
            derivative = derivative @ base_inverse
        out.append(derivative.apply(_tidy))
    return out


def _structure_constants(generators):
    count = len(generators)
    if matrix_dgcv([_flat(E) for E in generators]).rank() < count:
        raise ValueError(_INDEPENDENCE_TEXT)
    pairs = [(s, t) for s in range(count) for t in range(s + 1, count)]
    constants = {}
    if pairs:
        brackets = [
            _flat(generators[s] @ generators[t] - generators[t] @ generators[s])
            for s, t in pairs
        ]
        solutions, inconsistent, _ = _columns([_flat(E) for E in generators]).solve_right_batch(
            _columns(brackets), zero_test=is_zero_knowing_zero_is_expected
        )
        if inconsistent:
            raise ValueError(_GROUP_TEXT)
        for (s, t), solution in zip(pairs, solutions):
            for rho, value in enumerate(solution):
                value = _tidy(value)
                if not _scalar_is_zero(value):
                    constants[(s, t, rho)] = value
    return constants


def _base_slots(coframe):
    index = {form: position for position, form in enumerate(coframe.forms)}
    return {
        (index[form_i], index[form_j], index[form_l]): value
        for (form_i, form_j, form_l), value in coframe.coefficients().items()
    }


def _transported(slots, g, h):
    size = len(g)
    totals = {}
    for (i, j, origin), value in slots.items():
        minors = {}
        for m in range(size):
            if _scalar_is_zero(h[i][m]):
                continue
            for n in range(size):
                if n == m or _scalar_is_zero(h[j][n]):
                    continue
                key, term = (m, n), h[i][m] * h[j][n]
                if m > n:
                    key, term = (n, m), -term
                minors[key] = minors[key] + term if key in minors else term
        for k in range(size):
            if _scalar_is_zero(g[k][origin]):
                continue
            scale = g[k][origin] * value
            for (m, n), minor in minors.items():
                slot = (m, n, k)
                totals[slot] = totals[slot] + scale * minor if slot in totals else scale * minor
    return _cleaned(totals)


def _value_span(coframe, slots):
    constant = {}
    families = {}
    for slot, value in slots.items():
        if _bridges._constant_on(value, coframe):
            constant[slot] = value
            continue
        varying = frozenset(
            str(symbol)
            for symbol in get_free_symbols(value) or ()
            if not _bridges._is_parameter(symbol, coframe)
        )
        for representative, vector in families.setdefault(varying, []):
            ratio = _tidy(value / representative)
            if _bridges._constant_on(ratio, coframe):
                vector[slot] = ratio
                break
        else:
            families[varying].append((value, {slot: 1}))
    vectors = [vector for family in families.values() for _, vector in family]
    return [constant] + vectors if constant else vectors


def _cleaned(vector):
    out = {}
    for slot, value in vector.items():
        value = _tidy(value)
        if not _scalar_is_zero(value):
            out[slot] = value
    return out


def _acted(vector, rows, columns):
    image = {}

    def add(first, second, target, value):
        slot = (first, second, target)
        if first > second:
            slot, value = (second, first, target), -value
        image[slot] = image[slot] + value if slot in image else value

    for (i, j, origin), weight in vector.items():
        for k, entry in columns[origin].items():
            add(i, j, k, weight * entry)
        for m, entry in rows[i].items():
            if m != j:
                add(m, j, origin, -weight * entry)
        for n, entry in rows[j].items():
            if n != i:
                add(i, n, origin, -weight * entry)
    return _cleaned(image)


def _reduced(vector, echelon):
    while True:
        pivot = next((slot for slot in sorted(vector) if slot in echelon), None)
        if pivot is None:
            return vector
        row, factor = echelon[pivot], vector[pivot]
        vector = _cleaned(
            {
                slot: vector.get(slot, 0) - factor * row.get(slot, 0)
                for slot in set(vector) | set(row)
            }
        )


def _moved_slots(seeds, generators, size):
    operators = []
    for E in generators:
        rows = {i: {} for i in range(size)}
        columns = {i: {} for i in range(size)}
        for i in range(size):
            for j in range(size):
                if not _scalar_is_zero(E[i, j]):
                    rows[i][j] = columns[j][i] = E[i, j]
        operators.append((rows, columns))
    echelon = {}
    queue = []

    def admit(vector):
        vector = _reduced(vector, echelon)
        if vector:
            lead = min(vector)
            scale = _reciprocal(vector[lead])
            vector = {slot: _tidy(value * scale) for slot, value in vector.items()}
            echelon[lead] = vector
            queue.append(vector)

    for seed in seeds:
        admit(seed)
    moved = set()
    while queue:
        vector = queue.pop()
        for rows, columns in operators:
            image = _acted(vector, rows, columns)
            moved.update(image)
            admit(image)
    return moved


def _lifted_slots(coframe, slots, generators, targets):
    moved = _moved_slots(_value_span(coframe, slots), generators, coframe.dimension)
    targets = set(targets)
    generic = {slot for slot in moved if slot[2] in targets}
    constants = {}
    for slot, value in slots.items():
        if slot[2] not in targets or slot in generic:
            continue
        if _bridges._constant_on(value, coframe):
            constants[slot] = value
        else:
            generic.add(slot)
    return constants, sorted(generic)


def _family_stem(label):
    prefix = conjugation_prefix()
    if prefix and label.startswith(prefix):
        label = label[len(prefix) :]
    cuts = [label.find(mark) for mark in ("_low_", "_hi_") if mark in label]
    return label[: min(cuts)] if cuts else label


def _base_coefficient_stem(coframe):
    label = _coframe_label_of(coframe)
    if label is not None:
        parent = get_variable_registry()["eds"]["coframes"][label].get("cousins_parent")
        if parent:
            return parent
    stems = {_family_stem(atom.label) for atom in coframe.coefficient_atoms()}
    return stems.pop() if len(stems) == 1 else "Gamma"


def _decoration(decorations):
    if decorations is None:
        return ""
    if isinstance(decorations, str):
        decorations = [decorations]
    return "".join(f"{str(item).rstrip('_')}_" for item in decorations)


def _decorated(label, decoration):
    prefix = conjugation_prefix()
    if prefix and label.startswith(prefix):
        return prefix + decoration + label[len(prefix) :]
    return decoration + label


def _all_free(labels, taken):
    prefix = conjugation_prefix()
    names = list(
        dict.fromkeys(
            name[len(prefix) :] if prefix and name.startswith(prefix) else name for name in labels
        )
    )
    return available_labels(*names, taken=taken) == tuple(names)


def _stem_labels(stem, count, pairs):
    partners = set(pairs.values())
    primaries = [index for index in range(count) if index not in partners]
    names = dict(zip(primaries, _prefix_labels(stem, len(primaries))))
    prefix = conjugation_prefix()
    for index, partner in pairs.items():
        names[partner] = prefix + names[index]
    return [names[index] for index in range(count)]


def _listed_labels(given, count, pairs):
    given = [str(name) for name in given]
    partners = set(pairs.values())
    primaries = [index for index in range(count) if index not in partners]
    if len(given) == count:
        return given
    if len(given) != len(primaries):
        raise ValueError(
            f"The vertical forms need {len(primaries)} labels; received {len(given)}."
        )
    names = dict(zip(primaries, given))
    prefix = conjugation_prefix()
    for index, partner in pairs.items():
        names[partner] = prefix + names[index]
    return [names[index] for index in range(count)]


def _minted_forms(labels, pairs, real, register):
    if not register:
        return [
            abstract_differential_form_atom(
                1, 1, label=name, _markers=frozenset({"real"}) if index in real else frozenset()
            )
            for index, name in enumerate(labels)
        ]
    owned = creator_label_check_enabled()
    prefix = conjugation_prefix()
    partners = set(pairs.values())
    forms = [None] * len(labels)
    for index, name in enumerate(labels):
        if index in partners:
            continue
        partner = pairs.get(index)
        if partner is None:
            forms[index] = _DFFactory(name, 1, assumeReal=index in real, return_obj=True)[
                "original"
            ]
        elif labels[partner] == prefix + name:
            minted = _DFFactory(name, 1, return_obj=True)
            forms[index], forms[partner] = minted["original"], minted["conjugated"]
        else:
            forms[index], forms[partner] = (
                _DFFactory(term, 1, return_obj=True, mint_conjugate=not owned)["original"]
                for term in (name, labels[partner])
            )
            if owned:
                _pair_registered_forms(forms[index], forms[partner])
    return forms


def lift_coframe_to_G_structure(
    coframe,
    structure_group,
    new_coframe_labels=None,
    vertical_labels=None,
    str_eqns_labels=None,
    decorate_lifts=None,
    identity=None,
    with_conjugates=True,
    label=None,
    register_in_vmf=False,
    return_structure_data=False,
):
    register = register_in_vmf is True
    if label is not None and not register:
        dgcv_warning(
            f"`{_NAME}` received `label` without `register_in_vmf=True`, so the new coframe was not "
            "registered."
        )
        label = None
    size = coframe.dimension
    matrix = _as_matrix(structure_group, size)
    basis, settled, g = _completed(coframe, matrix, with_conjugates)
    base_pairs = _carried_pairs(coframe, basis, settled, _NAME) if with_conjugates else {}
    base_real = _real_forms(coframe, basis, g)

    variables, names, bars, vertical_pairs, vertical_real = _group_variables(
        g, coframe, with_conjugates
    )
    generators = []
    structure_constants = {}
    point = _base_point(g, variables, names, bars, identity) if variables else {}
    base_matrix = _evaluated(g, point)
    slots = _base_slots(coframe)
    base_inverse = None
    if not _is_identity(base_matrix):
        base_inverse = matrix_dgcv(base_matrix).inverse().apply(_tidy)
        slots = _transported(slots, base_matrix, _entries(base_inverse))
    if variables:
        generators = _generators(g, variables, point, base_inverse)
        structure_constants = _structure_constants(generators)

    base_partners = set(base_pairs.values())
    targets = [k for k in range(size) if k not in base_partners]
    constant_slots, generic_slots = _lifted_slots(coframe, slots, generators, targets)

    count = len(variables)
    base_labels = vertical_names = None
    if isinstance(new_coframe_labels, str):
        base_labels = _stem_labels(new_coframe_labels, size, base_pairs)
    elif new_coframe_labels is not None:
        base_labels = [str(name) for name in new_coframe_labels]
        if len(base_labels) != size:
            raise ValueError(
                f"The lifted coframe needs {size} labels; received {len(base_labels)}."
            )
    if isinstance(vertical_labels, str):
        vertical_names = _stem_labels(vertical_labels, count, vertical_pairs)
    elif vertical_labels is not None:
        vertical_names = _listed_labels(vertical_labels, count, vertical_pairs)
    decoration = _decoration(decorate_lifts)
    lifted_labels = [_decorated(form.label, decoration) for form in coframe.forms]
    if register:
        if label is None:
            label = "CF_" + create_key()
        given = (base_labels or []) + (vertical_names or [])
        validate_creator_labels(
            "eds_coframes", (label,), given + [str_eqns_labels if generic_slots else None]
        )
        if creator_label_check_enabled():
            clearVar(label, report=False)
        taken = given + [str_eqns_labels, label]
        stems = ("Gamma", "gamma")
        if decoration:
            stems = (decoration + _base_coefficient_stem(coframe),) + stems
        form_stem, vertical_stem, coefficient_stem = available_labels(
            ("theta", "psi"), "tau", stems, taken=taken
        )
        if decoration and _all_free(lifted_labels, taken):
            form_stem = None
    else:
        form_stem = None
        coefficient_stem = decoration + _base_coefficient_stem(coframe)
    if base_labels is None and form_stem is None:
        base_labels = lifted_labels
    elif base_labels is None:
        base_labels = _stem_labels(form_stem, size, base_pairs)
    if not register:
        (vertical_stem,) = available_labels("tau", taken=base_labels, consult_vmf=False)
    if vertical_names is None:
        vertical_names = _stem_labels(vertical_stem, count, vertical_pairs)
    if str_eqns_labels is None:
        str_eqns_labels = coefficient_stem
    form_labels = base_labels + vertical_names
    coefficient_labels = [
        f"{str_eqns_labels}_low_{m + 1}_{n + 1}_hi_{k + 1}" for m, n, k in generic_slots
    ]
    stem = str_eqns_labels if generic_slots else None

    pairs = dict(base_pairs) | {
        size + first: size + second for first, second in vertical_pairs.items()
    }
    real = base_real | {size + index for index in vertical_real}
    forms = _minted_forms(form_labels, pairs, real, register)
    lifted = abstract_coframe(
        forms,
        {form: abstract_differential_form([]) for form in forms},
        pairs,
        parameters=coframe.parameters,
    )
    if register:
        _register_primary(lifted)
        label = validate_label(label)
        atoms = ()
        if generic_slots:
            atoms = _zeroFormFactory(
                stem,
                {"low_hi_pairs": [[[m + 1, n + 1], [k + 1]] for m, n, k in generic_slots]},
                coframe=lifted,
            )
    else:
        lifted._own()
        atoms = tuple(zero_form_atom(name, coframe=lifted) for name in coefficient_labels)

    horizontal, vertical = forms[:size], forms[size:]
    slot_values = dict(constant_slots) | dict(zip(generic_slots, atoms))
    terms = {k: [] for k in targets}
    for E, tau in zip(generators, vertical):
        for k in targets:
            for m in range(size):
                if not _scalar_is_zero(E[k, m]):
                    terms[k].append(E[k, m] * tau * horizontal[m])
    for (m, n, k), value in slot_values.items():
        terms[k].append(value * horizontal[m] * horizontal[n])
    equations = {horizontal[k]: abstract_differential_form(terms[k]) for k in targets}
    for rho, tau in enumerate(vertical):
        equations[tau] = abstract_differential_form(
            [
                value * vertical[s] * vertical[t]
                for (s, t, target), value in structure_constants.items()
                if target == rho
            ]
        )
    lifted.update_structure_equations(
        replace_eqns=equations, simplify=False, with_conjugates=with_conjugates
    )
    if register:
        _register_coframe(label, lifted, [form.label for form in forms], coefficient_labels, stem)
    if not return_structure_data:
        return lifted
    pi = DF_representation(
        size,
        size,
        [
            [
                _combined([E[k, m] for E in generators], vertical) if generators else 0
                for m in range(size)
            ]
            for k in range(size)
        ],
    )
    return lifted, G_structure_data(
        vertical_forms=tuple(vertical),
        vertical_form_matrix=pi,
        generators=dict(zip(vertical, generators)),
        structure_constants=structure_constants,
        coefficients=dict(zip(atoms, generic_slots)),
        group_variables=dict(zip(vertical, variables)),
    )
