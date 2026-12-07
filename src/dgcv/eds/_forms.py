"""
package: dgcv - Differential Geometry with Complex Variables

sub-package: dgcv.eds - Exterior Differential Systems

module: dgcv.eds._forms

---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

import itertools
import numbers
import os
import weakref

from .._aux._backends._cls_coercion import register_legacy_sympy_class
from .._aux._backends._display import latex as _routed_latex
from .._aux._backends._engine import engine_kind
from .._aux._backends._symbolic_router import (
    _scalar_is_minus_one,
    _scalar_is_one,
    _scalar_is_zero,
    get_free_symbols,
    scalars_equal,
)
from .._aux._backends._symbolic_router import ratio as _routed_ratio
from .._aux._backends._symbolic_router import simplify as _routed_simplify
from .._aux._backends._types_and_constants import (
    OP_ADD,
    as_engine_scalar,
    expr_numeric_types,
    expr_types,
    integer,
    op_expr,
    to_active_engine,
)
from .._aux._utilities._config import dgcv_warning, get_variable_registry
from .._aux._vmf._safeguards import (
    creator_label_check_enabled,
    get_dgcv_category,
    query_dgcv_categories,
    retrieve_passkey,
)
from .._aux.printing.printing._eds import (
    bar_label_latex,
    conjugation_prefix,
    ext_der_latex,
    ext_der_repr,
    ext_der_str,
)
from .._aux.printing.printing._string_processing import coeff_needs_parens_latex
from ..core.base import dgcv_class
from ..core.combinatorics.combinatorics import weightedPermSign
from ..core.tensors import tensorProduct
from ._atoms import (
    SortableObj,
    _custom_conj,
    _new_bridge,
    _zero_obstruction,
    barSortedStr,
    zero_form_atom,
)
from ._zero_forms import (
    _sympy_to_abstract_ZF,
    _zf_coeff_str,
    zero_form_class,
)


class _coefficient_mapped:
    def __dgcv_conjugate__(self, symbolic=False):
        return self._eval_conjugate()

    def __dgcv_apply__(self, func, **kwargs):
        return self._map_coefficients(lambda coeff: func(coeff, **kwargs))

    def simplify(self, **kwargs):
        return self._eval_simplify(**kwargs)

    def factor(self, **kwargs):
        return self._induce_method_from_descending("factor", **kwargs)

    def expand(self, **kwargs):
        return self._induce_method_from_descending("expand", **kwargs)

    def trigsimp(self, **kwargs):
        return self._induce_method_from_descending("trigsimp", **kwargs)

    def cancel(self, **kwargs):
        return self._induce_method_from_descending("cancel", **kwargs)

    def together(self, **kwargs):
        return self._induce_method_from_descending("together", **kwargs)

    def apart(self, **kwargs):
        return self._induce_method_from_descending("apart", **kwargs)

    def ratsimp(self, **kwargs):
        return self._induce_method_from_descending("ratsimp", **kwargs)

    def powsimp(self, **kwargs):
        return self._induce_method_from_descending("powsimp", **kwargs)

    def logcombine(self, **kwargs):
        return self._induce_method_from_descending("logcombine", **kwargs)

    def expand_log(self, **kwargs):
        return self._induce_method_from_descending("expand_log", **kwargs)

    def expand_trig(self, **kwargs):
        return self._induce_method_from_descending("expand_trig", **kwargs)

    def expand_power_exp(self, **kwargs):
        return self._induce_method_from_descending("expand_power_exp", **kwargs)

    def expand_power_base(self, **kwargs):
        return self._induce_method_from_descending("expand_power_base", **kwargs)

    def numer(self, **kwargs):
        return self._induce_method_from_descending("numer", **kwargs)

    def denom(self, **kwargs):
        return self._induce_method_from_descending("denom", **kwargs)


def _unit_sign(coeff):
    if isinstance(coeff, (zero_form_atom, zero_form_class)):
        if coeff.is_one:
            return ""
        return "-" if (-1 * coeff).is_one else None
    if _scalar_is_one(coeff):
        return ""
    return "-" if _scalar_is_minus_one(coeff) else None


def _check_wedge_forms(forms):
    for form in forms:
        if _is_scaled_form(form):
            raise ValueError(
                f"`coefficient` expects unit basis forms; received the scaled form {form}"
            )
        if not isinstance(form, abstract_differential_form_atom) or form.degree == 0:
            raise TypeError(
                "`coefficient` expects basis form atoms of positive degree as its arguments"
            )


def _check_modulo_forms(forms):
    for form in forms:
        if (
            not isinstance(form, abstract_differential_form_atom)
            or form.degree != 1
            or not _scalar_is_one(form.coeff)
            or form.primary_coframe is None
        ):
            raise TypeError(
                f"`modulo` expects unit 1-forms of a coframe; received {form!r}"
            )


def _is_parenthesized(text):
    if not (text.startswith("(") and text.endswith(")")):
        return False
    depth = 0
    for place, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return place == len(text) - 1
    return False


def _scaled_form_latex(coeff, unit):
    body = unit._latex()
    if isinstance(coeff, (zero_form_atom, zero_form_class)):
        coeff_latex = _routed_latex(coeff)
        if coeff_needs_parens_latex(coeff_latex):
            coeff_latex = f"\\left({coeff_latex}\\right)"
        return f"{coeff_latex}{body}"
    coeff = as_engine_scalar(coeff)
    if _scalar_is_one(coeff):
        return body
    if _scalar_is_minus_one(coeff):
        return f"-{body}"
    coeff_latex = _routed_latex(coeff)
    if op_expr(coeff) == OP_ADD:
        coeff_latex = f"\\left({coeff_latex}\\right)"
    return f"{coeff_latex}{body}"


def _is_scaled_form(obj):
    return isinstance(obj, abstract_differential_form_monomial) and obj._lone


def _is_single_form(obj):
    return isinstance(obj, abstract_differential_form_atom) or _is_scaled_form(obj)


def _wedge_coefficient(forms, tail, scalar):
    if len(forms) != len(tail) or len(set(forms)) != len(forms):
        return 0
    places = []
    for form in forms:
        for place, factor in enumerate(tail):
            if factor == form:
                places.append(place)
                break
        else:
            return 0
    sign = weightedPermSign(
        [SortableObj((form, place)) for form, place in zip(forms, places)],
        list(forms),
        use_degree_attribute=True,
    )
    return scalar if sign == 1 else -scalar


def _bare_scalar(value):
    if not isinstance(value, zero_form_class):
        return value
    base = value._base
    if base is None:
        symbols = value.free_symbols
        if len(symbols) == 1:
            atom = next(iter(symbols))
            if isinstance(atom, zero_form_atom) and value == atom:
                return atom
        return value
    return base if isinstance(base, zero_form_atom) else value


def _exact_quotient(x, y):
    if isinstance(x, (zero_form_atom, zero_form_class)) or isinstance(
        y, (zero_form_atom, zero_form_class)
    ):
        return x / y
    return _routed_ratio(x, y)


def _repeats_odd_factor(factors):
    if len(factors) == len(set(factors)):
        return False
    seen = set()
    for factor in factors:
        if factor in seen:
            if factor.degree % 2:
                return True
        else:
            seen.add(factor)
    return False


def _is_formal_atom(factor):
    return factor.label is None and factor.ext_deriv_order and factor.degree


def _wedge_place(factor):
    generator = factor._gen
    if generator is not None:
        return (factor.degree, barSortedStr(factor.label), generator._order, "")
    text = str(factor.coeff) if _is_formal_atom(factor) else ""
    return (factor.degree, barSortedStr(None), 0, text)


def _factor_ids(factors):
    return tuple(
        "<Coeff>"
        if place == 0 and factor.label is None
        else (
            factor._term_id
            if factor._gen is not None
            else (factor if _is_formal_atom(factor) else "<None>")
        )
        for place, factor in enumerate(factors)
    )


def _extDer_target(form):
    if isinstance(form, zero_form_class):
        form = _bare_scalar(form)
    if isinstance(form, zero_form_atom):
        if not form._has_indices():
            return form
    else:
        if isinstance(form, abstract_differential_form) and len(form.terms) == 1:
            form = form.terms[0]
        if _is_scaled_form(form) and _scalar_is_one(form.factors_sorted[0].coeff):
            form = form.factors_sorted[1]
        if (
            isinstance(form, abstract_differential_form_atom)
            and form._gen is not None
            and _scalar_is_one(form.coeff)
        ):
            return form
    raise TypeError(
        f"the exterior derivative is declared for dgcv differential form atoms: received {form}"
    )


def _extDer_value(value):
    if value is None or isinstance(
        value,
        (
            abstract_differential_form,
            abstract_differential_form_monomial,
            abstract_differential_form_atom,
        ),
    ):
        return value
    if isinstance(value, (zero_form_atom, zero_form_class)) or isinstance(
        value, expr_numeric_types()
    ):
        return abstract_differential_form([abstract_differential_form_atom(value, 0)])
    return value


def _extDer_coframe(target):
    if isinstance(target, abstract_differential_form_atom):
        return target.primary_coframe
    return None


def _declared_extDer(form):
    value = form._dgcv_extD_hook
    if value is not None:
        return value
    partner = form._gen._partner
    if partner is None or partner is form._gen:
        return None
    order = form.ext_deriv_order
    twin = partner._derivatives.get(order) if order else partner
    value = None if twin is None else twin._dgcv_extD_hook
    return None if value is None else _custom_conj(value)


def set_extDer_value(form, value):
    target = _extDer_target(form)
    value = _extDer_value(value)
    coframe = _extDer_coframe(target)
    if coframe is None:
        target._set_dgcv_extD_hook(value)
        return
    for key, equation in coframe._conjugate_equations({target: value}).items():
        coframe.structure_equations[key] = (
            abstract_differential_form([]) if equation is None else equation
        )


def update_extDer_value(form, subs_rules, **kwargs):
    from ..symbolic_router import subs

    target = _extDer_target(form)
    coframe = _extDer_coframe(target)
    if coframe is None:
        current = target._dgcv_extD_hook
        if current is not None:
            target._set_dgcv_extD_hook(_extDer_value(subs(current, subs_rules, **kwargs)))
        return
    current = coframe.structure_equations.get(target)
    if current is not None:
        coframe.structure_equations[target] = _extDer_value(
            subs(current, subs_rules, **kwargs)
        )


_form_serials = itertools.count(1)
_SESSION = os.urandom(8).hex()
_generators = weakref.WeakValueDictionary()
_CONJUGATE_MARKERS = {"holomorphic": "antiholomorphic", "antiholomorphic": "holomorphic"}


def _normalized_coefficient(coeff):
    coeff = to_active_engine(coeff)
    if _scalar_is_zero(coeff):
        coeff = 0
    elif _scalar_is_one(coeff):
        coeff = 1
    if isinstance(coeff, numbers.Integral):
        coeff = integer(coeff)
    return coeff


class abstract_differential_form_atom(_coefficient_mapped, dgcv_class):
    _dgcv_class_check = retrieve_passkey()
    _dgcv_category = "abstDFAtom"
    _dgcv_categories = {"abstDFAtom", "eds_form"}

    def __dgcv_solve_bridge__(self, bridge):
        bridge.note_eds_forms()
        return bridge.lower(self._coeff)

    @property
    def __dgcv_zero_obstr__(self):
        return _zero_obstruction(self)

    def __new__(
        cls,
        coeff=1,
        degree=0,
        label=None,
        ext_deriv_order=0,
        _markers=frozenset(),
        _namespace=None,
    ):
        if isinstance(label, abstract_differential_form_atom):
            if label._gen is not None:
                return label._gen._atom(coeff, ext_deriv_order)
            label = None
        self = object.__new__(cls)
        coeff = _normalized_coefficient(coeff)
        if label is None:
            if ext_deriv_order:
                coeff = _bare_scalar(coeff)
            self._set_fields(coeff, degree, None, ext_deriv_order)
            self._gen = None
            self._own_markers = _markers
            return self
        owner = next((m for m in _markers if not isinstance(m, str)), None)
        strings = frozenset(m for m in _markers if isinstance(m, str))
        self._set_fields(integer(1), degree - ext_deriv_order, label, 0)
        self._set_generator(strings, owner, _namespace)
        if ext_deriv_order or not _scalar_is_one(coeff):
            return self._atom(coeff, ext_deriv_order)
        return self

    def __init__(
        self,
        coeff,
        degree,
        label=None,
        ext_deriv_order=0,
        _markers=frozenset(),
        _namespace=None,
    ):
        pass

    def _set_fields(self, coeff, degree, label, ext_deriv_order):
        self.label = label
        self.degree = degree
        self.coeff = coeff
        self._coeff = coeff
        self.ext_deriv_order = ext_deriv_order
        self._hash = None
        self._dgcv_extD_hook = None
        self.coeffs = [coeff]

    def _set_generator(self, markers, owner, namespace, token=None):
        label = self.label
        serial = next(_form_serials)
        hash_label = label
        if namespace is not None:
            if isinstance(namespace, tuple):
                key, hash_label = namespace, namespace[1]
            else:
                key = (namespace, label)
            order, term_id = 0, key
        elif (
            not isinstance(label, str)
            or self.degree == 0
            or not creator_label_check_enabled()
        ):
            key, order, term_id = label, 0, label
        else:
            key, order, term_id = serial, serial, (label, serial)
        self._gen = self
        self._hash_label = hash_label
        self._string_markers = markers
        self._owner = owner
        self._partner = None
        self._derivatives = {}
        self._namespace = namespace
        self._key = key
        self._by_label = order == 0 and namespace is None
        self._order = order
        self._term_id = term_id
        self._token = (_SESSION, serial) if token is None else token
        _generators[self._token] = self

    def _atom(self, coeff, order=0):
        coeff = _normalized_coefficient(coeff)
        if not _scalar_is_one(coeff):
            if self.degree + order:
                return abstract_differential_form_monomial._from_sorted(
                    coeff, (self._atom(1, order),)
                )
            obj = object.__new__(type(self))
            obj._set_fields(coeff, 0, self.label, 0)
            obj._gen = self
            return obj
        if not order:
            return self
        found = self._derivatives.get(order)
        if found is None:
            found = object.__new__(type(self))
            found._set_fields(coeff, self.degree + order, self.label, order)
            found._gen = self
            found._term_id = (self._term_id, order)
            self._derivatives[order] = found
        return found

    def _rescaled(self, coeff):
        generator = self._gen
        if generator is None:
            return abstract_differential_form_atom(
                coeff,
                self.degree,
                ext_deriv_order=self.ext_deriv_order,
                _markers=self._own_markers,
            )
        return generator._atom(coeff, self.ext_deriv_order)

    @property
    def _unit(self):
        generator = self._gen
        if generator is None:
            return self if _scalar_is_one(self.coeff) else self._rescaled(1)
        order = self.ext_deriv_order
        return generator._atom(1, order) if order else generator

    def _formal_derivative(self):
        generator = self._gen
        order = self.ext_deriv_order + 1
        if generator is None:
            return abstract_differential_form_atom(
                self.coeff,
                self.degree + 1,
                ext_deriv_order=order,
                _markers=frozenset(
                    m
                    for m in self._own_markers
                    if m != "holomorphic" and m != "antiholomorphic"
                ),
            )
        return generator._atom(self.coeff, order)

    def _fresh(self):
        generator = self._gen
        return abstract_differential_form_atom(
            1,
            generator.degree,
            label=generator.label,
            _markers=generator._string_markers,
            _namespace=generator._namespace,
        )

    def _same_form(self, other):
        first, second = self._gen, other._gen
        return first is second or (
            first is not None and second is not None and first._key == second._key
        )

    @property
    def _markers(self):
        generator = self._gen
        if generator is None:
            return self._own_markers
        owner = generator._owner
        if owner is None:
            return generator._string_markers
        return generator._string_markers | {owner}

    def _conjugate_generator(self):
        partner = self._paired_form()
        if partner is not None:
            return partner._gen
        if "real" in self._string_markers:
            return self
        partner = self._partner
        if partner is None:
            pref = conjugation_prefix()
            label = self.label
            if not isinstance(label, str):
                return self
            label = label[len(pref) :] if label.startswith(pref) else f"{pref}{label}"
            namespace = self._namespace
            if isinstance(namespace, tuple):
                name = namespace[1]
                name = name[len(pref) :] if name.startswith(pref) else f"{pref}{name}"
                namespace = (namespace[0], name)
            partner = abstract_differential_form_atom(
                1,
                self.degree,
                label=label,
                _markers=frozenset(_CONJUGATE_MARKERS.get(m, m) for m in self._string_markers),
                _namespace=namespace,
            )
            partner._partner = self
            self._partner = partner
        return partner

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    @property
    def is_zero(self):
        return _scalar_is_zero(self._coeff) or self._is_formal_zero()

    def _is_formal_zero(self):
        if self.label is not None or not self.ext_deriv_order:
            return False
        coeff = self._coeff
        if isinstance(coeff, (zero_form_atom, zero_form_class)):
            return not coeff.free_symbols
        return not get_free_symbols(as_engine_scalar(coeff))

    @property
    def primary_coframe(self):
        if self.ext_deriv_order or not isinstance(self.label, str):
            return None
        generator = self._gen
        owner = generator._owner
        if owner is not None:
            return owner if self in owner.forms else None
        if not generator._by_label:
            return None
        registry = get_variable_registry()
        info = registry["paths"].get(self.label)
        if info is None:
            return None
        kind = info.get("kind")
        if kind not in (
            "differential_form",
            "differential_form_conjugate",
            "zero_form",
            "zero_form_conjugate",
        ):
            return None
        system = registry["eds"]["atoms"].get(info["path"][1])
        coframe = None if system is None else system.get("primary_coframe")
        if coframe is None:
            return None
        if kind.startswith("differential_form") and self not in coframe.forms:
            return None
        return coframe

    def _set_dgcv_extD_hook(self, value):
        self._dgcv_extD_hook = value

    def _coframe_slot(self, name):
        coframe = self.primary_coframe
        if coframe is None:
            return None
        items = getattr(coframe, name, None)
        if items is None:
            return None
        return items[coframe.forms.index(self)]

    @property
    def dual_vector_field(self):
        return self._coframe_slot("dual_frame_in_coordinates")

    @property
    def form_in_coordinates(self):
        return self._coframe_slot("forms_in_coordinates")

    @property
    def parameters(self):
        coframe = self.primary_coframe
        return frozenset() if coframe is None else coframe.parameters

    @property
    def source_form(self):
        if not self.ext_deriv_order:
            return self
        if self.label is None:
            return abstract_differential_form_atom(
                self.coeff, 0, _markers=self._markers
            )
        return self._gen

    def _sage_(self):
        raise AttributeError

    def __eq__(self, other):
        """
        Check equality of two abstract_DF_atom instances.
        """
        if not isinstance(other, abstract_differential_form_atom):
            return NotImplemented
        if self is other:
            return True
        return (
            self._same_form(other)
            and self.degree == other.degree
            and self.ext_deriv_order == other.ext_deriv_order
            and scalars_equal(self.coeff, other.coeff)
        )

    def __hash__(self):
        """
        Hash the abstract_DF_atom instance based on its attributes.
        """
        h = self._hash
        if h is None:
            generator = self._gen
            label = self.label if generator is None else generator._hash_label
            h = hash((self.coeff, self.degree, label, self.ext_deriv_order))
            self._hash = h
        return h

    def __reduce__(self):
        coeff = self.coeff
        carried = not isinstance(coeff, (zero_form_class, zero_form_atom))
        generator = self._gen
        if generator is None:
            state = {key: value for key, value in self.__dict__.items() if key != "_hash"}
            return (
                abstract_differential_form_atom._from_pickle,
                (
                    coeff if carried else None,
                    carried,
                    self.degree,
                    self.label,
                    self.ext_deriv_order,
                ),
                state,
            )
        if generator is self:
            return (
                abstract_differential_form_atom._generator_from_pickle,
                (
                    self._token,
                    self.label,
                    self.degree,
                    tuple(sorted(self._string_markers)),
                    self._namespace,
                    self._by_label,
                ),
                {
                    "owner": self._owner,
                    "partner": self._partner,
                    "extD": self._dgcv_extD_hook,
                },
            )
        return (
            abstract_differential_form_atom._atom_from_pickle,
            (generator, coeff if carried else None, carried, self.ext_deriv_order),
            None if carried else {"coeff": coeff},
        )

    @classmethod
    def _from_pickle(cls, coeff, carried, degree, label, ext_deriv_order):
        obj = object.__new__(cls)
        obj._hash = hash((coeff, degree, label, ext_deriv_order)) if carried else None
        return obj

    @classmethod
    def _generator_from_pickle(cls, token, label, degree, markers, namespace, by_label):
        found = _generators.get(token)
        if found is not None:
            return found
        obj = object.__new__(cls)
        obj._set_fields(integer(1), degree, label, 0)
        obj._set_generator(frozenset(markers), None, namespace, token=token)
        if by_label and not obj._by_label and namespace is None:
            obj._key, obj._order, obj._term_id, obj._by_label = label, 0, label, True
        obj._restoring = True
        return obj

    @classmethod
    def _atom_from_pickle(cls, generator, coeff, carried, ext_deriv_order):
        if carried:
            return generator._atom(coeff, ext_deriv_order)
        obj = object.__new__(cls)
        obj._set_fields(None, generator.degree + ext_deriv_order, generator.label, ext_deriv_order)
        obj._gen = generator
        return obj

    def __setstate__(self, state):
        generator = self.__dict__.get("_gen")
        if generator is None:
            self.__dict__.update(state)
        elif generator is not self:
            coeff = state["coeff"]
            self.coeff = self._coeff = coeff
            self.coeffs = [coeff]
        elif self.__dict__.pop("_restoring", False):
            self._owner = state["owner"]
            self._partner = state["partner"]
            self._dgcv_extD_hook = state["extD"]

    def _paired_form(self):
        if self.ext_deriv_order or not isinstance(self.label, str):
            return None
        coframe = self._gen._owner
        if coframe is None:
            return None
        rules = coframe.conj_rules
        for index, form in enumerate(coframe.forms):
            if form._same_form(self):
                target = rules.get(index, index)
                return None if target == index else coframe.forms[target]
        return None

    def _eval_conjugate(self):
        generator = self._gen
        coeff = _custom_conj(self.coeff)
        if generator is None:
            return abstract_differential_form_atom(
                coeff,
                self.degree,
                ext_deriv_order=self.ext_deriv_order,
                _markers=frozenset(_CONJUGATE_MARKERS.get(m, m) for m in self._own_markers),
            )
        return generator._conjugate_generator()._atom(coeff, self.ext_deriv_order)

    def __repr__(self):
        """String representation for abstract_DF_atom."""

        if self._is_formal_zero():
            return "0"
        if isinstance(self.coeff, (zero_form_atom, zero_form_class)):
            coeff_str = _zf_coeff_str(self.coeff, self.coeff.__repr__())
            return ext_der_repr(
                f"{coeff_str}*{self.label}" if self.label else coeff_str,
                self.ext_deriv_order,
            )
        coeff_sympy = as_engine_scalar(self.coeff)
        if _scalar_is_one(coeff_sympy):
            return (
                ext_der_repr(str(self.label), self.ext_deriv_order)
                if self.label
                else "1"
            )
        elif _scalar_is_minus_one(coeff_sympy):
            return (
                ext_der_repr(f"-{self.label}", self.ext_deriv_order)
                if self.label
                else "-1"
            )
        else:
            # Wrap in parentheses if there are multiple terms
            coeff_str = (
                f"({coeff_sympy})"
                if op_expr(coeff_sympy) == OP_ADD
                else str(coeff_sympy)
            )
            return (
                ext_der_repr(f"{coeff_str}*{self.label}", self.ext_deriv_order)
                if self.label
                else ext_der_repr(coeff_str, self.ext_deriv_order)
            )

    def _latex(self, printer=None, raw=True, **kwargs):
        """LaTeX representation for abstract_DF_atom."""

        if self._is_formal_zero():
            return "0"
        if isinstance(self.coeff, (zero_form_atom, zero_form_class)):
            coeff_latex = _routed_latex(self.coeff)
            if self.label and coeff_needs_parens_latex(coeff_latex):
                coeff_latex = f"\\left({coeff_latex}\\right)"
            return ext_der_latex(
                f"{coeff_latex}{bar_label_latex(self.label)}"
                if self.label
                else coeff_latex,
                self.ext_deriv_order,
            )
        coeff_sympy = as_engine_scalar(self.coeff)
        if _scalar_is_one(coeff_sympy):
            return (
                ext_der_latex(bar_label_latex(self.label), self.ext_deriv_order)
                if self.label
                else "1"
            )
        elif _scalar_is_minus_one(coeff_sympy):
            return (
                ext_der_latex(f"-{bar_label_latex(self.label)}", self.ext_deriv_order)
                if self.label
                else "-1"
            )
        else:
            # Wrap in parentheses if there are multiple terms
            coeff_latex = (
                f"\\left({_routed_latex(coeff_sympy)}\\right)"
                if op_expr(coeff_sympy) == OP_ADD
                else _routed_latex(coeff_sympy)
            )
            return (
                ext_der_latex(
                    f"{coeff_latex}{bar_label_latex(self.label)}", self.ext_deriv_order
                )
                if self.label
                else coeff_latex
            )

    def _repr_latex_(self, raw=False, **kwargs):
        return self._latex() if raw else f"${self._latex()}$"

    def __str__(self):
        if self._is_formal_zero():
            return "0"
        if isinstance(self.coeff, (zero_form_atom, zero_form_class)):
            coeff_str = _zf_coeff_str(self.coeff, self.coeff.__repr__())
            return ext_der_str(
                f"{coeff_str}*{self.label}" if self.label else coeff_str,
                self.ext_deriv_order,
            )
        coeff_sympy = as_engine_scalar(self.coeff)
        if _scalar_is_one(coeff_sympy):
            return (
                ext_der_str(str(self.label), self.ext_deriv_order)
                if self.label
                else "1"
            )
        elif _scalar_is_minus_one(coeff_sympy):
            return (
                ext_der_str(f"-{self.label}", self.ext_deriv_order)
                if self.label
                else "-1"
            )
        else:
            # Wrap in parentheses if there are multiple terms
            coeff_str = (
                f"({coeff_sympy})"
                if op_expr(coeff_sympy) == OP_ADD
                else str(coeff_sympy)
            )
            return (
                ext_der_str(f"{coeff_str}*{self.label}", self.ext_deriv_order)
                if self.label
                else ext_der_str(coeff_str, self.ext_deriv_order)
            )

    def to_engine(self):
        if self.degree == 0:
            if self.label is not None:
                dgcv_warning(
                    "`abstract_DF_atom.to_sympy()` was called for an instance with nontrivial basis label, and that label is not encoded in the method's output."
                )
            return _new_bridge().lower(self.coeff)[0]
        else:
            dgcv_warning(
                "`abstract_DF_atom.to_sympy()` was called for an instance with positive degree, so `None` was returned."
            )

    def to_sympy(self):
        expr = self.to_engine()
        if engine_kind() == "sage" and hasattr(expr, "_sympy_"):
            return expr._sympy_()
        return expr

    def has_common_factor(self, other):
        if not isinstance(
            other,
            (abstract_differential_form_atom, abstract_differential_form_monomial),
        ):
            return False

        if isinstance(other, abstract_differential_form_atom):
            # Special case: label None and degree 0
            if self.label is None and self.degree == 0:
                return other.label is None and other.degree == 0
            return self._same_form(other)

        elif isinstance(other, abstract_differential_form_monomial):
            # Match against all factors in the monomial
            return any(
                self.has_common_factor(factor) for factor in other.factors_sorted
            )

        return False

    def _eval_simplify(
        self,
        ratio=None,
        measure=None,
        inverse=True,
        doit=True,
        rational=True,
        expand=False,
        **kwargs,
    ):
        constraints = kwargs.pop("constraints", None)
        with_conjugates = kwargs.pop("with_conjugates", True)
        if constraints is not None:
            return _simplify_under_constraints(
                self, constraints, with_conjugates, **kwargs
            )
        if self._gen is not None and self.degree:
            return self
        return self._rescaled(_routed_simplify(self.coeff, **kwargs))

    def _eval_canonicalize(self, depth=1000):
        if hasattr(self.coeff, "_eval_canonicalize"):
            new_coeff = self.coeff._eval_canonicalize(depth=depth)
        else:
            new_coeff = self.coeff
        if new_coeff is self.coeff:
            return self
        return self._rescaled(new_coeff)

    def _map_coefficients(self, fn):
        return self._rescaled(fn(self.coeff))

    def _induce_method_from_descending(self, method_name, **kwargs):
        new_coeff = (
            getattr(self.coeff, method_name)(**kwargs)
            if hasattr(self.coeff, method_name)
            else self.coeff
        )
        return self._rescaled(new_coeff)

    def _subs_dgcv(self, data, with_diff_corollaries=False, with_conjugates=None):
        # an alias for regular subs so that other functions can know the with_diff_corollaries keyword is available
        return self.subs(
            data,
            with_diff_corollaries=with_diff_corollaries,
            with_conjugates=with_conjugates,
        )

    def subs(self, subs_data, with_diff_corollaries=False, with_conjugates=None):
        if isinstance(subs_data, (list, tuple)) and all(
            isinstance(j, tuple) and len(j) == 2 for j in subs_data
        ):
            l1 = len(subs_data)
            subs_data = dict(subs_data)
            if len(subs_data) < l1:
                dgcv_warning(
                    "Provided substitution rules had repeat keys, and only one was used."
                )
        close = with_diff_corollaries if with_conjugates is None else with_conjugates
        if close and isinstance(subs_data, dict):
            subs_data = _conjugate_closure(subs_data, "subs")
        if self in subs_data:
            return subs_data[self]
        new_coeff = None
        if isinstance(self.coeff, (zero_form_atom, zero_form_class)):
            new_coeff = (self.coeff).subs(
                subs_data,
                with_diff_corollaries=with_diff_corollaries,
                with_conjugates=False,
            )
        elif isinstance(self.coeff, expr_types()):
            if not all(
                isinstance(k, expr_types()) and isinstance(v, expr_numeric_types())
                for k, v in subs_data.items()
            ):
                new_coeff = zero_form_class(
                    _sympy_to_abstract_ZF(self.coeff, subs_rules=subs_data)
                )
            else:
                new_coeff = (self.coeff).subs(subs_data)
        for k, v in subs_data.items():
            if _is_scaled_form(k):
                k, k_coeff = k._seperated_form
            elif isinstance(k, abstract_differential_form_atom):
                k_coeff = k.coeff
            else:
                continue
            if (
                self.degree == k.degree
                and self._same_form(k)
                and self.ext_deriv_order == k.ext_deriv_order
                and (self._gen is not None or self._markers == k._markers)
            ):
                coeff = self.coeff if new_coeff is None else new_coeff
                if _scalar_is_one(k_coeff):
                    return coeff * v
                return _exact_quotient(coeff, k_coeff) * v
        if with_diff_corollaries and self.ext_deriv_order and self._gen is not None:
            for k, v in subs_data.items():
                if _is_scaled_form(k):
                    k, k_coeff = k._seperated_form
                elif isinstance(k, abstract_differential_form_atom):
                    k_coeff = k.coeff
                else:
                    continue
                if (
                    k._gen is not None
                    and self._same_form(k)
                    and k.ext_deriv_order < self.ext_deriv_order
                ):
                    coeff = self.coeff if new_coeff is None else new_coeff
                    image = (
                        coeff * v
                        if _scalar_is_one(k_coeff)
                        else _exact_quotient(coeff, k_coeff) * v
                    )
                    return extDer(image, order=self.ext_deriv_order - k.ext_deriv_order)
        if new_coeff is None:
            return self
        else:
            return self._rescaled(new_coeff)

    @property
    def free_symbols(self):
        return set(get_free_symbols(self.coeff))

    @property
    def _seperated_form(self):
        return self._unit, self.coeff

    def coefficient(self, *forms):
        _check_wedge_forms(forms)
        if self.is_zero:
            return 0
        if self.degree == 0:
            return _bare_scalar(self.coeff) if not forms else 0
        if self.label is None and self.ext_deriv_order:
            unit, scalar = self, 1
        else:
            unit, scalar = self._seperated_form
        return _bare_scalar(_wedge_coefficient(forms, (unit,), scalar))

    def coefficients(self):
        if self.is_zero:
            return {}
        if self.degree == 0:
            return {(): _bare_scalar(self.coeff)}
        if self.label is None and self.ext_deriv_order:
            return {(self,): 1}
        unit, scalar = self._seperated_form
        return {(unit,): _bare_scalar(scalar)}

    def modulo(self, *one_forms):
        _check_modulo_forms(one_forms)
        if self.degree == 0 or (self.label is None and self.ext_deriv_order):
            return self
        if self._seperated_form[0] in one_forms:
            return abstract_differential_form([])
        return self

    def _convert_to_tp(self):
        return _form_tp(self)

    def __call__(self, *vectors):
        return _evaluate_on_vectors(self, vectors)

    def dual(self):
        return _form_dual(self)

    def __mul__(self, other):
        """Handle left multiplication."""
        if isinstance(other, abstract_differential_form_atom):
            # Combine two atoms into a monomial product
            return abstract_differential_form_monomial([self, other])
        elif isinstance(other, abstract_differential_form_monomial):
            # Prepend this atom as a factor to the monomial's factors
            return abstract_differential_form_monomial([self] + other.factors_sorted)
        elif isinstance(other, (zero_form_atom, zero_form_class)) or isinstance(
            other, expr_numeric_types()
        ):
            if self.label is None and self.ext_deriv_order:
                return abstract_differential_form_monomial(
                    [abstract_differential_form_atom(other, 0), self]
                )
            return self._rescaled(self.coeff * other)
        else:
            return NotImplemented

    def __rmul__(self, other):
        """Handle right multiplication."""
        if isinstance(other, abstract_differential_form_monomial):
            # Append this atom as a factor to the monomial
            return abstract_differential_form_monomial(other.factors_sorted + [self])
        elif isinstance(other, (zero_form_atom, zero_form_class)) or isinstance(
            other, expr_numeric_types()
        ):
            if self.label is None and self.ext_deriv_order:
                return abstract_differential_form_monomial(
                    [abstract_differential_form_atom(other, 0), self]
                )
            return self._rescaled(self.coeff * other)
        else:
            return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, abstract_differential_form_atom) and other.degree == 0:
            if other.label is None or other.label == "":
                other = other.coeff
            else:
                other = other.coeff * zero_form_atom(
                    other.label, _markers=other._markers
                )
        if isinstance(other, (zero_form_class, zero_form_atom)) or isinstance(
            other, expr_numeric_types()
        ):
            if _scalar_is_zero(other):
                raise ZeroDivisionError("division by zero")
            return _exact_quotient(1, other) * self
        return NotImplemented

    def __neg__(self):
        return -1 * self

    def __add__(self, other):
        """Addition with another atom or monomial returns an abstract_DF."""
        if other is None:
            return self
        if isinstance(other, expr_numeric_types()):
            other = zero_form_class(other)
        if isinstance(
            other,
            (abstract_differential_form_monomial, abstract_differential_form_atom),
        ):
            return abstract_differential_form(
                [abstract_differential_form_monomial([self]), other]
            )
        elif isinstance(other, zero_form_atom):
            return abstract_differential_form(
                [
                    abstract_differential_form_monomial([self]),
                    abstract_differential_form_monomial(
                        [
                            abstract_differential_form_atom(
                                other, 0, _markers=other._markers
                            )
                        ]
                    ),
                ]
            )
        elif isinstance(other, zero_form_class):
            return abstract_differential_form(
                [
                    abstract_differential_form_monomial([self]),
                    abstract_differential_form_monomial(
                        [abstract_differential_form_atom(other, 0)]
                    ),
                ]
            )
        elif isinstance(other, abstract_differential_form):
            return abstract_differential_form(
                (abstract_differential_form_monomial([self]),) + tuple(other.terms)
            )
        return NotImplemented

    def __sub__(self, other):
        """Subtraction with another atom or monomial returns an abstract_DF."""
        if other is None:
            return self
        if isinstance(other, expr_numeric_types()):
            other = zero_form_class(other)
        if isinstance(
            other,
            (abstract_differential_form_monomial, abstract_differential_form_atom),
        ):
            return abstract_differential_form(
                [abstract_differential_form_monomial([self]), -1 * other]
            )
        if isinstance(other, abstract_differential_form):
            negated_terms = [-1 * term for term in other.terms]
            return abstract_differential_form(
                [abstract_differential_form_monomial([self])] + negated_terms
            )
        if isinstance(other, (zero_form_atom, zero_form_class)):
            return abstract_differential_form(
                [
                    abstract_differential_form_monomial([self]),
                    abstract_differential_form_monomial(
                        [abstract_differential_form_atom(-1 * other, 0)]
                    ),
                ]
            )
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        return other + (-self)

    def __lt__(self, other):
        """
        Lexicographic comparison: First by degree, then by label.
        """
        if not isinstance(other, abstract_differential_form_atom):
            return NotImplemented

        # Primary comparison: degree
        if self.degree != other.degree:
            return self.degree < other.degree

        # Secondary comparison: label (None precedes any string)
        if self.label is None:
            return True
        if other.label is None:
            return False
        return self.label < other.label


class abstract_differential_form_monomial(_coefficient_mapped, dgcv_class):
    _dgcv_class_check = retrieve_passkey()
    _dgcv_category = "abstDFMonom"
    _dgcv_categories = {"abstDFMonom", "eds_form"}

    def __dgcv_solve_bridge__(self, bridge):
        bridge.note_eds_forms()
        return bridge.lower(self._coeff)

    @property
    def __dgcv_zero_obstr__(self):
        return _zero_obstruction(self)

    def __init__(self, factors):
        if not isinstance(factors, (list, tuple)):
            raise TypeError(
                "`abstract_DF_monomial` expects `factors` to be a list or tuple"
            )
        if not all(
            isinstance(elem, abstract_differential_form_atom) for elem in factors
        ):
            flat = []
            for elem in factors:
                if isinstance(elem, abstract_differential_form_monomial):
                    flat.extend(elem.factors_sorted)
                elif isinstance(elem, abstract_differential_form_atom):
                    flat.append(elem)
                else:
                    raise TypeError(
                        "`abstract_DF_monomial` expects `factors` to be a list of `abstract_DF_atom`"
                    )
            factors = flat

        class DegreeLabelSortable:
            def __init__(self, atom):
                self.degree = atom.degree
                self.label = atom.label

            def __lt__(self, other):
                if self.degree != other.degree:
                    return self.degree < other.degree
                if self.label is None:
                    return True
                if other.label is None:
                    return False
                return self.label < other.label

            def __eq__(self, other):
                return self.degree == other.degree and self.label == other.label

            def __le__(self, other):
                return self < other or self == other

        weighted_objs = [SortableObj((j, _wedge_place(j))) for j in factors]
        parity, objs_sorted, _ = weightedPermSign(
            weighted_objs,
            [DegreeLabelSortable(j) for j in factors],
            returnSorted=True,
            use_degree_attribute=True,
        )

        if parity == -1:
            objs_sorted = [
                SortableObj((abstract_differential_form_atom(-1, 0), (0, None)))
            ] + objs_sorted

        coeffFactor = 1
        new_objs = []

        for j in objs_sorted:
            if j.value.label is None and j.value.ext_deriv_order and j.value.degree:
                if j.value.is_zero:
                    coeffFactor = 0
                else:
                    new_objs.append(j.value)
                continue
            if not _scalar_is_zero(coeffFactor):
                coeffFactor = (
                    coeffFactor * j.value.coeff
                    if not _scalar_is_zero(j.value.coeff)
                    else 0
                )
            if j.place[0] != 0:
                new_objs.append(j.value._unit)

        consolidated_factor = abstract_differential_form_atom(
            coeffFactor, 0
        )  ### check !!!
        if _scalar_is_zero(coeffFactor):
            self.factors_sorted = [abstract_differential_form_atom(0, 0)]
            self._coeff = 0
        else:
            self.factors_sorted = [consolidated_factor] + new_objs
            self._coeff = coeffFactor
        if len(self.factors_sorted) == 0 or _repeats_odd_factor(self.factors_sorted):
            self.factors_sorted = [abstract_differential_form_atom(0, 0)]
            self._coeff = 0
        self.factors = factors
        fs = self.factors_sorted
        self.str_ids = _factor_ids(fs)
        self._lone = len(fs) == 2 and fs[1].label is not None
        self.degree = sum(
            factor.degree
            for factor in self.factors
            if not _scalar_is_zero(factor.coeff)
        )

    @classmethod
    def _from_sorted(cls, coeff, tail):
        if _scalar_is_zero(coeff):
            return cls([abstract_differential_form_atom(0, 0)])
        obj = object.__new__(cls)
        factors = [abstract_differential_form_atom(coeff, 0)] + list(tail)
        obj.factors_sorted = factors
        obj._coeff = factors[0].coeff
        obj.factors = factors
        obj.str_ids = _factor_ids(factors)
        obj.degree = sum(factor.degree for factor in tail)
        obj._lone = len(factors) == 2 and factors[1].label is not None
        return obj

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("str_ids", None)
        return state

    def __getattr__(self, name):
        if name == "str_ids" and "factors_sorted" in self.__dict__:
            ids = self.str_ids = _factor_ids(self.factors_sorted)
            return ids
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def _lone_form(self):
        if self._lone:
            return self.factors_sorted[1]
        raise AttributeError

    @property
    def label(self):
        return self._lone_form().label

    @property
    def ext_deriv_order(self):
        return self._lone_form().ext_deriv_order

    @property
    def source_form(self):
        return self._lone_form().source_form

    @property
    def _seperated_form(self):
        return self._lone_form(), self.factors_sorted[0].coeff

    @property
    def primary_coframe(self):
        self._lone_form()
        return None

    def _sage_(self):
        raise AttributeError

    def __eq__(self, other):
        """
        Check equality of two abstract_DF_monomial instances.
        """
        if not isinstance(other, abstract_differential_form_monomial):
            return NotImplemented
        return (
            self.factors_sorted == other.factors_sorted and self.degree == other.degree
        )

    def __hash__(self):
        """
        Hash the abstract_DF_monomial instance based on sorted factors.
        """
        return hash((tuple(self.factors_sorted), self.degree))

    def sort_key(self, order=None):  # for the sympy sorting.py default_sort_key
        return (
            4,
            self.degree,
            tuple(self.factors_sorted),
        )  # 4 is to group with function-like objects

    @property
    def is_zero(self):
        return _scalar_is_zero(self._coeff)

    @property
    def coeff(self):
        coeff = 1
        for factor in self.factors_sorted:
            if (
                isinstance(factor, abstract_differential_form_atom)
                and factor.degree == 0
            ):
                factor = factor.coeff
            if _scalar_is_zero(factor):
                coeff = 0
                break
            if isinstance(factor, (zero_form_class, zero_form_atom)) or isinstance(
                factor, expr_numeric_types()
            ):
                coeff *= factor
        return coeff

    @property
    def coeffs(self):
        return [self.coeff]

    def coefficient(self, *forms):
        _check_wedge_forms(forms)
        if self.is_zero:
            return 0
        return _bare_scalar(
            _wedge_coefficient(
                forms, self.factors_sorted[1:], self.factors_sorted[0].coeff
            )
        )

    def coefficients(self):
        if self.is_zero:
            return {}
        return {
            tuple(self.factors_sorted[1:]): _bare_scalar(self.factors_sorted[0].coeff)
        }

    def modulo(self, *one_forms):
        _check_modulo_forms(one_forms)
        if any(factor in one_forms for factor in self.factors_sorted[1:]):
            return abstract_differential_form([])
        return self

    def _convert_to_tp(self):
        return _form_tp(self)

    def __call__(self, *vectors):
        return _evaluate_on_vectors(self, vectors)

    def dual(self):
        return _form_dual(self)

    def _eval_conjugate(self):
        return abstract_differential_form_monomial(
            [j._eval_conjugate() for j in self.factors]
        )

    def _eval_simplify(
        self,
        ratio=None,
        measure=None,
        inverse=True,
        doit=True,
        rational=True,
        expand=False,
        **kwargs,
    ):
        constraints = kwargs.pop("constraints", None)
        with_conjugates = kwargs.pop("with_conjugates", True)
        if constraints is not None:
            return _simplify_under_constraints(
                self, constraints, with_conjugates, **kwargs
            )
        return abstract_differential_form_monomial(
            [j._eval_simplify(**kwargs) for j in self.factors]
        )

    def _eval_canonicalize(self, depth=1000):
        def _canon(obj):
            if hasattr(obj, "_eval_canonicalize"):
                return obj._eval_canonicalize(depth=depth)
            return obj

        new_factors = [_canon(j) for j in self.factors]
        if all(new is old for new, old in zip(new_factors, self.factors)):
            return self
        return abstract_differential_form_monomial(new_factors)

    def _subs_dgcv(self, data, with_diff_corollaries=False, with_conjugates=None):
        # an alias for regular subs so that other functions can know the with_diff_corollaries keyword is available
        return self.subs(
            data,
            with_diff_corollaries=with_diff_corollaries,
            with_conjugates=with_conjugates,
        )

    def subs(self, subs_data, with_diff_corollaries=False, with_conjugates=None):
        close = with_diff_corollaries if with_conjugates is None else with_conjugates
        if close and isinstance(subs_data, dict):
            subs_data = _conjugate_closure(subs_data, "subs")
        images = [
            j._subs_dgcv(
                subs_data,
                with_diff_corollaries=with_diff_corollaries,
                with_conjugates=False,
            )
            for j in self.factors_sorted
        ]
        if all(
            isinstance(
                j, (abstract_differential_form_atom, abstract_differential_form_monomial)
            )
            for j in images
        ):
            return abstract_differential_form_monomial(images)
        product = images[0]
        for image in images[1:]:
            product = product * image
        return product

    def _map_coefficients(self, fn):
        return abstract_differential_form_monomial(
            [
                j._map_coefficients(fn) if hasattr(j, "_map_coefficients") else j
                for j in self.factors_sorted
            ]
        )

    def _induce_method_from_descending(self, method_name, **kwargs):
        new_factors = [
            getattr(j, method_name)(**kwargs) if hasattr(j, method_name) else j
            for j in self.factors_sorted
        ]
        return abstract_differential_form_monomial(new_factors)

    def _latex(self, printer=None, raw=True, **kwargs):
        """
        LaTeX representation
        """
        if self._lone:
            return _scaled_form_latex(self.factors_sorted[0].coeff, self.factors_sorted[1])
        return self._latex_term()

    def _latex_term(self):
        # Handle the leading degree 0 factor (coefficient)
        coeff0 = self.factors_sorted[0]
        if isinstance(coeff0, abstract_differential_form_atom):
            coeff_inner = coeff0.coeff
        else:
            coeff_inner = coeff0
        if isinstance(coeff_inner, zero_form_atom):
            if coeff_inner.is_one:
                coeff_latex = ""
            elif ((-1) * coeff_inner).is_one:
                coeff_latex = "-"
            elif coeff_inner.is_zero:
                coeff_latex = "0"
            else:
                coeff_latex = _routed_latex(coeff0)
        elif isinstance(coeff_inner, zero_form_class):
            if coeff_inner.is_one:
                coeff_latex = ""
            elif (-1 * coeff_inner).is_one:
                coeff_latex = "-"
            elif coeff_inner.is_zero:
                coeff_latex = "0"
            else:
                coeff_latex = _routed_latex(coeff0)
                if (
                    isinstance(coeff_inner.base, tuple)
                    and coeff_inner.base[0] in {"sub", "add"}
                ) or coeff_needs_parens_latex(coeff_latex):
                    coeff_latex = f"\\left({coeff_latex}\\right)"
        else:
            if _scalar_is_one(coeff_inner):
                coeff_latex = ""
            elif _scalar_is_minus_one(coeff_inner):
                coeff_latex = "-"
            elif _scalar_is_zero(coeff_inner):
                coeff_latex = "0"
            else:
                coeff_latex = _routed_latex(coeff0)

        # Join the remaining factors using '\wedge'
        if len(self.factors_sorted) > 1:
            # Generate LaTeX for all non-coefficient factors
            factors_latex = " \\wedge ".join(
                _routed_latex(factor) for factor in self.factors_sorted[1:]
            )

            # Combine coefficient and factors, but omit '\cdot' if coeff_latex is empty or "-"
            if coeff_latex in ["", "-"]:
                return f"{coeff_latex}{factors_latex}"
            else:
                return f"{coeff_latex} \\cdot {factors_latex}"
        else:
            # Only the degree 0 factor (no other factors to join)
            if coeff_latex == "":
                return "1"
            elif coeff_latex == "-":
                return "-1"
            return coeff_latex

    def _repr_latex_(self, raw=False, **kwargs):
        return self._latex() if raw else f"${self._latex()}$"

    def __repr__(self):
        """
        String representation for abstract_DF_monomial.
        """
        # Handle the coefficient (first factor)
        coeff0 = self.factors_sorted[0]
        if isinstance(coeff0, abstract_differential_form_atom):
            coeff_inner = coeff0.coeff
        else:
            coeff_inner = coeff0
        if isinstance(coeff_inner, zero_form_atom):
            coeff_str = coeff0.__str__()
        elif isinstance(coeff_inner, zero_form_class):
            coeff_str = coeff0.__str__()
            if (
                isinstance(coeff_inner.base, tuple)
                and coeff_inner.base[0] in {"sub", "add"}
                and not _is_parenthesized(coeff_str)
            ):
                coeff_str = f"({coeff_str})"
        else:
            coeff_str = str(coeff0)
        # Join the other factors using '*'
        if len(self.factors_sorted) > 1:
            sign = _unit_sign(coeff_inner)
            if sign is not None:
                coeff_str = sign
            factors_str = "*".join(str(factor) for factor in self.factors_sorted[1:])

            # Combine coefficient and factors, but omit '*' if coeff_str is empty or "-"
            if coeff_str in ["", "-"]:
                return f"{coeff_str}{factors_str}"
            else:
                return f"{coeff_str}*{factors_str}"
        else:
            # Only the degree 0 factor (no other factors to join)
            return coeff_str

    def __str__(self):
        """Fallback to the string representation."""
        return self.__repr__()

    def __mul__(self, other):
        """Handle left multiplication."""
        if isinstance(other, abstract_differential_form_monomial):
            # Combine factors of both monomials
            return abstract_differential_form_monomial(
                self.factors_sorted + other.factors_sorted
            )
        elif isinstance(other, abstract_differential_form_atom):
            # Append the atom as a factor to this monomial
            return abstract_differential_form_monomial(self.factors_sorted + [other])
        elif isinstance(other, (zero_form_class, zero_form_atom)) or isinstance(
            other, expr_numeric_types()
        ):
            if self._lone:
                fs = self.factors_sorted
                return fs[1]._rescaled(fs[0].coeff * other)
            # Scalar multiplication (prepend as an atom with degree 0)
            other_sympy = as_engine_scalar(other)
            return abstract_differential_form_monomial(
                [abstract_differential_form_atom(other_sympy, 0)] + self.factors_sorted
            )
        elif isinstance(other, (zero_form_class, zero_form_atom)):
            return abstract_differential_form_monomial(
                [abstract_differential_form_atom(other, 0)] + self.factors_sorted
            )
        else:
            # Allow Python to try __rmul__ of the other operand
            return NotImplemented

    def __rmul__(self, other):
        """Handle right multiplication (symmetrically supports scalar * abstract_DF_monomial)."""
        if self._lone and (
            isinstance(other, (zero_form_class, zero_form_atom))
            or isinstance(other, expr_numeric_types())
        ):
            fs = self.factors_sorted
            return fs[1]._rescaled(fs[0].coeff * other)
        if isinstance(other, expr_numeric_types()):
            other_sympy = as_engine_scalar(other)
            return abstract_differential_form_monomial(
                [abstract_differential_form_atom(other_sympy, 0)] + self.factors_sorted
            )
        elif isinstance(other, (zero_form_class, zero_form_atom)):
            return abstract_differential_form_monomial(
                [abstract_differential_form_atom(other, 0)] + self.factors_sorted
            )
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, abstract_differential_form_atom) and other.degree == 0:
            if other.label is None or other.label == "":
                other = other.coeff
            else:
                other = other.coeff * zero_form_atom(
                    other.label, _markers=other._markers
                )
        if isinstance(other, (zero_form_class, zero_form_atom)) or isinstance(
            other, expr_numeric_types()
        ):
            if _scalar_is_zero(other):
                raise ZeroDivisionError("division by zero")
            return _exact_quotient(1, other) * self
        return NotImplemented

    def __neg__(self):
        return -1 * self

    def __add__(self, other):
        """Addition with another monomial or atom returns an abstract_DF."""
        if other is None:
            return self
        if isinstance(other, expr_numeric_types()):
            other = zero_form_class(other)
        if isinstance(
            other,
            (abstract_differential_form_monomial, abstract_differential_form_atom),
        ):
            return abstract_differential_form([self, other])
        if isinstance(other, abstract_differential_form):
            return abstract_differential_form((self,) + tuple(other.terms))
        if isinstance(other, (zero_form_class, zero_form_atom)):
            return abstract_differential_form(
                [self, abstract_differential_form_atom(other, 0)]
            )
        return NotImplemented

    def __sub__(self, other):
        """Subtraction with another monomial or atom returns an abstract_DF."""
        if other is None:
            return self
        if isinstance(other, expr_numeric_types()):
            other = zero_form_class(other)
        if isinstance(
            other,
            (abstract_differential_form_monomial, abstract_differential_form_atom),
        ):
            return abstract_differential_form([self, -1 * other])
        if isinstance(other, abstract_differential_form):
            negated_terms = [-1 * term for term in other.terms]
            return abstract_differential_form([self] + negated_terms)
        if isinstance(other, (zero_form_class, zero_form_atom)):
            return abstract_differential_form(
                [self, abstract_differential_form_atom(-1 * other, 0)]
            )
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        return other + (-self)

    @property
    def free_symbols(self):
        var_set = set()
        for factor in self.factors_sorted:
            if hasattr(factor, "free_symbols"):
                var_set |= factor.free_symbols
        return var_set


class abstract_differential_form(_coefficient_mapped, dgcv_class):
    _dgcv_class_check = retrieve_passkey()
    _dgcv_category = "abstract_DF"
    _dgcv_categories = {"abstract_DF", "eds_form"}

    def __dgcv_solve_bridge__(self, bridge):
        bridge.note_eds_forms()
        lowered = []
        for term in self.terms:
            lowered += bridge.lower(term)
        return lowered

    @property
    def __dgcv_zero_obstr__(self):
        return _zero_obstruction(self)

    def __init__(self, terms):
        # Validate terms input
        if not isinstance(terms, (list, tuple)):
            raise TypeError("`abstract_DF` expects `terms` to be a list or tuple")
        if not all(
            isinstance(
                elem,
                (abstract_differential_form_monomial, abstract_differential_form_atom),
            )
            for elem in terms
        ):
            raise TypeError(
                "`abstract_DF` expects `terms` to be a list of `abstract_DF_monomial` or `abstract_DF_atom`"
            )

        def process_abstDF(elem):
            """
            Check that all elements are abstract_DF_monomial/Atom instances.
            """
            if isinstance(elem, abstract_differential_form_monomial):
                return elem
            elif isinstance(elem, abstract_differential_form_atom):
                return abstract_differential_form_monomial([elem])
            else:
                raise TypeError(
                    "`abstract_DF` initializer expects `abstract_DF_monomial` or `abstract_DF_atom` instances"
                )

        # Process terms into abstract_DF_monomial instances
        processed_terms = [
            term for term in map(process_abstDF, terms) if not term.is_zero
        ]
        # Simplify terms by combining like terms and removing zeros
        collected_terms = tuple(self.simplify_terms(processed_terms))
        if len(collected_terms) == 0:
            collected_terms = (
                abstract_differential_form_monomial(
                    [abstract_differential_form_atom(0, 0)]
                ),
            )
        self.terms = collected_terms
        self.degree = (
            self.terms[0].degree
            if all(j.degree == self.terms[0].degree for j in self.terms)
            else None
        )
        self._hash = None
        self._coefficient_key = None

    @classmethod
    def _from_terms(cls, terms):
        terms = tuple(term for term in terms if not term.is_zero)
        if not terms:
            return cls([])
        obj = object.__new__(cls)
        obj.terms = terms
        obj.degree = (
            terms[0].degree if all(j.degree == terms[0].degree for j in terms) else None
        )
        obj._hash = None
        obj._coefficient_key = None
        return obj

    def _sage_(self):
        raise AttributeError

    def simplify_terms(self, terms):
        """
        Simplify a list of terms by combining like terms and removing zero terms.
        Terms with "<None>" in their `str_ids` will not be combined.
        """
        term_dict = {}

        for term in terms:
            # Use str_ids as the key for grouping like terms
            key = tuple(term.str_ids)

            # Skip combining terms that contain "<None>" in their key
            if "<None>" in key:
                # Treat these terms individually
                term_dict[id(term)] = {
                    "coeff": term.factors_sorted[0].coeff,
                    "tail": term.factors_sorted[1:],
                }
                continue

            # Extract the leading coefficient and trailing factors
            coeff = term.factors_sorted[0].coeff  # Leading coefficient
            tail = term.factors_sorted[
                1:
            ]  # Trailing factors (actual abstract_DF_atom instances)

            # Combine coefficients for like terms
            if key in term_dict:
                term_dict[key]["coeff"] = coeff + term_dict[key]["coeff"]
            else:
                term_dict[key] = {"coeff": coeff, "tail": tail}

        # Rebuild simplified terms list
        simplified_terms = [
            abstract_differential_form_monomial._from_sorted(
                data["coeff"], data["tail"]
            )
            for key, data in term_dict.items()
            if not _scalar_is_zero(data["coeff"])
        ]

        if not simplified_terms:
            return [
                abstract_differential_form_monomial(
                    [abstract_differential_form_atom(0, 0)]
                )
            ]

        # Return the simplified, sorted terms
        return tuple(sorted(simplified_terms, key=lambda t: t.factors_sorted))

    @property
    def coeffs(self):
        coeff_list = []
        for term in self.terms:
            if hasattr(term, "factors_sorted") and len(term.factors_sorted) > 0:
                coeff_list += [term.factors_sorted[0]]
        return coeff_list

    def coefficient(self, *forms):
        _check_wedge_forms(forms)
        total = 0
        for term in self.terms:
            if term.is_zero:
                continue
            found = _wedge_coefficient(
                forms, term.factors_sorted[1:], term.factors_sorted[0].coeff
            )
            if not _scalar_is_zero(found):
                total = found if _scalar_is_zero(total) else total + found
        return _bare_scalar(total)

    def coefficients(self):
        out = {}
        for term in self.terms:
            if term.is_zero:
                continue
            key = tuple(term.factors_sorted[1:])
            scalar = term.factors_sorted[0].coeff
            out[key] = scalar if key not in out else out[key] + scalar
        return {key: _bare_scalar(value) for key, value in out.items()}

    def modulo(self, *one_forms):
        _check_modulo_forms(one_forms)
        kept = [
            term
            for term in self.terms
            if not any(factor in one_forms for factor in term.factors_sorted[1:])
        ]
        return (
            self if len(kept) == len(self.terms) else abstract_differential_form(kept)
        )

    def _convert_to_tp(self):
        return _form_tp(self)

    def __call__(self, *vectors):
        return _evaluate_on_vectors(self, vectors)

    def dual(self):
        return _form_dual(self)

    @property
    def is_zero(self):
        return all(term.is_zero for term in self.terms)

    def _comparison_key(self):
        key = self._coefficient_key
        if key is None:
            key = self.coefficients()
            self._coefficient_key = key
        return key

    def __eq__(self, other):
        """
        Check equality of two abstract_DF instances.
        """
        if not isinstance(other, abstract_differential_form):
            return NotImplemented
        if self is other or (self.terms == other.terms and self.degree == other.degree):
            return True
        if self.degree != other.degree:
            return False
        mine, theirs = self._comparison_key(), other._comparison_key()
        return mine.keys() == theirs.keys() and all(
            scalars_equal(mine[key], theirs[key]) for key in mine
        )

    def __hash__(self):
        """
        Hash the abstract_DF instance based on its coefficients.
        """
        h = self._hash
        if h is None:
            key = self._comparison_key()
            h = hash((self.degree, tuple(sorted(hash((k, v)) for k, v in key.items()))))
            self._hash = h
        return h

    def sort_key(self, order=None):  # for the sympy sorting.py default_sort_key
        return (4, self.degree, self.terms)  # 4 is to group with function-like objects

    def _eval_conjugate(self):
        return abstract_differential_form([j._eval_conjugate() for j in self.terms])

    def _eval_simplify(
        self,
        ratio=None,
        measure=None,
        inverse=True,
        doit=True,
        rational=True,
        expand=False,
        **kwargs,
    ):
        constraints = kwargs.pop("constraints", None)
        with_conjugates = kwargs.pop("with_conjugates", True)
        if constraints is not None:
            return _simplify_under_constraints(
                self, constraints, with_conjugates, **kwargs
            )
        return abstract_differential_form(
            [j._eval_simplify(**kwargs) for j in self.terms]
        )

    def _eval_canonicalize(self, depth=1000):
        def _canon(obj):
            if hasattr(obj, "_eval_canonicalize"):
                return obj._eval_canonicalize(depth=depth)
            return obj

        return abstract_differential_form([_canon(j) for j in self.terms])

    def _subs_dgcv(self, data, with_diff_corollaries=False, with_conjugates=None):
        # an alias for regular subs so that other functions can know the with_diff_corollaries keyword is available
        return self.subs(
            data,
            with_diff_corollaries=with_diff_corollaries,
            with_conjugates=with_conjugates,
        )

    def subs(self, subs_data, with_diff_corollaries=False, with_conjugates=None):
        close = with_diff_corollaries if with_conjugates is None else with_conjugates
        if close and isinstance(subs_data, dict):
            subs_data = _conjugate_closure(subs_data, "subs")
        terms = []
        for j in self.terms:
            image = j._subs_dgcv(
                subs_data,
                with_diff_corollaries=with_diff_corollaries,
                with_conjugates=False,
            )
            if isinstance(image, abstract_differential_form):
                terms.extend(image.terms)
            elif isinstance(
                image,
                (abstract_differential_form_monomial, abstract_differential_form_atom),
            ):
                terms.append(image)
            else:
                terms.append(abstract_differential_form_atom(image, 0))
        return abstract_differential_form(terms)

    def _map_coefficients(self, fn):
        return abstract_differential_form(
            [
                j._map_coefficients(fn) if hasattr(j, "_map_coefficients") else j
                for j in self.terms
            ]
        )

    def _induce_method_from_descending(self, method_name, **kwargs):
        new_terms = [
            getattr(j, method_name)(**kwargs) if hasattr(j, method_name) else j
            for j in self.terms
        ]
        return abstract_differential_form(new_terms)

    def __add__(self, other):
        if isinstance(other, expr_numeric_types()):
            other = zero_form_class(other)
        if isinstance(other, (zero_form_class, zero_form_atom)):
            other = abstract_differential_form_atom(other, 0)
        elif isinstance(other, expr_numeric_types()):
            other = abstract_differential_form_atom(as_engine_scalar(other), 0)
        if other is None:
            return self
        elif isinstance(other, abstract_differential_form):
            return abstract_differential_form(self.terms + other.terms)
        elif isinstance(
            other,
            (abstract_differential_form_monomial, abstract_differential_form_atom),
        ):
            return abstract_differential_form(self.terms + (other,))
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, expr_numeric_types()):
            other = zero_form_class(other)
        if isinstance(other, (zero_form_class, zero_form_atom)):
            other = abstract_differential_form_atom(other, 0)
        elif isinstance(other, expr_numeric_types()):
            other = abstract_differential_form_atom(as_engine_scalar(other), 0)
        if other is None:
            return self
        elif isinstance(other, abstract_differential_form):
            negated_terms = tuple([-1 * term for term in other.terms])
            return abstract_differential_form(self.terms + negated_terms)
        elif isinstance(
            other,
            (abstract_differential_form_monomial, abstract_differential_form_atom),
        ):
            return self + (-1 * other)
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        if isinstance(other, (zero_form_class, zero_form_atom)):
            other = abstract_differential_form_atom(other, 0)
        elif isinstance(other, expr_numeric_types()):
            other = abstract_differential_form_atom(as_engine_scalar(other), 0)
        if isinstance(other, expr_numeric_types()):
            # Scalar multiplication
            return abstract_differential_form([term * other for term in self.terms])
        if isinstance(other, abstract_differential_form):
            # Distribute over terms
            new_terms = [t1 * t2 for t1 in self.terms for t2 in other.terms]
            return abstract_differential_form(new_terms)
        if isinstance(other, abstract_differential_form_atom):
            other = abstract_differential_form_monomial([other])
        if isinstance(other, abstract_differential_form_monomial):
            # Multiply each term by the monomial
            return abstract_differential_form([term * other for term in self.terms])
        return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, (zero_form_class, zero_form_atom)):
            other = abstract_differential_form_atom(other, 0)
        elif isinstance(other, expr_numeric_types()):
            other = abstract_differential_form_atom(as_engine_scalar(other), 0)
        if isinstance(other, expr_numeric_types()):
            return self * other
        if isinstance(other, abstract_differential_form_atom):
            other = abstract_differential_form_monomial([other])
        if isinstance(other, abstract_differential_form_monomial):
            other = abstract_differential_form([other])
        if isinstance(other, abstract_differential_form):
            return other.__mul__(self)
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, (zero_form_class, zero_form_atom)) or isinstance(
            other, expr_numeric_types()
        ):
            if _scalar_is_zero(other):
                raise ZeroDivisionError("division by zero")
            return _exact_quotient(1, other) * self
        return NotImplemented

    def __neg__(self):
        return -1 * self

    def __repr__(self):
        """String representation for abstract_DF."""
        if len(self.terms) == 1:
            return repr(self.terms[0])

        # Build the string for terms
        terms_repr = [repr(term) for term in self.terms]

        result = terms_repr[0] if len(terms_repr) > 0 else ""
        for term in terms_repr[1:]:
            if term.startswith("-"):
                result += (
                    f" - {term[1:]}"  # Add space before "-" and strip the leading "-"
                )
            else:
                result += f" + {term}"  # Add "+" before positive terms
        return result

    def _latex(self, printer=None, raw=True, **kwargs):
        """LaTeX representation for SymPy's LaTeX printer."""
        if len(self.terms) == 1:
            return self.terms[0]._latex_term()

        # Build the LaTeX string for terms
        terms_latex = [term._latex_term() for term in self.terms]

        result = terms_latex[0] if len(terms_latex) > 0 else ""
        for term in terms_latex[1:]:
            if term.startswith("-"):
                result += (
                    " - " + term[1:]
                )  # Add space before "-" and strip the leading "-"
            else:
                result += " + " + term  # Add "+" before positive terms
        return result

    def _repr_latex_(self, raw=False, **kwargs):
        return self._latex() if raw else f"${self._latex()}$"

    def __str__(self):
        return self.__repr__()

    @property
    def free_symbols(self):
        var_set = set()
        for term in self.terms:
            if hasattr(term, "free_symbols"):
                var_set |= term.free_symbols
        return var_set


def _unit_frame(units):
    coframes = set()
    for unit in units:
        coframe = unit.primary_coframe
        if coframe is None:
            raise TypeError(f"{unit} belongs to no coframe, so it has no dual frame")
        coframes.add(coframe)
    if len(coframes) > 1:
        raise TypeError(
            "the form mixes 1-forms of two coframes; a pairing with vector fields needs one coframe"
        )
    return next(iter(coframes)).dual() if coframes else None


def _form_from_entries(frame, entries):
    forms = frame.coframe.forms
    terms = []
    for key, value in entries.items():
        if _scalar_is_zero(value):
            continue
        factors = [abstract_differential_form_atom(value, 0)]
        factors.extend(forms[idx] for idx in key)
        terms.append(abstract_differential_form_monomial(factors))
    return abstract_differential_form(terms)


def _form_tp(form):
    entries = form.coefficients()
    frame = _unit_frame([unit for key in entries for unit in key])
    if frame is None:
        return tensorProduct({(): entries.get((), 0)})
    index = {unit: idx for idx, unit in enumerate(frame.coframe.forms)}
    card = frame.card
    return tensorProduct(
        {
            tuple((index[unit], 0, card) for unit in key): value
            for key, value in entries.items()
        },
        shape="skew",
    )


def _form_dual(form):
    if form.degree != 1:
        raise TypeError(
            "`dual` of a form is defined for 1-forms; higher degrees pair through `form(X, ...)`"
        )
    entries = form.coefficients()
    frame = _unit_frame([unit for key in entries for unit in key])
    if frame is None:
        raise TypeError(
            "the 1-form belongs to no coframe, so it has no dual vector field"
        )
    index = {unit: idx for idx, unit in enumerate(frame.coframe.forms)}
    return frame.element({index[key[0]]: value for key, value in entries.items()})


def _permutation_sign(order):
    sign = 1
    seen = [False] * len(order)
    for start in range(len(order)):
        if seen[start]:
            continue
        length = 0
        pos = start
        while not seen[pos]:
            seen[pos] = True
            pos = order[pos]
            length += 1
        if length % 2 == 0:
            sign = -sign
    return sign


def _contract_first_slots(current, steps):
    for step in steps:
        by_index = isinstance(step, numbers.Integral)
        nxt = {}
        for key, c in current.items():
            for pos, idx in enumerate(key):
                if by_index:
                    if idx != step:
                        continue
                    term = c
                else:
                    xi = step.get(idx)
                    if xi is None:
                        continue
                    term = c * xi
                if pos % 2:
                    term = -term
                tail = key[:pos] + key[pos + 1 :]
                nxt[tail] = nxt[tail] + term if tail in nxt else term
        current = nxt
    return current


def _multivector_frame(tensor):
    frames = set()
    for key in tensor.coeff_dict:
        for idx, valence, card in key:
            if valence != 1:
                raise TypeError(
                    "a form evaluates on multivectors, not on tensors with covariant factors"
                )
            space = getattr(card, "space", None)
            if not query_dgcv_categories(space, "eds_frame"):
                raise TypeError(
                    "a form evaluates on multivectors over an abstract frame"
                )
            frames.add(space)
    if len(frames) != 1:
        raise TypeError("the multivector mixes frames")
    return frames.pop()


def _evaluate_on_multivector(form, tensor):
    if tensor.shape not in ("skew", "all", "general"):
        raise TypeError(
            "a form evaluates on skew or general tensors of vectors, not on a symmetric tensor"
        )
    if tensor.min_degree != tensor.max_degree:
        raise TypeError("a multivector of mixed degree cannot be evaluated")
    frame = _multivector_frame(tensor)
    if tensor.max_degree == 1:
        return _evaluate_on_vectors(form, (frame.element(tensor),))
    if form.is_zero:
        return 0
    degree = form.degree
    if degree is None:
        raise TypeError("a form of mixed degree cannot be evaluated on multivectors")
    p = tensor.max_degree
    if degree == 0 or p == 0:
        return 0
    if p > degree:
        raise TypeError(
            f"a {degree}-form takes a multivector of degree at most {degree}; received {p}"
        )
    entries = form.coefficients()
    index = {unit: idx for idx, unit in enumerate(frame.coframe.forms)}
    if not all(unit in index for key in entries for unit in key):
        raise TypeError(
            "the multivector belongs to another frame than the form's coframe"
        )
    current = {
        tuple(index[unit] for unit in key): value for key, value in entries.items()
    }
    total = {}
    for key, weight in tensor.coeff_dict.items():
        if _scalar_is_zero(weight):
            continue
        partial = _contract_first_slots(current, tuple(factor[0] for factor in key))
        for tail, value in partial.items():
            term = weight * value
            total[tail] = total[tail] + term if tail in total else term
    if p == degree:
        return total.get((), 0)
    return _form_from_entries(frame, total)


def _evaluate_on_vectors(form, vectors):
    if not vectors:
        return form
    if len(vectors) == 1 and get_dgcv_category(vectors[0]) == "tensorProduct":
        return _evaluate_on_multivector(form, vectors[0])
    frames = set()
    for vector in vectors:
        if not query_dgcv_categories(vector, "eds_vector"):
            raise TypeError(
                f"a form evaluates on abstract vector fields, not {type(vector).__name__}"
            )
        frames.add(vector.frame)
    if len(frames) != 1:
        raise TypeError("the vector fields belong to different frames")
    frame = frames.pop()
    if form.is_zero:
        return 0
    degree = form.degree
    if degree is None:
        raise TypeError("a form of mixed degree cannot be evaluated on vector fields")
    if len(vectors) > degree:
        raise TypeError(
            f"a {degree}-form takes at most {degree} vector field arguments; received {len(vectors)}"
        )
    if degree == 0:
        return 0
    entries = form.coefficients()
    index = {unit: idx for idx, unit in enumerate(frame.coframe.forms)}
    if not all(unit in index for key in entries for unit in key):
        raise TypeError(
            "the vector fields belong to another frame than the form's coframe"
        )
    current = {
        tuple(index[unit] for unit in key): value for key, value in entries.items()
    }
    current = _contract_first_slots(current, [vector.coeff_dict for vector in vectors])
    if len(vectors) == degree:
        return current.get((), 0)
    return _form_from_entries(frame, current)


# old dgcv version support stuff
for _cls in (
    abstract_differential_form_atom,
    abstract_differential_form_monomial,
    abstract_differential_form,
):
    register_legacy_sympy_class(_cls)

abstract_DF_atom = abstract_differential_form_atom
abstract_DF_monomial = abstract_differential_form_monomial
abstract_DF = abstract_differential_form
abstDFAtom = abstract_differential_form_atom
abstDFMonom = abstract_differential_form_monomial
