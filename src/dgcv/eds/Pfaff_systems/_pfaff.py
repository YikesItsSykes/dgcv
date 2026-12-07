"""
package: dgcv - Differential Geometry with Complex Variables

sub-package: dgcv.eds.Pfaff_systems

module: dgcv.eds.Pfaff_systems._pfaff

---
Author (of this module): David Gamble Sykes

Project page: https://realandimaginary.com/dgcv/


Copyright (c) 2024-present David Gamble Sykes

Licensed under the Apache License, Version 2.0

SPDX-License-Identifier: Apache-2.0
"""

import numbers
import random

from ..._aux._backends._calculus import diff
from ..._aux._backends._display import latex as _routed_latex
from ..._aux._backends._engine import engine_kind
from ..._aux._backends._symbolic_router import _scalar_is_zero, function_occurrences
from ..._aux._backends._symbolic_router import subs as _routed_subs
from ..._aux._backends._types_and_constants import fast_scalar_types, symbol
from ..._aux._utilities._config import dgcv_warning
from ..._aux._vmf._safeguards import (
    get_dgcv_category,
    query_dgcv_categories,
    retrieve_passkey,
)
from ..._aux.printing.printing._eds import conjugation_prefix
from ...core.arrays import matrix_dgcv
from ...core.arrays._matrix_linalg import _eliminate
from ...core.base import dgcv_class
from ...core.conversions.conversions import holToReal, realToSym, symToHol, symToReal
from ...core.solvers import solve_dgcv
from .. import _bridges
from .._atoms import zero_form_atom
from .._calculus import _atoms_in, _conjugate_closure
from .._coframes import abstract_coframe
from .._forms import (
    abstract_differential_form,
    abstract_differential_form_atom,
    abstract_differential_form_monomial,
)
from .._zero_forms import zero_form_class
from ..eds_operations import transform_coframe
from ..pde._functions import (
    _is_symbol,
    function_name,
    function_parts,
    listed_names,
    partial_text,
    read_functions,
    split_locus,
)
from ..pde._systems import _coordinate_kind, _equation_list, is_pde_input
from ._chart import _is_complex_formula, _restrict_forms, _warn_on_divisors
from ._coordinates import (
    _abstract_closed,
    _appended_rows,
    _closed_equations,
    _conjugated_rows,
    _conjugated_scalar,
    _coordinate_reality,
    _forms_from_rows,
    _local_coordinates,
    _registered_coordinates,
)
from ._flag import (
    _chain_data,
    _characters,
    _combination,
    _entry_size,
    _exact_chain_work_limit,
    _exact_choice_work_limit,
    _exact_coframe_mass_limit,
    _exact_polar_level,
    _ExactChainTooLarge,
    _flag_data,
    _flag_weights,
    _general_solution,
    _no_generic_choice,
    _numeric_chart_data,
    _numeric_run,
    _polar,
    _polar_basis,
    _projects_onto,
    _rank_data,
    _sample_bound,
    _sample_runs,
    _sample_tries,
    _sampled_run,
)
from ._sampling import (
    _completed_point,
    _conjugate_consistent,
    _designated_coordinates,
    _equation_list_or_none,
    _loci_from_divisors,
    _locus_key,
    _polynomial_in,
    _pruned_loci,
    _random_rational,
    _random_values,
    _rank_drop_loci,
    _sampling_tail,
    _singular_factors,
    _unavailable_message,
)
from ._summary import (
    integral_flag_summary as _integral_flag_summary,
)
from ._summary import (
    system_summary as _system_summary,
)
from ._util import (
    _as_list,
    _at_point,
    _chain_simplifier,
    _dot,
    _form_is_zero,
    _free,
    _is_abstract,
    _is_vector,
    _point_key,
    _point_values,
    _rank,
    _subs,
    _symbols,
    _tidy,
    _translated,
    _unit,
    _zero_test,
)

_passkey = retrieve_passkey()


def _closed_labels(labels, given_count, sources, rows, subset, width):
    labels = [None if name is None else str(name) for name in labels]
    rest = width - len(subset)
    if len(labels) in (len(subset), len(subset) + rest):
        return labels
    pre = _independent_rows(rows[:given_count])
    if len(labels) != len(pre):
        raise ValueError(
            f"`labels` lists the system's forms ({len(subset)}, the conjugates added by the closure "
            f"included) or every form of the new coframe ({len(subset) + rest}); received {len(labels)}"
        )
    table = dict(zip(pre, labels))
    prefix = conjugation_prefix()
    for k, src in enumerate(sources):
        if table.get(src) is not None:
            table[given_count + k] = f"{prefix}{table[src]}"
    return [table.get(idx) for idx in subset]


class _SingularPointError(ValueError):
    pass


class _Chart:
    def __init__(
        self, coframe, Pfaffian_forms, complementary_forms, matrix=None, images=None
    ):
        self.coframe = coframe
        self.Pfaffian_forms = tuple(Pfaffian_forms)
        self.complementary_forms = tuple(complementary_forms)
        self.matrix = matrix
        self.images = tuple(coframe.forms if images is None else images)
        self.complementary_index = [coframe.forms.index(f) for f in self.complementary_forms]
        self.complementary_position = {f: k for k, f in enumerate(self.complementary_forms)}
        self.Pfaffian_index = [coframe.forms.index(f) for f in self.Pfaffian_forms]
        self._inverse = None

    @property
    def frame(self):
        return self.coframe.dual()

    @property
    def inverse(self):
        if self._inverse is None:
            self._inverse = matrix_dgcv(self.matrix).inverse()
        return self._inverse

    def element(self, components):
        return self.frame.element(dict(zip(self.complementary_index, components)))

    def structure_pairs(self, form, at=None):
        for (fi, fj, _), value in self.coframe.coefficients(of=form).items():
            if fi in self.complementary_position and fj in self.complementary_position:
                yield self.complementary_position[fi], self.complementary_position[fj], _at_point(value, at)


class PfaffSystem(dgcv_class):
    _dgcv_class_check = _passkey
    _dgcv_category = "pfaff_system"

    def __init__(
        self,
        Pfaffian_forms,
        *,
        coframe=None,
        labels="omega",
        parameters=None,
        coordinates=None,
        horizontal_forms=None,
        filter_horizontals_for_indep_mod_Pfaff=True,
        dependent=None,
        restrict=None,
        _objects=None,
    ):
        self.defining_equations = ()
        self._pde = None
        self._pde_inverse = {}
        self._coordinate_tex = {}
        self._coordinate_parts = {}
        self._jet_unknowns = frozenset()
        self._complementary_coordinates = {}
        self._singularities = {}
        self._independent_variables = ()
        self._functions_cache = None
        self._space = None
        self._equation_source = None
        attach = None
        if get_dgcv_category(Pfaffian_forms) == "distribution":
            Pfaffian_forms = list(Pfaffian_forms.df_basis)
        elif isinstance(Pfaffian_forms, jetSpace) or is_pde_input(Pfaffian_forms):
            if coordinates is not None or horizontal_forms is not None:
                raise TypeError(
                    "a Pfaff system built from differential equations or a jet space fixes its own "
                    "coordinates and horizontal forms"
                )
            if isinstance(Pfaffian_forms, jetSpace):
                if dependent is not None or parameters is not None or coframe is not None:
                    raise TypeError("a `jetSpace` already fixes the unknowns, parameters and coframe")
                space = Pfaffian_forms
            else:
                space = jetSpace.from_equations(
                    Pfaffian_forms, dependent=dependent, parameters=parameters, coframe=coframe
                )
            Pfaffian_forms, coordinates, horizontal_forms, defining, divisors, built, source = (
                space._pfaff_inputs(None, restrict, labels, filter_horizontals_for_indep_mod_Pfaff)
            )
            coframe, parameters, _objects = None, space.parameter_symbols, space._objects
            attach = (defining, divisors, space, source)
            if built is not None:
                self.__dict__.update(built.__dict__)
                self._set_horizontal_forms(
                    self._checked_forms(horizontal_forms, strict=not self._filter_horizontals)
                )
                self._attach_equations(*attach)
                return
        elif dependent is not None or restrict is not None:
            raise TypeError(
                "`dependent` and `restrict` belong to a Pfaff system built from differential equations"
            )
        if _objects is None:
            _objects = _registered_coordinates()
        given = [_unit_atom(form) for form in _as_list(Pfaffian_forms)]
        if not given:
            raise TypeError("a Pfaff system needs at least one 1-form")
        if not isinstance(labels, (str, list, tuple)):
            raise TypeError("`labels` is a stem, or a list of labels")
        self._source = _source_coframe(given, coframe)
        self._labels = labels
        self._objects = _objects
        self._parameters = _bridges._as_parameters(parameters)
        if self._source is None:
            self._columns = _coordinate_columns(given, self._parameters, coordinates)
            self._reality = _coordinate_reality(
                self._columns,
                getattr(self._objects, "conjugates", None),
                getattr(self._objects, "minted", ()),
            )
        else:
            self._columns = self._source.forms
            self._reality = _coordinate_reality(
                _source_coordinates(self._source, self._parameters)
            )
        rows = self._source_rows(given)
        extra, sources = [], []
        if self._closed:
            extra, sources = _appended_rows(rows, self._conjugated(rows))
            given += self._forms_of(extra)
            rows += extra
        self._given = tuple(given)
        self._rows = rows
        self._charts = {}
        self._flags = {}
        self._rank_records = {}
        self._exact_prefixes = {}
        self._loci_not_computed = {}
        self._matrices = {}
        self._numeric_charts = {}
        self._curls = {}
        self._samples = None
        self._summary_cache = {}
        self.coordinates = (
            tuple(self._columns)
            if self._source is None
            else _source_coordinates(self._source, self._parameters)
        )
        self._point_mode = False
        self._choice_certificate = "exact"
        self._built_default = None
        limit = _exact_choice_work_limit if self._source is None else None
        try:
            subset = _independent_rows(self._rows, limit=limit)
            pivots = _pivot_columns([self._rows[idx] for idx in subset], limit=limit)
        except _ExactChainTooLarge:
            self._point_mode = True
            subset, pivots = self._sampled_choice()
        if self._source is None and not self._point_mode:
            mass = sum(max(0, _entry_size(entry) - 2) for idx in subset for entry in rows[idx])
            self._point_mode = mass > _exact_coframe_mass_limit
        if extra and not isinstance(labels, str):
            labels = _closed_labels(
                labels, len(rows) - len(extra), sources, rows, subset, len(self._columns)
            )
            self._labels = labels
        self._choice = (subset, pivots)
        if not self._point_mode:
            self._built_default = self._local_coframe(*self._choice, labels)
            if self._built_default.coframe is self._source and not isinstance(labels, str):
                raise ValueError(
                    "the forms are members of their coframe, so there are no new forms to label"
                )
        self._filter_horizontals = bool(filter_horizontals_for_indep_mod_Pfaff)
        self.horizontal_forms = ()
        self._dropped_horizontals = ()
        self._set_horizontal_forms(
            self._checked_forms(horizontal_forms, strict=not self._filter_horizontals)
        )
        if attach is not None:
            self._attach_equations(*attach)

    @property
    def _default(self):
        if self._built_default is None:
            self._built_default = self._local_coframe(*self._choice, self._labels)
        return self._built_default

    def _sampled_choice(self):
        rows = self._rows
        full = min(len(rows), len(rows[0]))
        picks = []
        for seed in range(_sample_runs):
            rng = random.Random(seed)
            try:
                numeric = self._rows_at(self._generic_point(rng))
            except ZeroDivisionError:
                continue
            subset = _independent_rows(rows, numeric)
            pick = (
                subset,
                _pivot_columns([rows[idx] for idx in subset], [numeric[idx] for idx in subset]),
            )
            if len(subset) == full:
                self._choice_certificate = "certified"
                return pick
            if pick in picks:
                break
            picks.append(pick)
        if not picks:
            raise _no_generic_choice()
        self._choice_certificate = "sampled"
        return max(picks, key=lambda pick: len(pick[0]))

    def _curl_terms(self):
        if self._built_default is not None:
            return self._built_default.coframe.coefficients().values()
        return [h for idx in self._choice[0] for _, _, h in self._curl(idx)]

    @property
    def _functions(self):
        if self._functions_cache is None:
            independent = self._independent_variables
            if not independent:
                self._functions_cache = ({}, {})
            else:
                reality = self._reality
                jets = set(self.coordinates) - set(independent)
                self._functions_cache = read_functions(
                    [
                        *self.defining_equations,
                        *(entry for row in self._rows for entry in row),
                        *self._curl_terms(),
                    ],
                    [x for x in independent if x not in reality.pairs and x not in reality.lone],
                    jets.__contains__,
                )
        return self._functions_cache

    @property
    def fixed_functions(self):
        return tuple(entry[0] for entry in self._functions[0].values())

    def _attach_equations(self, equations, divisors, space, source=None, record=True):
        self.defining_equations = tuple(equations)
        self._space = space
        self._equation_source = source
        self._independent_variables = tuple(space.x)
        self._functions_cache = None
        self._coordinate_tex = dict(getattr(space, "coordinate_tex", None) or {})
        self._coordinate_parts = dict((getattr(space, "_coordinate_parts", None) or ({}, {}))[0])
        self._jet_unknowns = frozenset(space.u)
        if record and space.pde is not None:
            self._pde = space.pde
            self._pde_inverse = {
                coordinate: atom for atom, coordinate in space.jet_coordinate_rules.items()
            }
        self._record_singularities("chart", _loci_from_divisors(divisors, ()))
        if equations:
            self._record_singularities(
                "distribution_rank",
                _rank_drop_loci(self._rows, len(space.contact_forms), len(equations)),
            )

    def _record_singularities(self, source, loci):
        if not loci:
            return
        if self._independent_variables:
            loci = [
                tuple(part for parts in split_locus(locus, self._independent_variables) for part in parts)
                for locus in loci
            ]
        known = self._singularities.setdefault(source, [])
        seen = {_locus_key(locus) for locus in known}
        fresh = [locus for locus in loci if _locus_key(locus) not in seen]
        known.extend(fresh)
        if self._pde is not None and fresh:
            translated = [
                tuple(_translated(condition, self._pde_inverse) for condition in locus)
                for locus in fresh
            ]
            cache = self._pde._cache.setdefault("singularities", {})
            held = cache.setdefault(source, [])
            held_keys = {_locus_key(locus) for locus in held}
            held.extend(locus for locus in translated if _locus_key(locus) not in held_keys)

    def singularities(self):
        return {
            source: [list(locus) for locus in _pruned_loci(loci)]
            for source, loci in self._singularities.items()
            if loci
        }

    def random_point(self, seed=None, bound=3, tries=40):
        point, verdict, detail = self._sample_point(seed, bound, tries)
        if verdict == "found":
            return point
        if verdict == "unavailable":
            raise NotImplementedError(detail)
        raise ValueError(
            f"no point of the defining equations was found in {tries} random samples"
            + _sampling_tail(verdict, detail)
        )

    def _sample_point(self, seed=None, bound=3, tries=40):
        if not self.coordinates:
            raise TypeError("a point needs coordinates, and this system has none")
        rng = random.Random(seed)
        equations = list(self.defining_equations)
        reality = self._reality
        pairs = reality.pairs if reality.closed else {}
        designated = _designated_coordinates(equations, self.coordinates, reality)
        parameters = set(self._parameters)
        others = [x for x in self.coordinates if x not in designated]
        if not any(x in _free(F) for F in equations for x in others):
            tries = min(tries, 1)
        roots_seen, non_real = False, []
        is_zero = _zero_test()
        functions, occurring = self._functions
        sampled = [
            occurrence
            for (key, _), occurrence in occurring.items()
            if functions[key][3] and not any(arg in designated for arg in functions[key][2])
        ]
        for _ in range(tries):
            values = _random_values(rng, bound, self.coordinates, pairs)
            drawn = {occurrence: _random_rational(rng, bound) for occurrence in sampled}
            if not equations:
                return values | drawn, "found", None
            fixed = {x: value for x, value in values.items() if x not in designated}
            at = _point_values(
                fixed, {_subs(occurrence, fixed): value for occurrence, value in drawn.items()}
            )
            reduced = _equation_list_or_none([_at_point(F, at) for F in equations], is_zero)
            if reduced is None:
                continue
            if not reduced:
                return fixed | {y: values[y] for y in designated} | drawn, "found", None
            try:
                solutions = solve_dgcv(reduced, list(designated))
            except NotImplementedError as exc:
                return None, "unavailable", _unavailable_message(exc)
            except ValueError:
                solutions = []
            accepted = []
            for solution in solutions:
                roots_seen = True
                point = _completed_point(rng, bound, fixed, solution, designated, parameters, pairs)
                if point is None:
                    continue
                bad = [y for y in designated if reality.is_real(y) and _is_complex_formula(point[y], is_zero)]
                if bad:
                    non_real.extend(y for y in bad if y not in non_real)
                    continue
                if pairs and not _conjugate_consistent(point, reality):
                    continue
                accepted.append(point | drawn)
            if accepted:
                return rng.choice(accepted), "found", None
        if not roots_seen:
            if all(_polynomial_in(F, designated) for F in equations):
                return None, "inconsistent", None
            return None, "inconclusive", None
        if non_real:
            return None, "non_real", [y for y in self.coordinates if y in non_real]
        return None, "inconclusive", None

    def _system_form_names(self):
        subset, pivots = self._choice
        columns = self._columns
        names = [
            _complementary_name(columns[idx], self._reality)
            for idx in range(len(columns))
            if idx not in pivots
        ]
        return _form_labels(self._labels, [None] * len(subset), names, names)[: len(subset)]

    def _local_coframe(self, subset, pivots, labels):
        source, given, columns = self._source, self._given, self._columns
        rest = [idx for idx in range(len(columns)) if idx not in pivots]
        if source is None:
            kept = [None] * len(subset)
            names = [_complementary_name(columns[idx], self._reality) for idx in rest]
            defaults = names
            images = [self._objects.form(columns[idx]) for idx in rest]
            taken = names
        else:
            kept = [_member_label(given[idx], source) for idx in subset]
            if None not in kept:
                forms = tuple(
                    source.forms[source.forms.index(given[idx])] for idx in subset
                )
                return _Chart(
                    source, forms, tuple(f for f in source.forms if f not in forms)
                )
            names = [source.forms[idx].label for idx in rest]
            images = [source.forms[idx] for idx in rest]
            taken = [form.label for form in source.forms]
        names = _form_labels(labels, kept, names, taken)
        images = [given[idx] for idx in subset] + images
        if source is None:
            coframe = _coordinate_coframe(
                names, images, columns, self._parameters, self._objects, len(subset), defaults
            )
        else:
            coframe = _rebased_coframe(source, names, images)
        count = len(subset)
        if source is None:
            self._complementary_coordinates.update(
                zip(coframe.forms[count:], (columns[idx] for idx in rest))
            )
        matrix = [self._rows[idx] for idx in subset] + [
            _unit(len(columns), idx) for idx in rest
        ]
        return _Chart(
            coframe, coframe.forms[:count], coframe.forms[count:], matrix, images
        )

    def _rows_at(self, at):
        return [[_at_point(entry, at) for entry in row] for row in self._rows]

    def _rank_up_to(self, rows, bound):
        if self._parameters and rows:
            rng = random.Random(0)
            for _ in range(2):
                sample = {
                    parameter: _random_rational(rng, _sample_bound) or 1
                    for parameter in self._parameters
                }
                try:
                    numeric = [[_subs(entry, sample) for entry in row] for row in rows]
                except ZeroDivisionError:
                    continue
                if _rank(matrix_dgcv(numeric)) >= bound:
                    return bound
        return _rank(matrix_dgcv(rows))

    def _choice_holds(self, rows):
        subset, pivots = self._choice
        minor = [[rows[i][j] for j in pivots] for i in subset]
        return not minor or self._rank_up_to(minor, len(subset)) == len(subset)

    def _chosen_at(self, at):
        rows = self._rows_at(at)
        if self._choice_holds(rows):
            return self._default
        subset = _independent_rows(rows)
        pivots = _pivot_columns([rows[idx] for idx in subset])
        return self._local_coframe(
            subset, pivots, self._labels if isinstance(self._labels, str) else "omega"
        )

    def _local(self, at=None):
        if at is None:
            return self._default
        key = _point_key(at)
        if key not in self._charts:
            self._charts[key] = self._chosen_at(at)
        return self._charts[key]

    def _singular_point(self, spanned):
        return _SingularPointError(
            f"the point is singular for this system: the forms span {spanned} dimensions "
            f"there, below their rank {self.Pfaff_distribution_codim()} over functions, and these numbers "
            "are defined at regular points"
        )

    def _chart(self, at=None):
        chart = self._local(at)
        if len(chart.Pfaffian_forms) < self.Pfaff_distribution_codim():
            raise self._singular_point(len(chart.Pfaffian_forms))
        return chart

    def _curl(self, idx):
        if idx not in self._curls:
            row = self._rows[idx]
            position = {x: j for j, x in enumerate(self._columns)}
            partials = {}
            for j, entry in enumerate(row):
                if _bridges._is_number(entry):
                    continue
                for z in _free(entry):
                    k = position.get(z)
                    if k is None or k == j:
                        continue
                    value = diff(entry, z)
                    if not _scalar_is_zero(value):
                        partials[(k, j)] = value
            is_zero = _zero_test()
            terms = []
            for a, b in sorted({(min(key), max(key)) for key in partials}):
                value = partials.get((a, b), 0) - partials.get((b, a), 0)
                if not is_zero(value):
                    terms.append((a, b, value))
            self._curls[idx] = terms
        return self._curls[idx]

    def _numeric_chart(self, at):
        key = (_point_key(at), frozenset(getattr(at, "parameters", {}).items()))
        if key not in self._numeric_charts:
            rows = self._rows_at(at)
            if any(_is_infinite(entry) for row in rows for entry in row):
                raise ZeroDivisionError
            choice = self._choice
            if not self._choice_holds(rows):
                subset = _independent_rows(rows)
                if len(subset) < len(choice[0]):
                    raise self._singular_point(len(subset))
                choice = (subset, _pivot_columns([rows[idx] for idx in subset]))
            subset, pivots = choice
            rest = [j for j in range(len(self._columns)) if j not in pivots]
            reduced = [
                [rows[i][j] for j in pivots] + [rows[i][j] for j in rest] for i in subset
            ]
            _, pivot_rows, _, _ = _eliminate(
                reduced,
                rhs_cols=len(rest),
                simplify_steps=True,
                want_pivmap=True,
                zero_test=_zero_test(),
                simplifier=_chain_simplifier(),
            )
            frame = []
            for k, column in enumerate(rest):
                vector = {column: 1}
                for position, pivot in enumerate(pivots):
                    value = reduced[pivot_rows[position]][len(pivots) + k]
                    if not _scalar_is_zero(value):
                        vector[pivot] = -value
                frame.append(vector)
            f = len(rest)
            matrices = []
            for idx in subset:
                terms = [(a, b, _at_point(value, at)) for a, b, value in self._curl(idx)]
                if not terms:
                    continue
                matrix = matrix_dgcv.zeros(f, f)
                for i in range(f):
                    u = frame[i]
                    for j in range(i + 1, f):
                        v = frame[j]
                        total = 0
                        for a, b, value in terms:
                            minor = u.get(a, 0) * v.get(b, 0) - v.get(a, 0) * u.get(b, 0)
                            if not _scalar_is_zero(minor):
                                total = total + value * minor
                        if not _scalar_is_zero(total):
                            matrix[i, j] = total
                            matrix[j, i] = -total
                matrices.append(matrix)
            self._numeric_charts[key] = _numeric_chart_data(
                (tuple(subset), tuple(pivots)), tuple(rest), tuple(frame), tuple(matrices)
            )
        return self._numeric_charts[key]

    def _generic_samples(self):
        if self._samples is None:
            choice = (tuple(self._choice[0]), tuple(self._choice[1]))
            samples = []
            for seed in range(_sample_runs):
                rng = random.Random(seed)
                for _ in range(_sample_tries):
                    point = self._generic_point(rng)
                    try:
                        if self._numeric_chart(point).choice == choice:
                            samples.append(point)
                            break
                    except (ZeroDivisionError, _SingularPointError):
                        continue
                if len(samples) == 2:
                    break
            if not samples:
                raise _no_generic_choice()
            self._samples = samples
        return self._samples

    def _horizontal_rows_at(self, forms, at):
        frame = self._numeric_chart(at).frame
        rows = [
            [_at_point(entry, at) for entry in row] for row in self._coordinate_rows(forms)
        ]
        return [
            [sum((row[j] * value for j, value in vector.items()), 0) for vector in frame]
            for row in rows
        ]

    def _sampled_rank(self, rows_at):
        return max(
            (_rank(matrix_dgcv(rows)) for rows in map(rows_at, self._generic_samples()) if rows and rows[0]),
            default=0,
        )

    def _coordinate_rows(self, forms):
        return _rows_on_fields(forms, [self._objects.field(x) for x in self._columns])

    @property
    def _closed(self):
        if self._source is None:
            return self._reality.closed
        return _abstract_closed(self._source)

    def _source_rows(self, forms):
        if self._source is None:
            return self._coordinate_rows(forms)
        return _abstract_rows(forms, self._source)

    def _conjugated(self, rows):
        reality = self._reality
        if self._source is None:
            columns = self._columns
            index = {x: idx for idx, x in enumerate(columns)}
            return _conjugated_rows(
                rows, reality, lambda idx: index[reality.partner(columns[idx])]
            )
        return _conjugated_rows(rows, reality, self._source.conj_rules.__getitem__)

    def _forms_of(self, rows):
        if self._source is None:
            return _forms_from_rows(rows, self._columns, self._objects)
        return [_unit_atom(form) for form in _on_forms(rows, self._source.forms)]

    def _form_rows(self, forms, chart):
        if _on_coframe(forms, chart.coframe):
            return _abstract_rows(forms, chart.coframe), True
        if self._source is None:
            _check_coordinate_forms(forms)
            return self._coordinate_rows(forms), False
        return _abstract_rows(forms, self._source), False

    def _checked_forms(self, forms, strict=True):
        forms = tuple(_unit_atom(form) for form in _as_list(forms))
        if strict and forms:
            if self._point_mode:
                rows = self._coordinate_rows(forms)
                rank = self._sampled_rank(
                    lambda at: [[_at_point(entry, at) for entry in row] for row in rows]
                )
            else:
                rank = _rank(matrix_dgcv(self._form_rows(forms, self._default)[0]))
            if rank < len(forms):
                raise ValueError("the forms of the projection must be independent")
        return forms

    def _horizontal_rank(self, forms):
        if self._point_mode:
            return self._sampled_rank(lambda at: self._horizontal_rows_at(forms, at))
        return _rank(matrix_dgcv(self._on_complementary(forms, self._default)))

    def _complementary_count(self):
        if self._source is None:
            return len(self._columns) - len(self._choice[0])
        return len(self._default.complementary_index)

    def _closed_horizontals(self, forms):
        forms = list(forms)
        if not forms or not self._complementary_count() or not self._closed:
            return forms
        candidates = self._forms_of(self._conjugated(self._source_rows(forms)))
        rank = self._horizontal_rank(forms)
        for candidate in candidates:
            if _form_is_zero(candidate):
                continue
            raised = self._horizontal_rank(forms + [candidate])
            if raised > rank:
                forms.append(candidate)
                rank = raised
        return forms

    def _set_horizontal_forms(self, forms):
        forms = tuple(
            self._closed_horizontals([_unit_atom(form) for form in _as_list(forms)])
        )
        dropped = ()
        if forms and self._filter_horizontals:
            if self._point_mode:
                keeps = [
                    self._independent_mod_Pfaff(self._horizontal_rows_at(forms, at))
                    for at in self._generic_samples()
                ]
                keep = max(keeps, key=len)
            else:
                rows = self._on_complementary(forms, self._default)
                keep = range(len(forms))
                if not self._default.complementary_index or _rank(matrix_dgcv(rows)) < len(forms):
                    keep = self._independent_mod_Pfaff(rows)
            if len(keep) < len(forms):
                dropped = tuple(f for idx, f in enumerate(forms) if idx not in keep)
                forms = tuple(forms[idx] for idx in keep)
                dgcv_warning(
                    f"{len(dropped)} of the {len(dropped) + len(forms)} horizontal forms dropped as dependent modulo "
                    "the forms of the Pfaff system; Use `filter_horizontals_for_indep_mod_Pfaff=False` to keep them all"
                )
        self.horizontal_forms = forms
        self._dropped_horizontals = dropped

    @staticmethod
    def _independent_mod_Pfaff(rows):
        if not rows or not rows[0]:
            return []
        columns = [[row[idx] for row in rows] for idx in range(len(rows[0]))]
        return sorted(
            matrix_dgcv(columns).pivot_columns(
                simplify_steps=True, zero_test=_zero_test()
            )
        )

    def _on_complementary(self, forms, chart):
        rows, on_chart = self._form_rows(forms, chart)
        if on_chart:
            return [[row[idx] for idx in chart.complementary_index] for row in rows]
        if self._source is None:
            frame = chart.coframe.dual_frame_in_coordinates
            return _rows_on_fields(forms, [frame[idx] for idx in chart.complementary_index])
        inverse = chart.inverse
        return [
            _tidy([_dot(row, inverse.col(idx)) for idx in chart.complementary_index])
            for row in rows
        ]

    @property
    def coframe(self):
        return self._default.coframe

    @property
    def Pfaffian_forms(self):
        return self._default.Pfaffian_forms

    @property
    def complementary_forms(self):
        return self._default.complementary_forms

    @property
    def dimension(self):
        if self._built_default is None:
            return len(self._columns)
        return self._default.coframe.dimension

    @property
    def frame(self):
        return self.coframe.dual()

    def _point(self, at):
        if at is None or isinstance(at, _point_values):
            return at
        if not self.coordinates:
            raise TypeError(
                "a point needs coordinates, and this system has none; "
                "subs(system, rules) substitutes into its definition instead"
            )
        given, at, partials, ignored = dict(at), {}, {}, []
        functions = self._functions[0]
        for key, value in given.items():
            if key in self.coordinates:
                at[key] = value
                continue
            parts = function_parts(key)
            entry = None if parts is None else functions.get((parts[0], tuple(str(arg) for arg in parts[1])))
            if entry is None:
                ignored.append(key)
            elif not entry[3]:
                raise TypeError(
                    "values in `at` are available for fixed functions of real or standard independent "
                    f"variables only; {partial_text(*parts[:3])} is not one"
                )
            else:
                partials[key] = (value, parts)
        if ignored:
            dgcv_warning(
                f"ignored {len(ignored)} key(s) of `at` that are neither coordinates of this system nor "
                "derivatives of its fixed functions: "
                + ", ".join(function_name(key) or str(key) for key in ignored)
                + "; subs(system, rules) substitutes such symbols",
                wc_label="dgcvImportantWarning",
            )
        if self._reality.closed:
            is_zero = _zero_test()
            for key in list(at):
                if key not in self._reality.pairs:
                    continue
                partner = self._reality.pairs[key]
                conj = _conjugated_scalar(at[key], self._reality)
                if partner not in at:
                    at[partner] = conj
                elif not is_zero(at[partner] - conj):
                    raise ValueError(
                        f"`at` gives {partner} = {at[partner]} where the conjugate of {key} = {at[key]} is {conj}"
                    )
        evaluated = {}
        for key, (value, (label, args, derivs, _)) in partials.items():
            if any(arg not in at for arg in args):
                raise ValueError(
                    f"a value for {partial_text(label, args, derivs)} is a value at a point: give "
                    f"{listed_names(args)} in `at` as well"
                )
            evaluated[_subs(key, at)] = value
        return _point_values(at, evaluated, {key: value for key, (value, _) in partials.items()})

    def Pfaff_distribution_codim(self, at=None):
        at = self._point(at)
        if at is None:
            return len(self._choice[0])
        return self._rank_up_to(self._rows_at(at), len(self._choice[0]))

    def Pfaff_distribution_rank(self, at=None):
        return self.dimension - self.Pfaff_distribution_codim(at)

    def is_regular_point(self, at):
        return self.Pfaff_distribution_codim(at) == self.Pfaff_distribution_codim()

    @property
    def free_symbols(self):
        out = set()
        for form in (*self._given, *self.horizontal_forms):
            out |= _free(form)
        if self._source is not None:
            out |= set(self._source.free_symbols)
        return out

    def _engine_rules(self, rules):
        if self._space is None:
            return rules
        known = self._space.jet_coordinate_rules
        out = {}
        for key, value in rules.items():
            atom = key
            if isinstance(key, zero_form_class) and isinstance(key.base, zero_form_atom):
                atom = key.base
            if isinstance(atom, zero_form_atom) and atom in known:
                key = known[atom]
            out[key] = _engine_value(value, known)
        return out

    def _occurrences(self):
        exprs = []
        if self._equation_source is not None:
            exprs.extend(self._equation_source[0])
        if self._source is None:
            exprs.extend(entry for row in self._rows for entry in row)
            if self._equation_source is None and self.horizontal_forms:
                rows = self._coordinate_rows(self._in_source(self.horizontal_forms))
                exprs.extend(entry for row in rows for entry in row)
        out = []
        for expr in exprs:
            if not isinstance(expr, numbers.Number):
                out.extend(function_occurrences(expr))
        return out

    def _function_rules(self, rules):
        keyed = {key: function_parts(key) for key in rules}
        if not any(parts is not None for parts in keyed.values()):
            return rules, []
        given = {
            (parts[0], tuple(str(arg) for arg in parts[1]))
            for parts in keyed.values()
            if parts is not None and not any(parts[2])
        }
        out, images = dict(rules), []
        for key, parts in keyed.items():
            if parts is None:
                continue
            label, args, derivs, _ = parts
            name = (label, tuple(str(arg) for arg in args))
            if any(derivs):
                if name not in given:
                    raise ValueError(
                        f"a rule on {partial_text(label, args, derivs)} alone does not substitute {label}: "
                        f"give a rule for {label}, or the value at a point with `at`"
                    )
                continue
            images.append(rules[key])
            if not all(_is_symbol(arg) for arg in args):
                continue
            for occurrence, other, other_args, orders, _ in self._occurrences():
                if any(orders) and (other, tuple(str(arg) for arg in other_args)) == name:
                    out.setdefault(occurrence, _derivative(rules[key], args, orders))
        return out, images

    def _subs_equations(self, rules, parameters):
        equations, restrict = self._equation_source
        space = self._space
        substituted = []
        for F in equations:
            try:
                value = _subs(F, rules)
            except (ZeroDivisionError, ValueError):
                raise ValueError(f"the rules give a pole in a coefficient of {F}") from None
            if _is_infinite(value):
                raise ValueError(f"the rules give a pole in a coefficient of {F}")
            substituted.append(value)
        labels = self._labels if isinstance(self._labels, str) else "omega"
        forms, chart, horizontal, defining, divisors, _, source = space._pfaff_inputs(
            substituted, restrict, labels, self._filter_horizontals
        )
        system = PfaffSystem(
            forms,
            labels=labels,
            parameters=parameters,
            coordinates=chart,
            filter_horizontals_for_indep_mod_Pfaff=self._filter_horizontals,
            _objects=space._objects,
        )
        system._set_horizontal_forms(horizontal)
        system._attach_equations(defining, divisors, space, source, record=False)
        return system

    def subs(self, rules, with_diff_corollaries=False, with_conjugates=None):
        rules = _rule_dict(rules)
        if not rules:
            return self
        rules, images = self._function_rules(self._engine_rules(rules))
        fixed = [key for key in rules if key in self.coordinates]
        if fixed:
            raise ValueError(
                "a rule on a coordinate ("
                + ", ".join(str(key) for key in fixed)
                + ") gives no new system; evaluate at a point with `at`"
            )
        close = (
            with_conjugates
            if with_conjugates is not None
            else self._reality.closed
            or (self._source is not None and _abstract_closed(self._source))
        )
        if close:
            rules = _conjugate_closure(rules, escape="subs")
        kwargs = {
            "with_diff_corollaries": with_diff_corollaries,
            "with_conjugates": with_conjugates,
        }
        parameters = _substituted_parameters(self._parameters, rules, self.coordinates) | frozenset(
            s for image in images for s in _free(image) if s not in self.coordinates
        )
        if self._equation_source is not None:
            return self._subs_equations(rules, parameters)
        horizontal = self._in_source(self.horizontal_forms)
        if self._source is None:
            coframe = None
            given = _subs_forms(self._given, rules)
            horizontal = _subs_forms(horizontal, rules)
        else:
            coframe = _subs_source(self._source, rules, self.coordinates, kwargs)
            given = _subs_forms(self._given, rules, kwargs)
            horizontal = _subs_forms(horizontal, rules, kwargs)
            if coframe is not self._source:
                coframe = _rebased_coframe(
                    coframe, [form.label for form in coframe.forms], coframe.forms, adopt=True
                )
                coframe._origin = self._source
                given = _on_forms(_abstract_rows(given, self._source), coframe.forms)
                horizontal = _on_forms(
                    _abstract_rows(horizontal, self._source), coframe.forms
                )
        system = PfaffSystem(
            given,
            coframe=coframe,
            labels=self._fitting_labels(given, coframe),
            parameters=parameters,
            coordinates=self.coordinates if coframe is None else None,
            filter_horizontals_for_indep_mod_Pfaff=self._filter_horizontals,
            _objects=self._objects,
        )
        system._set_horizontal_forms(horizontal)
        return system

    def _subs_dgcv(self, data, with_diff_corollaries=False, with_conjugates=None):
        return self.subs(
            data, with_diff_corollaries=with_diff_corollaries, with_conjugates=with_conjugates
        )

    def __dgcv_converter__(
        self,
        conv,
        skipVar=None,
        variables_scope=None,
        convert_everything=False,
        conversion_dict=None,
    ):
        entry = _CONVERTERS.get(conv)
        if entry is None:
            return None
        if self._source is not None or isinstance(self._objects, _local_coordinates):
            return self
        convert, basis = entry
        if basis is None:
            return self
        kwargs = {
            "skipVar": skipVar,
            "convert_everything": convert_everything,
            "variables_scope": variables_scope,
        }
        coordinates = _converted_symbols(self._columns, basis, kwargs)
        parameters = frozenset(_converted_symbols(self._parameters, basis, kwargs))
        if [str(x) for x in coordinates] == [str(x) for x in self._columns]:
            return self
        system = PfaffSystem(
            [convert(form, **kwargs) for form in self._given],
            labels=self._labels if isinstance(self._labels, str) else "omega",
            parameters=parameters,
            coordinates=coordinates,
            filter_horizontals_for_indep_mod_Pfaff=self._filter_horizontals,
        )
        system._set_horizontal_forms(
            [convert(form, **kwargs) for form in self.horizontal_forms]
        )
        return system

    def _fitting_labels(self, given, coframe):
        labels = self._labels
        if isinstance(labels, str):
            return labels
        given = [_unit_atom(form) for form in given]
        rows = (
            self._coordinate_rows(given) if coframe is None else _abstract_rows(given, coframe)
        )
        subset = _independent_rows(rows)
        if coframe is not None and all(
            _member_label(given[idx], coframe) is not None for idx in subset
        ):
            return "omega"
        if len(labels) in (len(subset), self.dimension):
            return list(labels)
        return "omega"

    def __str__(self):
        return self.__repr__()

    def _shown_forms(self):
        if self._built_default is None:
            return _fresh_atoms(self._system_form_names())
        return self.Pfaffian_forms

    def __repr__(self):
        head = ", ".join(str(f) for f in self._shown_forms()) or "0"
        return f"PfaffSystem({head} = 0)"

    def _latex(self, printer=None, raw=True, **kwargs):
        body = (
            ", ".join(_routed_latex(f) + " = 0" for f in self._shown_forms()) or "0 = 0"
        )
        return r"\left\{" + body + r"\right\}"

    def _repr_latex_(self, raw=False, **kwargs):
        return self._latex() if raw else f"${self._latex()}$"

    def _in_source(self, forms):
        rows, on_chart = self._form_rows(forms, self._default)
        if not on_chart or self._default.coframe is self._source:
            return list(forms)
        return _on_forms(rows, self._default.images)

    def restrict(self, equations):
        if self._source is not None:
            raise TypeError("restriction needs coordinates, and this system has none")
        _, divisors, chart, (given, horizontal) = _restrict_forms(
            _closed_equations(_equation_list(equations, _zero_test()), self._reality),
            self._columns,
            self._objects,
            self._reality,
            self._given,
            self._in_source(self.horizontal_forms),
        )
        _warn_on_divisors(divisors)
        system = PfaffSystem(
            given,
            labels=self._labels if isinstance(self._labels, str) else "omega",
            parameters=self._parameters,
            coordinates=chart,
            filter_horizontals_for_indep_mod_Pfaff=self._filter_horizontals,
            _objects=self._objects,
        )
        system._set_horizontal_forms(horizontal)
        return system

    def is_completely_integrable(self):
        chart = self._default
        is_zero = _zero_test()
        return all(
            is_zero(value)
            for form in chart.Pfaffian_forms
            for _, _, value in chart.structure_pairs(form)
        )

    @staticmethod
    def _built_structure_matrices(chart, at):
        f = len(chart.complementary_forms)
        is_zero = _zero_test()
        out = []
        for form in chart.Pfaffian_forms:
            matrix = matrix_dgcv.zeros(f, f)
            for i, j, value in chart.structure_pairs(form, at):
                if is_zero(value):
                    continue
                matrix[i, j] = value
                matrix[j, i] = -value
            out.append(matrix)
        return out

    def _structure_matrices(self, chart, at):
        key = _point_key(at)
        if key not in self._matrices:
            self._matrices[key] = self._built_structure_matrices(chart, at)
        return self._matrices[key]

    def structure_coefficients_on_annihilator(self, at=None):
        at = self._point(at)
        return list(self._structure_matrices(self._chart(at), at))

    def _omega_check(self, values, chart, at):
        is_zero = _zero_test()
        for idx, form in zip(chart.Pfaffian_index, chart.Pfaffian_forms):
            value = _at_point(values(idx), at)
            if not is_zero(value):
                raise ValueError(
                    f"the vector is not annihilated by {form}: {form}(X) = {value}"
                )

    def _to_components(self, data, chart, at):
        forms = chart.complementary_forms
        if _is_vector(data):
            if data.frame is not chart.frame:
                raise TypeError(
                    "the vector field belongs to another frame than the one at this point; "
                    "give a coordinate vector field or a vector of that frame"
                )
            values = data.coeff_dict
            self._omega_check(lambda idx: values.get(idx, 0), chart, at)
            return [_at_point(values.get(idx, 0), at) for idx in chart.complementary_index]
        if isinstance(data, matrix_dgcv):
            if data.nrows > 1 and data.ncols > 1:
                raise ValueError(
                    "a vector is one row or one column of a matrix, not several"
                )
            data = data.col(0) if data.ncols == 1 else data.row(0)
        if isinstance(data, dict):
            components = [0] * len(forms)
            for form, value in data.items():
                if form not in chart.complementary_position:
                    raise ValueError(
                        f"{form} is not a complementary form of the system: {forms}"
                    )
                components[chart.complementary_position[form]] = _at_point(value, at)
            return components
        if query_dgcv_categories(data, {"vector_field"}):
            images = chart.coframe.forms_in_coordinates
            if images is None:
                raise TypeError(
                    "a coordinate vector field needs a coframe with coordinate forms"
                )
            self._omega_check(
                lambda idx: _bridges._scalar(images[idx](data)), chart, at
            )
            return [
                _at_point(_bridges._scalar(images[idx](data)), at) for idx in chart.complementary_index
            ]
        data = list(data)
        if len(data) != self.dimension:
            raise ValueError(
                f"a vector has {self.dimension} components in coframe order, received {len(data)}"
            )
        self._omega_check(lambda idx: data[idx], chart, at)
        return [_at_point(data[idx], at) for idx in chart.complementary_index]

    def vector(self, data, at=None):
        at = self._point(at)
        chart = self._chart(at)
        components = self._to_components(data, chart, at)
        if _is_vector(data) and at is None:
            return data
        return chart.element(components)

    def _subspace(self, N, chart, at):
        if (
            isinstance(N, (dict, matrix_dgcv))
            or _is_vector(N)
            or query_dgcv_categories(N, {"vector_field"})
        ):
            N = [N]
        vectors = [self._to_components(v, chart, at) for v in N]
        basis = _independent_rows(vectors) if chart.complementary_index else []
        if not basis:
            raise ValueError("a subspace needs a nonzero vector")
        return [vectors[idx] for idx in basis]

    def polar_matrix(self, N, at=None):
        at = self._point(at)
        chart = self._chart(at)
        vectors = self._subspace(N, chart, at)
        return _polar(
            self._structure_matrices(chart, at), vectors, len(chart.complementary_index)
        )

    def polar_rank(self, N, at=None):
        return _rank(self.polar_matrix(N, at))

    def polar_system_solutions(self, N, at=None):
        at = self._point(at)
        chart = self._chart(at)
        return [
            chart.element(v)
            for v in _polar_basis(self.polar_matrix(N, at), len(chart.complementary_index))
        ]

    @staticmethod
    def _integral(vectors, matrices):
        f = len(vectors[0])
        is_zero = _zero_test()
        for matrix in matrices:
            for a in range(len(vectors)):
                for b in range(a + 1, len(vectors)):
                    value = _dot(
                        vectors[a], [_dot(matrix.row(i), vectors[b]) for i in range(f)]
                    )
                    if not is_zero(value):
                        return False
        return True

    def is_integral(self, N, at=None):
        at = self._point(at)
        chart = self._chart(at)
        vectors = self._subspace(N, chart, at)
        return self._integral(vectors, self._structure_matrices(chart, at))

    def _exact_levels(self, chart, at):
        f = len(chart.complementary_index)
        flag, ranks, divisors = [], [], []
        if f == 0:
            return flag, ranks, divisors, True
        matrices = self._structure_matrices(chart, at)
        generic = None
        if at is not None:
            generic = self._flags.get(None) or self._rank_records.get(None)
        exact_levels = None if generic is None else generic.exact_levels
        vector = _combination([_unit(f, k) for k in range(f)], "t_1_")
        while True:
            if exact_levels is not None and len(flag) >= exact_levels:
                return flag, ranks, divisors, False
            polar = _polar(matrices, flag + [vector], f)
            try:
                rank, divs, rows, pivot_rows = _exact_polar_level(
                    polar, _exact_chain_work_limit
                )
            except _ExactChainTooLarge:
                return flag, ranks, divisors, False
            flag.append(vector)
            p = len(flag)
            ranks.append(rank)
            divisors.extend(divs)
            if rank >= f - p or p >= f:
                return flag, ranks, divisors, True
            vector = _general_solution(rows, pivot_rows, _symbols(f"t_{p + 1}_", f))

    def _exact_prefix(self, chart, at):
        key = _point_key(at)
        if key not in self._exact_prefixes:
            self._exact_prefixes[key] = self._exact_levels(chart, at)
        return self._exact_prefixes[key]

    def _chain(self, chart, at):
        flag, ranks, divisors, complete = self._exact_prefix(chart, at)
        if complete:
            return _chain_data(list(flag), list(ranks), list(divisors), ())
        f = len(chart.complementary_index)
        return self._sampled_chain(
            self._structure_matrices(chart, at), f, flag, ranks, divisors
        )

    def _generic_point(self, rng):
        reality = self._reality
        pairs = reality.pairs if reality.closed else {}
        for _ in range(_sample_tries):
            values = _random_values(rng, _sample_bound, self.coordinates, pairs)
            if not any(_scalar_is_zero(value) for value in values.values()):
                break
        drawn = {}
        if self._independent_variables:
            functions, occurring = self._functions
            drawn = {
                occurrence: _random_rational(rng, _sample_bound)
                for (key, _), occurrence in occurring.items()
                if functions[key][3]
            }
        point = _point_values(values) if not drawn else self._point(values | drawn)
        point.parameters = {
            parameter: _random_rational(rng, _sample_bound) or 1 for parameter in self._parameters
        }
        return point

    def _point_matrices(self, point):
        if self._built_default is None:
            numeric = self._numeric_chart(point)
            if numeric.choice != (tuple(self._choice[0]), tuple(self._choice[1])):
                return None
            return numeric.matrices
        if not self._choice_holds(self._rows_at(point)):
            return None
        matrices = self._built_structure_matrices(self._default, point)
        f = len(self._default.complementary_index)
        if any(_is_infinite(m[i, j]) for m in matrices for i in range(f) for j in range(i)):
            return None
        return matrices

    def _point_run(self, f, exact_ranks, rng):
        for _ in range(_sample_tries):
            point = self._generic_point(rng)
            try:
                matrices = self._point_matrices(point)
                if matrices is None:
                    continue
                flag, ranks = _numeric_run(matrices, f, rng)
            except (ZeroDivisionError, _SingularPointError):
                continue
            if ranks[: len(exact_ranks)] != list(exact_ranks):
                continue
            return tuple(ranks), point, tuple(flag)
        raise _no_generic_choice()

    def _agreeing_runs(self, run):
        runs = []
        for seed in range(_sample_runs):
            new = run(random.Random(seed))
            agreeing = [other for other in runs if other[0] == new[0]]
            runs.append(new)
            if agreeing:
                return agreeing[0], new
        dgcv_warning(
            f"the polar system ranks of {_sample_runs} randomly sampled integral flags disagree; "
            "the largest ranks are reported"
        )
        best = max(other[0] for other in runs)
        return tuple(other for other in runs if other[0] == best)

    def _point_sampled_ranks(self, chart, exact_ranks, divisors):
        f = len(self._columns) - len(self._choice[0])
        if f == 0:
            return _rank_data(chart, (), (), None, (), 0)
        kept = self._agreeing_runs(lambda rng: self._point_run(f, exact_ranks, rng))
        ranks = kept[0][0]
        self._record_flag_loci(divisors, len(ranks), f, len(exact_ranks))
        return _rank_data(
            chart=chart,
            polar_ranks=ranks,
            characters=_characters(ranks),
            genre=len(ranks) or None,
            singularities=tuple(_singular_factors(divisors)),
            exact_levels=len(exact_ranks),
            points=tuple(run[1:] for run in kept),
        )

    def _record_flag_loci(self, divisors, levels, f, exact_levels):
        flag_symbols = [w for p in range(1, levels + 2) for w in _symbols(f"t_{p}_", f)]
        self._record_singularities(
            "integral_flag", _loci_from_divisors(divisors, flag_symbols)
        )
        if exact_levels is not None and exact_levels < levels:
            self._loci_not_computed["integral_flag"] = tuple(
                range(exact_levels + 1, levels + 1)
            )
        else:
            self._loci_not_computed.pop("integral_flag", None)

    def _ranks_at(self, at):
        numeric = self._numeric_chart(at)
        f = len(numeric.rest)
        if f == 0:
            return _rank_data(None, (), (), None, (), 0)

        def run(rng):
            flag, ranks = _numeric_run(numeric.matrices, f, rng)
            return tuple(ranks), at, tuple(flag)

        kept = self._agreeing_runs(run)
        ranks = kept[0][0]
        return _rank_data(
            chart=None,
            polar_ranks=ranks,
            characters=_characters(ranks),
            genre=len(ranks) or None,
            singularities=(),
            exact_levels=0,
            points=tuple(other[1:] for other in kept),
        )

    def _ranks(self, at=None):
        at = self._point(at)
        key = _point_key(at)
        if key in self._flags:
            return self._flags[key]
        if key not in self._rank_records:
            if self._point_mode:
                if at is None:
                    self._rank_records[key] = self._point_sampled_ranks(None, (), ())
                else:
                    self._rank_records[key] = self._ranks_at(at)
                return self._rank_records[key]
            if at is not None or self._source is not None:
                return self._warm_caches(at)
            chart = self._chart(at)
            _, ranks, divisors, complete = self._exact_prefix(chart, at)
            if complete:
                return self._warm_caches(at)
            self._rank_records[key] = self._point_sampled_ranks(chart, ranks, divisors)
        return self._rank_records[key]

    @staticmethod
    def _sampled_chain(matrices, f, exact_flag, exact_ranks, exact_divisors):
        runs = []
        for seed in range(_sample_runs):
            run = _sampled_run(matrices, f, exact_flag, exact_ranks, random.Random(seed))
            twin = next((other for other in runs if other.ranks == run.ranks), None)
            runs.append(run)
            if twin is not None:
                break
        else:
            dgcv_warning(
                f"the polar system ranks of {_sample_runs} randomly sampled integral flags disagree; "
                "the largest ranks are reported"
            )
            run = max(runs, key=lambda other: other.ranks)
        return _chain_data(
            run.vectors, run.ranks, exact_divisors, run.samples, len(exact_ranks)
        )

    def _warm_caches(self, at=None):
        at = self._point(at)
        key = _point_key(at)
        if key not in self._flags:
            chart = self._chart(at)
            data = self._chain(chart, at)
            vectors, ranks, divisors = data.vectors, data.ranks, data.divisors
            f = len(chart.complementary_index)
            if at is None:
                self._record_flag_loci(divisors, len(vectors), f, data.exact_levels)
                sampled = self._rank_records.pop(key, None)
                if sampled is not None and sampled.polar_ranks != tuple(ranks):
                    dgcv_warning(
                        f"the polar system ranks of {_sample_runs} randomly sampled integral flags disagree; "
                        "the largest ranks are reported"
                    )
            self._exact_prefixes.pop(key, None)
            self._flags[key] = _flag_data(
                chart=chart,
                vectors=tuple(vectors),
                polar_ranks=tuple(ranks),
                characters=_characters(ranks),
                genre=len(ranks) or None,
                singularities=tuple(_singular_factors(divisors)),
                weights=tuple(_flag_weights(vectors, f)),
                samples=tuple(data.samples),
                exact_levels=data.exact_levels,
            )
        return self._flags[key]

    def characters(self, at=None):
        return self._ranks(at).characters

    def polar_ranks(self, at=None):
        return self._ranks(at).polar_ranks

    def genre(self, at=None):
        return self._ranks(at).genre

    def integral_flag(self, at=None):
        return [list(subspace) for subspace in self._warm_caches(at).flag]

    def integral_flag_singularities(self, at=None):
        return list(self._ranks(at).singularities)

    def summary(
        self,
        theme=None,
        use_latex=None,
        *,
        plain_text=None,
        return_displayable=False,
        at=None,
        interrupt_to_partial_report=True,
        _reporting_threshold_s=7.0,
        **kwargs,
    ):
        at = self._point(at)
        return _system_summary(
            self,
            at=at,
            theme=theme,
            use_latex=use_latex,
            plain_text=plain_text,
            return_displayable=return_displayable,
            interrupt_to_partial_report=interrupt_to_partial_report,
            reporting_threshold_s=_reporting_threshold_s,
            **kwargs,
        )

    def integral_flag_summary(
        self,
        theme=None,
        use_latex=None,
        *,
        plain_text=None,
        return_displayable=False,
        at=None,
        **kwargs,
    ):
        at = self._point(at)
        return _integral_flag_summary(
            self,
            self._warm_caches(at),
            at=at,
            theme=theme,
            use_latex=use_latex,
            plain_text=plain_text,
            return_displayable=return_displayable,
            **kwargs,
        )

    @staticmethod
    def _ordinary(vectors, polar_ranks, matrices):
        count = len(vectors) - 1
        if count > len(polar_ranks):
            return False
        f = len(vectors[0])
        flag = []
        for q in range(count):
            flag.append(_combination(vectors, f"u_{q + 1}_"))
            if _rank(_polar(matrices, flag, f)) != polar_ranks[q]:
                return False
        return True

    def is_ordinary(self, N, at=None):
        at = self._point(at)
        chart = self._chart(at)
        vectors = self._subspace(N, chart, at)
        matrices = self._structure_matrices(chart, at)
        if not self._integral(vectors, matrices):
            return False
        return self._ordinary(vectors, self.polar_ranks(at), matrices)

    def is_regular(self, N, at=None):
        at = self._point(at)
        chart = self._chart(at)
        vectors = self._subspace(N, chart, at)
        matrices = self._structure_matrices(chart, at)
        if not self._integral(vectors, matrices):
            return False
        polar_ranks = self.polar_ranks(at)
        p = len(vectors)
        if p > len(polar_ranks) or not self._ordinary(vectors, polar_ranks, matrices):
            return False
        return _rank(_polar(matrices, vectors, len(vectors[0]))) == polar_ranks[p - 1]

    def characteristic_distribution(self, at=None):
        at = self._point(at)
        chart = self._chart(at)
        f = len(chart.complementary_index)
        if f == 0:
            return []
        rows = [
            row
            for matrix in self._structure_matrices(chart, at)
            for row in matrix.tolist()
        ]
        return [
            chart.element(v) for v in _polar_basis(matrix_dgcv(rows or [[0] * f]), f)
        ]

    def is_Cartan_involutive(self, horizontal_forms=None, at=None):
        try:
            return self._Cartan_obstruction(horizontal_forms, at) is None
        except _SingularPointError:
            return None

    def _Cartan_obstruction(self, horizontal_forms=None, at=None):
        at = self._point(at)
        own = horizontal_forms is None
        forms = (
            self.horizontal_forms
            if own
            else tuple(self._closed_horizontals(self._checked_forms(horizontal_forms)))
        )
        if not forms:
            if own and self._dropped_horizontals:
                return "every horizontal form given is dependent on the distribution"
            raise TypeError(
                "no horizontal forms: pass them as `horizontal_forms`, or build the system with them"
            )
        data = self._ranks(at)
        chart = data.chart
        n = len(forms)
        if chart is None:
            located = [
                (self._horizontal_rows_at(forms, point), flag) for point, flag in data.points
            ]
            if all(_rank(matrix_dgcv(rows)) < n for rows, _ in located if rows and rows[0]):
                return "the horizontal forms are dependent on the distribution"
            if data.genre < n:
                return f"the genre {data.genre} is smaller than {n}"
            for rows, flag in located:
                projection = [[_dot(h, v) for v in flag[:n]] for h in rows]
                if _projects_onto(projection, n, ()):
                    return None
            return f"no {n}-dimensional horizontal ordinary subspace"
        rows = [[_at_point(entry, at) for entry in row] for row in self._on_complementary(forms, chart)]
        if not chart.complementary_index or _rank(matrix_dgcv(rows)) < n:
            return "the horizontal forms are dependent on the distribution"
        if data.genre < n:
            return f"the genre {data.genre} is smaller than {n}"
        if isinstance(data, _rank_data):
            flags = [
                ([[_at_point(entry, point) for entry in row] for row in rows], vectors, ())
                for point, vectors in data.points
            ]
        else:
            flags = [(rows, data.vectors, data.weights)]
        for rows_there, vectors, weights in flags:
            projection = [[_dot(h, v) for v in vectors[:n]] for h in rows_there]
            if _projects_onto(projection, n, weights):
                return None
        return f"no {n}-dimensional horizontal ordinary subspace"


def _hol_to_real(expr, **kwargs):
    return symToReal(holToReal(expr, **kwargs), **kwargs)


_CONVERTERS = {
    "holToReal": (_hol_to_real, _hol_to_real),
    "symToReal": (symToReal, symToReal),
    "realToSym": (realToSym, realToSym),
    "realToHol": (realToSym, realToSym),
    "symToHol": (symToHol, None),
}


def _sub_type(x):
    return _coordinate_kind(x)[0]


def _converted_symbols(symbols, basis, kwargs):
    out = []
    for x in symbols:
        atoms = sorted(
            _free(basis(x, **kwargs)),
            key=lambda atom: (_sub_type(atom) in ("anti", "imag"), str(atom)),
        ) or [x]
        for atom in atoms:
            if not any(str(atom) == str(seen) for seen in out):
                out.append(atom)
    return out


def _unit_atom(form):
    if isinstance(
        form, (abstract_differential_form_monomial, abstract_differential_form)
    ):
        items = list(form.coefficients().items())
        if len(items) == 1:
            key, value = items[0]
            if len(key) == 1 and _scalar_is_zero(value - 1):
                return key[0]
    return form


def _source_coordinates(source, parameters):
    images = source.forms_in_coordinates
    if images is None:
        return ()
    return tuple(
        _bridges._coordinate_space(images, set(parameters) | set(source.parameters or ()))
    )


def _on_forms(rows, forms):
    return [
        sum(
            (
                value * form
                for value, form in zip(row, forms)
                if not _scalar_is_zero(value)
            ),
            0,
        )
        for row in rows
    ]


def _rule_dict(rules):
    if isinstance(rules, dict):
        return dict(rules)
    if isinstance(rules, (list, tuple)) and all(
        isinstance(rule, tuple) and len(rule) == 2 for rule in rules
    ):
        return dict(rules)
    raise TypeError("`subs` takes a dict of rules or a list of (key, value) pairs")


def _engine_value(value, known):
    if engine_kind() == "builtin" or not isinstance(value, (zero_form_class, zero_form_atom)):
        return value
    found = set()
    _atoms_in(value, found)
    rules = {atom: known[atom] if atom in known else symbol(atom.label) for atom in found}
    if isinstance(value, zero_form_atom):
        return rules[value]
    value = value.subs(rules)
    return value.to_engine() if isinstance(value, zero_form_class) else value


def _derivative(image, args, orders):
    for arg, order in zip(args, orders):
        for _ in range(order):
            image = diff(image, arg)
    return image


def _substituted_parameters(parameters, rules, coordinates):
    kept = {p for p in parameters if p not in rules}
    for key, value in rules.items():
        if key in parameters:
            kept |= {s for s in _free(value) if s not in coordinates}
    return frozenset(kept)


def _coefficients(form):
    if isinstance(form, numbers.Number):
        return [form]
    if _is_abstract(form):
        return list(form.coefficients().values())
    return list(getattr(form, "coeff_dict", {}).values())


def _is_infinite(value):
    return getattr(value, "is_finite", None) is False


def _subs_forms(forms, rules, kwargs=None):
    out = []
    for form in forms:
        try:
            new = _routed_subs(form, rules, **(kwargs or {}))
        except (ZeroDivisionError, ValueError):
            raise ValueError(
                f"the rules give a pole in a coefficient of {form}"
            ) from None
        if any(_is_infinite(value) for value in _coefficients(new)):
            raise ValueError(f"the rules give a pole in a coefficient of {form}")
        out.append(new)
    return out


def _slot_symbols(slots):
    out = set()
    for name in ("frame", "coordinate_forms"):
        for obj in slots[name] or ():
            out |= _free(obj)
    for value in slots["potentials"].values():
        out |= _free(value)
    return out


def _subs_source(source, rules, coordinates, kwargs):
    slots = source._slots()
    if not set(rules) & (set(source.free_symbols) | _slot_symbols(slots)):
        return source
    substituted = source.subs(rules, **kwargs)
    new = dict(zip(source.forms, substituted.forms))
    for name in ("frame", "coordinate_forms"):
        if slots[name] is not None:
            slots[name] = tuple(_subs_forms(slots[name], rules))
    slots["potentials"] = {
        new[form]: _routed_subs(value, rules) for form, value in slots["potentials"].items()
    }
    slots["parameters"] = _substituted_parameters(
        set(slots["parameters"] or ()), rules, coordinates
    )
    return abstract_coframe(
        substituted.forms,
        dict(substituted.structure_equations),
        source.min_conj_rules,
        **slots,
    )


def _source_coframe(forms, coframe):
    nonzero = [form for form in forms if not _form_is_zero(form)]
    abstract = all(_is_abstract(form) for form in nonzero)
    if coframe is not None:
        if not isinstance(coframe, abstract_coframe):
            raise TypeError("`coframe` must be an abstract coframe")
        if not abstract:
            raise TypeError("`coframe` takes abstract 1-forms")
        return coframe
    if nonzero and abstract:
        owners = {
            atom.primary_coframe
            for form in nonzero
            for key in form.coefficients()
            for atom in key
        }
        if len(owners) != 1 or None in owners:
            raise TypeError(
                "the abstract 1-forms given belong to no single coframe; pass `coframe=`"
            )
        return owners.pop()
    _check_coordinate_forms(nonzero)
    return None


def _check_coordinate_forms(forms):
    for form in forms:
        if _form_is_zero(form):
            continue
        if (
            not query_dgcv_categories(form, {"differential_form"})
            or getattr(form, "degree", None) != 1
        ):
            raise TypeError(
                f"expected coordinate 1-forms or abstract 1-forms; received {form!r}"
            )


def _abstract_rows(forms, coframe):
    rows = []
    for form in forms:
        row = [0] * coframe.dimension
        if not _form_is_zero(form):
            for key, value in form.coefficients().items():
                if len(key) != 1:
                    raise TypeError(f"expected 1-forms; received {form!r}")
                if key[0] not in coframe.forms:
                    raise ValueError(
                        f"{form} is not a combination of the forms of {coframe}"
                    )
                row[coframe.forms.index(key[0])] = value
        rows.append(row)
    return rows


def _on_coframe(forms, coframe):
    return all(
        _form_is_zero(form)
        or (
            _is_abstract(form)
            and all(
                atom in coframe.forms for key in form.coefficients() for atom in key
            )
        )
        for form in forms
    )


def _coordinate_columns(forms, parameters, coordinates):
    if coordinates is None:
        nonzero = [form for form in forms if not _form_is_zero(form)]
        coordinates = _bridges._coordinate_space(nonzero, parameters)
    if not coordinates:
        raise TypeError(
            "zero forms name no manifold; pass `coframe=` or `coordinates=`"
        )
    return list(coordinates)


def _rows_on_fields(forms, fields):
    return [
        [0] * len(fields)
        if _form_is_zero(form)
        else [_bridges._scalar(form(field)) for field in fields]
        for form in forms
    ]


def _vanishes_nowhere(row):
    return any(
        _bridges._is_number(entry) and not _scalar_is_zero(entry) for entry in row
    )


def _columns_numbers_first(rows):
    return sorted(
        range(len(rows[0])),
        key=lambda idx: sum(not _bridges._is_number(row[idx]) for row in rows),
    )


def _pivots_within(rows, limit):
    if limit is None:
        return matrix_dgcv(rows).pivot_columns(simplify_steps=True, zero_test=_zero_test())
    work_rows = [list(row) for row in rows]
    fast = fast_scalar_types()
    inner = _zero_test()
    work = [0]

    def test(value):
        work[0] += max(0, _entry_size(value) - 2)
        if work[0] > limit:
            raise _ExactChainTooLarge
        return inner(value)

    _, _, pivots, _ = _eliminate(
        work_rows,
        simplify_steps=True,
        fast_only=all(isinstance(entry, fast) for row in work_rows for entry in row),
        want_pivmap=True,
        zero_test=test,
    )
    return pivots


def _independent_rows(rows, numeric=None, limit=None):
    if not rows:
        return []
    order = sorted(range(len(rows)), key=lambda idx: not _vanishes_nowhere(rows[idx]))
    values = rows if numeric is None else numeric
    transposed = [[values[i][j] for i in order] for j in _columns_numbers_first(rows)]
    return sorted(order[k] for k in _pivots_within(transposed, limit))


def _pivot_columns(rows, numeric=None, limit=None):
    if not rows:
        return []
    order = _columns_numbers_first(rows)
    values = rows if numeric is None else numeric
    pivots = _pivots_within([[row[idx] for idx in order] for row in values], limit)
    return sorted(order[k] for k in pivots)


def _member_label(form, coframe):
    if isinstance(form, abstract_differential_form_atom) and form in coframe.forms:
        return form.label
    return None


def _form_labels(labels, kept, rest, taken):
    if isinstance(labels, str):
        taken = set(taken)
        names = []
        index = 0
        for label in kept:
            if label is None:
                index += 1
                while f"{labels}{index}" in taken:
                    index += 1
                label = f"{labels}{index}"
            names.append(label)
        return names + rest
    if any(name is None for name in labels):
        labels = _form_labels(
            "omega",
            [None if name is None else str(name) for name in labels],
            [],
            set(taken) | {str(name) for name in labels if name is not None},
        )
    labels = [str(name) for name in labels]
    if len(labels) == len(kept):
        return labels + rest
    if len(labels) == len(kept) + len(rest):
        return labels
    raise ValueError(
        f"`labels` lists the system's forms ({len(kept)}) or every form of the new coframe "
        f"({len(kept) + len(rest)}); received {len(labels)}"
    )


def _complementary_name(x, reality):
    partner = reality.pairs.get(x)
    prefix = conjugation_prefix()
    if partner is not None and str(x).startswith(prefix):
        return f"{prefix}d{partner}"
    return f"d{x}"


def _fresh_atoms(names):
    return [abstract_differential_form_atom(1, 1, label=name) for name in names]


def _owned_coframe(atoms, coefficients, owned=None, **slots):
    coframe = abstract_coframe(
        atoms, {atom: abstract_differential_form([]) for atom in atoms}, **slots
    )
    coframe._own(owned)
    terms = {}
    for (i, j, k), value in coefficients.items():
        terms.setdefault(atoms[k], []).append(value * atoms[i] * atoms[j])
    coframe.update_structure_equations(
        replace_eqns={
            form: abstract_differential_form(items) for form, items in terms.items()
        },
        simplify=False,
        with_conjugates=False,
    )
    return coframe


def _coordinate_coframe(names, images, coordinates, parameters, objects, count, defaults):
    images = tuple(images)
    frame = tuple(objects.frame(images, coordinates))
    atoms = _fresh_atoms(names[:count]) + [
        abstract_differential_form_atom(1, 1, label=name, _namespace=("coordinate", default))
        for name, default in zip(names[count:], defaults)
    ]
    return _owned_coframe(
        atoms,
        objects.structure(images, frame, parameters),
        frame=frame,
        coordinate_forms=images,
        parameters=parameters,
        potentials=_bridges.coordinate_potentials(atoms, images, parameters),
    )


def _rebased_coframe(source, names, images, adopt=False):
    kept = [_member_label(image, source) is not None for image in images]
    atoms = [
        source.forms[source.forms.index(image)] if member else _fresh_atoms([name])[0]
        for name, image, member in zip(names, images, kept)
    ]
    rebased = transform_coframe(
        source, images, new_coframe_basis=atoms, label=None, with_conjugates=False
    )
    position = {form: idx for idx, form in enumerate(rebased.forms)}
    return _owned_coframe(
        atoms,
        {
            (position[a], position[b], position[c]): value
            for (a, b, c), value in rebased.coefficients().items()
        },
        owned=None if adopt else [atom for atom, member in zip(atoms, kept) if not member],
        frame=rebased.dual_frame_in_coordinates,
        coordinate_forms=rebased.forms_in_coordinates,
        parameters=rebased.parameters,
        potentials=rebased.potentials,
        potential_index=rebased._potential_index,
    )
