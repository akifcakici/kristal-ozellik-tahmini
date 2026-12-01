"""Input-only, scale-aware descriptors for the volume router.

Only the CIF full-cell chemical formula and atom-site occupancy/multiplicity
are inspected. Cell volume, density, lattice lengths/angles and determinants
are never extracted or used. Symmetry comes from the cached scientific text,
because the audit CIFs were serialized with symprec=None (usually P1).
"""
from functools import lru_cache
from fractions import Fraction
import hashlib
import math
import re
import shlex
import unicodedata

import numpy as np

from textedge_router.composition import parse_formula
from textedge_router.structured_predictor import ELEMENTS


SCHEMA = 'physics-volume-input-features-v4.1'
_ELEMENT_INDEX = {symbol: index for index, symbol in enumerate(ELEMENTS)}
_SYSTEMS = ('cubic', 'monoclinic', 'orthorhombic', 'tetragonal',
            'trigonal', 'triclinic', 'hexagonal')
_SYSTEM_CONTEXT = re.compile(r'\bcrystalliz(?:es|e)\s+in\s+(?:the\s+|a\s+)?('
                             + '|'.join(_SYSTEMS) + r')\b', re.I)
_HM_PATTERN = re.compile(r'\b([PABCIFR][^\s,;.]{0,40})\s+space\s+group\b', re.I)
_ALLOWED_SCALARS = frozenset({'_chemical_formula_sum'})
_SITE_FIELDS = frozenset({'_atom_site_type_symbol', '_atom_site_label',
    '_atom_site_symmetry_multiplicity', '_atom_site_occupancy'})
_OXIDATION_FIELDS = frozenset({'_atom_type_symbol', '_atom_type_oxidation_number'})
_NUMBER_UNCERTAINTY = re.compile(r'\(\d+\)$')
_TYPE_SYMBOL = re.compile(r'^([A-Z][a-z]?)(?:(\d+(?:\.\d+)?)?([+-])|([+-])(\d+(?:\.\d+)?)?)?$')
_LABEL_ELEMENT = re.compile(r'^([A-Z][a-z]?)')


@lru_cache(maxsize=1)
def radius_snapshot():
    """Genuine installed Cordero covalent radii; missing entries stay missing.

    Element.ionic_radii is indexed only by an explicitly recorded oxidation
    state. No average ionic radius or guessed oxidation state is substituted.
    """
    try:
        from pymatgen.core.molecule_structure_comparator import CovalentRadius
    except ImportError:
        from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
    radii = {}
    for symbol in ELEMENTS:
        value = CovalentRadius.radius.get(symbol)
        if value is not None and math.isfinite(float(value)) and float(value) > 0:
            radii[symbol] = float(value)
    return {'schema': SCHEMA, 'radius_units': 'angstrom', 'covalent_radii': radii,
        'covalent_radius_source': 'pymatgen CovalentRadius.radius; Cordero et al., doi:10.1039/b801115j',
        'missing_covalent_elements': [symbol for symbol in ELEMENTS if symbol not in radii],
        'ionic_radius_source': 'pymatgen Element.ionic_radii, only explicit oxidation',
        'ionic_coordination_assumed': False,
        'basis_definition': 'sum(full-cell occupied atom count per element * radius**3)'}


def composition_fractions(formula):
    """Fixed-schema fractions; reject unrepresented elements instead of zeros."""
    counts = parse_formula(formula)
    unknown = set(counts) - set(_ELEMENT_INDEX)
    if unknown:
        raise ValueError('Element outside frozen composition schema: ' + ','.join(sorted(unknown)))
    total = float(sum(counts.values()))
    if not math.isfinite(total) or total <= 0:
        raise ValueError('Invalid composition atom sum')
    vector = np.zeros(len(ELEMENTS), dtype=np.float32)
    for symbol, value in counts.items():
        vector[_ELEMENT_INDEX[symbol]] = float(value) / total
    return vector


def _normalized_hm(value):
    text = unicodedata.normalize('NFKC', value).replace('\u2212', '-').replace('_', '')
    result = []
    for char in text:
        if char in ('\u0305', '\u0304'):
            # Robocrys can place an overbar after a digit (3-bar) or after
            # its preceding symbol (P-bar-1 / Fm-bar-3m). Preserve inversion.
            if result and result[-1].isdigit():
                start = len(result) - 1
                while start and result[start - 1].isdigit():
                    start -= 1
                if not start or result[start - 1] != '-':
                    result.insert(start, '-')
            elif not result or result[-1] != '-':
                result.append('-')
        elif not char.isspace():
            result.append(char)
    return ''.join(result).casefold()


def symmetry_features(description):
    """Seven crystal-system flags, 16 stable HM bins, one unknown-HM flag.

    These are textual categorical descriptors, not a computed space-group
    determination or an inferred International Tables number.
    """
    text = unicodedata.normalize('NFKC', str(description))
    output = np.zeros(24, dtype=np.float32)
    system_match = _SYSTEM_CONTEXT.search(text)
    if system_match:
        output[_SYSTEMS.index(system_match.group(1).casefold())] = 1.0
    match = _HM_PATTERN.search(text)
    hm = _normalized_hm(match.group(1)) if match else 'unknown'
    if hm == 'unknown':
        output[-1] = 1.0
    else:
        index = int.from_bytes(hashlib.sha256(hm.encode('utf-8')).digest()[:4], 'big') % 16
        output[7 + index] = 1.0
    return output, hm


def _tokens(line):
    # Canonical CifWriter atom rows need only split(); quoted values/comments
    # are uncommon and use the slower proper tokenizer only when necessary.
    if not any(char in line for char in ("'", '"', '#')):
        return line.split()
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = '#'
    return list(lexer)


def _number(value):
    text = _NUMBER_UNCERTAINTY.sub('', str(value).strip())
    if not text or text in ('.', '?'):
        raise ValueError('Unknown CIF numeric value')
    result = float(Fraction(text)) if '/' in text else float(text)
    if not math.isfinite(result):
        raise ValueError('Nonfinite CIF numeric value')
    return result


def _boundary(line):
    lower = line.casefold()
    return (line.startswith('_') or lower == 'loop_' or lower == 'stop_' or
            lower.startswith('data_') or lower.startswith('save_'))


def _cif_input_fields(cif):
    """Read only allowlisted scientific fields from a single CIF data block.

    Irrelevant scalar values and loops are skipped, not retained. Atom-site
    fractional coordinates can occur between required columns but are ignored.
    This parser deliberately fails on unsupported/ambiguous required syntax.
    """
    if not isinstance(cif, str) or not cif.strip():
        raise ValueError('missing_cif')
    lines = cif.splitlines()
    scalars, site_rows, oxidation_rows = {}, [], []
    blocks, i = 0, 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith('#'):
            continue
        lower = line.casefold()
        if lower.startswith('data_'):
            blocks += 1
            if blocks > 1:
                raise ValueError('multiple_cif_data_blocks')
            continue
        if lower == 'loop_':
            headers = []
            while i < len(lines):
                header = lines[i].strip()
                if not header or header.startswith('#'):
                    i += 1
                    continue
                if not header.startswith('_'):
                    break
                fields = header.split()
                if len(fields) != 1:
                    raise ValueError('unsupported_cif_loop_header')
                headers.append(fields[0].casefold())
                i += 1
            if not headers:
                raise ValueError('empty_cif_loop')
            wanted = _SITE_FIELDS if set(headers) & _SITE_FIELDS else _OXIDATION_FIELDS
            relevant = bool(set(headers) & (_SITE_FIELDS | _OXIDATION_FIELDS))
            selected = [(index, name) for index, name in enumerate(headers) if name in wanted]
            if len(set(headers)) != len(headers) and relevant:
                raise ValueError('duplicate_required_cif_loop_headers')
            buffer = []
            while i < len(lines):
                row = lines[i].strip()
                if row and not row.startswith('#') and _boundary(row):
                    break
                i += 1
                if not relevant or not row or row.startswith('#'):
                    continue
                if row.startswith(';'):
                    raise ValueError('unsupported_multiline_atom_site_value')
                buffer.extend(_tokens(row))
                while len(buffer) >= len(headers):
                    values, buffer = buffer[:len(headers)], buffer[len(headers):]
                    picked = {name: values[index] for index, name in selected}
                    if wanted == _SITE_FIELDS:
                        site_rows.append(picked)
                    else:
                        oxidation_rows.append(picked)
            if buffer:
                raise ValueError('incomplete_cif_atom_site_row')
            continue
        if line.startswith('_'):
            tag = line.split(None, 1)[0].casefold()
            if tag not in _ALLOWED_SCALARS:
                continue
            if tag in scalars:
                raise ValueError('duplicate_cif_formula_sum')
            rest = line.split(None, 1)
            value = rest[1] if len(rest) > 1 else ''
            if not value:
                while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith('#')):
                    i += 1
                if i >= len(lines) or _boundary(lines[i].strip()):
                    raise ValueError('missing_cif_formula_sum_value')
                value = lines[i].strip()
                i += 1
            if value.startswith(';'):
                # CifWriter wraps very long full-cell compositions as a
                # semicolon-delimited scalar. This is still one formula,
                # not a reason to substitute reduced stoichiometry.
                pieces = [value[1:]]
                closed = False
                while i < len(lines):
                    piece = lines[i]
                    i += 1
                    if piece.startswith(';'):
                        if piece[1:].strip() and not piece[1:].lstrip().startswith('#'):
                            raise ValueError('extra_tokens_after_cif_formula_sum')
                        closed = True
                        break
                    pieces.append(piece)
                if not closed:
                    raise ValueError('unterminated_cif_formula_sum')
                scalars[tag] = ' '.join(pieces).strip()
                continue
            parts = _tokens(value)
            if len(parts) != 1:
                raise ValueError('ambiguous_cif_formula_sum_value')
            scalars[tag] = parts[0]
    if blocks != 1:
        raise ValueError('missing_cif_data_block')
    return scalars, site_rows, oxidation_rows


def _species_type(value, is_label=False):
    text = str(value)
    matched = _TYPE_SYMBOL.fullmatch(text)
    if matched:
        symbol, mag1, sign1, sign2, mag2 = matched.groups()
        if sign1 or sign2:
            magnitude = float(mag1 or mag2 or 1.0)
            charge = magnitude * (-1 if (sign1 or sign2) == '-' else 1)
            return symbol, charge
        return symbol, None
    if is_label:
        matched = _LABEL_ELEMENT.match(text)
        if matched:
            return matched.group(1), None
    raise ValueError('unreadable_atom_type_symbol')


@lru_cache(maxsize=2048)
def _explicit_ionic_radius(symbol, oxidation):
    if abs(oxidation - round(oxidation)) > 1e-8:
        return None
    from pymatgen.core import Element
    value = Element(symbol).ionic_radii.get(int(round(oxidation)))
    if value is None or not math.isfinite(float(value)) or float(value) <= 0:
        return None
    return float(value)


def cell_metadata(formula, cif, description):
    """Verified occupied atoms and size bases; no geometry/target values.

    `n_atoms` is sum(occupancy * symmetry multiplicity), not a reduced-formula
    atom count and not necessarily the number of distinct disordered positions.
    Missing counts/radii are explicit unavailable values, never invented ones.
    """
    _, hm = symmetry_features(description)
    result = {'schema': SCHEMA, 'valid': False, 'n_atoms': None,
        'covalent_basis': None, 'ionic_basis': None, 'ionic_available': False,
        'covalent_available': False,
        'space_group': hm, 'reason': '', 'n_atoms_definition': 'full-cell occupancy-weighted atoms',
        'positional_site_count': None, 'atom_site_rows': 0}
    try:
        scalars, rows, oxidation_rows = _cif_input_fields(cif)
        raw_sum = scalars.get('_chemical_formula_sum')
        if not raw_sum:
            raise ValueError('missing_full_cell_formula_sum')
        full_counts = parse_formula(re.sub(r'\s+', '', raw_sum))
        declared = parse_formula(formula)
        if set(full_counts) - set(_ELEMENT_INDEX):
            raise ValueError('full_cell_element_outside_feature_schema')
        full_n = float(sum(full_counts.values()))
        declared_n = float(sum(declared.values()))
        if full_n <= 0 or declared_n <= 0 or not math.isfinite(full_n) or not math.isfinite(declared_n):
            raise ValueError('invalid_full_cell_formula_sum')
        for symbol in set(full_counts) | set(declared):
            if abs(full_counts.get(symbol, 0.) / full_n - declared.get(symbol, 0.) / declared_n) > 1e-4:
                raise ValueError('formula_full_cell_composition_mismatch')
        if not rows:
            raise ValueError('missing_atom_site_count_crosscheck')
        oxidation_map, oxidation_conflicts = {}, set()
        for row in oxidation_rows:
            if not {'_atom_type_symbol', '_atom_type_oxidation_number'}.issubset(row):
                continue
            atom_type = row['_atom_type_symbol']
            try:
                oxidation = _number(row['_atom_type_oxidation_number'])
            except ValueError:
                oxidation_conflicts.add(atom_type)
                continue
            if atom_type in oxidation_map and abs(oxidation_map[atom_type] - oxidation) > 1e-8:
                oxidation_conflicts.add(atom_type)
            oxidation_map[atom_type] = oxidation
        counts, ionic_terms, ionic_ok = {}, [], True
        for row in rows:
            if not {'_atom_site_symmetry_multiplicity', '_atom_site_occupancy'}.issubset(row):
                raise ValueError('missing_occupancy_or_multiplicity')
            occupancy = _number(row['_atom_site_occupancy'])
            multiple = _number(row['_atom_site_symmetry_multiplicity'])
            if occupancy < 0 or occupancy > 1 + 1e-6 or multiple <= 0 or abs(multiple - round(multiple)) > 1e-6:
                raise ValueError('invalid_occupancy_or_multiplicity')
            amount = occupancy * multiple
            atom_type = row.get('_atom_site_type_symbol')
            if atom_type is not None:
                symbol, oxidation = _species_type(atom_type)
            elif row.get('_atom_site_label') is not None:
                atom_type = row['_atom_site_label']
                symbol, oxidation = _species_type(atom_type, is_label=True)
            else:
                raise ValueError('missing_atom_site_element')
            counts[symbol] = counts.get(symbol, 0.) + amount
            if amount <= 0:
                continue
            table_oxidation = oxidation_map.get(atom_type)
            if atom_type in oxidation_conflicts or (oxidation is not None and table_oxidation is not None
                    and abs(oxidation - table_oxidation) > 1e-8):
                ionic_ok = False
            if oxidation is None:
                oxidation = table_oxidation
            if oxidation is None:
                ionic_ok = False
            elif ionic_ok:
                radius = _explicit_ionic_radius(symbol, oxidation)
                if radius is None:
                    ionic_ok = False
                else:
                    ionic_terms.append(amount * radius ** 3)
        loop_n = float(sum(counts.values()))
        tolerance = max(1e-4, full_n * 1e-4)
        if abs(loop_n - full_n) > tolerance:
            raise ValueError('full_cell_atom_count_disagrees_with_site_loop')
        for symbol in set(counts) | set(full_counts):
            if abs(counts.get(symbol, 0.) - full_counts.get(symbol, 0.)) > tolerance:
                raise ValueError('full_cell_element_count_disagrees_with_site_loop')
        result.update(valid=True, n_atoms=full_n, atom_site_rows=len(rows), reason='ok')
        radii = radius_snapshot()['covalent_radii']
        missing = sorted(set(full_counts) - set(radii))
        if missing:
            result['covalent_reason'] = 'covalent_radius_unavailable:' + ','.join(missing)
        else:
            basis = float(sum(amount * radii[symbol] ** 3 for symbol, amount in full_counts.items()))
            if math.isfinite(basis) and basis > 0:
                result.update(covalent_basis=basis, covalent_available=True)
            else:
                result['covalent_reason'] = 'invalid_covalent_basis'
        if ionic_ok and ionic_terms:
            ionic_basis = float(sum(ionic_terms))
            if math.isfinite(ionic_basis) and ionic_basis > 0:
                result.update(ionic_basis=ionic_basis, ionic_available=True)
        if not result['ionic_available']:
            result['ionic_reason'] = 'explicit_oxidation_or_corresponding_ionic_radius_unavailable'
        return result
    except (ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError) as error:
        result['reason'] = str(error)
        return result
