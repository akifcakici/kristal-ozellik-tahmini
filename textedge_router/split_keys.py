import math
import re
from fractions import Fraction
from functools import reduce
from .composition import parse_formula


def reduced_counts(formula):
    counts = {e: Fraction(str(v)).limit_denominator(10000) for e, v in parse_formula(formula).items()}
    multiple = math.lcm(*(n.denominator for n in counts.values()))
    integers = {e: int(n * multiple) for e, n in counts.items()}
    divisor = reduce(math.gcd, integers.values())
    return {e: n // divisor for e, n in integers.items()}


def composition_key(formula):
    return "|".join(f"{e}:{n}" for e, n in sorted(reduced_counts(formula).items()))


def space_group_key(description):
    match = re.search(r"\b([PIFRABC][a-zA-Z0-9_/-]*)\s+space\s+group", str(description))
    return match.group(1).lower().replace("_", "") if match else "unknown"


def prototype_core_key(formula, description):
    return str(sorted(reduced_counts(formula).values())) + "|" + space_group_key(description)


def prototype_key(formula, description):
    family = re.search(r"\b(perovskite|spinel|rocksalt|wurtzite|zincblende)\b", str(description), re.I)
    return prototype_core_key(formula, description) + "|" + (family.group(1).lower() if family else "unknown")
