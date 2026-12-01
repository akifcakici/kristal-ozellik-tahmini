"""Small strict chemical formula parser, including nested groups and fractions."""
import re


def parse_formula(formula):
    text = str(formula).strip().replace("[", "(").replace("]", ")")
    tokens = re.findall(r"[A-Z][a-z]?|\d*\.\d+|\d+|[()]", text)
    if "".join(tokens) != text or not tokens:
        raise ValueError(f"Unsupported formula: {formula!r}")
    stack = [{}]
    i = 0
    def number():
        nonlocal i
        if i < len(tokens) and re.fullmatch(r"\d*\.?\d+", tokens[i]):
            result = float(tokens[i]); i += 1
            if result <= 0: raise ValueError("Stoichiometry must be positive")
            return result
        return 1.0
    while i < len(tokens):
        token = tokens[i]; i += 1
        if token == "(":
            stack.append({})
        elif token == ")":
            if len(stack) == 1: raise ValueError("Unmatched closing group")
            group = stack.pop(); factor = number()
            for element, count in group.items():
                stack[-1][element] = stack[-1].get(element, 0) + count * factor
        elif re.fullmatch(r"[A-Z][a-z]?", token):
            stack[-1][token] = stack[-1].get(token, 0) + number()
        else:
            raise ValueError(f"Unexpected formula token: {token}")
    if len(stack) != 1: raise ValueError("Unclosed group")
    return stack[0]


def fractional_composition(formula):
    counts = parse_formula(formula)
    total = sum(counts.values())
    return {e: n / total for e, n in counts.items()}


def weighted_jaccard(left, right):
    keys = set(left) | set(right)
    denominator = sum(max(left.get(k, 0), right.get(k, 0)) for k in keys)
    return sum(min(left.get(k, 0), right.get(k, 0)) for k in keys) / denominator if denominator else 0.0
