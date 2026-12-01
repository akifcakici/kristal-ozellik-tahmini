import math


def typed_equal(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(typed_equal(v,right[k]) for k,v in left.items())
    if isinstance(left, (list,tuple)) and isinstance(right,(list,tuple)):
        return len(left)==len(right) and all(typed_equal(a,b) for a,b in zip(left,right))
    if isinstance(left,bool) or isinstance(right,bool): return type(left) is type(right) and left==right
    if isinstance(left,(int,float)) and isinstance(right,(int,float)):
        return math.isclose(left,right,rel_tol=1e-8,abs_tol=1e-8)
    return type(left) is type(right) and left == right
