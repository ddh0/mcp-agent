# math_tools.py
#
# Math, number theory, and small linear-algebra tools.

import math
from typing import Optional

import numpy as np

from .core import serve
from .utils import isnum

_N_PREFETCH = 256
_DTYPE_NP = np.float32


class PowersOfTwo:
    """On-demand cached sequence of powers of two."""

    def _compute_to(self, n: int) -> None:
        while self._computed_through < n:
            self._values.append(self._values[-1] * 2)
            self._computed_through += 1

    def __getitem__(self, n: int) -> int:
        if not isinstance(n, int):
            raise TypeError("index must be a non-negative integer")
        if n < 0:
            raise IndexError("negative indices not supported")
        self._compute_to(n)
        return self._values[n]

    def __iter__(self):
        index = 0
        while True:
            yield self[index]
            index += 1

    def get(self, n: int) -> int:
        """Explicit getter; same as indexing."""
        return self[n]

    def __init__(self):
        self._values: list[int] = [1]
        self._computed_through: int = 0
        self._compute_to(_N_PREFETCH)


class Primes:
    """On-demand cached sequence of prime numbers."""

    def _compute_to(self, n: int) -> None:
        while self._computed_through < n:
            candidate = self._candidate
            if all(candidate % p != 0 for p in self._primes):
                self._primes.append(candidate)
                self._computed_through += 1
            self._candidate += 1

    def __getitem__(self, n: int) -> int:
        if not isinstance(n, int):
            raise TypeError("index must be a non-negative integer")
        if n < 0:
            raise IndexError("negative indices not supported")
        self._compute_to(n)
        return self._primes[n]

    def __iter__(self):
        index = 0
        while True:
            yield self[index]
            index += 1

    def get(self, n: int) -> int:
        """Explicit getter; same as indexing."""
        return self[n]

    def __init__(self):
        self._primes: list[int] = []
        self._computed_through: int = -1
        self._candidate: int = 2
        self._compute_to(_N_PREFETCH)


POWERS = PowersOfTwo()
PRIMES = Primes()


@serve.tool
def is_prime(n: int) -> bool:
    """Return whether `n` is a prime number."""
    if not isinstance(n, int):
        raise TypeError("n must be an integer")
    if n < 2:
        return False
    if n < 4:  # 2, 3
        return True
    if n % 2 == 0:
        return False
    limit = math.isqrt(n)
    idx = 0
    while True:
        p = PRIMES[idx]
        if p > limit:
            return True
        if n % p == 0:
            return False
        idx += 1


_builtin_eval = eval  # save this, because we shadow eval for a tool name


@serve.tool
def eval(expr: str) -> object:
    """Evaluate a single mathematical expression given as a Python string.

    May return a list or tuple to perform multiple calculations at once.
    Assignments are not supported: only simple expressions (no semicolons or
    newlines).

    Runs in a restricted namespace exposing common math constants and
    functions. Attribute access, lambdas, comprehensions over unknown names,
    and calls to anything outside the whitelist are rejected.
    """
    import ast as _ast
    import math as _math

    _namespace = {
        # constants
        "pi": _math.pi,
        "e": _math.e,
        "tau": _math.tau,
        "inf": float("inf"),
        "nan": float("nan"),
        "NaN": float("nan"),
        "True": True,
        "False": False,
        # math module functions
        "sqrt": _math.sqrt,
        "isqrt": _math.isqrt,
        "log": _math.log,
        "log2": _math.log2,
        "log10": _math.log10,
        "exp": _math.exp,
        "sin": _math.sin,
        "cos": _math.cos,
        "tan": _math.tan,
        "asin": _math.asin,
        "acos": _math.acos,
        "atan": _math.atan,
        "atan2": _math.atan2,
        "sinh": _math.sinh,
        "cosh": _math.cosh,
        "tanh": _math.tanh,
        "asinh": _math.asinh,
        "acosh": _math.acosh,
        "atanh": _math.atanh,
        "degrees": _math.degrees,
        "radians": _math.radians,
        "floor": _math.floor,
        "ceil": _math.ceil,
        "trunc": _math.trunc,
        "factorial": _math.factorial,
        "comb": _math.comb,
        "perm": _math.perm,
        "gcd": _math.gcd,
        "lcm": _math.lcm,
        "fabs": _math.fabs,
        "fmod": _math.fmod,
        "modf": _math.modf,
        "frexp": _math.frexp,
        "ldexp": _math.ldexp,
        "pow": _math.pow,
        "prod": _math.prod,
        "dist": _math.dist,
        "hypot": _math.hypot,
        "erf": _math.erf,
        "erfc": _math.erfc,
        "gamma": _math.gamma,
        "lgamma": _math.lgamma,
        # limited builtins
        "abs": abs,
        "min": min,
        "max": max,
        "round": round,
        "sum": sum,
        "int": int,
        "float": float,
        "complex": complex,
        "bool": bool,
        "len": len,
        "range": range,
        "list": list,
        "tuple": tuple,
        "dict": dict,
        "set": set,
        "sorted": sorted,
        "reversed": reversed,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "any": any,
        "all": all,
        "ord": ord,
    }

    def _reject_unsafe(node: _ast.AST) -> None:
        bound = {
            n.id for n in _ast.walk(node)
            if isinstance(n, _ast.Name) and isinstance(n.ctx, _ast.Store)
        }
        for child in _ast.walk(node):
            if isinstance(child, _ast.Attribute):
                raise ValueError("attribute access is not allowed")
            if isinstance(child, (_ast.Lambda, _ast.Await, _ast.Yield,
                                  _ast.YieldFrom, _ast.NamedExpr, _ast.JoinedStr)):
                raise ValueError(f"{type(child).__name__} is not allowed")
            if isinstance(child, _ast.Call):
                fn = child.func
                if not isinstance(fn, _ast.Name) or (fn.id not in _namespace and fn.id not in bound):
                    raise ValueError("calls are limited to the provided functions")
            if (isinstance(child, _ast.Name) and isinstance(child.ctx, _ast.Load)
                    and child.id not in _namespace and child.id not in bound):
                raise ValueError(f"name {child.id!r} is not allowed")

    try:
        tree = _ast.parse(expr, mode="eval")
        _reject_unsafe(tree)
        code = compile(tree, "<eval>", "eval")
        return _builtin_eval(code, {"__builtins__": {}}, _namespace)
    except Exception as e:
        raise type(e)(f"eval: error evaluating {repr(expr)}: {e}") from e


@serve.tool
def matmul(A: list[list], B: list[list]) -> list[list]:
    """Return the matrix product of two 2D matrices A and B.

    Params:
    - `A: list[list]`: First matrix as a list of rows.
    - `B: list[list]`: Second matrix as a list of rows.

    Returns:
        The product A @ B as a list of rows."""
    A_arr = np.array(A, dtype=float)
    B_arr = np.array(B, dtype=float)

    if A_arr.ndim != 2 or B_arr.ndim != 2:
        raise ValueError("both inputs must be 2D matrices")
    if A_arr.shape[1] != B_arr.shape[0]:
        raise ValueError(f"incompatible shapes: {A_arr.shape} and {B_arr.shape}")

    return (A_arr @ B_arr).tolist()


@serve.tool
def softmax(z: list[float | int], T: float = 1.0, axis: int = -1) -> list:
    """Numerically stable softmax over a specified axis of an array.

    Optional temperature scaling by parameter `T` (default == 1). A negative
    temperature negates the input before scaling."""
    z_arr = np.array(z, dtype=_DTYPE_NP)
    if z_arr.size == 0:
        return z_arr.tolist()
    if T == 0.0:
        result = np.zeros_like(z_arr)
        indices = np.argmax(z_arr, axis=axis)
        np.put_along_axis(result, np.expand_dims(indices, axis), 1.0, axis=axis)
        return result.tolist()
    if T < 0:
        z_arr = -z_arr
        T = -T
    max_val = np.max(z_arr, axis=axis, keepdims=True)
    exp_vals = np.exp((z_arr - max_val) / T)
    return (exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)).tolist()


@serve.tool
def softmax_n(z: list[float | int], n: int, T: float = 1.0, axis: int = -1) -> list:
    """Apply softmax `n` times and return the final result.

    Optional temperature scaling by parameter `T` (default == 1)."""
    for _ in range(n):
        z = softmax(z=z, T=T, axis=axis)
    return z


@serve.tool
def GEOMEAN(a: float | int, b: float | int) -> float:
    """Return the geometric mean of two numbers."""
    if not (isnum(a) and isnum(b)):
        raise TypeError
    if a == 0 or b == 0:
        return 0.0
    return math.exp((math.log(a) + math.log(b)) * 0.5)


@serve.tool
def geomean(arr: list[float | int]) -> float:
    """Return the geometric mean of an array."""
    if not isinstance(arr, np.ndarray):
        arr = np.array(arr, dtype=_DTYPE_NP)
    else:
        arr = arr.astype(_DTYPE_NP)
    if arr.size == 0:
        raise ValueError("array size is 0")
    if np.any(arr < 0):
        return float(_DTYPE_NP(np.nan))
    if np.any(arr == 0):
        return 0.0
    return float(np.exp(np.mean(np.log(arr))))


@serve.tool
def factors(n: int) -> list[int]:
    """Return the list of all factors of the absolute value of an integer `n`.

    Raises ValueError for `n == 0`."""
    if not isinstance(n, int):
        raise TypeError
    if n == 0:
        raise ValueError("factors is undefined for 0")
    _n = abs(n)
    found: set[int] = set()
    for i in range(1, math.isqrt(_n) + 1):
        if _n % i == 0:
            found.add(i)
            found.add(_n // i)
    return sorted(found)


@serve.tool
def GCD(a: int, b: int) -> int:
    """Return the greatest common divisor of two integers."""
    a = abs(a)
    b = abs(b)
    while b != 0:
        a, b = b, a % b
    return a


@serve.tool
def LCM(a: int, b: int) -> int:
    """Return the least common multiple of two integers."""
    if a == 0 or b == 0:
        return 0
    return abs(a) // GCD(a, b) * abs(b)


@serve.tool
def gcd(nums: list[int]) -> int:
    """Return the greatest common divisor of a list of integers."""
    if not nums:
        raise ValueError("nums is empty")
    if len(nums) == 1:
        return abs(nums[0])
    res = abs(nums[0])
    for i in range(1, len(nums)):
        res = GCD(res, abs(nums[i]))
    return res


@serve.tool
def lcm(nums: list[int]) -> int:
    """Return the least common multiple of a list of integers."""
    if not nums:
        raise ValueError("nums is empty")
    res = abs(nums[0])
    for i in range(1, len(nums)):
        res = LCM(res, abs(nums[i]))
    return res


@serve.tool
def cofactors(nums: list[int]) -> list[int]:
    """Return the list of factors common to all integers in the given list."""
    if not nums:
        return []
    return factors(gcd(nums))


@serve.tool
def binary_decomposition(n: int) -> list[int]:
    """Return a list of integers representing the binary decomposition
    (factorization) of an integer.

    Examples:

        `binary_decomposition(0)`     -> `[]`        because                 == 0
        `binary_decomposition(1)`     -> `[0]`       because 2^0             == 1
        `binary_decomposition(4)`     -> `[2]`       because 2^2             == 4
        `binary_decomposition(9)`     -> `[3, 0]`    because 2^3 + 2^0       == 9
        `binary_decomposition(100)`   -> `[6, 5, 2]` because 2^6 + 2^5 + 2^2 == 100
        `binary_decomposition(81920)` -> `[16, 14]`  because 2^16 + 2^14     == 81920"""
    if not isinstance(n, int):
        raise TypeError("only supports integer input")
    if n < 0:
        raise ValueError("does not support negative input")
    decomp = []
    if n == 0:
        return decomp
    p = 0
    while n > 0:
        if n % 2:
            decomp.append(p)
        n //= 2
        p += 1
    return decomp[::-1]


@serve.tool
def binary_composition(nums: list[int]) -> int:
    """Reconstruct an integer from its binary decomposition (inverse of
    `binary_decomposition`).

    Examples:

        `binary_composition([])`        -> `0`   because 0
        `binary_composition([0])`       -> `1`   because 2^0
        `binary_composition([2])`       -> `4`   because 2^2
        `binary_composition([3, 0])`    -> `9`   because 2^3 + 2^0
        `binary_composition([6, 5, 2])` -> `100` because 2^6 + 2^5 + 2^2"""
    res = 0
    for n in nums:
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError("exponents must be non-negative integers")
        res += 1 << n
    return res