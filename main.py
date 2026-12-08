"""Exact 0/1 knapsack solver.

Reads a batch of cases from the only file in /input (``<id>.in``) and writes
one answer per case to ``/output/<id>.out``.  Falls back to stdin/stdout when
/input holds no test file (local use).

Every case is guaranteed to meet at least one of four bounds, and the solver
picks per case whichever exact method is cheapest under the bound it meets:

  * everything fits            -> sum of values
  * n * W small                -> DP over capacities
  * n * total value small      -> DP over values (min weight per value)
  * n <= 30                    -> meet in the middle with Pareto pruning

A density-ordered branch and bound covers anything the bounds miss.
Standard library only, deterministic.
"""

import os
import sys
from bisect import bisect_right
from itertools import repeat
from operator import add


def solve_capacity(items, cap):
    """DP over capacities: dp[c] = best value with weight exactly c.

    Exact-weight semantics (unreachable weights hold a very negative
    sentinel) lets the update stop at the weight reachable so far;
    items sorted by ascending weight keep that frontier low longest.
    """
    neg = -10 ** 30
    dp = [neg] * (cap + 1)
    dp[0] = 0
    reach = 0
    for w, v in items:
        if w > cap:
            continue
        reach += w
        hi = cap if reach > cap else reach
        span = hi - w + 1
        dp[w:hi + 1] = list(map(max, dp[w:hi + 1],
                                 map(add, dp[:span], repeat(v))))
    return max(dp)


def _bundles(items):
    """Group identical items and split counts binary-wise (1, 2, 4, ...).

    A bundle of k identical items is one 0/1 item of weight k*w and
    value k*v; binary splitting represents every count 0..m, so the
    optimum is unchanged while duplicate-heavy cases shrink a lot.
    """
    counts = {}
    for w, v in items:
        key = (w, v)
        counts[key] = counts.get(key, 0) + 1
    out = []
    for (w, v), m in counts.items():
        k = 1
        while m:
            take = k if k < m else m
            out.append((w * take, v * take))
            m -= take
            k <<= 1
    out.sort()
    return out


def solve_value(items, cap, total_value):
    """DP over values: dp[v] = least weight achieving value v."""
    inf = 10 ** 30
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    reach = 0  # max value reachable so far
    for w, v in items:
        reach += v
        hi = total_value if reach > total_value else reach
        span = hi - v + 1
        if span <= 0:
            continue
        dp[v:hi + 1] = list(map(min, dp[v:hi + 1],
                                 map(add, dp[:span], repeat(w))))
    ans = 0
    for val in range(total_value, -1, -1):
        if dp[val] <= cap:
            ans = val
            break
    return ans


def _subsets(items):
    """All subset (weight, value) pairs, Pareto-pruned to increasing value."""
    pairs = [(0, 0)]
    for w, v in items:
        pairs += [(pw + w, pv + v) for pw, pv in pairs]
    pairs.sort()
    pruned = []
    best_v = -1
    for w, v in pairs:
        if v > best_v:
            pruned.append((w, v))
            best_v = v
    return pruned


def solve_mitm(items, cap):
    """Meet in the middle: enumerate both halves, join by binary search."""
    half = len(items) // 2
    left = _subsets(items[:half])
    right = _subsets(items[half:])
    r_weights = [w for w, _ in right]
    best = 0
    for w, v in left:
        if w > cap:
            break
        j = bisect_right(r_weights, cap - w) - 1
        total = v + right[j][1]
        if total > best:
            best = total
    return best


def solve_branch_bound(items, cap):
    """Density-ordered DFS with a fractional-knapsack upper bound."""
    items = sorted(items, key=lambda it: it[1] / it[0], reverse=True)
    n = len(items)
    weights = [w for w, _ in items]
    values = [v for _, v in items]
    # Greedy lower bound.
    room = cap
    best = 0
    for w, v in items:
        if w <= room:
            room -= w
            best += v
    sys.setrecursionlimit(100000)

    def dfs(i, room, gained):
        nonlocal best
        if gained > best:
            best = gained
        if i == n or room == 0:
            return
        # Fractional upper bound on what items i.. can still add, kept
        # exact: bound = whole + values[j] * r / weights[j].
        whole = gained
        r = room
        bound_num = None
        bound_den = 1
        for j in range(i, n):
            w = weights[j]
            if w <= r:
                r -= w
                whole += values[j]
            else:
                bound_num = whole * w + values[j] * r
                bound_den = w
                break
        if bound_num is None:
            bound_num = whole
        if bound_num <= best * bound_den:
            return
        w = weights[i]
        if w <= room:
            dfs(i + 1, room - w, gained + values[i])
        dfs(i + 1, room, gained)

    dfs(0, cap, 0)
    return best


def solve_case(items, cap):
    # Only usable items (weight <= cap) with positive value can matter.
    usable = [(w, v) for w, v in items if w <= cap and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= cap:
        return total_v
    # Bundle identical items first: every method below is exact over
    # bundles (binary splitting represents every count), and duplicate-
    # heavy cases shrink to a handful of bundles.
    bundles = _bundles(usable)
    n = len(bundles)
    eff_cap = cap if cap < total_w else total_w
    cap_ops = n * eff_cap
    val_ops = n * total_v
    if n <= 34:
        mitm_ops = (1 << (n // 2 + 1)) * 4
    else:
        mitm_ops = None
    # Pick the cheapest exact method; constants reflect per-step costs.
    choices = [(cap_ops, 0), (val_ops * 2, 1)]
    if mitm_ops is not None:
        choices.append((mitm_ops, 2))
    choices.sort()
    cost, method = choices[0]
    if cost > 6_000_000:
        return solve_branch_bound(bundles, cap)
    if method == 0:
        return solve_capacity(bundles, eff_cap)
    if method == 1:
        return solve_value(bundles, cap, total_v)
    return solve_mitm(bundles, cap)


def main():
    in_path = None
    if os.path.isdir("/input"):
        for name in sorted(os.listdir("/input")):
            if name.endswith(".in"):
                in_path = os.path.join("/input", name)
                break
    if in_path is not None:
        with open(in_path, "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    t = nums[0]
    pos = 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        out_lines.append(str(solve_case(items, cap)))
    text = "\n".join(out_lines) + "\n"
    if in_path is not None:
        os.makedirs("/output", exist_ok=True)
        out_name = os.path.basename(in_path)[:-3] + ".out"
        with open(os.path.join("/output", out_name), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
