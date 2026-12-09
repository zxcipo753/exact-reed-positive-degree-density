#!/usr/bin/env python3
"""Exact finite checks accompanying Exact Reed colorings at every positive degree density
for small cliques. Run with Python 3.8 or later. SPDX-License-Identifier: MIT
"""

import argparse
import json
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import ceil, comb, floor
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile


# Graph representations and exact finite colorings


def adjacency(order, edges):
    neighbors = [set() for _ in range(order)]
    for left, right in edges:
        neighbors[left].add(right)
        neighbors[right].add(left)
    return neighbors


def adjacency_masks(order, edges):
    adj = [0] * order
    for x, y in edges:
        assert x != y
        adj[x] |= 1 << y
        adj[y] |= 1 << x
    return adj


def graph_from_predicate(order, adjacent):
    return adjacency(order, (pair for pair in combinations(range(order), 2) if adjacent(*pair)))


def cyclic_distance(left, right, order):
    return min((left - right) % order, (right - left) % order)


def missing_pairs(neighbors, vertex):
    return sum(right not in neighbors[left] for left, right in combinations(neighbors[vertex], 2))


def clique_blowup(base, t):
    return graph_from_predicate(
        len(base) * t, lambda i, j: i // t == j // t or j // t in base[i // t]
    )


def cycle_blowup(order, radius, width):
    size = order * width
    pairs = (
        (u, v)
        for u, v in combinations(range(size), 2)
        if cyclic_distance(u // width, v // width, order) <= radius
    )
    return adjacency(size, pairs)


def capped_optima(neighbors, caps):
    """Find the clique number and, by subset DP, the best palette for each cap."""
    order = len(neighbors)
    full = (1 << order) - 1
    masks = [sum(1 << v for v in row) for row in neighbors]
    clique = [True] + [False] * full
    stable = [True] + [False] * full
    classes = [[] for _ in neighbors]
    max_cap = max(caps)
    omega = 0
    for mask in range(1, full + 1):
        bit = mask & -mask
        i = bit.bit_length() - 1
        rest = mask ^ bit
        size = bin(mask).count("1")
        clique[mask] = clique[rest] and not (rest & ~masks[i])
        stable[mask] = stable[rest] and not (rest & masks[i])
        if clique[mask]:
            omega = max(omega, size)
        if stable[mask] and size <= max_cap:
            classes[i].append((mask, size))

    @lru_cache(None)
    def palette(mask, cap):
        if not mask:
            return 0
        i = (mask & -mask).bit_length() - 1
        return 1 + min(
            palette(mask ^ group, cap)
            for group, size in classes[i]
            if size <= cap and mask & group == group
        )

    return omega, [palette(full, cap) for cap in caps]


def partition_optima(adj):
    """Return maximum packing weight, its minimum cost, and true minimum cost."""
    n = len(adj)
    assert n <= 11
    cliques = [True] + [False] * ((1 << n) - 1)
    for mask in range(1, 1 << n):
        pivot = mask & -mask
        rest = mask ^ pivot
        cliques[mask] = cliques[rest] and not (rest & ~adj[pivot.bit_length() - 1])

    @lru_cache(None)
    def visit(mask):
        if not mask:
            return 0, 0, 0
        pivot = mask & -mask
        best = (-1, 0)
        least_cost = n + 1
        subset = mask
        while subset:
            if subset & pivot and cliques[subset]:
                weight, tied_cost, cost = visit(mask ^ subset)
                gain = max(0, bin(subset).count("1") - 2)
                best = max(best, (weight + gain, -tied_cost - 1))
                least_cost = min(least_cost, cost + 1)
            subset = (subset - 1) & mask
        return best[0], -best[1], least_cost

    return visit((1 << n) - 1)


def check_packing(neighbors):
    omega, (optimum,) = capped_optima(neighbors, (3,))
    p = 1 + max(map(len, neighbors))
    order = len(neighbors)
    assert 4 * optimum <= max(2 * (p + omega), 2 * order + omega)
    if 20 * order <= 21 * p:
        assert optimum <= (p + omega + 1) // 2


def check_small_graphs():
    pairs = list(combinations(range(5), 2))
    for mask in range(1 << len(pairs)):
        edges = [pair for i, pair in enumerate(pairs) if mask & (1 << i)]
        check_packing(adjacency(5, edges))
    rng = Random(2419)
    for order in (6, 7, 8):
        pairs = list(combinations(range(order), 2))
        for trial in range(40):
            probability = (1 + trial % 9) / 10
            edges = [pair for pair in pairs if rng.random() < probability]
            check_packing(adjacency(order, edges))
    return (1 << 10) + 3 * 40


def exact_capped_palettes():
    cases = [
        (graph_from_predicate(16, lambda i, j: bin(i ^ j).count("1") not in (3, 4)), 1, True),
        (graph_from_predicate(8, lambda i, j: cyclic_distance(i, j, 8) <= 2), 2, True),
        (
            graph_from_predicate(
                7,
                lambda i, j: (j < 5 and cyclic_distance(i, j, 5) == 1)
                or (i, j) in ((0, 5), (5, 6)),
            ),
            2,
            False,
        ),
    ]
    results = []
    for base, width, capacity_two in cases:
        g = clique_blowup(base, width)
        n = len(g)
        omega, palettes = capped_optima(g, (3, 4, 5, 6))
        p = 1 + max(map(len, g))
        K = (p + omega + 1) // 2
        assert all(count <= K for count in palettes)
        if capacity_two:
            assert palettes == [n // 2] * 4
        results.append((n, p, omega, tuple(palettes)))
    return [
        {
            "order": n,
            "closed_degree": p,
            "clique_number": w,
            "minimum_palettes_for_caps_3_to_6": list(palettes),
        }
        for n, p, w, palettes in results
    ]


# Covering programs and tight patterns


def det(a, b, c):
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def polytope_vertices(inequalities):
    """Solve triples of active constraints by integer Cramer's rule."""
    vertices = set()
    for active in combinations(inequalities, 3):
        rows, rhs = zip(*active)
        denominator = det(*rows)
        if not denominator:
            continue
        columns = list(zip(*rows))
        numerators = []
        for i in range(3):
            replaced = columns[:]
            replaced[i] = rhs
            numerators.append(det(*replaced))
        if denominator < 0:
            denominator = -denominator
            numerators = [-v for v in numerators]
        if all(
            sum(c * v for c, v in zip(row, numerators)) <= bound * denominator
            for row, bound in inequalities
        ):
            vertices.add(tuple(Fraction(v, denominator) for v in numerators))
    return vertices


def admissible(counts, q, cap):
    """q is twice the missing-density charge: strong=0, weak=1, absent=2."""
    if not 0 < sum(counts) <= cap or any(v not in (0, 1, 2) for v in counts):
        return False
    for i, j in combinations(range(len(counts)), 2):
        if counts[i] and counts[j] and (q[i][j] == 2 or (counts[i] == counts[j] == 2 and q[i][j])):
            return False
    return True


def pattern_rows(q, cap):
    return [p for p in product(range(3), repeat=len(q)) if admissible(p, q, cap)]


def three_cell_lp():
    programs = vertices_tested = 0
    for links in product(range(3), repeat=3):
        q = [[2 if i == j else 0 for j in range(3)] for i in range(3)]
        for (i, j), d in zip(combinations(range(3), 2), links):
            q[i][j] = q[j][i] = d
        for cap in (3, 4, 5, 6, 7):
            rows = pattern_rows(q, cap)
            constraints = [(tuple(-int(i == j) for j in range(3)), 0) for i in range(3)]
            # Keep only maximal clique constraints in this downward-closed family.
            constraints += [
                (b, 2)
                for b in rows
                if not any(all(v <= u for v, u in zip(b, a)) and a != b for a in rows)
            ]
            vertices = polytope_vertices(constraints)
            for mass in product((1, 2, 4), repeat=3):
                order = sum(mass)
                budget = max(Fraction(sum(v * w for v, w in zip(qi, mass)), 2 * order) for qi in q)

                def mean(x):
                    return sum(v * w for v, w in zip(x, mass)) / order

                optimum = max(map(mean, vertices))
                assert optimum <= max(Fraction(2, cap), budget)
                if optimum > Fraction(2, cap):
                    for x in vertices:
                        if mean(x) != optimum:
                            continue
                        tight = [b for b in rows if sum(v * u for v, u in zip(b, x)) == 2]
                        assert min(map(sum, tight)) < cap
                        if optimum == budget:
                            assert any(
                                all(q[i][j] == 2 for i, j in combinations(A, 2))
                                and sum(mass[i] for i in A) == budget * order
                                for nsel in (1, 2, 3)
                                for A in combinations(range(3), nsel)
                            )
                        vertices_tested += 1
                programs += 1
    return {"programs": programs, "optimal_vertices_above_threshold": vertices_tested}


def simplex(rows, mass):
    """Exact dictionary simplex for max mass*x with rows*x <= 2, x >= 0."""
    n = len(mass)
    a = [list(map(Fraction, row)) for row in rows]
    rhs = [Fraction(2) for _ in rows]
    profit = list(map(Fraction, mass))
    basic = list(range(n, n + len(rows)))
    nonbasic = list(range(n))
    while any(x > 0 for x in profit):
        enter = min((j for j in range(n) if profit[j] > 0), key=nonbasic.__getitem__)
        leave = min(
            (i for i, row in enumerate(a) if row[enter] > 0),
            key=lambda i: (rhs[i] / a[i][enter], basic[i]),
        )
        pivot = a[leave][enter]
        rhs[leave] /= pivot
        pivot_row = [x / pivot for x in a[leave]]
        pivot_row[enter] = 1 / pivot
        for i, row in enumerate(a):
            if i == leave or not row[enter]:
                continue
            factor = row[enter]
            rhs[i] -= factor * rhs[leave]
            a[i] = [x - factor * y for x, y in zip(row, pivot_row)]
            a[i][enter] = -factor * pivot_row[enter]
        a[leave] = pivot_row
        factor = profit[enter]
        profit = [x - factor * y for x, y in zip(profit, pivot_row)]
        profit[enter] = -factor * pivot_row[enter]
        basic[leave], nonbasic[enter] = nonbasic[enter], basic[leave]
    x = [Fraction(0)] * n
    for var, val in zip(basic, rhs):
        if var < n:
            x[var] = val
    # Validate primal AND dual certificates in the original coordinates.
    costs = [Fraction(0)] * len(rows)
    for j, var in enumerate(nonbasic):
        if var >= n:
            costs[var - n] = -profit[j]
    assert min(x + costs) >= 0
    assert all(sum(v * y for v, y in zip(row, x)) <= 2 for row in rows)
    assert all(sum(c * row[i] for c, row in zip(costs, rows)) >= m for i, m in enumerate(mass))
    assert 2 * sum(costs) == sum(c * m for c, m in zip(x, mass))
    return x


def larger_lps():
    rng = Random(9251)
    total = tight = 0
    for n in (4, 5, 6, 7):
        for trial in range(20):
            cap = 3 + trial % 6
            q = [[2 if i == j else 0 for j in range(n)] for i in range(n)]
            for i, j in combinations(range(n), 2):
                q[i][j] = q[j][i] = (
                    2 * int(i // 2 == j // 2) if trial % 4 == 0 else rng.randrange(3)
                )
            mass = [rng.randrange(1, 7) for _ in range(n)]
            rows = pattern_rows(q, cap)
            row_set = set(rows)
            maximal = [
                b
                for b in rows
                if not any(
                    b[:i] + (v + 1,) + b[i + 1 :] in row_set for i, v in enumerate(b) if v < 2
                )
            ]
            x = simplex(maximal, mass)
            P = max(Fraction(sum(y * m for y, m in zip(row, mass)), 2 * sum(mass)) for row in q)
            mean = sum(v * m for v, m in zip(x, mass)) / sum(mass)
            assert mean <= max(P, Fraction(2, cap))
            if mean > Fraction(2, cap):
                assert any(sum(b) < cap and sum(u * v for u, v in zip(b, x)) == 2 for b in rows)
            if mean == P and P > Fraction(2, cap):
                tight += 1
                assert any(
                    sum(mass[i] for i in A) == P * sum(mass)
                    and all(q[i][j] == 2 for i, j in combinations(A, 2))
                    for size in range(1, n + 1)
                    for A in combinations(range(n), size)
                )
            total += 1
    return {"certified_programs": total, "equalities_above_threshold": tight}


def exchange_types():
    cases = 0
    # Independently build the enlarged pattern and count its weak single-double links.
    for doubles in range(1, 4):
        for singles in range(4):
            if doubles * singles > 7:
                continue
            b = (2,) * doubles + (1,) * singles
            n = len(b)
            for bits in product((0, 1), repeat=doubles * singles):
                q = [[0] * (n + 1) for _ in range(n + 1)]
                for (i, j), v in zip(product(range(doubles), range(doubles, n)), bits):
                    q[i][j] = q[j][i] = v

                # Strong/weak between two singletons does not enter the count.
                def links(c):
                    return sum(
                        q[i][j] == 1 and {c[i], c[j]} == {1, 2}
                        for i, j in combinations(range(n + 1), 2)
                    )

                old = links(b + (0,))
                for row in product(range(3), repeat=n):
                    for i, v in enumerate(row):
                        q[i][n] = q[n][i] = v
                    kept = tuple(min(a, 2 - v) for a, v in zip(b, row))
                    lost = sum(b) - sum(kept)
                    assert 2 * lost <= sum(a * v for a, v in zip(b, row))
                    if 2 not in row:
                        assert admissible(b + (1,), q, sum(b) + 1)
                    if lost:
                        new = kept + (2,)
                        assert admissible(new, q, sum(b) + 1)
                    if lost != 2 or any(v == 1 and a == 1 for v, a in zip(row, b)):
                        continue
                    if 2 not in row:
                        continue
                    if 2 in row[:doubles]:
                        i = row.index(2)
                        assert links(new) == old - sum(q[i][j] for j in range(doubles, n))
                    elif 1 in row[:doubles]:
                        i, j = row.index(1), row.index(2)
                        di = sum(q[i][k] for k in range(doubles, n))
                        dj = sum(q[k][j] for k in range(doubles))
                        assert links(new) == old - di - dj + q[i][j] + 1
                        if di and dj and links(new) >= old:
                            assert di == dj == q[i][j] == 1
                    cases += 1
    return cases


def compatible(a, b, deficit, unit):
    """Deficit 0, 1, 2 means strong, weak, absent, in half units."""
    if deficit == 0:
        return a + b <= unit
    if deficit == 1:
        return a + b + max(a, b) <= 2 * unit
    return True


def check_pivot_inequalities(unit=32):
    half = unit // 2
    singles = pairs = 0
    for maximum in range(half + 1, unit + 1):
        for x, q in product(range(maximum + 1), range(3)):
            if compatible(maximum, x, q, unit):
                error = max(0, 3 * half - 2 * maximum) if q == 1 and x > half else 0
                assert 2 * x <= unit + (2 * maximum - unit) * (q - 1) + 2 * error
                singles += 1
        for b in range(half + 1, maximum + 1):
            if not compatible(maximum, b, 1, unit):
                continue
            for x, q, t in product(range(maximum + 1), range(3), range(3)):
                if not (compatible(maximum, x, q, unit) and compatible(b, x, t, unit)):
                    continue
                if max(q, t) < 2 and 2 * maximum + b + x > 2 * unit:
                    continue
                assert x <= half + (maximum - half) * (q + t - 2)
                pairs += 1
    return singles, pairs


def dual_constraints(deficits):
    inequalities = []
    for i in range(3):
        row = [0] * 3
        row[i] = 1
        inequalities.append((row[:], 1))
        row[i] = -1
        inequalities.append((row, 0))
    for (i, j), d in zip(combinations(range(3), 2), deficits):
        if d == 2:
            continue
        for ai, aj in [(1, 1)] if d == 0 else [(2, 1), (1, 2)]:
            row = [0] * 3
            row[i], row[j] = ai, aj
            inequalities.append((row, 1 if d == 0 else 2))
    if 2 not in deficits:
        for i in range(3):
            row = [1] * 3
            row[i] = 2
            inequalities.append((row, 2))
    return inequalities


def check_continuous_two_pivot_bound():
    """An affine bound can be checked at all vertices of each bounded polytope."""
    half = Fraction(1, 2)
    checked = 0
    for q, t in product(range(3), repeat=2):
        constraints = dual_constraints((1, q, t))
        # The pivots are weakly linked, with M >= b >= 1/2 and M >= x.
        constraints.extend([((-1, 1, 0), 0), ((0, -2, 0), -1), ((-1, 0, 1), 0)])
        vertices = polytope_vertices(constraints)
        assert vertices
        for maximum, b, x in vertices:
            assert x <= half + (maximum - half) * (q + t - 2)
            checked += 1
    return checked


def check_weighted_optima():
    tested = equalities = 0
    for deficits in product(range(3), repeat=3):
        costs = [[2 if i == j else 0 for j in range(3)] for i in range(3)]
        for (i, j), cost in zip(combinations(range(3), 2), deficits):
            costs[i][j] = costs[j][i] = cost
        vertices = polytope_vertices(dual_constraints(deficits))
        for mass in product((1, 2, 4), repeat=3):
            total = sum(mass)
            budget = max(
                Fraction(sum(c * s for c, s in zip(row, mass)), 2 * total) for row in costs
            )
            if 2 * budget <= 1:
                continue
            for weights in vertices:
                mean = sum(x * s for x, s in zip(weights, mass)) / total
                assert mean <= budget
                if mean == budget:
                    high = [i for i, x in enumerate(weights) if 3 * x > 2]
                    assert max(weights) == 1
                    assert sum(mass[i] for i in high) >= total * budget
                    assert all(costs[i][j] == 2 for i, j in combinations(high, 2))
                    equalities += 1
            tested += 1
    return tested, equalities


# Matching, alignment and finite blocks


def layer_tables(n):
    """Independent set maximum and perfect-matching feasibility on every subset."""
    pairs = list(combinations(range(n), 2))
    tables = []
    for mask in range(1 << len(pairs)):
        adj = [0] * n
        for k, (i, j) in enumerate(pairs):
            if mask >> k & 1:
                adj[i] |= 1 << j
                adj[j] |= 1 << i
        pm = [True] + [False] * ((1 << n) - 1)
        alpha = [0] * (1 << n)
        for U in range(1, 1 << n):
            bit = U & -U
            i = bit.bit_length() - 1
            rest = U ^ bit
            alpha[U] = max(alpha[rest], 1 + alpha[rest & ~adj[i]])
            pm[U] = any(pm[rest ^ (1 << j)] for j in range(n) if rest & adj[i] & (1 << j))
        tables.append((alpha[-1], sum(1 << U for U in range(1, 1 << n) if pm[U])))
    return tables


def matching_switches():
    checked = 0
    for n in (2, 3, 4, 5):
        tables = layer_tables(n)
        for i, (a, match_a) in enumerate(tables):
            for b, match_b in tables[i:]:
                if not match_a & match_b:
                    assert a + b >= n + 1
                checked += 1
    return checked


def inject(allowed):
    owner = {}

    def move(row, seen):
        for col in sorted(allowed[row]):
            if col in seen:
                continue
            seen.add(col)
            if col not in owner or move(owner[col], seen):
                owner[col] = row
                return True
        return False

    for i in range(len(allowed)):
        assert move(i, set())
    return {row: col for col, row in owner.items()}


def two_core_gluing():
    """Exercise the occupied last label, a split pair repair, two cuts and five slots."""
    k = 24
    reserved = 0

    def edge(u, v):
        if u > v:
            u, v = v, u
        part, i = u
        other, j = v
        if part == other and part < 2:
            return i // 2 != j // 2 and (i % 2 != j % 2 or cyclic_distance(i // 2, j // 2, k) != 1)
        if other == 2 and part < 2:
            return i % 2 == 1 if j == reserved else i == (3 * j + part) % (2 * k)
        if (part, other) == (0, 1):
            return i == j
        return part == other == 2 and i != j

    def proper(U):
        return all(not edge(u, v) for u, v in combinations(U, 2))

    colors = [[] for _ in range(k)]
    colors[reserved] = [(2, reserved)]
    for part in range(2):
        rows = [[(part, 2 * i), (part, 2 * i + 1)] for i in range(k)]
        assert all(not proper(row + [(2, reserved)]) for row in rows)
        j = 2 * part
        u, v = rows[j]
        w, z = rows[j + 1]
        rows[j], rows[j + 1] = [u, w], [v, z]
        lock = rows.pop(j)
        assert proper(colors[reserved] + lock)
        colors[reserved] += lock
        allowed = [{c for c in range(1, k) if proper(row + colors[c])} for row in rows]
        for i, c in inject(allowed).items():
            colors[c] += rows[i]
    residual = [(2, i) for i in range(1, k - 4)]
    allowed = [{c for c in range(1, k) if proper([x] + colors[c])} for x in residual]
    for i, c in inject(allowed).items():
        colors[c].append(residual[i])
    assert all(proper(U) and len(U) <= 5 for U in colors)
    vertices = {v for U in colors for v in U}
    assert len(vertices) == sum(map(len, colors)) == 4 * k + len(residual) + 1
    return {
        "order": len(vertices),
        "labels": k,
        "repaired_parts": 2,
        "largest_class": max(map(len, colors)),
    }


def shared_palette():
    rng = Random(2402)
    checked = 0
    for k, b, s in product(range(1, 10), range(1, 5), range(1, 4)):
        Q = k + s * b
        for _ in range(10):
            forbidden = [set(rng.sample(range(Q), rng.randrange(s * b + 1))) for _ in range(k)]
            used = set()
            for row in forbidden:
                c = min(set(range(Q)) - row - used)
                used.add(c)
            assert len(used) == k
            checked += 1
    for m, b in product(range(10, 21), range(3, 9)):
        k = (2 * m + b + 2) // 2
        assert m + b - k == (b - 1) // 2
    for m in range(4, 9):
        # By symmetry fix the labels used by the first m-1 neighbors.
        labels = set(range(m + 1))
        first = set(range(m - 1))
        choices = list(permutations(labels, 2))
        assert Fraction(
            sum(first | set(pair) == labels for pair in choices), len(choices)
        ) == Fraction(1, comb(m + 1, 2))
    return checked


def check_constants():
    excluded = Fraction(1, 150) / Fraction(1, 12)
    crossing = Fraction(1, 150) / (Fraction(1, 2) - Fraction(1, 3))
    neighbors_inside = Fraction(1, 2) - Fraction(1, 6) - crossing
    block_size = 1 + Fraction(1, 150) / neighbors_inside
    assert 2 * excluded < Fraction(1, 6)
    assert 9 * crossing < Fraction(1, 2)
    assert block_size == Fraction(45, 44) < Fraction(21, 20)
    # A complement consisting of fourteen disjoint triangles needs triples.
    parts = 14
    degree_plus_one, omega, order = 3 * parts - 2, parts, 3 * parts
    assert 20 * order == 21 * degree_plus_one
    assert 2 * parts > (degree_plus_one + omega + 1) // 2 >= parts


def check_dense_components():
    """Test both edge types of a vertex-transitive, 3,200-vertex example."""
    width, length = 800, 4

    def closed(bag, index):
        same_block = {(bag, j) for j in range(width) if j // 2 != index // 2}
        return same_block | {(bag, index), ((bag - 1) % length, index), ((bag + 1) % length, index)}

    def joined(left, right):
        if left[0] == right[0]:
            return left[1] // 2 != right[1] // 2
        return left[1] == right[1] and cyclic_distance(left[0], right[0], length) == 1

    root = closed(0, 0)
    degree_plus_one = len(root)
    holes = sum(not joined(u, v) for u, v in combinations(root - {(0, 0)}, 2))
    assert holes == 5 * width // 2 - 4
    assert 300 * holes <= degree_plus_one**2
    assert 3 * len(root & closed(0, 2)) >= degree_plus_one
    assert 3 * len(root & closed(1, 0)) < degree_plus_one
    assert 9 * 2 <= (degree_plus_one + width // 2 + 1) // 2


def check_density_and_rounding():
    for k in range(2, 12):
        even = Fraction(3 * k - 5, 3 * k - 2)
        assert 2 * k - 2 - 2 * k * even == Fraction(4, 3 * k - 2)
        assert (2 * k - 1) * (1 - even) - 2 == Fraction(1, 3 * k - 2)
        assert 2 * k * (1 - Fraction(k - 1, k)) == 2
    # All feasible triples/pairs/singletons counts at the tested sizes.
    checked = 0
    for size in range(1, 33):
        for palette in range(1, size + 1):
            for old_triples in range(min(palette, size // 3) + 1):
                if size - 3 * old_triples > 2 * (palette - old_triples):
                    continue
                for omega in range(1, palette + 1):
                    target = max(0, size + omega - 2 * palette)
                    if old_triples < target:
                        continue
                    rest = size - 3 * target
                    unmatched = min(rest, omega)
                    unmatched -= (rest - unmatched) % 2
                    assert target + (rest + unmatched) // 2 <= palette
                    checked += 1
    return checked


def check_sparse_component():
    tested = 0
    for p in range(2, 80):
        for omega in range(1, p + 1):
            k = (p + omega + 1) // 2
            parity = 2 * k - p - omega
            groups = min(omega, 2 * k // (omega + parity + 1))
            smallest, remainder = divmod(2 * k, groups)
            sizes = [smallest + (i < remainder) for i in range(groups)]
            assert sum(sizes) == 2 * k and max(sizes) - min(sizes) <= 1
            assert 2 * k - min(sizes) <= p - 1 and groups <= omega
            tested += 1
    return tested


# Factors, degree bands and template colorings


def sharp_factor_threshold():
    base = graph_from_predicate(5, lambda i, j: cyclic_distance(i, j, 5) == 1)
    v, d = len(base), len(base[0])
    bags = [("old", i) for i in range(v) for _ in range(v - d)]
    bags.extend(("twin", i) for i in range(v) for _ in range(d))
    bags.extend([("apex", None)] * (d * d))

    def adjacent(i, j):
        side, u = bags[i]
        other, w = bags[j]
        if "apex" in (side, other):
            return "twin" in (side, other)
        return "old" in (side, other) and w in base[u]

    core = graph_from_predicate(len(bags), adjacent)
    assert len(core) == 29 and all(len(nbr) == 10 for nbr in core)
    assert all(not (core[i] & core[j]) for i, nbr in enumerate(core) for j in nbr)
    masks = [sum(1 << j for j in nbr) for nbr in core]

    @lru_cache(None)
    def independence(U):
        if not U:
            return 0
        bit = U & -U
        i = bit.bit_length() - 1
        rest = U ^ bit
        return max(independence(rest), 1 + independence(rest & ~masks[i]))

    alpha = independence((1 << len(core)) - 1)
    assert alpha == 10
    k = (len(core) - 1) // 2
    for r in range(3, 8):
        order = r * k
        host = graph_from_predicate(order, lambda i, j: j >= len(core) or j in core[i])
        assert sum(len(nbr) == order - 1 for nbr in host) == order - 2 * k - 1
        assert min(map(len, host)) == order - 2 * k + alpha - 1
        assert 2 * k < len(core)
    for _ in range(9):
        nv, nd = v * v + d * d, v * d
        assert nv % 2 == 1 and nd % 2 == 0
        assert Fraction(nv, nd) ** 2 > Fraction(v, d) ** 2 + 2
        v, d = nv, nd
    return {
        "core_order": len(core),
        "degree": len(core[0]),
        "independence": alpha,
        "host_clique_sizes": list(range(3, 8)),
        "recurrence_steps": 9,
    }


def check_threshold_examples():
    """Realize the capacity obstruction, including approach from below at 2/r."""
    checks = 0
    for r in range(3, 11):
        for scale in range(2, 13):
            # Closed degree p=2m at order rm. One full class contains the center.
            m = r * scale
            n, p = r * m, 2 * m
            star = graph_from_predicate(n, lambda i, j: i == 0 and j < p)
            assert 1 + max(map(len, star)) == p and not any(
                star[i] & star[j] for i in range(n) for j in star[i]
            )
            order = [0] + list(range(p, p + r - 1))
            order += [i for i in range(1, n) if i not in order]
            classes = [order[i : i + r] for i in range(0, n, r)]
            assert len(classes) == m and len(set(order)) == n
            assert all(j not in star[i] for group in classes for i, j in combinations(group, 2))
            assert r * ((p - 4 + 2 + 1) // 2) < n  # star with closed degree p-4
            checks += 1
    return checks


def check_band_endpoints():
    cases = 0
    for j in range(1, 10):
        t = Fraction(j, 3 * j - 1)
        z = Fraction(j + 1, 3 * j + 2)
        left, right = 1 - t, 1 - z
        peak = (t - z) / (2 + 3 * (t - z))
        for p in (left, left + (3 * t - 1) * peak, right):
            depth = min((right - p) / (3 * (1 - z)), (p - left) / (3 * t - 1))
            assert depth == (0 if p in (left, right) else peak)
            w = 1 - p - depth
            slacks = (
                (2 - 3 * z) * p + 3 * (1 - z) * w - 2 * (1 - z),
                3 * t * p + (3 * t - 1) * w - 2 * t,
            )
            assert min(slacks) == 0
            cases += 1
    return cases


def check_capacity():
    # Each cycle position supplies one copy to each incident edge. The other ten vertices are universal.
    edges = [
        (i, j) for i, j in combinations(range(20), 2) if j >= 10 or (i // 2 - j // 2) % 5 in (1, 4)
    ]
    adj = adjacency_masks(20, edges)
    factor = [(2 * i, 2 * ((i + 1) % 5) + 1, 10 + 2 * i, 11 + 2 * i) for i in range(5)]
    assert len(set(x for block in factor for x in block)) == 20

    def is_clique(block):
        return all(adj[x] & (1 << y) for x, y in combinations(block, 2))

    assert all(is_clique(block) for block in factor)
    assert (
        max(sum(x < 10 for x in block) for block in combinations(range(20), 4) if is_clique(block))
        == 2
    )


def check_five_vertex_hall():
    n = 5
    all_edges = list(combinations(range(n), 2))
    tested_endpoint = tested_partition = 0
    for code in range(1 << len(all_edges)):
        adj = adjacency_masks(n, [edge for i, edge in enumerate(all_edges) if code & (1 << i)])
        independent, triangles = [], []
        for size in range(n + 1):
            for subset in combinations(range(n), size):
                pairs = list(combinations(subset, 2))
                if all(not (adj[x] & (1 << y)) for x, y in pairs):
                    independent.append(set(subset))
                if size == 3 and all(adj[x] & (1 << y) for x, y in pairs):
                    triangles.append(set(subset))
        a = max(map(len, independent))
        d = min(bin(neighbors).count("1") for neighbors in adj)
        p = n - d
        k = (p + a + 1) // 2
        k4_free = all(
            any(not (adj[x] & (1 << y)) for x, y in combinations(four, 2))
            for four in combinations(range(n), 4)
        )
        endpoint = k4_free and 5 * d >= 3 * n
        split = any(
            4 * d >= p + 2 * len(part) + 3 * a and all(triangle & part for triangle in triangles)
            for part in independent
        )
        if endpoint or split:
            assert partition_optima(adj)[2] <= k
        tested_endpoint += endpoint
        tested_partition += split
    assert tested_endpoint and tested_partition
    return tested_endpoint, tested_partition


def check_padding_rounding():
    for j in (2, 3, 4, 5):
        for c in (Fraction(1, 8), Fraction(1, 2), Fraction(3, 4)):
            r = ceil(2 * j / c)
            for eps in (Fraction(1, 100), Fraction(1, 7)):
                scale = Fraction(1, j) + eps / 2
                margin = (j - 1 / scale) / r
                leftover = eps / (4 * r * (scale + 1))
                for p in (11, 24, 100, 1001):
                    q = ceil(scale * p)
                    order = r * q
                    assert order >= floor((p - 1) / c)
                    assert 1 - Fraction(p, order) >= 1 - Fraction(j, r) + margin
                    assert q + floor(leftover * order) <= ceil((Fraction(1, j) + eps) * p)


def check_template_bounds():
    for lam in (Fraction(1, 2), Fraction(1, 3), Fraction(1, 10), Fraction(1, 500)):
        eps = lam**2 / 2000
        v = eps**2
        assert v + 4 * eps + eps / lam - lam / 5 <= -lam / 8
        assert -(Fraction(1, 10) - 2 * v) + (v + 4 * eps) / lam <= -lam / 8
        assert 2 * v + v**2 / eps <= lam / 64

    connected_templates = 0
    for parts in range(2, 6):
        sizes = [(8 + i) * 10**6 for i in range(parts)]
        n = sum(sizes)
        lam = Fraction(1, 10)
        eps = lam**2 / 2000
        all_edges = list(combinations(range(parts), 2))
        for code in range(1 << len(all_edges)):
            adj = adjacency_masks(parts, [e for i, e in enumerate(all_edges) if code & (1 << i)])
            seen = 1
            for _ in range(parts):
                for i in range(parts):
                    if seen & (1 << i):
                        seen |= adj[i]
            if seen != (1 << parts) - 1:
                continue
            connected_templates += 1
            cliques = [
                part
                for size in range(1, parts + 1)
                for part in combinations(range(parts), size)
                if all(adj[i] & (1 << j) for i, j in combinations(part, 2))
            ]
            for p_inside in (
                [size // 10 for size in sizes],
                [size * (3 + i) // 8 for i, size in enumerate(sizes)],
            ):
                w = [
                    min(floor((size + eps * n) / 2), floor(Fraction(p_i, 2) + 2 * eps * n))
                    for size, p_i in zip(sizes, p_inside)
                ]
                p = max(
                    p_inside[i] + sum(size for j, size in enumerate(sizes) if adj[i] & (1 << j))
                    for i in range(parts)
                )
                if all(len(part) < parts for part in cliques) or 10 * p <= 9 * n:
                    for i in range(parts):
                        closed = w[i] + sum(w[j] for j in range(parts) if adj[i] & (1 << j))
                        clique = max(sum(w[j] for j in part) for part in cliques if i in part)
                        assert closed + clique <= p - lam * n / 8
    return connected_templates


# Extremal graphs and probability counts


def check_cycles():
    for radius in range(1, 5):
        order = 3 * radius + 2
        for width in (1, 2, 3):
            short = cycle_blowup(order, radius, width)
            long = cycle_blowup(8 * (radius + 1), radius, width)
            expected = radius * (radius + 1) * width**2 // 2
            for graph in (short, long):
                assert len(graph[0]) + 1 == (2 * radius + 1) * width
                assert missing_pairs(graph, 0) == expected
            coordinates = [(i, j) for i in range(-radius, radius + 1) for j in range(width)]
            long_order = len(long) // width
            for (i, j), (k, h) in combinations(coordinates, 2):
                in_short = (k % order) * width + h in short[(i % order) * width + j]
                in_long = (k % long_order) * width + h in long[(i % long_order) * width + j]
                assert in_short == in_long
            # Match along the spanning complement cycle, including its last step.
            cycle = [
                ((i * (radius + 1)) % order) * width + layer
                for layer in range(width)
                for i in range(order)
            ]
            assert len(set(cycle)) == len(short)
            assert all(v not in short[u] for u, v in zip(cycle, cycle[1:] + cycle[:1]))
            beta = Fraction(radius + 1, 2 * radius + 1)
            assert 2 * expected == beta * (1 - beta) * (len(short[0]) + 1) ** 2


def check_joined_cycles():
    for copies in (1, 2, 3, 4):
        width = 5 * copies

        def joined(u, v):
            left, right = u // width, v // width
            if left != right:
                return cyclic_distance(left, right, 5) == 1
            if (u % width) // 5 != (v % width) // 5:
                return True
            return cyclic_distance(u % 5, v % 5, 5) == 1

        size = 5 * width
        graph = adjacency(size, (pair for pair in combinations(range(size), 2) if joined(*pair)))
        assert len(graph[0]) == 15 * copies - 3
        assert missing_pairs(graph, 0) == 25 * copies**2 + 15 * copies - 4


def check_neighborhood_witnesses():
    # The 8-vertex Andrasfai graph is regular with independence number three.
    p, d, t = 8, 3, 4
    h = graph_from_predicate(p, lambda i, j: cyclic_distance(i, j, p) in (1, 4))
    assert all(len(a) == d for a in h)
    assert not any(h[i] & h[j] for i in range(p) for j in h[i])
    assert all(any(j in h[i] for i, j in combinations(B, 2)) for B in combinations(range(p), d + 1))
    g = clique_blowup(graph_from_predicate(p, lambda i, j: j not in h[i]), t)
    n, k = p * t, p * t // 2
    assert all(
        (len(a) + 1, 2 * missing_pairs(g, v)) == ((p - d) * t, d * (p - 2 * d) * t * t)
        for v, a in enumerate(g)
    )
    nonedges = sum(n - 1 - len(a) for a in g) // 2
    assert (n - k) * k > nonedges
    # Check one complementary perfect matching explicitly.
    mate = [(i ^ 1) * t + a for i in range(p) for a in range(t)]
    assert all(mate[mate[v]] == v and mate[v] not in g[v] for v in range(n))
    # Short powers with the exact obstruction to product pair marginals.
    for r, t in product(range(1, 6), (2, 4)):
        p = 3 * r + 2
        g = clique_blowup(graph_from_predicate(p, lambda i, j: cyclic_distance(i, j, p) <= r), t)
        n, k = p * t, p * t // 2
        assert len(g[0]) + 1 == (2 * r + 1) * t
        assert 2 * missing_pairs(g, 0) == r * (r + 1) * t * t
        assert n - 1 - len(g[0]) == (r + 1) * t
        assert (n - k) * k > n * (r + 1) * t // 2
        cycle = [((a * (r + 1)) % p) * t + b for b in range(t) for a in range(p)]
        assert all(v not in g[u] for u, v in zip(cycle, cycle[1:] + cycle[:1]))
    # Unequal degrees test the formula at each type of root.
    base = graph_from_predicate(
        7, lambda i, j: (j < 5 and cyclic_distance(i, j, 5) == 1) or (i, j) in ((0, 5), (5, 6))
    )
    for t in (2, 3, 6):
        g = clique_blowup(base, t)
        for i, neighbors in enumerate(g):
            j = len(base[i // t])
            assert comb(len(neighbors), 2) - missing_pairs(g, i) == comb(t - 1, 2) + j * comb(
                t, 2
            ) + j * t * (t - 1)
    # D=10^6 and log(D)<14 in the first-moment construction of the triangle-free base.
    assert 10**12 > (8 * 14) ** 2 * (6 * 10**6 + 1)
    return {"regular_base_order": 8, "short_cycle_expansions": 10, "unequal_degree_expansions": 3}


def check_triangle_exchange(t, universal, shared):
    left = range(3, 3 + t)
    right = range(3 + t, 3 + 2 * t)
    base = 3 + 2 * t
    edges = list(combinations(range(3), 2))
    edges += [(x, y) for x in left for y in right]
    edges += [(0, x) for x in left] + [(1, x) for x in left[:shared]]
    edges += [(2, y) for y in right]
    edges += [(x, y) for y in range(base, base + universal) for x in range(y)]
    adj = adjacency_masks(base + universal, edges)
    assert partition_optima(adj) == (1 + universal, t + 1, t + 1)
    assert sum((adj[q] >> x) & 1 for q in range(3) for x in range(3, base)) == 2 * t + shared


def check_three_clique_example(t):
    size = 2 * t
    edges = []
    for part in range(3):
        edges.extend(combinations(range(part * size, (part + 1) * size), 2))
    for i, j in combinations(range(3), 2):
        for x in range(size):
            for shift in range(1, (t + 1) // 2 + 1):
                edges.append((i * size + x, j * size + (x + shift) % size))
    adj = adjacency_masks(3 * size, edges)
    assert all(bin(neighbors).count("1") == 3 * t for neighbors in adj)
    assert all(x % size != y % size for x, y in edges)
    k = (5 * t + 1) // 2
    assert 6 * t - 1 - 3 * t == 6 * t - 2 * k + 2 * t


def check_cycle_power(s, t):
    period = 3 * s + 1

    def adjacent(i, j):
        return min((i - j) % period, (j - i) % period) < s

    def stable(triple):
        return all(not adjacent(i, j) for i, j in combinations(triple, 2))

    assert all(
        any(not adjacent(i, j) for i, j in combinations(group, 2))
        for group in combinations(range(period), s + 1)
    )
    assert all(
        any(adjacent(i, j) for i, j in combinations(group, 2))
        for group in combinations(range(period), 4)
    )
    rounds = [tuple((i + shift) % period for shift in (0, s, 2 * s)) for i in range(period)]
    assert all(stable(triple) for triple in rounds)
    assert all(sum(i in triple for triple in rounds) == 3 for i in range(period))
    for missing in range(period):
        triples = [
            tuple((missing + 1 + i + shift) % period for shift in (0, s, 2 * s)) for i in range(s)
        ]
        assert all(stable(triple) for triple in triples)
        assert {i for triple in triples for i in triple} == set(range(period)) - {missing}
    n, p, omega = period * t, (2 * s - 1) * t, s * t
    k = (p + omega + 1) // 2
    h, parity, degree = n - 2 * k, 2 * k - p - omega, n - p
    assert h == 2 * t - parity and n - 3 * (h + omega) == -5 * t + 3 * parity
    assert h + omega <= degree <= n - 1 - k
    assert (t - 1) // 3 * period + s + 1 == (n + 2) // 3 <= k


def check_critical_substitutions():
    # The 17t graph has chromatic demand 3t at each of the five positions.
    for t in (1, 3, 5):
        demands = [3 * t] * 5
        fractional = [Fraction(5 * t, 2)] + [3 * t] * 4
        masses = [Fraction(a * t, 4) for a in (5, 7, 7, 5, 5)]
        assert all(masses[i] + masses[(i - 2) % 5] == fractional[i] for i in range(5))
        assert sum(masses) == Fraction(29 * t, 4)
        chromatic = (sum(demands) + 1) // 2
        palette = (17 * t + 1) // 2
        assert palette - chromatic == t and 17 * t - 2 * palette == -1
    # Three cliques with cyclic shifts, including the 3t-regular instances.
    for t, ell in ((3, 2), (5, 3), (6, 4), (8, 6)):
        size = 2 * t
        labels = list(product(range(3), range(size)))

        def adjacent(v, w):
            (i, x), (j, y) = sorted((v, w))
            return (i == j and x != y) or (i < j and 1 <= (y - x) % size <= ell)

        deg = size - 1 + 2 * ell
        assert all(sum(adjacent(v, w) for w in labels) == deg for v in labels)
        for x in range(size):
            assert all(not adjacent((i, x), (j, x)) for i, j in combinations(range(3), 2))
        k = size + ell
        assert 6 * t - deg - 1 == 6 * t - 2 * k + size
    # The critical five-bag example with clique number just above n/6.
    for s in range(1, 8):
        t = 7 * s - 1
        n, p, omega = 5 * (s + 5 * t), 3 * (s + 5 * t), 2 * (s + 2 * t)
        k = (p + omega + 1) // 2
        h = n - 2 * k
        assert (s + 3 * t) % 2 == 1 and 6 * omega == n + 1
        assert (n, h, n - 3 * (h + omega)) == (180 * s - 25, 42 * s - 7, 8 - 36 * s)
        assert 100 * (p - 1) >= 59 * n and 150 * h > 23 * n


def incidence_pruning():
    for d in range(2, 6):
        # Conditional on root 0 being present, enumerate all retained same-color jobs.
        g = graph_from_predicate(2 * d, lambda i, j: i < d <= j)
        for m in range(1, 1 << (2 * d), 2):
            kept = {i for i in range(2 * d) if m >> i & 1}
            common = any(len(g[0] & g[j] & kept) >= 2 for j in (kept - {0}) if j < d)
            assert common == (len(kept & set(range(d))) >= 2 and len(kept - set(range(d))) >= 2)
        for m in range(1, 1 << d, 2):
            chosen = [i for i in range(d) if m >> i & 1]
            clique = graph_from_predicate(d, lambda i, j: True)
            triangles_at_root = sum(
                j in clique[i]
                for i, j in combinations(chosen[1:], 2)
                if i in clique[0] and j in clique[0]
            )
            assert triangles_at_root == comb(len(chosen) - 1, 2)
    return {"shore_sizes": list(range(2, 6))}


def check_pair_marginals():
    """Enumerate balanced splits and matching decompositions of two small hosts."""
    results = []
    for base_order, steps in ((5, (1,)), (8, (1, 4))):
        base = graph_from_predicate(
            base_order, lambda i, j: cyclic_distance(i, j, base_order) in steps
        )
        host = graph_from_predicate(2 * base_order, lambda i, j: j // 2 in base[i // 2])
        degree = len(host[0])
        labels = base_order
        occurrences = {(i, j): 0 for i in range(len(host)) for j in host[i] if i < j}
        factors = 0
        for flips in product((0, 1), repeat=base_order):
            left = [2 * i + flips[i] for i in range(base_order)]
            right = set(range(len(host))) - set(left)
            remaining = [host[i] & right for i in left]
            for _ in range(degree // 2):
                matching = inject(remaining)
                assert set(matching.values()) == right
                for row, vertex in matching.items():
                    edge = tuple(sorted((left[row], vertex)))
                    occurrences[edge] += 1
                    remaining[row].remove(vertex)
                factors += 1
            assert not any(remaining)
        # Uniform labels on a chosen factor give a further factor 1/labels.
        marginal = Fraction(1, degree * labels)
        assert all(Fraction(v, factors * labels) == marginal for v in occurrences.values())
        results.append(
            {
                "host_order": len(host),
                "factors_over_all_splits": factors,
                "pair_probability_per_label": str(marginal),
            }
        )
    return results


def check_local_collapse():
    """Enumerate independent proposals for a held-out root on small twin shores."""
    counts = []
    for d in range(2, 6):
        rate = Fraction(1, 2 * d)
        mass = Fraction(0)
        host = graph_from_predicate(2 * d, lambda i, j: i < d <= j)
        for bits in product((0, 1), repeat=2 * d - 1):
            if any(bits[: d - 1]) and not any(bits[d - 1 :]):
                proposed = {i for i, bit in enumerate(bits, 1) if bit}
                accepted = {i for i in proposed if not host[i] & proposed}
                assert not host[0] & accepted
                assert all(host[v] & accepted for v in host[0])
                proposals = len(proposed)
                mass += rate**proposals * (1 - rate) ** (2 * d - 1 - proposals)
        assert mass == (1 - rate) ** d * (1 - (1 - rate) ** (d - 1))
        counts.append(str(mass))
    return counts


def check_transversal_matchings():
    cases = 0
    for s in range(2, 8):
        for parts in range(4, 11):
            # Coordinates are (transversal index, original independent part).
            rows = [[(i, j) for j in range(parts)] for i in range(s)]
            for left, right in combinations(rows, 2):
                assert all(sum(y[1] == x[1] for y in right) == 1 for x in left)
            p = s * parts - s + 1
            k = (p + parts + 1) // 2
            assert parts <= k < s * parts
            cases += 1
    return cases


def capacity_and_barriers():
    for p in range(12, 54):
        for n in range(p, 4 * p):
            for r in range(3, 10):
                if 2 * n >= r * p:
                    continue
                for h in range((r - 1) // 2 + 1):
                    b = r - 2 * h
                    assert b * p - 2 * (n - h * p) == r * p - 2 * n
    # Exact same-label probabilities with uniformly distributed matching edges.
    for n, d in ((8, 3), (5, 2), (16, 5), (11, 4)):
        for t in (2, 4, 6):
            k = n * t // 2
            C = Fraction(k, d * t)
            assert Fraction(k, n * t) + C * Fraction(d * t, 2 * k) == 1
            assert Fraction(1, d * t * k) == C / (k * k)
    # Tight dual with maximum 1/2, two internally absent regions and a reservoir.
    q = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    x = (Fraction(1, 2), Fraction(1, 2), 0)
    for P in (Fraction(41, 100), Fraction(9, 20), Fraction(49, 100), Fraction(1, 2)):
        mass = (P, P, 1 - 2 * P)
        assert max(sum(Fraction(v, 2) * m for v, m in zip(row, mass)) for row in q) == P
        assert sum(z * m for z, m in zip(x, mass)) == P
        assert max(sum(z * b for z, b in zip(x, row)) for row in pattern_rows(q, 5)) == 2
    for s in range(1, 10):
        n, p, w, h = 180 * s - 25, 108 * s - 15, 30 * s - 4, 42 * s - 7
        assert n - 3 * (h + w) == 8 - 36 * s and 6 * w == n + 1
    # Five strong cycle links in a reduced five-cycle. Its mean is 1/2.
    cycle = [[0 if cyclic_distance(i, j, 5) == 1 else 2 for j in range(5)] for i in range(5)]
    for r in (4, 5, 6):
        x = simplex(pattern_rows(cycle, r), [1] * 5)
        assert sum(x) / 5 == Fraction(1, 2) < Fraction(3, 5)
    for n, d in ((8, 3), (16, 5), (5, 2)):
        t = 4
        if n == 16:
            H = graph_from_predicate(n, lambda i, j: bin(i ^ j).count("1") in (3, 4))
        else:
            lengths = (1, 4) if n == 8 else (1,)
            H = graph_from_predicate(n, lambda i, j: cyclic_distance(i, j, n) in lengths)
        assert all(len(row) == d for row in H)
        core = graph_from_predicate(n * t - 1, lambda i, j: j // t in H[i // t])
        assert min(map(len, core)) == d * t - 1
        k = (len(core) - 1) // 2
        for r in (3, 4, 5):
            universals = r * k - len(core)
            assert universals + min(map(len, core)) == (r - 2) * k + d * t - 2
    for j in range(1, 10):
        t, u = Fraction(j, 3 * j - 1), Fraction(j + 1, 3 * j + 2)
        P = 1 - (t + u) / 2
        W = 1 - P - Fraction(1, 100000)
        assert (2 - 3 * u) * P + 3 * (1 - u) * W > 2 * (1 - u)
        assert 3 * t * P + (3 * t - 1) * W > 2 * t
    return {"class_caps": list(range(3, 10)), "strict_bands": 9, "two_component_masses": 4}


# Run the checks and write their results


def packing_and_template_examples():
    for t in (1, 2, 3):
        for universal in (0, 1, 2):
            for shared in sorted({1, t}):
                check_triangle_exchange(t, universal, shared)
    for size in (3, 4):
        edges = list(combinations(range(size), 2)) + [(i, i + size) for i in range(size)]
        assert partition_optima(adjacency_masks(2 * size, edges)) == (size - 2, size + 1, size)
    for t in (1, 2):
        # The complement of a clique expansion of C5 is an independent expansion of C5.
        adj = adjacency_masks(
            5 * t,
            [(i, j) for i, j in combinations(range(5 * t), 2) if (i // t - j // t) % 5 in (1, 4)],
        )
        assert partition_optima(adj) == (0, (5 * t + 1) // 2, (5 * t + 1) // 2)
    for t in (3, 5):
        check_three_clique_example(t)
    for s in (4, 5, 6):
        for t in (4, 7):
            check_cycle_power(s, t)
    for k in range(2, 21):
        r = 2 * k + 1
        tau = Fraction(3 * k - 2, 3 * k + 1)
        gap = 1 - Fraction(2, r) - tau
        assert gap == Fraction(1, r * (3 * k + 1))
        assert 1 / (r * (1 - tau)) == Fraction(1, 2) - Fraction(1, 6 * r)
    demands = [Fraction(5, 2), 3, 3, 3, 3]
    weights = [Fraction(x, 4) for x in (5, 7, 7, 5, 5)]
    assert all(weights[i] + weights[(i - 2) % 5] == demands[i] for i in range(5))
    assert sum(weights) == Fraction(29, 4)
    check_capacity()
    check_padding_rounding()
    connected_templates = check_template_bounds()
    endpoint, split = check_five_vertex_hall()
    return {
        "connected_labeled_templates": connected_templates,
        "five_vertex_graphs": 1024,
        "independence_three_degree_cases": endpoint,
        "independent_part_hall_cases": split,
    }


def run_checks():
    check_cycles()
    check_joined_cycles()
    check_constants()
    check_dense_components()
    check_critical_substitutions()
    one_pivot, two_pivots = check_pivot_inequalities()
    return {
        "bounded_packing": {
            "graphs_checked": check_small_graphs(),
            "exhaustive_labeled_order": 5,
            "seeded_graphs_per_order_6_to_8": 40,
            "joined_cycle_examples": 4,
            "rooted_cycle_pairs": 12,
            "dense_block_example_order": 3200,
            "exact_palettes": exact_capped_palettes(),
        },
        "covering_programs": {
            "three_cells": three_cell_lp(),
            "four_to_seven_cells": larger_lps(),
            "two_erasure_exchanges": exchange_types(),
            "cap_four_grid_cases": [one_pivot, two_pivots],
            "cap_four_polytope_vertices": check_continuous_two_pivot_bound(),
            "cap_four_programs_and_equalities": check_weighted_optima(),
        },
        "packing_and_alignment": {
            "matching_layer_pairs": matching_switches(),
            "two_part_coloring": two_core_gluing(),
            "shared_palette_boards": shared_palette(),
            "triple_reservations": check_density_and_rounding(),
            "component_parameter_pairs": check_sparse_component(),
            "sharp_factor": sharp_factor_threshold(),
            "packing_and_templates": packing_and_template_examples(),
        },
        "extremal_examples": {
            "neighborhoods": check_neighborhood_witnesses(),
            "incidence_cycles": incidence_pruning(),
            "twin_collapse_probabilities": check_local_collapse(),
            "uniform_pair_marginals": check_pair_marginals(),
            "capacity_and_pairs": capacity_and_barriers(),
            "star_examples": check_threshold_examples(),
            "matching_templates": check_transversal_matchings(),
            "band_vertices": check_band_endpoints(),
        },
        "status": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("verification_summary.json"),
        help="destination for the deterministic JSON summary",
    )
    output = parser.parse_args().output
    if not __debug__:
        parser.error("run without Python optimization so that all assertions are active")
    report = json.dumps(run_checks(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=output.parent, prefix="." + output.name + ".", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(report)
        if output.exists():
            temporary.chmod(output.stat().st_mode & 0o777)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print("All finite checks passed. Wrote {}".format(output))


if __name__ == "__main__":
    main()
