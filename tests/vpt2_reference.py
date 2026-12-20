#!/usr/bin/env python3
"""Independent VPT2 and GVPT2 reference values for the vpt2 gates.

This script assembles the anharmonicity matrix, the constant term, the
deperturbed transition energies and the variational polyads directly from the
published VPT2 formulas and a dense oscillator-basis contact transformation.
It shares no code with the library. The fixtures match those constructed in
tests/vpt2_test.cpp.

Requires numpy. Run: python3 tests/vpt2_reference.py
"""

import math

import numpy as np

K_WAVENUMBERS_PER_HARTREE = 219474.6313632


def quartic_value(semi, modes, i, j, k, l):
    """Phi_i j k l from the semi-diagonal tensor Phi_a b c c."""
    indices = [i, j, k, l]
    for candidate in range(4):
        repeated = indices[candidate]
        if sum(1 for value in indices if value == repeated) < 2:
            continue
        remaining = []
        skipped = 0
        for value in indices:
            if value == repeated and skipped < 2:
                skipped += 1
                continue
            remaining.append(value)
        return semi[(remaining[0] * modes + remaining[1]) * modes + repeated]
    return 0.0


def coriolis_zeta(normal_modes, principal_axes, modes):
    """zeta_alpha i j = sum_atoms l_i . (e_alpha x l_j)."""
    dimension = len(normal_modes) // modes
    atoms = dimension // 3
    zeta = np.zeros((3, modes, modes))
    for axis in range(3):
        a = principal_axes[axis]
        for i in range(modes):
            for j in range(modes):
                total = 0.0
                for atom in range(atoms):
                    base = 3 * atom
                    x = normal_modes[(base + 0) * modes + j]
                    y = normal_modes[(base + 1) * modes + j]
                    z = normal_modes[(base + 2) * modes + j]
                    cx = a[1] * z - a[2] * y
                    cy = a[2] * x - a[0] * z
                    cz = a[0] * y - a[1] * x
                    total += (
                        normal_modes[(base + 0) * modes + i] * cx
                        + normal_modes[(base + 1) * modes + i] * cy
                        + normal_modes[(base + 2) * modes + i] * cz
                    )
                zeta[axis, i, j] = total
    return zeta


def make_phi3(modes, table):
    result = np.zeros(modes**3)
    for i in range(modes):
        for j in range(modes):
            for k in range(modes):
                result[(i * modes + j) * modes + k] = table[tuple(sorted((i, j, k)))]
    return result


def make_semi_quartic(modes, table):
    result = np.zeros(modes**3)
    for a in range(modes):
        for b in range(modes):
            for c in range(modes):
                result[(a * modes + b) * modes + c] = table[
                    tuple(sorted((a, b, c, c)))
                ]
    return result


def nonzero_coriolis_modes(modes):
    normal_modes = [0.0] * (9 * modes)
    for k in range(min(modes, 3)):
        normal_modes[k * modes + k] = 1.0
    axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return coriolis_zeta(normal_modes, axes, modes)


def zero_coriolis_modes(modes):
    normal_modes = [0.0] * (9 * modes)
    for k in range(modes):
        normal_modes[(3 * k) * modes + k] = 1.0
    axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return coriolis_zeta(normal_modes, axes, modes)


def build_fock(modes, nmax, omega, phi3, semi, rotational, zeta):
    """Dense oscillator-basis matrices for V3, V4, H_Cor and H0."""
    n = nmax
    q1 = np.zeros((n, n))
    p1 = np.zeros((n, n), dtype=complex)
    for level in range(n - 1):
        root = math.sqrt(level + 1) / math.sqrt(2.0)
        q1[level, level + 1] = root
        q1[level + 1, level] = root
        p1[level, level + 1] = -1j * root
        p1[level + 1, level] = 1j * root

    def kron_ops(operators):
        result = np.array([[1.0]])
        for operator in operators:
            result = np.kron(result, operator)
        return result

    dimension = n**modes

    def one_mode(operator, mode):
        operators = [np.eye(n)] * modes
        operators[mode] = operator
        return kron_ops(operators)

    def power_operator(power):
        return np.linalg.matrix_power(q1, power)

    q_ops = [one_mode(q1, mode) for mode in range(modes)]
    p_ops = [one_mode(p1, mode) for mode in range(modes)]

    v3 = np.zeros((dimension, dimension))
    for i in range(modes):
        for j in range(i, modes):
            for k in range(j, modes):
                value = phi3[(i * modes + j) * modes + k]
                if value == 0.0:
                    continue
                counts = {}
                for mode in (i, j, k):
                    counts[mode] = counts.get(mode, 0) + 1
                multiplicity = 6
                for count in counts.values():
                    multiplicity //= math.factorial(count)
                operator = np.eye(dimension)
                for mode, count in counts.items():
                    operator = operator @ one_mode(power_operator(count), mode)
                v3 += value * multiplicity / 6.0 * operator

    v4 = np.zeros((dimension, dimension))
    for i in range(modes):
        for j in range(i, modes):
            for k in range(j, modes):
                for l in range(k, modes):
                    value = quartic_value(semi, modes, i, j, k, l)
                    if value == 0.0:
                        continue
                    counts = {}
                    for mode in (i, j, k, l):
                        counts[mode] = counts.get(mode, 0) + 1
                    multiplicity = 24
                    for count in counts.values():
                        multiplicity //= math.factorial(count)
                    operator = np.eye(dimension)
                    for mode, count in counts.items():
                        operator = operator @ one_mode(power_operator(count), mode)
                    v4 += value * multiplicity / 24.0 * operator

    h_coriolis = np.zeros((dimension, dimension), dtype=complex)
    for axis in range(3):
        if rotational[axis] == 0.0:
            continue
        pi = np.zeros((dimension, dimension), dtype=complex)
        for i in range(modes):
            for j in range(i + 1, modes):
                z = zeta[axis, i, j]
                if z == 0.0:
                    continue
                c1 = z * math.sqrt(omega[j] / omega[i])
                c2 = z * math.sqrt(omega[i] / omega[j])
                pi += c1 * (q_ops[i] @ p_ops[j]) - c2 * (q_ops[j] @ p_ops[i])
        h_coriolis += rotational[axis] * (pi @ pi)

    energies = np.zeros(dimension)
    for index in range(dimension):
        occupation = [0] * modes
        rest = index
        for mode in range(modes - 1, -1, -1):
            occupation[mode] = rest % n
            rest //= n
        energies[index] = sum(omega[mode] * occupation[mode] for mode in range(modes))

    def encode(occupation):
        value = 0
        for count in occupation:
            value = value * n + count
        return value

    return v3, v4, h_coriolis, energies, encode


def effective_coupling(v3, v4, h_coriolis, energies, index_a, index_b):
    coupling = v4[index_a, index_b].real + h_coriolis[index_a, index_b].real
    energy_a = energies[index_a]
    energy_b = energies[index_b]
    for q in range(len(energies)):
        left = v3[index_a, q]
        right = v3[index_b, q]
        if left == 0.0 or right == 0.0:
            continue
        d_left = energy_a - energies[q]
        d_right = energy_b - energies[q]
        if abs(d_left) < 1e-12 or abs(d_right) < 1e-12:
            continue
        coupling += 0.5 * left * right * (1.0 / d_left + 1.0 / d_right)
    return coupling


def solve_polyads(diagonal, state_keys, edges):
    parent = list(range(len(state_keys)))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b, _ in edges:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a
    components = {}
    for index in range(len(state_keys)):
        components.setdefault(find(index), []).append(index)
    solved = {}
    for members in components.values():
        if len(members) < 2:
            continue
        size = len(members)
        local = {members[i]: i for i in range(size)}
        matrix = np.zeros((size, size))
        for i, member in enumerate(members):
            matrix[i, i] = diagonal[state_keys[member]]
        for a, b, coupling in edges:
            ia = local.get(a)
            ib = local.get(b)
            if ia is None or ib is None:
                continue
            matrix[ia, ib] += coupling
            matrix[ib, ia] += coupling
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        used_rows = set()
        used_columns = set()
        assignment = {}
        for _ in range(size):
            best = -1.0
            best_row = 0
            best_column = 0
            for row in range(size):
                if row in used_rows:
                    continue
                for column in range(size):
                    if column in used_columns:
                        continue
                    weight = eigenvectors[row, column] ** 2
                    if weight > best:
                        best = weight
                        best_row = row
                        best_column = column
            assignment[best_row] = best_column
            used_rows.add(best_row)
            used_columns.add(best_column)
        for i, member in enumerate(members):
            solved[state_keys[member]] = float(eigenvalues[assignment[i]])
    return solved


def vpt2(omega, rotational, zeta, phi3, semi, options=None):
    options = dict(options or {})
    settings = {
        "deperturbFermi": True,
        "variational": False,
        "includeDarlingDennison": True,
        "fermiWindow": 200.0,
        "fermiMartinThreshold": 1.0,
        "darlingDennisonWindow": 100.0,
        "darlingDennisonThreshold": 10.0,
        "linear": False,
    }
    settings.update(options)
    modes = len(omega)

    type1 = set()
    type2 = set()
    resonances = []
    if settings["deperturbFermi"]:
        for i in range(modes):
            for k in range(modes):
                if i == k:
                    continue
                gap = abs(2.0 * omega[i] - omega[k])
                if gap > settings["fermiWindow"]:
                    continue
                phi = phi3[(k * modes + i) * modes + i]
                if gap > 0.0:
                    martin = phi**4 / (256.0 * gap**3)
                else:
                    martin = math.inf if phi != 0.0 else 0.0
                if martin < settings["fermiMartinThreshold"] or phi == 0.0:
                    continue
                type1.add((k, i))
                resonances.append(("Fermi1", (k,), (i, i), gap, phi / 4.0, martin))
        for k in range(modes):
            for i in range(modes):
                for j in range(i + 1, modes):
                    if i == k or j == k:
                        continue
                    gap = abs(omega[i] + omega[j] - omega[k])
                    if gap > settings["fermiWindow"]:
                        continue
                    phi = phi3[(k * modes + i) * modes + j]
                    if gap > 0.0:
                        martin = phi**4 / (64.0 * gap**3)
                    else:
                        martin = math.inf if phi != 0.0 else 0.0
                    if martin < settings["fermiMartinThreshold"] or phi == 0.0:
                        continue
                    type2.add((k, i, j))
                    type2.add((k, j, i))
                    resonances.append(
                        (
                            "Fermi2",
                            (k,),
                            (i, j),
                            gap,
                            phi / (2.0 * math.sqrt(2.0)),
                            martin,
                        )
                    )

    def resonant(fundamental, a, b):
        if settings["deperturbFermi"] and a == b and (fundamental, a) in type1:
            return True
        return (fundamental, a, b) in type2

    chi = np.zeros((modes, modes))
    chi0_raw = 0.0
    for i in range(modes):
        iiii = quartic_value(semi, modes, i, i, i, i)
        chi0_raw += iiii
        chi0_raw -= (
            (7.0 / 9.0) * phi3[(i * modes + i) * modes + i] ** 2 / omega[i]
        )
        value = iiii
        for k in range(modes):
            phi = phi3[(i * modes + i) * modes + k]
            if settings["deperturbFermi"] and (k, i) in type1:
                value -= (phi * phi / 2.0) * (
                    1.0 / (2.0 * omega[i] + omega[k]) + 4.0 / omega[k]
                )
            else:
                value -= (
                    (8.0 * omega[i] ** 2 - 3.0 * omega[k] ** 2)
                    * phi
                    * phi
                    / (omega[k] * (4.0 * omega[i] ** 2 - omega[k] ** 2))
                )
        chi[i, i] = value / 16.0

    for i in range(modes):
        for j in range(modes):
            if j == i:
                continue
            if settings["deperturbFermi"] and (i, j) in type1:
                phi = phi3[(i * modes + j) * modes + j]
                chi0_raw -= (
                    3.0
                    * omega[j]
                    * phi
                    * phi
                    / (4.0 * omega[j] ** 2 + 2.0 * omega[i] * omega[j])
                )
            else:
                phi = phi3[(i * modes + j) * modes + j]
                chi0_raw += (
                    3.0
                    * omega[i]
                    * phi
                    * phi
                    / (4.0 * omega[j] ** 2 - omega[i] ** 2)
                )
            value = quartic_value(semi, modes, i, i, j, j)
            rot = sum(
                rotational[axis] * zeta[axis, i, j] ** 2 for axis in range(3)
            )
            value += (
                4.0
                * (omega[i] ** 2 + omega[j] ** 2)
                / (omega[i] * omega[j])
                * rot
            )
            for k in range(modes):
                value -= (
                    phi3[(i * modes + i) * modes + k]
                    * phi3[(j * modes + j) * modes + k]
                    / omega[k]
                )
                wi, wj, wk = omega[i], omega[j], omega[k]
                # F1 = wi+wj-wk, F2 = wi+wj+wk, F3 = wi-wj+wk,
                # F4 = wi-wj-wk: -8 wi wj wk / (F1 F2 F3 F4) =
                # 1/F1 - 1/F2 + 1/F3 - 1/F4, dropping the resonant term.
                if resonant(k, i, j):
                    d_ij = (
                        1.0 / (wi + wj + wk)
                        + 1.0 / (-wi + wj + wk)
                        + 1.0 / (wi - wj + wk)
                    ) / -2.0
                    d_0 = (
                        -1.0 / (wi + wj + wk)
                        + 1.0 / (wi - wj + wk)
                        - 1.0 / (wi - wj - wk)
                    )
                elif resonant(i, j, k):
                    d_ij = (
                        1.0 / (wi + wj + wk)
                        - 1.0 / (wi + wj - wk)
                        + 1.0 / (wi - wj + wk)
                    ) / -2.0
                    d_0 = (
                        1.0 / (wi + wj - wk)
                        - 1.0 / (wi + wj + wk)
                        + 1.0 / (wi - wj + wk)
                    )
                elif resonant(j, i, k):
                    d_ij = (
                        1.0 / (wi + wj + wk)
                        - 1.0 / (wi + wj - wk)
                        + 1.0 / (-wi + wj + wk)
                    ) / -2.0
                    d_0 = (
                        1.0 / (wi + wj - wk)
                        - 1.0 / (wi + wj + wk)
                        - 1.0 / (wi - wj - wk)
                    )
                else:
                    delta = (
                        (wi + wj - wk)
                        * (wi + wj + wk)
                        * (wi - wj + wk)
                        * (wi - wj - wk)
                    )
                    d_ij = 2.0 * wk * (wi**2 + wj**2 - wk**2) / delta
                    d_0 = -8.0 * wi * wj * wk / delta
                phi = phi3[(i * modes + j) * modes + k]
                value += phi * phi * d_ij
                if j > i and k > j:
                    chi0_raw += 2.0 * phi * phi * d_0
            chi[i, j] = value / 4.0
    for i in range(modes):
        for j in range(i + 1, modes):
            average = 0.5 * (chi[i, j] + chi[j, i])
            chi[i, j] = chi[j, i] = average
    if not settings["linear"]:
        for axis in range(3):
            zeta_sum = sum(
                zeta[axis, i, j] ** 2
                for i in range(modes)
                for j in range(i + 1, modes)
            )
            chi0_raw -= 16.0 * rotational[axis] * (1.0 + 2.0 * zeta_sum)
    chi0 = chi0_raw / 64.0

    zpe_harmonic = sum(0.5 * value for value in omega)
    zpe = chi0 + sum(0.5 * omega[i] + 0.25 * chi[i, i] for i in range(modes))
    zpe += sum(
        0.25 * chi[i, j] for i in range(modes) for j in range(i + 1, modes)
    )

    fundamental = np.zeros(modes)
    overtone = np.zeros(modes)
    combination = np.zeros((modes, modes))
    for i in range(modes):
        fundamental[i] = (
            omega[i]
            + 2.0 * chi[i, i]
            + sum(0.5 * chi[i, j] for j in range(modes) if j != i)
        )
        overtone[i] = (
            2.0 * omega[i]
            + 6.0 * chi[i, i]
            + sum(chi[i, j] for j in range(modes) if j != i)
        )
    for i in range(modes):
        for j in range(i + 1, modes):
            value = (
                omega[i]
                + omega[j]
                + 2.0 * chi[i, i]
                + 2.0 * chi[j, j]
                + 2.0 * chi[i, j]
            )
            for k in range(modes):
                if k not in (i, j):
                    value += 0.5 * (chi[i, k] + chi[j, k])
            combination[i, j] = combination[j, i] = value

    result = {
        "chi": chi,
        "chi0": float(chi0),
        "zpe_harmonic": zpe_harmonic,
        "zpe": float(zpe),
        "fundamentalsDeperturbed": fundamental.copy(),
        "overtonesDeperturbed": overtone.copy(),
        "combinationsDeperturbed": combination.copy(),
        "resonances": list(resonances),
        "fundamentals": fundamental.copy(),
        "overtones": overtone.copy(),
        "combinations": combination.copy(),
    }
    if not settings["variational"] or not settings["deperturbFermi"]:
        return result

    v3, v4, h_coriolis, energies, encode = build_fock(
        modes, 7, omega, phi3, semi, rotational, zeta
    )

    def state_index(key):
        occupation = [0] * modes
        for mode in key:
            occupation[mode] += 1
        return encode(occupation)

    variational_resonances = list(resonances)
    if settings["includeDarlingDennison"]:
        for i in range(modes):
            for j in range(i + 1, modes):
                gap = abs(omega[i] - omega[j])
                if gap > settings["darlingDennisonWindow"]:
                    continue
                index_a = state_index((i,))
                index_b = state_index((j,))
                coupling = effective_coupling(
                    v3, v4, h_coriolis, energies, index_a, index_b
                )
                if not math.isfinite(coupling) or abs(coupling) < settings[
                    "darlingDennisonThreshold"
                ]:
                    continue
                variational_resonances.append(
                    ("DD11", (i,), (j,), gap, coupling, 0.0)
                )
        two_quanta = [((i, i), 2.0 * omega[i]) for i in range(modes)]
        two_quanta.extend(
            ((i, j), omega[i] + omega[j])
            for i in range(modes)
            for j in range(i + 1, modes)
        )
        for a_index in range(len(two_quanta)):
            for b_index in range(a_index + 1, len(two_quanta)):
                gap = abs(two_quanta[a_index][1] - two_quanta[b_index][1])
                if gap > settings["darlingDennisonWindow"]:
                    continue
                index_a = state_index(two_quanta[a_index][0])
                index_b = state_index(two_quanta[b_index][0])
                coupling = effective_coupling(
                    v3, v4, h_coriolis, energies, index_a, index_b
                )
                if not math.isfinite(coupling) or abs(coupling) < settings[
                    "darlingDennisonThreshold"
                ]:
                    continue
                left_key = two_quanta[a_index][0]
                right_key = two_quanta[b_index][0]
                if right_key < left_key:
                    left_key, right_key = right_key, left_key
                variational_resonances.append(
                    ("DD22", left_key, right_key, gap, coupling, 0.0)
                )
    result["resonances"] = variational_resonances
    if not variational_resonances:
        return result

    state_keys = []
    index = {}
    for _, left, right, _, _, _ in variational_resonances:
        for key in (left, right):
            if key not in index:
                index[key] = len(state_keys)
                state_keys.append(key)
    edges = []
    for _, left, right, _, coupling, _ in variational_resonances:
        index_a = index[left]
        index_b = index[right]
        if index_a == index_b:
            continue
        if index_a > index_b:
            index_a, index_b = index_b, index_a
        edges.append((index_a, index_b, coupling))

    def deperturbed_energy(key):
        if len(key) == 1:
            return float(fundamental[key[0]])
        if len(key) == 2 and key[0] == key[1]:
            return float(overtone[key[0]])
        return float(combination[key[0], key[1]])

    solved = solve_polyads(
        {key: deperturbed_energy(key) for key in state_keys}, state_keys, edges
    )
    for key, value in solved.items():
        if len(key) == 1:
            result["fundamentals"][key[0]] = value
        elif key[0] == key[1]:
            result["overtones"][key[0]] = value
        else:
            result["combinations"][key[0], key[1]] = value
            result["combinations"][key[1], key[0]] = value
    return result


def fixture_nonlinear():
    modes = 3
    omega = [3900.0, 3657.0, 1595.0]
    rotational = [27.9, 14.5, 9.3]
    zeta = nonzero_coriolis_modes(modes)
    phi3 = make_phi3(
        modes,
        {
            (0, 0, 0): 150.0,
            (0, 0, 1): -90.0,
            (0, 0, 2): 60.0,
            (0, 1, 1): 210.0,
            (0, 1, 2): -140.0,
            (0, 2, 2): 100.0,
            (1, 1, 1): -320.0,
            (1, 1, 2): 80.0,
            (1, 2, 2): -45.0,
            (2, 2, 2): 260.0,
        },
    )
    semi = make_semi_quartic(
        modes,
        {
            (0, 0, 0, 0): 300.0,
            (0, 0, 0, 1): 80.0,
            (0, 0, 0, 2): -40.0,
            (0, 0, 1, 1): 150.0,
            (0, 0, 1, 2): 55.0,
            (0, 0, 2, 2): -120.0,
            (0, 1, 1, 1): -30.0,
            (0, 1, 1, 2): 65.0,
            (0, 1, 2, 2): 90.0,
            (0, 2, 2, 2): 45.0,
            (1, 1, 1, 1): 400.0,
            (1, 1, 1, 2): -110.0,
            (1, 1, 2, 2): -160.0,
            (1, 2, 2, 2): 70.0,
            (2, 2, 2, 2): 330.0,
        },
    )
    return omega, rotational, zeta, phi3, semi


def fixture_fermi1():
    modes = 2
    omega = [2030.0, 1000.0]
    rotational = [15.0, 10.0, 7.0]
    zeta = zero_coriolis_modes(modes)
    phi3 = make_phi3(
        modes,
        {
            (0, 0, 0): 80.0,
            (0, 0, 1): 70.0,
            (0, 1, 1): 300.0,
            (1, 1, 1): -120.0,
        },
    )
    semi = make_semi_quartic(
        modes,
        {
            (0, 0, 0, 0): 400.0,
            (0, 0, 0, 1): 50.0,
            (0, 0, 1, 1): 180.0,
            (0, 1, 1, 1): -70.0,
            (1, 1, 1, 1): 250.0,
        },
    )
    return omega, rotational, zeta, phi3, semi


def fixture_fermi2():
    modes = 3
    omega = [2530.0, 1320.0, 1200.0]
    rotational = [20.0, 12.0, 8.0]
    zeta = zero_coriolis_modes(modes)
    phi3 = make_phi3(
        modes,
        {
            (0, 0, 0): 100.0,
            (0, 0, 1): 70.0,
            (0, 0, 2): -40.0,
            (0, 1, 1): 80.0,
            (0, 1, 2): 250.0,
            (0, 2, 2): 60.0,
            (1, 1, 1): -150.0,
            (1, 1, 2): 90.0,
            (1, 2, 2): -50.0,
            (2, 2, 2): 120.0,
        },
    )
    semi = make_semi_quartic(
        modes,
        {
            (0, 0, 0, 0): 350.0,
            (0, 0, 0, 1): 60.0,
            (0, 0, 0, 2): -30.0,
            (0, 0, 1, 1): 160.0,
            (0, 0, 1, 2): 45.0,
            (0, 0, 2, 2): -110.0,
            (0, 1, 1, 1): -40.0,
            (0, 1, 1, 2): 75.0,
            (0, 1, 2, 2): 85.0,
            (0, 2, 2, 2): 55.0,
            (1, 1, 1, 1): 420.0,
            (1, 1, 1, 2): -100.0,
            (1, 1, 2, 2): -150.0,
            (1, 2, 2, 2): 65.0,
            (2, 2, 2, 2): 310.0,
        },
    )
    return omega, rotational, zeta, phi3, semi


def fixture_dd11():
    modes = 2
    omega = [2000.0, 1980.0]
    rotational = [15.0, 10.0, 7.0]
    zeta = nonzero_coriolis_modes(modes)
    phi3 = make_phi3(
        modes,
        {
            (0, 0, 0): 200.0,
            (0, 0, 1): 120.0,
            (0, 1, 1): 90.0,
            (1, 1, 1): 180.0,
        },
    )
    semi = make_semi_quartic(
        modes,
        {
            (0, 0, 0, 0): 300.0,
            (0, 0, 0, 1): 300.0,
            (0, 0, 1, 1): 500.0,
            (0, 1, 1, 1): 250.0,
            (1, 1, 1, 1): 350.0,
        },
    )
    return omega, rotational, zeta, phi3, semi


def fixture_dd22():
    modes = 3
    omega = [2400.0, 2000.0, 1590.0]
    rotational = [20.0, 12.0, 8.0]
    zeta = zero_coriolis_modes(modes)
    phi3 = make_phi3(
        modes,
        {
            (0, 0, 0): 120.0,
            (0, 0, 1): 50.0,
            (0, 0, 2): -35.0,
            (0, 1, 1): 70.0,
            (0, 1, 2): 60.0,
            (0, 2, 2): -25.0,
            (1, 1, 1): -140.0,
            (1, 1, 2): 45.0,
            (1, 2, 2): 30.0,
            (2, 2, 2): 100.0,
        },
    )
    semi = make_semi_quartic(
        modes,
        {
            (0, 0, 0, 0): 350.0,
            (0, 0, 0, 1): 70.0,
            (0, 0, 0, 2): -20.0,
            (0, 0, 1, 1): 170.0,
            (0, 0, 1, 2): 40.0,
            (0, 0, 2, 2): -90.0,
            (0, 1, 1, 1): -50.0,
            (0, 1, 1, 2): 600.0,
            (0, 1, 2, 2): 80.0,
            (0, 2, 2, 2): 35.0,
            (1, 1, 1, 1): 400.0,
            (1, 1, 1, 2): -80.0,
            (1, 1, 2, 2): -130.0,
            (1, 2, 2, 2): 60.0,
            (2, 2, 2, 2): 300.0,
        },
    )
    return omega, rotational, zeta, phi3, semi


def fixture_combined():
    modes = 3
    omega = [2000.0, 1985.0, 1005.0]
    rotational = [18.0, 11.0, 7.5]
    zeta = nonzero_coriolis_modes(modes)
    phi3 = make_phi3(
        modes,
        {
            (0, 0, 0): 110.0,
            (0, 0, 1): 60.0,
            (0, 0, 2): 40.0,
            (0, 1, 1): 70.0,
            (0, 1, 2): 50.0,
            (0, 2, 2): 300.0,
            (1, 1, 1): -130.0,
            (1, 1, 2): -45.0,
            (1, 2, 2): 0.0,
            (2, 2, 2): 140.0,
        },
    )
    semi = make_semi_quartic(
        modes,
        {
            (0, 0, 0, 0): 360.0,
            (0, 0, 0, 1): 200.0,
            (0, 0, 0, 2): -30.0,
            (0, 0, 1, 1): 450.0,
            (0, 0, 1, 2): 40.0,
            (0, 0, 2, 2): -80.0,
            (0, 1, 1, 1): 220.0,
            (0, 1, 1, 2): 55.0,
            (0, 1, 2, 2): 70.0,
            (0, 2, 2, 2): 30.0,
            (1, 1, 1, 1): 380.0,
            (1, 1, 1, 2): -60.0,
            (1, 1, 2, 2): -120.0,
            (1, 2, 2, 2): 50.0,
            (2, 2, 2, 2): 280.0,
        },
    )
    return omega, rotational, zeta, phi3, semi


def print_case(name, result):
    print(f"== {name}")
    print(f"chi0 {result['chi0']:.15g}")
    print(f"zpe_harmonic {result['zpe_harmonic']:.15g}")
    print(f"zpe {result['zpe']:.15g}")
    print("chi")
    for row in result["chi"]:
        print("  " + " ".join(f"{value:.15g}" for value in row))
    for key in ("fundamentalsDeperturbed", "fundamentals",
                "overtonesDeperturbed", "overtones"):
        print(key + " " + " ".join(f"{value:.15g}" for value in result[key]))
    for key in ("combinationsDeperturbed", "combinations"):
        print(key)
        for row in result[key]:
            print("  " + " ".join(f"{value:.15g}" for value in row))
    print("resonances")
    for kind, left, right, gap, coupling, martin in result["resonances"]:
        print(f"  {kind} {left} {right} gap {gap:.12g} "
              f"coupling {coupling:.15g} martin {martin:.12g}")


def exact_ground_second_order(omega, phi3, semi):
    """Exact second-order perturbation correction to the ground energy.

    Built from dense oscillator-basis V3, V4 and H_Cor matrices. Transitions
    with a vanishing harmonic denominator are not resonant from the ground
    state for positive frequencies; any such term is skipped explicitly.
    """
    modes = len(omega)
    v3, v4, h_coriolis, energies, _ = build_fock(
        modes, 7, omega, phi3, semi, [0.0, 0.0, 0.0], np.zeros((3, modes, modes))
    )
    correction = float(v4[0, 0].real + h_coriolis[0, 0].real)
    for index in range(1, len(energies)):
        denominator = -energies[index]
        if abs(denominator) < 1e-9:
            continue
        correction += float(v3[index, 0] ** 2 / denominator)
    return correction


def exact_deperturbed_chi0(omega, phi3, semi, options=None):
    """The deperturbed chi0 from the exact ground-state perturbation sum."""
    result = vpt2(
        omega,
        [0.0, 0.0, 0.0],
        np.zeros((3, len(omega), len(omega))),
        phi3,
        semi,
        options,
    )
    chi = result["chi"]
    modes = len(omega)
    correction = exact_ground_second_order(omega, phi3, semi)
    exact = correction - 0.25 * sum(chi[i, i] for i in range(modes))
    exact -= 0.25 * sum(
        chi[i, j] for i in range(modes) for j in range(i + 1, modes)
    )
    return result["chi0"], float(exact), result


def fixture_exact_fermi1():
    modes = 2
    omega = [1950.0, 1000.0]
    phi3 = make_phi3(
        modes,
        {(0, 0, 0): 0.0, (0, 0, 1): 0.0, (0, 1, 1): 80.0, (1, 1, 1): 0.0},
    )
    semi = np.zeros(modes**3)
    return omega, phi3, semi


def fixture_exact_fermi2():
    modes = 3
    omega = [1950.0, 1100.0, 845.0]
    phi3 = make_phi3(
        modes,
        {
            (0, 0, 0): 0.0,
            (0, 0, 1): 0.0,
            (0, 0, 2): 0.0,
            (0, 1, 1): 0.0,
            (0, 1, 2): 80.0,
            (0, 2, 2): 0.0,
            (1, 1, 1): 0.0,
            (1, 1, 2): 0.0,
            (1, 2, 2): 0.0,
            (2, 2, 2): 0.0,
        },
    )
    semi = np.zeros(modes**3)
    return omega, phi3, semi


def main():
    fixtures = [
        ("nonlinear", fixture_nonlinear, {}),
        ("nonlinear_no_coriolis", fixture_nonlinear,
         {"rotational": [0.0, 0.0, 0.0]}),
        ("fermi1_deperturbed", fixture_fermi1, {}),
        ("fermi1_plain", fixture_fermi1, {"deperturbFermi": False}),
        ("fermi1_variational", fixture_fermi1, {"variational": True}),
        ("fermi2_deperturbed", fixture_fermi2, {}),
        ("fermi2_plain", fixture_fermi2, {"deperturbFermi": False}),
        ("fermi2_variational", fixture_fermi2, {"variational": True}),
        ("dd11_deperturbed", fixture_dd11, {}),
        ("dd11_variational", fixture_dd11, {"variational": True}),
        ("dd22_deperturbed", fixture_dd22, {}),
        ("dd22_variational", fixture_dd22, {"variational": True}),
        ("combined_deperturbed", fixture_combined, {}),
        ("combined_variational", fixture_combined, {"variational": True}),
        ("combined_fermi_only", fixture_combined,
         {"variational": True, "includeDarlingDennison": False}),
    ]
    for name, builder, extra in fixtures:
        omega, rotational, zeta, phi3, semi = builder()
        if "rotational" in extra:
            rotational = extra["rotational"]
            options = {}
        else:
            options = extra
        print_case(name, vpt2(omega, rotational, zeta, phi3, semi, options))
    for name, builder in (("exact_fermi1", fixture_exact_fermi1),
                          ("exact_fermi2", fixture_exact_fermi2)):
        omega, phi3, semi = builder()
        closed_form, exact, result = exact_deperturbed_chi0(omega, phi3, semi)
        print(f"== {name}")
        print(f"chi0_closed_form {closed_form:.15g}")
        print(f"chi0_exact {exact:.15g}")
        print(f"chi0_difference {closed_form - exact:.3e}")
        print(f"zpe {result['zpe']:.15g}")
        if abs(closed_form - exact) > 1e-10:
            raise SystemExit(f"{name}: deperturbed chi0 disagrees with exact sum")


if __name__ == "__main__":
    main()
