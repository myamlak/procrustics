#!/usr/bin/env python3
"""Independent RRHO reference values for the thermochemistry gates.

This script implements the rigid-rotor harmonic-oscillator partition functions
directly in SI units from the CODATA 2018 constants and prints the numbers the
C++ thermochemistry tests compare against. It shares no code with the library.

Run: python3 tests/thermochemistry_reference.py
"""

import math

# CODATA 2018 constants (same values as procrustics/thermochemistry.hpp).
HARTREE_TO_JOULES = 4.3597447222071e-18
PLANCK = 6.62607015e-34
SPEED_OF_LIGHT = 299792458.0
BOLTZMANN = 1.380649e-23
AVOGADRO = 6.02214076e23
ATOMIC_MASS_UNIT_KG = 1.66053906660e-27
ELECTRON_MASS_KG = 9.1093837015e-31
BOHR_IN_METRES = 5.29177210903e-11
GAS_CONSTANT = AVOGADRO * BOLTZMANN
WAVENUMBERS_PER_HARTREE = 219474.6313632
QUASI_RRHO_BAV = 1.0e-44


def thermo(atom_count, linear, total_mass_u, moments_au, frequencies_cm,
           energy=0.0, temperature=298.15, pressure=1.0e5, symmetry_number=1,
           electronic_degeneracy=1, quasi_rrho=False, quasi_rrho_cutoff=100.0):
    kT_joules = BOLTZMANN * temperature
    kT_hartree = kT_joules / HARTREE_TO_JOULES

    mass_kg = total_mass_u * ATOMIC_MASS_UNIT_KG
    volume = kT_joules / pressure
    q_trans = volume * (2.0 * math.pi * mass_kg * kT_joules / PLANCK**2) ** 1.5
    s_trans = math.log(q_trans) + 2.5

    moments_kg = [moment * ELECTRON_MASS_KG * BOHR_IN_METRES**2 for moment in moments_au]
    if atom_count == 1:
        s_rot = 0.0
        h_rot = 0.0
        cv_rot = 0.0
    elif linear:
        perpendicular = 0.5 * (moments_kg[0] + moments_kg[1])
        q_rot = (8.0 * math.pi**2 * perpendicular * kT_joules /
                 (symmetry_number * PLANCK**2))
        s_rot = 1.0 + math.log(q_rot)
        h_rot = kT_hartree
        cv_rot = GAS_CONSTANT
    else:
        q_rot = (math.sqrt(math.pi) / symmetry_number *
                 (8.0 * math.pi**2 * kT_joules / PLANCK**2) ** 1.5 *
                 math.sqrt(moments_kg[0] * moments_kg[1] * moments_kg[2]))
        s_rot = 1.5 + math.log(q_rot)
        h_rot = 1.5 * kT_hartree
        cv_rot = 1.5 * GAS_CONSTANT

    zero_point = 0.0
    h_vib = 0.0
    s_vib = 0.0
    cv_vib = 0.0
    for frequency_cm in frequencies_cm:
        frequency = frequency_cm / WAVENUMBERS_PER_HARTREE
        reduced = frequency / kT_hartree
        occupancy = math.exp(-reduced) / (1.0 - math.exp(-reduced))
        zero_point += 0.5 * frequency
        h_vib += frequency * (0.5 + occupancy)
        s_harmonic = reduced * occupancy - math.log(1.0 - math.exp(-reduced))
        cv_vib += reduced**2 * occupancy / (1.0 - math.exp(-reduced)) * GAS_CONSTANT
        if quasi_rrho:
            ratio = quasi_rrho_cutoff / frequency_cm
            weight = 1.0 / (1.0 + ratio**4)
            frequency_hz = frequency_cm * SPEED_OF_LIGHT * 100.0
            raw_moment = PLANCK / (8.0 * math.pi**2 * frequency_hz)
            moment = raw_moment * QUASI_RRHO_BAV / (raw_moment + QUASI_RRHO_BAV)
            s_free = 0.5 + 0.5 * math.log(
                8.0 * math.pi**3 * moment * kT_joules / PLANCK**2)
            s_vib += weight * s_harmonic + (1.0 - weight) * s_free
        else:
            s_vib += s_harmonic

    s_electronic = math.log(electronic_degeneracy)
    s_total = s_trans + s_rot + s_vib + s_electronic
    enthalpy = energy + 2.5 * kT_hartree + h_rot + h_vib
    return {
        "zero_point_energy": zero_point,
        "enthalpy": enthalpy,
        "internal_energy": enthalpy - kT_hartree,
        "gibbs_free_energy": enthalpy - kT_hartree * s_total,
        "entropy": GAS_CONSTANT * s_total,
        "translational_entropy": GAS_CONSTANT * s_trans,
        "rotational_entropy": GAS_CONSTANT * s_rot,
        "vibrational_entropy": GAS_CONSTANT * s_vib,
        "electronic_entropy": GAS_CONSTANT * s_electronic,
        "heat_capacity_cv": 1.5 * GAS_CONSTANT + cv_rot + cv_vib,
        "heat_capacity_cp": 1.5 * GAS_CONSTANT + cv_rot + cv_vib + GAS_CONSTANT,
    }


def print_case(name, values):
    print(name)
    for key, value in values.items():
        print(f"  {key:24s} {value:.17g}")


def main():
    mass_o = 15.99491461957
    mass_h = 1.00782503223
    mass_c = 12.0
    water_mass = 2.0 * mass_h + mass_o
    water_moments = [4000.0, 1800.0, 1200.0]

    print_case("water_rrho",
               thermo(3, False, water_mass, water_moments,
                      [3657.0, 1595.0, 3756.0], symmetry_number=2))
    print_case("water_low_rrho",
               thermo(3, False, water_mass, water_moments,
                      [80.0, 1595.0, 3657.0], symmetry_number=2))
    print_case("water_qrrho",
               thermo(3, False, water_mass, water_moments,
                      [80.0, 1595.0, 3657.0], symmetry_number=2,
                      quasi_rrho=True, quasi_rrho_cutoff=100.0))

    bond_bohr = 1.16e-10 / BOHR_IN_METRES
    moment = 2.0 * (mass_o * 1822.888486217313) * bond_bohr**2
    co2 = thermo(3, True, 2.0 * mass_o + mass_c, [moment, moment, 0.0],
                 [667.0, 667.0, 1333.0, 2349.0], symmetry_number=2)
    print_case("co2_linear", co2)
    print(f"  co2_janaf_difference     {co2['entropy'] - 213.79:.17g}")

    argon = thermo(1, False, 39.948, [0.0, 0.0, 0.0], [])
    print_case("argon", argon)
    print(f"  argon_janaf_difference   {argon['entropy'] - 154.845:.17g}")
    argon_atmosphere = thermo(1, False, 39.948, [0.0, 0.0, 0.0], [], pressure=101325.0)
    print(f"  argon_1bar_minus_1atm    "
          f"{argon['entropy'] - argon_atmosphere['entropy']:.17g}")
    print(f"  R_ln_1.01325             {GAS_CONSTANT * math.log(1.01325):.17g}")


if __name__ == "__main__":
    main()
