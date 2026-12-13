# procrustics {#mainpage}

A standalone C++23 library for molecular geometry optimisation and vibrational
analysis: coordinates, minimisers, finite-difference surfaces,
transition-state searches, thermochemistry and vibrational perturbation
theory.

The library is independent of any electronic-structure program. It knows
only the surface seam declared here: a caller supplies energies, gradients
and Hessians at Cartesian geometries through a `procrustics::Surface`, and
every algorithm in the library works over that seam. A program that computes
those quantities adapts itself in one thin class; the library never depends
on it.

Units and layout are fixed at every entry point: Cartesian coordinates in
Bohr, energies in Hartree, atom-major ordering (entry 3*i + d is direction d
of atom i), and the caller's atom order is never permuted.

## Groups

@defgroup procrustics-core Core interface
@brief Error-as-value status, request masks and the surface seam.

@defgroup procrustics-coordinates Internal coordinates
@brief Redundant primitive internal coordinates, the B matrix, the metric and
the back-transformation.

@defgroup procrustics-optimizer Geometry optimisation
@brief The minimiser, its convergence profiles and its result records.

## Versioning

Semantic Versioning, with the version identifier in `CMakeLists.txt` and the
`Doxyfile`, checked for agreement in CI. Within a major version the public
signatures, units and conventions are stable; an incompatible change is a
minor bump in 0.x with a migration note.
