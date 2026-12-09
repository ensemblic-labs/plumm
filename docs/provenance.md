# Sources and provenance

The alanine PDB in `src/plumm/data/alanine-dipeptide.pdb` is copied unchanged
from `benchmark_systems/aladipep/system.pdb` in
[`hello-enhanced-sampling`](https://github.com/dlukauskis/hello-enhanced-sampling).
That repository is MIT licensed, copyright (c) Dominykas Lukauskis, with the same license text as this
repository. The PDB is tracked with Git LFS. The vacuum system setup and
zero-based torsion indices follow that repository's WT-MetaD example.

The OPES kernel compression, periodic merging, vectorised KDE evaluation and
incremental normalisation in `src/plumm/_opes_kernels.py` are adapted from
`opes/opes.py` in the MIT-licensed `hello-enhanced-sampling` repository above.
Its grid-cache error guard also informs `src/plumm/opes.py`. That source is
copyright (c) Dominykas Lukauskis. Default regularisation, initial weights and update
ordering follow PLUMED's OPES_METAD; see [OPES](opes.md).

The native table architecture is
inspired by [OpenMM's metadynamics implementation](https://github.com/openmm/openmm/blob/8.6.1/wrappers/python/openmm/app/metadynamics.py).
No PLUMED source is linked, bundled or required at runtime. The optional tests
invoke a separately installed PLUMED executable as an independent reference.

Interoperability specifications checked against PLUMED 2.10.1:

- [`METAD`](https://www.plumed.org/doc-v2.10/user-doc/html/_m_e_t_a_d.html):
  WT HILLS stores heights multiplied by gamma/(gamma-1).
- [`MetaD.cpp`](https://github.com/plumed/plumed2/blob/v2.10.1/src/bias/MetaD.cpp):
  field names, periodic metadata, step-zero behaviour, stretched Gaussian.
- [`Tools.h`](https://github.com/plumed/plumed2/blob/v2.10.1/src/tools/Tools.h):
  Gaussian cutoff q = 6.25, q = sum((s-center)/sigma)^2 / 2.
- [`OFile.cpp`](https://github.com/plumed/plumed2/blob/v2.10.1/src/tools/OFile.cpp)
  and [`Print.cpp`](https://github.com/plumed/plumed2/blob/v2.10.1/src/generic/Print.cpp):
  default HILLS numeric format `%23.16lg`; PRINT format ` %f`.
- [CVPack documentation](https://redesignscience.github.io/cvpack/latest/):
  CVs represented as OpenMM Force objects with units and periodic bounds.
- [`OPES_METAD`](https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__m_e_t_a_d.html)
  and [`OPESmetad.cpp`](https://github.com/plumed/plumed2/blob/v2.10.1/src/opes/OPESmetad.cpp):
  defaults, regularisation, kernel compression, weight statistics, normalisation,
  bandwidth rule, KERNELS schema and update timing. These are checked against
  an external PLUMED executable on prescribed CV paths.
- [`OPES_METAD_EXPLORE`](https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__m_e_t_a_d__e_x_p_l_o_r_e.html)
  and the EXPLORE branches of the same `OPESmetad.cpp`: unweighted KDE,
  counter-based normalisation and bandwidths, scaled input widths and bias
  prefactor. Free-energy scaling follows
  [`FES_from_State.py`](https://github.com/plumed/plumed2/blob/v2.10.1/user-doc/tutorials/others/opes-metad/FES_from_State.py).
- Adaptive sigma's online variance recurrence, warmup/gamma correction,
  additional-bias weighting and exclusion behavior follow `OPESmetad.cpp`.
  Update-window inclusivity follows `Action.cpp`. The tests compare these
  features together against PLUMED on prescribed periodic and nonperiodic paths.
- [`REWEIGHT_BIAS`](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_w_e_i_g_h_t__b_i_a_s.html):
  total-bias log weights for static/quasi-static trajectory reweighting. PLUMM's
  histogram implementation and contiguous-block jackknife are new NumPy code;
  log weights are independently compared against the PLUMED action.

The WT algorithm follows Barducci, Bussi & Parrinello,
[Physical Review Letters 100, 020603 (2008)](https://doi.org/10.1103/PhysRevLett.100.020603).
OPES follows Invernizzi & Parrinello,
[Journal of Physical Chemistry Letters 11, 2731–2736 (2020)](https://doi.org/10.1021/acs.jpclett.0c00497).

The OPES forces of the native backend reproduce PLUMED's kernel derivative, which
uses the cutoff-shifted kernel; the force tests compare them with PLUMED 2.9.4 and
2.10.1 executables.
