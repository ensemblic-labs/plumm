# Patches to cuPotential's OpenMM plugin

`Dockerfile.cupotential` builds NVIDIA cuPotential's OpenMM plugin (`plugins/openmm` of
[NVIDIA/cuPotential](https://github.com/NVIDIA/cuPotential), Apache 2.0) from source at the tag in
`CUPOTENTIAL_TAG` and applies every `*.patch` here first, with `git apply` at the repository's root. They change the
plugin's source only; cuPotential's runtime library (`libcupo`, NVIDIA proprietary) is the release's, unchanged.

## device-energy.patch (v0.3.5)

Without the patch, cuPotential's `NonbondedForce` returns its energy to OpenMM as a host value: when a force
evaluation asks for the energy, the plugin copies it from the device and waits for its stream (`readEnergy`, from the
post-computation `finishPendingEnergy`). The patch adds it to element 0 of OpenMM's energy buffer on the device
instead, as OpenMM's own forces do, and returns only the host-side corrections (lattice-sum, dispersion, cutoff and
tail terms, which depend on the box volume alone). OpenMM's total is the same; what changes is that the host does
not wait for the GPU.

This is for PLUMM's `OPESExpanded` (`backend="device"`): the expanded bias evaluates the System's forces with their
energy every step, in an inner Context whose energy it reduces on the device. `CUPO_PLUGIN_DEVICE_ENERGY=0` selects
the host readback.

With the patch on and off, the energies and forces of a solvated protein–ligand system agree to the last digit, and
OneOPES replicas start from identical energies, each bias's included.
