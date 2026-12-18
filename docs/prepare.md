# Building a system from a PDB

```python
import plumm

setup = plumm.from_pdb("protein.pdb", ligands=["ligand.sdf"], ph=7.4, box_shape="dodecahedron", padding=1.0)
setup.minimize("CUDA")                       # not done by from_pdb
simulation = setup.simulation("CUDA", {"Precision": "mixed"}, seed=1)
setup.save_pdb("system.pdb")
```

`from_pdb` returns the `Setup` of [the GROMACS and Amber loaders](inputs.md), so `read_plumed` and the rest apply.
Replicas need one System each: `setup.copy()`.

## Steps

1. **Protein.** PDBFixer reads the PDB; non-standard residues become their standard parents, waters and heterogens are
   removed (except structural metal ions listed in `keep_heterogens`: `"ZN"`, `"MG"`, `"CA"`), hydrogens are removed
   (they are assigned again) and the missing heavy atoms of the residues are built. Missing residues (REMARK 465) are
   not built, unless `add_missing_residues=True`: the chain is broken there.
2. **Caps and cyclic peptides.** Each linear chain end, and each side of a break (a C-N distance over 0.2 nm), gets ACE
   or NME (`cap=True`), unless the PDB already has one. The cap heavy atoms are built on the terminal residue's backbone
   in a trans peptide bond (the NME N opposite the terminal carbonyl O; the ACE torsion about the new bond is a fixed
   choice): minimize before dynamics. OXT is removed. Closed head-to-tail macrocyclic chains (`||C_last - N_first|| <
   0.22 nm`, or selected via `cyclic_chains`) skip ACE/NME capping and OXT addition, and receive an explicit
   `C_last`–`N_first` peptide bond so Amber assigns internal residue templates and backbone torsions across the ring
   closure (`cyclic_chains=False` disables auto-detection).
3. **Protonation and metal coordination.** `Modeller.addHydrogens` at `ph` (default 7.4). `ph_method="simple"` uses
   OpenMM's rule: the same state for every residue of a type (ASP, GLU, LYS, HIS, CYS by their standard pKa);
   `ph_method="propka"` uses PROPKA's pKa for each ASP, GLU, LYS and HIS in its environment (ASH, GLH, LYN, HIP where
   the pKa puts it off the standard state). Disulfide bonds are detected from the SG-SG distance. When structural metal
   ions are kept (`keep_heterogens`), non-disulfide CYS with `SG` within 0.26 nm of `ZN` receive the deprotonated Amber
   `CYM` template, and HIS with `ND1` or `NE2` within the metal coordination cutoff (0.26 nm for `ZN`/`MG`, 0.28 nm for
   `CA`) receive `HIE` or `HID` leaving the metal-bound nitrogen unprotonated. Metal ions are parameterized with the
   water-model-matched Amber ion parameters; optional harmonic coordination restraints (`metal_restraints=True`, default
   1000 kJ/mol/nm² at the input metal–donor distance; pass a float or `False` to configure or disable) are added as a
   periodic `HarmonicBondForce` without nonbonded exclusions.
4. **Ligands.** Each SDF (all of its molecules) is read by the OpenFF toolkit and must have its atoms assigned: hydrogens
   and a 3D conformer, in the protein's frame; its coordinates are used as they are. Partial charges come from
   **OpenFF NAGL** (`charge_model`, default `openff-gnn-am1bcc-1.0.0.pt`): a graph neural network that reproduces
   AM1-BCC charges in milliseconds, with no quantum calculation or conformer search. Parameters: the Open Force Field
   SMIRNOFF force field `ligand_forcefield` (default `openff-2.2.1`, Sage 2.2.1; `openff-2.3.0` is installed with current
   openff-forcefields) through openmmforcefields. Force fields with virtual sites (halogens in Sage 2.2) give those sites
   their own charges, as the force field says, and OpenFF warns that the preset charges are then adjusted.
5. **Solvent.** `Modeller.addSolvent` with a `box_shape` of "dodecahedron" (rhombic, 71 % of a cube's volume for the same
   distance), "octahedron" (truncated) or "cube", `padding` nm between the solute and the box's edge (GROMACS's
   `editconf -d`: the solute is at least 2 * padding from its periodic images), neutralizing ions and `ionic_strength`
   (0.15 M) of NaCl (`positive_ion`, `negative_ion`).
6. **System.** `protein_forcefield` "amber14" (ff14SB) or "amber19" (ff19SB) with `water_model` "tip3p", "tip3pfb", "spce",
   "tip4pew" or "opc"; PME at `cutoff` (1 nm), constraints on bonds to hydrogen, rigid water, `hydrogen_mass` for
   repartitioning, a MonteCarloBarostat at `pressure`, LangevinMiddle at `temperature` and `friction`. Water models
   other than TIP3P/TIP3P-FB are not what ff14SB and Sage were fitted with.

`setup.notes` records the choices made.

## Dependencies

`pdbfixer`, `openmmforcefields`, `openff-toolkit-base`, `openff-nagl`, `rdkit` and, for `ph_method="propka"`, `propka`,
from conda-forge (the OpenFF packages are not on PyPI): `conda install -c conda-forge pdbfixer openmmforcefields
openff-toolkit-base openff-nagl rdkit propka`. Without them `from_pdb` raises ImportError naming the missing package;
the rest of PLUMM does not need them.

## Not covered

Non-metal cofactors, lipids and glycans of the PDB (heterogens outside `keep_heterogens` are removed; add a cofactor as
an SDF ligand), modified residues without a standard parent, ligands without hydrogens or coordinates, and a pKa for
the ligand: its protonation state is the SDF's.
