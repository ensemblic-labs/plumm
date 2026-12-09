"""Systems from GROMACS and Amber input files, set up as OpenMM would be and as the simulation's own settings ask.

from_gromacs(top, gro, mdp) reads the topology (.top and the .itp files it includes, found next to it or in
GROMACS's share/gromacs/top), the coordinates (.gro or .pdb) and the run parameters (.mdp); from_amber(prmtop,
inpcrd, mdin) reads the parameter/topology file, the coordinates and restart (ASCII or NetCDF; OpenMM's reader) and
the sander/pmemd input. Each returns a Setup: the Topology, System, positions, box and the dynamics' settings, with
integrator() and simulation() to run it. Without an mdp/mdin the settings are the arguments' (and the defaults of
Setup, and a dispersion correction); an argument always overrides the file.

GROMACS settings that map to OpenMM (others are ignored, or raise ValueError when they would change the physics):
  integrator md/md-vv/sd, dt, ref-t, tau-t (sd: friction 1/tau-t; md with a thermostat: LangevinMiddle with `friction`,
  default 1/ps; no thermostat: Verlet), pcoupl and ref-p (MonteCarloBarostat; isotropic only), constraints
  (none, h-bonds, all-bonds, h-angles), define (-DNAME[=value] for the topology), pbc, coulombtype (PME, P3M-AD and Ewald:
  PME; Cut-off and Reaction-Field: CutoffPeriodic), rvdw, vdw-modifier (potential-shift: none; force-switch and
  potential-switch: a potential switch from rvdw-switch), DispCorr, comm-mode, nsteps, gen-vel/gen-temp/gen-seed
  (the velocities' temperature and seed). The topology's [ position_restraints ] are applied where its #ifdef POSRES
  is on (define = -DPOSRES), towards the coordinates (or `reference`).
Amber (&cntrl): dt, temp0, ntt (3: Langevin with gamma_ln; 0: Verlet; 1 and 2: LangevinMiddle with `friction`), ntp
and pres0 (1: MonteCarloBarostat; 2 and 3 raise), ntc (1: none, 2: h-bonds, 3: all-bonds), cut, ntb (0: no
cut-off, 1 and 2: PME), igb (1: HCT, 2: OBC1, 5: OBC2, 7: GBn, 8: GBn2), nstlim, ig. ntr = 1 raises.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np
import openmm as mm
from openmm import app, unit
from openmm.app.gromacstopfile import _replace_defines

__all__ = ["Setup", "from_gromacs", "from_amber", "read_mdp", "read_mdin", "whole_molecules"]

_CONSTRAINTS = {"none": None, "h-bonds": app.HBonds, "all-bonds": app.AllBonds, "h-angles": app.HAngles}
_IMPLICIT = {1: app.HCT, 2: app.OBC1, 5: app.OBC2, 7: app.GBn, 8: app.GBn2}


@dataclass
class Setup:
    """A system and how to run it.

    topology, system, positions (nm), box (the periodic box vectors in nm, or None), velocities (nm/ps, or None),
    temperature (K), timestep (ps), friction (1/ps; None: Verlet, no thermostat), pressure (bar, or None: constant
    volume; the barostat is already in `system`), steps (the file's step count, or None), seed (or None) and notes:
    the settings that PLUMM or OpenMM treats differently from the program the files are for.
    """
    topology: app.Topology
    system: mm.System
    positions: unit.Quantity
    box: unit.Quantity = None
    velocities: unit.Quantity = None
    temperature: float = 300.0
    timestep: float = 0.004
    friction: float = 1.0
    pressure: float = None
    steps: int = None
    seed: int = None
    notes: list = field(default_factory=list)

    def integrator(self, seed=None):
        """LangevinMiddleIntegrator at the temperature, friction and timestep (VerletIntegrator without friction)."""
        if self.friction:
            integrator = mm.LangevinMiddleIntegrator(self.temperature*unit.kelvin, self.friction/unit.picosecond,
                                                     self.timestep*unit.picosecond)
            seed = self.seed if seed is None else seed
            if seed is not None:
                integrator.setRandomNumberSeed(seed)
            return integrator
        return mm.VerletIntegrator(self.timestep*unit.picosecond)

    def simulation(self, platform=None, properties=None, seed=None, velocities=True, tolerance=1e-6):
        """An app.Simulation with the positions, box and (the file's, or else thermal) velocities; the constraints
        applied. `seed` seeds the integrator and the thermal velocities."""
        seed = self.seed if seed is None else seed
        simulation = app.Simulation(self.topology, self.system, self.integrator(seed),
                                    mm.Platform.getPlatformByName(platform) if isinstance(platform, str) else platform,
                                    properties or {})
        if self.box is not None:
            simulation.context.setPeriodicBoxVectors(*self.box)
        simulation.context.setPositions(self.positions)
        simulation.context.applyConstraints(tolerance)
        if velocities:
            if self.velocities is not None:
                simulation.context.setVelocities(self.velocities)
            else:
                simulation.context.setVelocitiesToTemperature(self.temperature*unit.kelvin,
                                                              seed if seed is not None else 0)
        return simulation

    def minimize(self, platform=None, properties=None, tolerance=10.0, max_iterations=0):
        """Minimize the energy (tolerance in kJ/mol/nm; 0 iterations: until converged) and keep the minimized
        positions in self.positions. Returns the potential energy in kJ/mol after minimization."""
        simulation = app.Simulation(self.topology, self.system, mm.VerletIntegrator(0.001),
                                    mm.Platform.getPlatformByName(platform) if isinstance(platform, str) else platform,
                                    properties or {})
        if self.box is not None:
            simulation.context.setPeriodicBoxVectors(*self.box)
        simulation.context.setPositions(self.positions)
        simulation.minimizeEnergy(tolerance=tolerance*unit.kilojoule_per_mole/unit.nanometer,
                                  maxIterations=max_iterations)
        state = simulation.context.getState(getPositions=True, getEnergy=True)
        self.positions = state.getPositions(asNumpy=True)
        return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    def save_pdb(self, path):
        """Write the topology, positions and box to a PDB file."""
        if self.box is not None:
            self.topology.setPeriodicBoxVectors(self.box)
        with open(path, "w") as handle:
            app.PDBFile.writeFile(self.topology, self.positions, handle, keepIds=True)

    def copy(self):
        """A Setup with its own System (a Force, a CV or a bias belongs to one System: one per replica)."""
        copy = Setup(**{**self.__dict__, "system": mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(self.system)),
                        "notes": list(self.notes)})
        return copy


# ---------------------------------------------------------------------------------------------------------------
# Parameter files


def read_mdp(path):
    """A GROMACS .mdp as {key: value}: keys in lower case with "_" as "-", comments (;) removed."""
    options = {}
    for line in Path(path).read_text().splitlines():
        line = line.split(";")[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            key = key.strip().lower().replace("_", "-")
            if key:
                options[key] = value.strip()
    return options


def read_mdin(path):
    """The &cntrl namelist of a sander/pmemd input as {key: value} with numbers converted and keys in lower case."""
    text = "\n".join(line.split("!")[0] for line in Path(path).read_text().splitlines())
    match = re.search(r"&cntrl(.*?)(?:^\s*/|&end|\n\s*/\s*$)", text, flags=re.S | re.I | re.M)
    if not match:
        raise ValueError(f"no &cntrl namelist in {path}")
    options = {}
    for key, value in re.findall(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|[^,\s]+)", match[1]):
        value = value.strip("'\"")
        for convert in (int, float):
            try:
                value = convert(value.replace("d", "e").replace("D", "E") if convert is float else value)
                break
            except ValueError:
                pass
        options[key.lower()] = value
    return options


def _number(options, key, default=None, convert=float):
    value = options.get(key)
    if value is None or value == "":
        return default
    return convert(value.split()[0]) if isinstance(value, str) else convert(value)


# ---------------------------------------------------------------------------------------------------------------
# Geometry


def whole_molecules(topology, positions, box):
    """Positions (a numpy array in nm) with every molecule made whole along its bonds (minimum images; any box)."""
    x = np.array(positions.value_in_unit(unit.nanometer) if hasattr(positions, "value_in_unit") else positions,
                 dtype=float)
    vectors = np.array(box.value_in_unit(unit.nanometer) if hasattr(box, "value_in_unit") else box, dtype=float)
    inverse = np.linalg.inv(vectors)
    neighbours = [[] for _ in range(len(x))]
    for a, b in topology.bonds():
        neighbours[a.index].append(b.index)
        neighbours[b.index].append(a.index)
    seen = np.zeros(len(x), dtype=bool)
    for start in range(len(x)):
        if seen[start]:
            continue
        seen[start] = True
        queue = deque([start])
        while queue:
            i = queue.popleft()
            for j in neighbours[i]:
                if not seen[j]:
                    d = x[j]-x[i]
                    x[j] = x[i]+d-np.round(d@inverse)@vectors
                    seen[j] = True
                    queue.append(j)
    return x


def _pdb_coordinates(path):
    """(positions in nm, box vectors in nm or None) from a PDB's fixed columns (app.PDBFile drops some waters)."""
    x, box = [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("CRYST1"):
            a, b, c, alpha, beta, gamma = [float(line[start:stop]) for start, stop in
                                           ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))]
            vectors = mm.Vec3(a/10, 0, 0), mm.Vec3(0, b/10, 0), mm.Vec3(0, 0, c/10)
            if (alpha, beta, gamma) != (90, 90, 90):
                vectors = app.internal.unitcell.computePeriodicBoxVectors(a/10, b/10, c/10,
                                                                          *np.radians((alpha, beta, gamma)))
            box = np.array([[v[0], v[1], v[2]] for v in vectors])
        elif line.startswith(("ATOM", "HETATM")):
            x.append([float(line[30+8*k:38+8*k])/10 for k in range(3)])
    return np.array(x), box


# ---------------------------------------------------------------------------------------------------------------
# GROMACS


class _TopFile(app.GromacsTopFile):
    """GromacsTopFile that also keeps each molecule type's [ position_restraints ] (OpenMM ignores them)."""

    def _processLine(self, line, file):
        stripped = line.split(";")[0].strip()
        if (self._currentCategory == "position_restraints" and stripped and stripped[0] not in "[#*" and
                all(self._ifStack)):
            if not hasattr(self, "_posres"):
                self._posres = {}
            self._posres.setdefault(self._currentMoleculeType.name, []).append(
                _replace_defines(stripped, self._defines).split())
        else:
            super()._processLine(line, file)

    def position_restraints(self):
        """[(0-based atom, (kx, ky, kz) in kJ/mol/nm^2)] for the molecules of [ molecules ], in order."""
        found, offset = [], 0
        for name, count in self._molecules:
            for _ in range(count):
                for fields in getattr(self, "_posres", {}).get(name, []):
                    if int(fields[1]) != 1:
                        raise ValueError(f"position restraint function {fields[1]} is not supported")
                    k = [float(v) for v in fields[2:5]]
                    found.append((offset+int(fields[0])-1, tuple(k if len(k) == 3 else k*3)))
                offset += len(self._moleculeTypes[name].atoms)
        return found


def _defines(text):
    result = {}
    for item in (text or "").split():
        if item.startswith("-D"):
            name, _, value = item[2:].partition("=")
            result[name] = value or "1"
    return result


def from_gromacs(top, coordinates=None, mdp=None, *, include_dir=None, defines=None, reference=None,
                 make_whole=True, barostat=True, temperature=None, timestep=None, friction=None, pressure=None,
                 cutoff=None, constraints=None, hydrogen_mass=None, ewald_tolerance=5e-4, barostat_interval=25,
                 seed=None):
    """A Setup from a GROMACS .top, coordinates (.gro or .pdb) and .mdp; the options override the .mdp.

    include_dir   GROMACS's share/gromacs/top for the force field files (default: OpenMM's search)
    defines       preprocessor definitions for the topology, with those of the mdp's `define`
    reference     coordinates (.gro/.pdb) for the position restraints (default: the positions; the mdp's
                  refcoord-scaling is not applied)
    make_whole    make molecules whole across the periodic boundary (GROMACS writes wrapped coordinates)
    barostat      False omits the MonteCarloBarostat that pressure coupling asks for
    temperature, timestep (ps), friction (1/ps), pressure (bar), cutoff (nm), constraints ("none", "h-bonds",
    "all-bonds", "h-angles"), seed
    ewald_tolerance  OpenMM's ewaldErrorTolerance (GROMACS's ewald-rtol is a different measure)
    """
    options = read_mdp(mdp) if mdp else {}
    notes = []
    top = Path(top)
    positions, box = _gromacs_coordinates(coordinates) if coordinates else (None, None)
    if box is not None and not np.any(np.diag(box)):
        box = None
    periodic = (options.get("pbc", "xyz").lower() != "no") and box is not None
    boxVectors = [mm.Vec3(*v) for v in box] if periodic else None
    parsed = _TopFile(str(top), periodicBoxVectors=boxVectors, includeDir=None if include_dir is None else str(include_dir),
                      defines={**_defines(options.get("define")), **(defines or {})})
    topology = parsed.topology
    if positions is not None and len(positions) != topology.getNumAtoms():
        raise ValueError(f"{coordinates} has {len(positions)} atoms, the topology {topology.getNumAtoms()}")
    if positions is not None and periodic and make_whole:
        positions = whole_molecules(topology, positions, box)

    # Nonbonded interactions
    # grompp's default is a plain cut-off; without an .mdp, PME.
    coulomb = options.get("coulombtype", "cut-off" if options else "pme").lower()
    if not periodic:
        method = app.NoCutoff
    elif coulomb in ("pme", "p3m-ad", "ewald", "pme-switch", "pme-user", "pme-user-switch"):
        method = app.PME
    elif coulomb in ("cut-off", "reaction-field", "generalized-reaction-field"):
        method = app.CutoffPeriodic
        notes.append(f"coulombtype {coulomb}: OpenMM's reaction field")
    else:
        raise ValueError(f"coulombtype {coulomb} is not supported")
    rvdw, rcoulomb = _number(options, "rvdw"), _number(options, "rcoulomb")
    radius = cutoff if cutoff is not None else rvdw if rvdw is not None else rcoulomb if rcoulomb is not None else 1.0
    if cutoff is None and rvdw is not None and rcoulomb is not None and abs(rvdw-rcoulomb) > 1e-9:
        notes.append(f"rcoulomb {rcoulomb} nm differs from rvdw {rvdw} nm: OpenMM's one cut-off is rvdw")
    modifier = options.get("vdw-modifier", options.get("vdwtype", "potential-shift")).lower()
    switch = None
    if modifier in ("force-switch", "potential-switch", "switch", "shift"):
        switch = _number(options, "rvdw-switch", 0.0)
        if modifier in ("force-switch", "shift"):
            notes.append(f"vdw-modifier {modifier}: OpenMM's potential switch")
    elif modifier not in ("potential-shift", "potential-shift-verlet", "none", "cut-off"):
        raise ValueError(f"vdw-modifier {modifier} is not supported")

    # Constraints
    dt = timestep if timestep is not None else _number(options, "dt", 0.001 if options else 0.004)
    kind = constraints or options.get("constraints", "none" if options else "h-bonds").lower()
    if dt >= 0.004 and kind == "none":
        raise ValueError("A timestep of 4 fs or longer requires hydrogen bond constraints")
    if kind not in _CONSTRAINTS:
        raise ValueError(f"constraints {kind} is not supported")
    rigid = "FLEXIBLE" not in _defines(options.get("define")) and "FLEXIBLE" not in (defines or {})
    if dt >= 0.004 and hydrogen_mass is not None and hydrogen_mass <= 1.5:
        raise ValueError("A timestep of 4 fs or longer requires hydrogen mass repartitioning")
    mass_value = hydrogen_mass if hydrogen_mass is not None else (3.0 if dt >= 0.004 else None)
    mass = mass_value*unit.amu if mass_value else None
    remove_cm = options.get("comm-mode", "linear").lower() != "none"
    system = parsed.createSystem(nonbondedMethod=method, nonbondedCutoff=radius*unit.nanometer,
                                 constraints=_CONSTRAINTS[kind], rigidWater=rigid,
                                 ewaldErrorTolerance=ewald_tolerance, removeCMMotion=remove_cm, hydrogenMass=mass,
                                 switchDistance=switch*unit.nanometer if switch is not None else None,
                                 useDispersionCorrection=options.get("dispcorr", "no" if options else "yes").lower() != "no")
    if periodic:
        system.setDefaultPeriodicBoxVectors(*boxVectors)

    # Position restraints
    restraints = parsed.position_restraints()
    if restraints:
        if positions is None:
            raise ValueError("position restraints need coordinates")
        anchor = positions
        if reference is not None:
            anchor, _ = _gromacs_coordinates(reference)
            if len(anchor) != len(positions):
                raise ValueError(f"{reference} has {len(anchor)} atoms, the topology {len(positions)}")
            anchor = whole_molecules(topology, anchor, box) if periodic and make_whole else anchor
        force = mm.CustomExternalForce("0.5*(kx*(x-x0)^2+ky*(y-y0)^2+kz*(z-z0)^2)")
        force.setName("position restraints")
        for name in ("kx", "ky", "kz", "x0", "y0", "z0"):
            force.addPerParticleParameter(name)
        for atom, k in restraints:
            force.addParticle(atom, [*k, *anchor[atom]])
        system.addForce(force)
        if periodic and options.get("refcoord-scaling", "no").lower() != "no":
            notes.append("refcoord-scaling is ignored: the restraint reference does not move with the box")

    # Dynamics
    t = temperature if temperature is not None else _reference_temperature(options)
    if t is None:
        t = 300.0
        if options:
            notes.append("no ref-t: 300 K")
    integrator = options.get("integrator", "md").lower()
    if integrator not in ("md", "md-vv", "md-vv-avek", "sd"):
        raise ValueError(f"integrator {integrator} is not supported")
    thermostat = options.get("tcoupl", "no").lower() not in ("no", "") or integrator == "sd" or not options
    gamma = friction
    if gamma is None:
        if integrator == "sd":
            tau = _number(options, "tau-t", 1.0)
            gamma = 1/tau
        elif thermostat:
            gamma = 1.0
            if options:
                notes.append(f"tcoupl {options['tcoupl']}: LangevinMiddle with friction 1/ps")
        else:
            gamma = 0.0
    bar = pressure if pressure is not None else None
    if bar is None and options.get("pcoupl", "no").lower() not in ("no", ""):
        coupling = options.get("pcoupltype", "isotropic").lower()
        if coupling != "isotropic" and barostat:
            raise ValueError(f"pcoupltype {coupling} is not supported (isotropic only)")
        bar = _number(options, "ref-p", 1.0)
        notes.append(f"pcoupl {options['pcoupl']}: MonteCarloBarostat every {barostat_interval} steps")
    if bar is not None and barostat:
        if not periodic:
            raise ValueError("pressure coupling needs a periodic box")
        system.addForce(mm.MonteCarloBarostat(bar*unit.bar, t*unit.kelvin, barostat_interval))
    elif bar is not None:
        bar = None
    if seed is None and _number(options, "gen-seed", -1, int) >= 0:
        seed = _number(options, "gen-seed", -1, int)
    return Setup(topology, system, None if positions is None else positions*unit.nanometer,
                 None if not periodic else box*unit.nanometer, None, t, dt, gamma, bar,
                 _number(options, "nsteps", None, int), seed, notes)


def _reference_temperature(options):
    values = options.get("ref-t", "").split()
    if not values:
        return None
    if len({float(v) for v in values}) > 1:
        raise ValueError(f"ref-t has several temperatures ({options['ref-t']}); pass temperature=")
    return float(values[0])


def _gromacs_coordinates(path):
    """(positions in nm, box vectors in nm or None) from a .gro or .pdb."""
    path = Path(path)
    if path.suffix.lower() == ".gro":
        gro = app.GromacsGroFile(str(path))
        x = np.array(gro.getPositions().value_in_unit(unit.nanometer))
        box = np.array(gro.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
        return x, box
    if path.suffix.lower() == ".pdb":
        return _pdb_coordinates(path)
    raise ValueError(f"unsupported coordinate file {path} (.gro or .pdb)")


# ---------------------------------------------------------------------------------------------------------------
# Amber


def from_amber(prmtop, coordinates=None, mdin=None, *, make_whole=False, barostat=True, temperature=None,
               timestep=None, friction=None, pressure=None, cutoff=None, constraints=None, hydrogen_mass=None,
               ewald_tolerance=5e-4, barostat_interval=25, seed=None):
    """A Setup from an Amber prmtop (parm7), coordinates (inpcrd, rst7: ASCII or NetCDF) and a sander/pmemd mdin;
    the options override the mdin (as for from_gromacs).

    Without an mdin: PME at 1 nm if there is a periodic box and no cut-off otherwise, constraints on bonds to
    hydrogen, 4 fs with hydrogen mass repartitioning, 300 K and 1/ps friction.
    """
    cntrl = read_mdin(mdin) if mdin else {}
    notes = []
    if cntrl.get("ntr", 0) == 1:
        raise ValueError("ntr = 1 (restraintmask) is not supported")
    parm = app.AmberPrmtopFile(str(prmtop))
    positions = velocities = box = None
    if coordinates is not None:
        crd = app.AmberInpcrdFile(str(coordinates))
        positions = crd.getPositions(asNumpy=True)
        velocities = crd.getVelocities(asNumpy=True) if crd.velocities is not None else None
        if crd.boxVectors is not None:
            box = crd.getBoxVectors(asNumpy=True)
            parm.topology.setPeriodicBoxVectors(box)
        if positions.shape[0] != parm.topology.getNumAtoms():
            raise ValueError(f"{coordinates} has {positions.shape[0]} atoms, the topology "
                             f"{parm.topology.getNumAtoms()}")
    if box is None and parm.topology.getPeriodicBoxVectors() is not None:
        box = parm.topology.getPeriodicBoxVectors()
    box_nm = None if box is None else np.array(box.value_in_unit(unit.nanometer)) if hasattr(box, "value_in_unit") \
        else np.array([[v.value_in_unit(unit.nanometer) for v in row] for row in box])
    ntb = cntrl.get("ntb", 1 if box_nm is not None else 0)
    igb = cntrl.get("igb", 0)
    if ntb and box_nm is None:
        raise ValueError("the mdin has a periodic box (ntb) but the files have none")
    implicit = None
    if igb:
        if igb not in _IMPLICIT:
            raise ValueError(f"igb = {igb} is not supported")
        implicit = _IMPLICIT[igb]
    # sander/pmemd's default cut is 8 Å with a periodic box; without an mdin, 1 nm.
    radius = cutoff if cutoff is not None else cntrl["cut"]/10 if "cut" in cntrl else 0.8 if cntrl else 1.0
    method = app.PME if ntb else app.NoCutoff
    ntc = cntrl.get("ntc", 2 if not cntrl else 1)
    kind = constraints or {1: "none", 2: "h-bonds", 3: "all-bonds"}.get(ntc)
    if kind is None:
        raise ValueError(f"ntc = {ntc} is not supported")
    if make_whole and box_nm is not None and positions is not None:
        positions = whole_molecules(parm.topology, positions, box_nm)*unit.nanometer
    dt = timestep if timestep is not None else float(cntrl.get("dt", 0.001 if cntrl else 0.004))
    if dt >= 0.004 and kind == "none":
        raise ValueError("A timestep of 4 fs or longer requires hydrogen bond constraints")
    if dt >= 0.004 and hydrogen_mass is not None and hydrogen_mass <= 1.5:
        raise ValueError("A timestep of 4 fs or longer requires hydrogen mass repartitioning")
    mass_value = hydrogen_mass if hydrogen_mass is not None else (3.0 if dt >= 0.004 else None)
    mass = mass_value*unit.amu if mass_value else None
    system = parm.createSystem(nonbondedMethod=method, nonbondedCutoff=radius*unit.nanometer,
                               constraints=_CONSTRAINTS[kind], rigidWater=True, implicitSolvent=implicit,
                               ewaldErrorTolerance=ewald_tolerance, hydrogenMass=mass)
    if box_nm is not None and ntb:
        system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box_nm])
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                force.setUseDispersionCorrection(True)

    t = temperature if temperature is not None else float(cntrl.get("temp0", 300.0))
    ntt = cntrl.get("ntt", 3 if not cntrl else 0)
    gamma = friction
    if gamma is None:
        if ntt == 3:
            gamma = float(cntrl.get("gamma_ln", 0.0 if cntrl else 1.0))
            if gamma == 0:
                notes.append("ntt = 3 with gamma_ln = 0 (Amber's default): no friction, a VerletIntegrator")
        elif ntt in (1, 2):
            gamma = 1.0
            notes.append(f"ntt = {ntt}: LangevinMiddle with friction 1/ps")
        else:
            gamma = 0.0
    bar = pressure
    ntp = cntrl.get("ntp", 0)
    if bar is None and ntp:
        if ntp != 1:
            if barostat:
                raise ValueError(f"ntp = {ntp} is not supported (isotropic scaling only)")
        else:
            bar = float(cntrl.get("pres0", 1.0))
            notes.append(f"ntp = 1: MonteCarloBarostat every {barostat_interval} steps")
    if bar is not None and barostat:
        if box_nm is None:
            raise ValueError("pressure coupling needs a periodic box")
        system.addForce(mm.MonteCarloBarostat(bar*unit.bar, t*unit.kelvin, barostat_interval))
    elif bar is not None:
        bar = None
    if seed is None and isinstance(cntrl.get("ig"), int) and cntrl["ig"] > 0:
        seed = cntrl["ig"]
    return Setup(parm.topology, system, positions, None if box_nm is None else box_nm*unit.nanometer, velocities, t,
                 dt, gamma, bar, cntrl.get("nstlim"), seed, notes)
