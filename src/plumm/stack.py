"""Several driving biases on one Simulation, as several bias actions in one plumed.dat."""

import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

import openmm as mm

from ._driver import drive
from ._grid import _rounding_swaps
from ._restore import has_barostat, rebuild_context_from_state


class BiasStack:
    """Drive one Simulation with several PLUMM biases at once.

    ``biases`` (Metadynamics, OPES, OPESExplore, OPESExpanded) are built on the
    same System, each with its own CVs, schedule and outputs. ``step``
    integrates to the next event of any of them; there, each bias due
    processes its events in list order, as PLUMED updates its actions in input
    order once all of them have been calculated. Every bias sees only its own
    energy, as in PLUMED (OPES's ``extra_biases`` aside), and the forces of all
    act together.

    A BiasStack can be a replica's bias in ReplicaExchange. Advance it only
    through ``step``: its biases must not be stepped individually.
    """

    def __init__(self, biases):
        self.biases = list(biases)
        if not self.biases:
            raise ValueError("Give at least one bias")
        for bias in self.biases:
            if not hasattr(bias, "_drive_begin"):
                raise TypeError(f"{type(bias).__name__} cannot be stacked "
                                "(Metadynamics, OPES, OPESExplore and OPESExpanded can)")
            if getattr(bias, "_walkers", None) is not None:
                raise ValueError("A stacked bias cannot also belong to MultipleWalkers")
        if len({id(bias) for bias in self.biases}) != len(self.biases):
            raise ValueError("Each bias may appear once")
        if len({id(bias._system) for bias in self.biases}) != 1:
            raise ValueError("Every bias must be built on the same System")
        directories = [Path(b.output_dir).resolve() for b in self.biases if b.output_dir is not None]
        if len(set(directories)) != len(directories):
            raise ValueError("Each bias needs its own output_dir")
        if any(bias._stack is not None for bias in self.biases):
            raise ValueError("A bias can belong to one BiasStack")
        self._system = self.biases[0]._system
        self._walkers = None
        self._hold = False
        for bias in self.biases:
            bias._stack = self

    @property
    def _held(self):
        return any(bias._held for bias in self.biases)

    def step(self, simulation, steps):
        """Advance every bias by ``steps``, each processing its events at its own schedule."""
        drive(self.biases, simulation, steps, self._hold)

    def save_checkpoint(self, simulation, path):
        """Each bias's checkpoint (see GridBias.save_checkpoint) and one Context checkpoint for all of them, in one
        archive, written atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            members = []
            for i, bias in enumerate(self.biases):
                member = Path(directory)/f"bias{i}.zip"
                bias.save_checkpoint(simulation, member, context=False)
                members.append(member)
            context = simulation.context.createCheckpoint()
            fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name+".")
            try:
                with os.fdopen(fd, "wb") as stream:
                    with zipfile.ZipFile(stream, "w", zipfile.ZIP_STORED) as archive:
                        archive.writestr("stack.json", json.dumps(dict(version=2, biases=len(self.biases))))
                        archive.writestr("context.chk", context, zipfile.ZIP_DEFLATED)
                        for member in members:
                            archive.write(member, member.name)
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

    def load_checkpoint(self, simulation, path):
        """Restore fresh biases and Simulation from save_checkpoint's archive, before the first step().

        Version 1 archives, with a Context checkpoint in each bias's, restore too."""
        path = Path(path)
        with zipfile.ZipFile(path) as archive:
            metadata = json.loads(archive.read("stack.json"))
            if metadata["version"] not in (1, 2):
                raise ValueError(f"Unknown bias stack checkpoint version {metadata['version']}")
            if metadata["biases"] != len(self.biases):
                raise ValueError("Checkpoint holds a different number of biases")
            members = [archive.read(f"bias{i}.zip") for i in range(len(self.biases))]
            context = archive.read("context.chk") if metadata["version"] == 2 else None
        # Restoring a bias writes its grid into the System; every member checks the System as it was saved, with the
        # rounding of every member's checkpoint (another CPU's; see _grid._rounding_swaps).
        pristine = mm.XmlSerializer.serialize(self._system)
        swaps = {}
        for bias, data in zip(self.biases, members):
            with zipfile.ZipFile(io.BytesIO(data)) as member:
                saved = json.loads(member.read("metadata.json"))["config"]
            _rounding_swaps(saved, bias._config, swaps)
        for bias in self.biases:
            bias._pristine_system_xml = pristine
            bias._restore_swaps = swaps
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            for i, (bias, data) in enumerate(zip(self.biases, members)):
                member = Path(directory)/f"bias{i}.zip"
                member.write_bytes(data)
                # Each bias loads the Context checkpoint after its grid, as from a checkpoint of its own.
                bias.load_checkpoint(simulation, member, rebuild_context=False, context_bytes=context)
        if has_barostat(simulation.system):  # one rebuild, after every bias is restored (see _restore.py)
            rebuild_context_from_state(simulation)
            for bias in self.biases:
                bias._after_context_rebuild(simulation.context)
        for bias in self.biases:  # each against the Context that will run
            bias._verify_restored(simulation)

    def close(self):
        for bias in self.biases:
            bias.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
