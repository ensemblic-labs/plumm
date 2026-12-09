"""PLUMED text tables: FIELDS, SET metadata, and default %23.16lg numbers."""

from pathlib import Path
import math

import numpy as np


def bound_string(value):
    if value == math.pi:
        return "pi"
    if value == -math.pi:
        return "-pi"
    return format(value, ".16g")


def periodic_metadata(variables):
    result = {}
    for v in variables:
        if v.periodic:
            result[f"min_{v.name}"] = bound_string(v.minimum)
            result[f"max_{v.name}"] = bound_string(v.maximum)
    return result


class TableWriter:
    """Exclusive creation prevents accidental overwriting of previous runs."""

    def __init__(self, path, fields, constants=None, append=False, fmt="%23.16g", allow_nonfinite=False):
        self.path = Path(path)
        self.fields = list(fields)
        self.constants = {k: str(v) for k, v in (constants or {}).items()}
        self.fmt = fmt
        self.allow_nonfinite = allow_nonfinite
        if append:
            fields_read, constants_read, _ = read_table(self.path)
            # Constants are compared without PLUMED's padding (e.g. "#! SET print_stride  1").
            if fields_read != self.fields or constants_read != {k: v.strip() for k, v in self.constants.items()}:
                raise ValueError(f"Incompatible output header: {path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a" if append else "x")
        if not append:
            self._file.write("#! FIELDS " + " ".join(fields) + "\n")
            for key, value in self.constants.items():
                self._file.write(f"#! SET {key} {value}\n")
            self._file.flush()

    def write(self, values):
        values = list(values)
        if len(values) != len(self.fields) or (not self.allow_nonfinite and not np.all(np.isfinite(values))):
            raise ValueError("Output row has incorrect length or non-finite values")
        self._file.write("".join(self.fmt % v for v in values)+"\n")
        self._file.flush()

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def read_table(path):
    """Read a fixed-schema PLUMED table without requiring PLUMED or pandas."""
    fields, constants, rows = None, {}, []
    for line in Path(path).read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[:2] == ["#!", "FIELDS"]:
            if fields is not None and fields != words[2:]:
                raise ValueError("Changing FIELDS schemas are not supported")
            fields = words[2:]
        elif words[:2] == ["#!", "SET"]:
            constants[words[2]] = " ".join(words[3:])
        elif not line.lstrip().startswith("#"):
            if fields is None or len(words) != len(fields):
                raise ValueError("Malformed PLUMED table")
            rows.append([float(x) for x in words])
    if fields is None:
        raise ValueError("Missing PLUMED FIELDS header")
    return fields, constants, np.asarray(rows, dtype=float).reshape(-1, len(fields))
