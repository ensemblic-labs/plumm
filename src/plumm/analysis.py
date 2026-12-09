"""Reconstruct fixed-width, diagonal metadynamics hills without PLUMED."""

import math
import re
import warnings

import numpy as np

from .io import TableWriter, bound_string, read_table
from .metadynamics import CUTOFF, STRETCH


def _bound(text):
    """A FIELDS-header bound: a number or an arithmetic expression of pi ("-pi", "2*pi", "pi/2"), as PLUMED reads."""
    if "pi" not in text:
        return float(text)
    if not re.fullmatch(r"(?:\s|[-+*/().]|\d|[eE](?=[-+\d])|pi)+", text):
        raise ValueError(f"unsupported periodic bound {text!r}")
    expression = re.sub(r"(?<=[\d.)])\s*pi", "*pi", text).replace("pi", "(%r)" % math.pi)  # "2pi" is 2*pi
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # "(3.14)(3.14)": a SyntaxWarning, then a TypeError
            return float(eval(expression, {"__builtins__": {}}))
    except (SyntaxError, SyntaxWarning, TypeError, ZeroDivisionError) as error:
        raise ValueError(f"unsupported periodic bound {text!r}") from error


def evaluate_hills(path, points, *, negative_bias=False):
    """Return FES estimate and analytic CV derivatives at (..., nCV) points.

    WT HILLS already contain gamma/(gamma-1)-scaled heights. Summing their
    negative gives the FES; do not rescale again. ``negative_bias=True`` instead
    returns -V. Supports fixed diagonal stretched-gaussian or gaussian kernels.
    """
    fields, constants, rows = read_table(path)
    if constants.get("multivariate", "false") != "false":
        raise ValueError("Multivariate HILLS are not supported")
    names = fields[1:fields.index(next(f for f in fields if f.startswith("sigma_")))]
    expected = ["time", *names, *("sigma_"+n for n in names), "height", "biasf"]
    if fields != expected:
        raise ValueError("Only fixed-width diagonal HILLS schemas are supported")
    kernel = constants.get("kerneltype", "stretched-gaussian")
    if kernel not in ("gaussian", "stretched-gaussian"):
        raise ValueError(f"Unsupported kernel type: {kernel}")
    points = np.asarray(points, dtype=float)
    if points.ndim < 1 or points.shape[-1] != len(names) or not np.all(np.isfinite(points)):
        raise ValueError("points must have shape (..., number of CVs) and be finite")
    result = np.zeros(points.shape[:-1])
    derivative = np.zeros_like(points)
    n = len(names)
    for row in rows:
        center, sigma, height, factor = row[1:1+n], row[1+n:1+2*n], row[-2], row[-1]
        if np.any(sigma <= 0) or not np.all(np.isfinite(row)):
            raise ValueError("Invalid hill parameters")
        if negative_bias and factor > 1:
            height *= (factor-1)/factor
        delta = points-center
        for i, name in enumerate(names):
            if "min_"+name in constants:
                width = _bound(constants["max_"+name])-_bound(constants["min_"+name])
                delta[..., i] = (delta[..., i]+width/2) % width-width/2
        q = 0.5*np.sum((delta/sigma)**2, axis=-1)
        exp = np.exp(-q)
        if kernel == "stretched-gaussian":
            active = q < CUTOFF
            value = np.where(active, STRETCH*(exp-math.exp(-CUTOFF)), 0)
            amplitude = np.where(active, STRETCH*exp, 0)
        else:
            value = exp
            amplitude = exp
        result -= height*value
        derivative += height*amplitude[..., None]*delta/sigma**2
    return result, derivative


def write_fes(hills_path, path, variables):
    """Write a sum_hills-style grid (CV0 fastest, periodic upper bound omitted).

    The FES has an arbitrary additive constant; no minimum shift is applied.
    Evaluates recorded hills directly, avoiding interpolation derivative error.
    """
    axes = [v.axis[:-1] if v.periodic else v.axis for v in variables]
    mesh = np.meshgrid(*reversed(axes), indexing="ij")
    points = np.stack(list(reversed(mesh)), axis=-1).reshape(-1, len(variables))
    energy, derivative = evaluate_hills(hills_path, points)
    constants = {}
    for v, axis in zip(variables, axes):
        constants.update({f"min_{v.name}": bound_string(v.minimum),
                          f"max_{v.name}": bound_string(v.maximum),
                          f"nbins_{v.name}": str(len(axis)),
                          f"periodic_{v.name}": str(v.periodic).lower()})
    fields = [v.name for v in variables]+["file.free"]+["der_"+v.name for v in variables]
    with TableWriter(path, fields, constants) as writer:
        for point, value, gradient in zip(points, energy, derivative):
            writer.write([*point, value, *gradient])
