import numpy as np
import pytest
from types import SimpleNamespace
from plumm._opes_kernels import KernelEstimator

@pytest.mark.parametrize("offset", [0., 1e8, -1e8])
def test_merge_preserves_centered_variance(offset):
    v = SimpleNamespace(minimum=-2e8, maximum=2e8, periodic=False, sigma=.01)
    estimator = KernelEstimator([v], 4, 1, 1)
    target = [offset, .01, 1., 1.]
    estimator._mergeKernels(target, target.copy())
    assert target[1] == pytest.approx(.01, rel=1e-14)
    target = [offset, .01, 1., 1.]
    source = [offset + 1., .03, 3., 1.]
    estimator._mergeKernels(target, source)
    assert target[1]**2 == pytest.approx(.25*.01**2+.75*.03**2+.25*.75, rel=1e-14)
