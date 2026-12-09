"""OPES kernel compression and incremental normalisation.

Adapted from hello-enhanced-sampling/opes/opes.py, MIT License,
copyright (c) Dominykas Lukauskis. See docs/provenance.md. This module has no MD engine
or PLUMED dependency; OpenMM integration lives in opes.py.
"""

import math
import numpy as np


class KernelEstimator:
    def __init__(self, variables, cutoff, compression_threshold, initial_weight, *, explore=False):
        self.explore = explore
        self.num_cvs = len(variables)
        self.periodic = [(v.minimum, v.maximum) if v.periodic else None for v in variables]
        self.sigma_vals = [v.sigma for v in variables]
        self.kernels = []
        self.kernel_cutoff2 = cutoff**2
        self.val_at_cutoff = math.exp(-0.5*self.kernel_cutoff2)
        self.compression_threshold2 = compression_threshold**2
        self.sum_weights = initial_weight
        self.sum_weights_sq = initial_weight**2
        self.Zed = self.Zn = 1.0
        self._kernel_revision = 0
        self._revision_before = -1  # Revision before the last deposition (one per kernel added).
        self._delta_kernels = []
        self._old_KDEnorm = self.normalization
        self._old_nker = 0
        self._build_numpy_cache()

    @property
    def normalization(self):
        """KDE denominator: sample counter in EXPLORE, raw weight sum otherwise."""
        return 1+self._kernel_revision if self.explore else self.sum_weights

    def deposit(self, values, sigmas, weight, amplitude):
        self.deposit_batch([(values, sigmas, amplitude)], [weight])

    def _add_weights(self, weights):
        # PLUMED OPES_METAD sums the walkers' weights before adding them.
        self.sum_weights += sum(weights)
        self.sum_weights_sq += sum(w*w for w in weights)

    def deposit_batch(self, kernels, weights):
        """Add kernels (values, sigmas, amplitude) in order with one Zed update.

        With several kernels (one per walker) this is PLUMED OPES_METAD with
        WALKERS_MPI: each is compressed in turn, and the deltas of all of them
        update Zed (and the probability grid) together.
        """
        self._old_KDEnorm = self.normalization
        self._old_nker = len(self.kernels)
        self._revision_before = self._kernel_revision
        self._add_weights(weights)
        self.sigma_vals = list(kernels[-1][1])
        self._delta_kernels = []
        for values, sigmas, amplitude in kernels:
            self._addKernel([*values, *sigmas, amplitude, 1.0])
            # The merge lookup reuses these arrays while the kernel count is unchanged.
            self._build_numpy_cache()
        self._updateZn()
        if not math.isfinite(self.Zed) or self.Zed <= 0:
            self._updateZn_full()
        if not math.isfinite(self.Zed) or self.Zed <= 0:
            raise FloatingPointError("Invalid OPES normalisation")

    @property
    def kernel_count(self):
        return len(self.kernels)

    @property
    def delta_count(self):
        """Number of kernels removed and added by the last deposition."""
        return len(self._delta_kernels)

    @property
    def delta_amplitude_sum(self):
        return float(sum(abs(d[0]) for d in self._delta_kernels))

    def state(self):
        return {name: getattr(self, name) for name in (
            'kernels', 'sigma_vals', 'sum_weights', 'sum_weights_sq', 'Zed',
            '_kernel_revision', '_delta_kernels', '_old_KDEnorm', '_old_nker')}

    def restore(self, state):
        for name, value in state.items():
            setattr(self, name, value)
        self.Zn = self.Zed
        self._build_numpy_cache()

    def _periodic_difference(self, value, center, cv_index):
        """Calculate periodic difference for a CV."""

        if self.periodic[cv_index] is None:
            delta = value - center
            return float(delta) if np.isscalar(delta) else delta

        period_min, period_max = self.periodic[cv_index]
        period = period_max - period_min

        diff = value - center
        diff = diff - period * np.round(diff / period)
        return float(diff) if np.isscalar(diff) else diff

    def _kernel_sigma(self, kernel):
        """Return the per-kernel sigma vector from a stored kernel row."""
        if len(kernel) >= 2 * self.num_cvs + 2:
            return [float(kernel[self.num_cvs + i]) for i in range(self.num_cvs)]
        return list(self.sigma_vals)

    def _kernel_weight(self, kernel):
        return float(kernel[2 * self.num_cvs]) if len(kernel) >= 2 * self.num_cvs + 2 else float(kernel[self.num_cvs])

    def _kernel_height(self, kernel):
        return float(kernel[2 * self.num_cvs + 1]) if len(kernel) >= 2 * self.num_cvs + 2 else float(kernel[self.num_cvs + 1])

    def _kernel_center(self, kernel):
        return [float(kernel[i]) for i in range(self.num_cvs)]

    def _kernel_amplitude(self, kernel):
        """Effective amplitude of a stored kernel (weight × height)."""
        return self._kernel_weight(kernel) * self._kernel_height(kernel)

    def _build_numpy_cache(self):
        """Rebuild numpy arrays from the kernel list.

        This is O(N) and called once per deposition step — negligible
        compared to the kernel evaluations it accelerates.
        """
        n = len(self.kernels)
        if n == 0:
            self._np_centers = np.empty((0, self.num_cvs))
            self._np_sigmas = np.empty((0, self.num_cvs))
            self._np_amps = np.empty(0)
            return
        arr = np.array(self.kernels, dtype=np.float64)
        self._np_centers = arr[:, :self.num_cvs]
        self._np_sigmas = arr[:, self.num_cvs:2 * self.num_cvs]
        self._np_amps = arr[:, 2 * self.num_cvs] * arr[:, 2 * self.num_cvs + 1]

    def _evaluate_probability_kernel_set(self, cv_values, kernels=None):
        """Evaluate the KDE probability using vectorized numpy operations.

        Returns  sum(amplitude_k * G_k(s)) / normalization.
        """
        if kernels is not None:
            return self._evaluate_probability_kernel_set_list(cv_values, kernels)
        if len(self.kernels) == 0 or self.normalization <= 0:
            return 0.0

        cv = np.asarray(cv_values, dtype=np.float64)
        diff = cv[np.newaxis, :] - self._np_centers          # (N, ncv)
        for j in range(self.num_cvs):
            if self.periodic[j] is not None:
                period = self.periodic[j][1] - self.periodic[j][0]
                diff[:, j] -= period * np.round(diff[:, j] / period)
        norm2 = np.sum((diff / self._np_sigmas) ** 2, axis=1)  # (N,)
        mask = norm2 < self.kernel_cutoff2
        gaussian = np.where(mask, np.exp(-0.5 * norm2) - self.val_at_cutoff, 0.0)
        return float(np.sum(self._np_amps * gaussian)) / self.normalization

    def _evaluate_probability_kernel_set_list(self, cv_values, kernels):
        """Fallback list-based probability evaluation for custom kernel sets."""
        if len(kernels) == 0:
            return 0.0
        weighted_sum = 0.0
        for kernel in kernels:
            centers = self._kernel_center(kernel)
            sigma_vals = self._kernel_sigma(kernel)
            norm2 = 0.0
            for j in range(self.num_cvs):
                diff = self._periodic_difference(cv_values[j], centers[j], j)
                norm2 += (diff / sigma_vals[j]) ** 2
            if norm2 >= self.kernel_cutoff2:
                gaussian = 0.0
            else:
                gaussian = math.exp(-0.5 * norm2) - self.val_at_cutoff
            weighted_sum += self._kernel_amplitude(kernel) * gaussian
        return weighted_sum / self.normalization if self.normalization > 0 else 0.0

    def _evaluateKernel(self, kernel, cv_values):
        """Evaluate a single kernel at a point, matching OPESmetad.cpp."""
        centers = self._kernel_center(kernel)
        sigma_vals = self._kernel_sigma(kernel)
        norm2 = 0.0
        for i in range(self.num_cvs):
            diff = self._periodic_difference(cv_values[i], centers[i], i)
            norm2 += (diff / sigma_vals[i]) ** 2
            if norm2 >= self.kernel_cutoff2:
                return 0.0
        return self._kernel_amplitude(kernel) * (math.exp(-0.5 * norm2) - self.val_at_cutoff)

    def _updateZn(self):
        """Update Zed using incremental delta-kernel approach.

        Instead of the O(N²) full double-sum over all kernel pairs,
        this tracks which kernels were added/removed (delta_kernels)
        and computes only the O(N·D) correction, where D is typically 2-3.

        Falls back to the full (but numpy-vectorized) computation when
        the kernel set is very small or no delta information is available.
        """
        if len(self.kernels) == 0 or self.normalization <= 0:
            self.Zed = 1.0
            self.Zn = 1.0
            return

        n_kernels = len(self.kernels)
        n_delta = len(self._delta_kernels)
        old_KDEnorm = self._old_KDEnorm
        old_nker = self._old_nker

        # Heuristic from OPESmetad.cpp: full recomputation is cheaper when
        # N² < 3·N·D + 2·D² (+ some overhead constant).
        few_kernels = (n_kernels * n_kernels
                       < 3 * n_kernels * n_delta + 2 * n_delta * n_delta + 100)

        if old_nker == 0 or old_KDEnorm <= 0 or n_delta == 0 or few_kernels:
            self._updateZn_full()
            return

        # --- Incremental update ---
        delta_sum = 0.0

        for d in range(n_delta):
            d_height, d_center, d_sigma = self._delta_kernels[d]
            d_center_arr = np.asarray(d_center, dtype=np.float64)
            d_sigma_arr = np.asarray(d_sigma, dtype=np.float64)
            d_sign = 1.0 if d_height >= 0 else -1.0

            # Part A: evaluateKernel(delta_d, center_k) for all k
            diff1 = self._np_centers - d_center_arr[np.newaxis, :]   # (N, ncv)
            for j in range(self.num_cvs):
                if self.periodic[j] is not None:
                    p = self.periodic[j][1] - self.periodic[j][0]
                    diff1[:, j] -= p * np.round(diff1[:, j] / p)
            norm2_1 = np.sum((diff1 / d_sigma_arr[np.newaxis, :]) ** 2, axis=1)
            mask1 = norm2_1 < self.kernel_cutoff2
            vals1 = np.where(mask1,
                             d_height * (np.exp(-0.5 * norm2_1) - self.val_at_cutoff),
                             0.0)

            # Part B: sign * evaluateKernel(kernel_k, center_d) for all k
            diff2 = d_center_arr[np.newaxis, :] - self._np_centers   # (N, ncv)
            for j in range(self.num_cvs):
                if self.periodic[j] is not None:
                    p = self.periodic[j][1] - self.periodic[j][0]
                    diff2[:, j] -= p * np.round(diff2[:, j] / p)
            norm2_2 = np.sum((diff2 / self._np_sigmas) ** 2, axis=1)
            mask2 = norm2_2 < self.kernel_cutoff2
            vals2 = np.where(mask2,
                             d_sign * self._np_amps * (np.exp(-0.5 * norm2_2)
                                                       - self.val_at_cutoff),
                             0.0)

            delta_sum += float(np.sum(vals1) + np.sum(vals2))

        # Part C: subtract delta–delta overcounting (D² terms, D is tiny)
        for d in range(n_delta):
            d_h, d_c, d_s = self._delta_kernels[d]
            d_sign = 1.0 if d_h >= 0 else -1.0
            d_c_arr = np.asarray(d_c, dtype=np.float64)
            for dd in range(n_delta):
                dd_h, dd_c, dd_s = self._delta_kernels[dd]
                dd_c_arr = np.asarray(dd_c, dtype=np.float64)
                dd_s_arr = np.asarray(dd_s, dtype=np.float64)
                diff = d_c_arr - dd_c_arr
                for j in range(self.num_cvs):
                    if self.periodic[j] is not None:
                        p = self.periodic[j][1] - self.periodic[j][0]
                        diff[j] -= p * round(float(diff[j]) / p)
                n2 = float(np.sum((diff / dd_s_arr) ** 2))
                if n2 < self.kernel_cutoff2:
                    delta_sum -= d_sign * dd_h * (math.exp(-0.5 * n2)
                                                  - self.val_at_cutoff)

        sum_uprob = self.Zed * old_KDEnorm * old_nker + delta_sum
        self.Zed = sum_uprob / self.normalization / n_kernels
        self.Zn = self.Zed

    def _updateZn_full(self):
        """Full Zed computation, fully vectorized with numpy.

        O(N²) in kernel evaluations, processed in chunks to bound memory
        at O(C*N) instead of O(N²).
        """
        if len(self.kernels) == 0 or self.normalization <= 0:
            self.Zed = 1.0
            self.Zn = 1.0
            return

        n = len(self.kernels)
        centers = self._np_centers   # (N, ncv)
        sigmas = self._np_sigmas     # (N, ncv)
        amps = self._np_amps         # (N,)
        sum_uprob = 0.0

        # Process outer dimension in chunks to cap memory at chunk*N*ncv
        chunk = min(n, 64)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            # (C, 1, ncv) - (1, N, ncv) → (C, N, ncv)
            diff = (centers[start:end, np.newaxis, :]
                    - centers[np.newaxis, :, :])
            for j in range(self.num_cvs):
                if self.periodic[j] is not None:
                    p = self.periodic[j][1] - self.periodic[j][0]
                    diff[:, :, j] -= p * np.round(diff[:, :, j] / p)
            norm2 = np.sum((diff / sigmas[np.newaxis, :, :]) ** 2, axis=2)  # (C, N)
            mask = norm2 < self.kernel_cutoff2
            vals = np.where(mask,
                            amps[np.newaxis, :] * (np.exp(-0.5 * norm2)
                                                   - self.val_at_cutoff),
                            0.0)
            sum_uprob += float(np.sum(vals))

        self.Zed = sum_uprob / self.normalization / n
        self.Zn = self.Zed

    def _getMergeableKernel(self, center, exclude_idx):
        """Find the closest kernel within the compression threshold.

        Vectorized with numpy for O(N) with fast constant factors.
        Reuses cached arrays while the kernel count matches. The only changed
        kernel before the first recursive lookup is exclude_idx, whose entry
        is ignored. After a removal, rebuild from the remaining kernels.
        """
        n = len(self.kernels)
        if n == 0:
            return None, self.compression_threshold2

        if len(self._np_centers) == n:
            centers_arr = self._np_centers
            sigmas_arr = self._np_sigmas
        else:
            centers_arr = np.array([k[:self.num_cvs] for k in self.kernels],
                                   dtype=np.float64)
            sigmas_arr = np.array([k[self.num_cvs:2 * self.num_cvs]
                                   for k in self.kernels], dtype=np.float64)

        center_arr = np.asarray(center, dtype=np.float64)
        diff = center_arr[np.newaxis, :] - centers_arr          # (N, ncv)
        for j in range(self.num_cvs):
            if self.periodic[j] is not None:
                period = self.periodic[j][1] - self.periodic[j][0]
                diff[:, j] -= period * np.round(diff[:, j] / period)
        norm2 = np.sum((diff / sigmas_arr) ** 2, axis=1)       # (N,)

        if 0 <= exclude_idx < n:
            norm2[exclude_idx] = np.inf

        min_k = int(np.argmin(norm2))
        min_norm2 = float(norm2[min_k])

        if min_norm2 < self.compression_threshold2:
            return min_k, min_norm2
        return None, self.compression_threshold2

    def _mergeKernels(self, target, source):
        """Merge *source* kernel into *target* kernel in-place.

        Matches PLUMED's ``mergeKernels``: heights add, centres and sigmas
        are height-weighted averages preserving the second moment.
        """
        h1 = self._kernel_amplitude(target)
        h2 = self._kernel_amplitude(source)
        h_total = h1 + h2

        c1 = self._kernel_center(target)
        c2 = self._kernel_center(source)
        s1 = self._kernel_sigma(target)
        s2 = self._kernel_sigma(source)

        for j in range(self.num_cvs):
            is_periodic = self.periodic[j] is not None
            if is_periodic:
                # Fix PBC: bring c1 close to c2
                c1[j] = c2[j] + self._periodic_difference(c1[j], c2[j], j)

            c_merged = (h1 * c1[j] + h2 * c2[j]) / h_total
            w1, w2 = h1 / h_total, h2 / h_total
            ss = w1*s1[j]**2 + w2*s2[j]**2 + w1*w2*(c2[j]-c1[j])**2

            if is_periodic:
                pmin, pmax = self.periodic[j]
                period = pmax - pmin
                c_merged = pmin + ((c_merged - pmin) % period)

            target[j] = c_merged
            target[self.num_cvs + j] = math.sqrt(max(ss, 1e-16))

        # Store merged amplitude in the weight slot; height stays 1.0.
        target[2 * self.num_cvs] = h_total
        target[2 * self.num_cvs + 1] = 1.0

    def _addKernel(self, kernel):
        """Add a kernel with PLUMED-style merge + recursive merge.

        Also populates self._delta_kernels for the incremental Zed update.
        """
        self._kernel_revision += 1
        if self.compression_threshold2 > 0 and len(self.kernels) > 0:
            center_new = self._kernel_center(kernel)
            taker_k, norm2 = self._getMergeableKernel(center_new, exclude_idx=-1)

            if taker_k is not None:
                # Snapshot the old taker (negative = removed)
                old = self.kernels[taker_k]
                self._delta_kernels.append((
                    -self._kernel_amplitude(old),
                    self._kernel_center(old),
                    self._kernel_sigma(old),
                ))

                # Merge new kernel into the closest existing one
                self._mergeKernels(self.kernels[taker_k], kernel)

                # Snapshot the new taker (positive = added)
                new = self.kernels[taker_k]
                self._delta_kernels.append((
                    self._kernel_amplitude(new),
                    self._kernel_center(new),
                    self._kernel_sigma(new),
                ))

                # Recursive merge: the merged kernel might now overlap another
                giver_k = taker_k
                while True:
                    center_g = self._kernel_center(self.kernels[giver_k])
                    taker_k2, norm2_2 = self._getMergeableKernel(center_g, exclude_idx=giver_k)
                    if taker_k2 is None:
                        break

                    # The last delta (positive) is about to be merged again — pop it
                    self._delta_kernels.pop()

                    # Snapshot old taker2 (negative = removed)
                    old2 = self.kernels[taker_k2]
                    self._delta_kernels.append((
                        -self._kernel_amplitude(old2),
                        self._kernel_center(old2),
                        self._kernel_sigma(old2),
                    ))

                    # Keep the lower index to avoid shifting issues on pop
                    if taker_k2 > giver_k:
                        taker_k2, giver_k = giver_k, taker_k2
                    self._mergeKernels(self.kernels[taker_k2], self.kernels[giver_k])

                    # Snapshot new merged result (positive = added)
                    merged = self.kernels[taker_k2]
                    self._delta_kernels.append((
                        self._kernel_amplitude(merged),
                        self._kernel_center(merged),
                        self._kernel_sigma(merged),
                    ))

                    self.kernels.pop(giver_k)
                    giver_k = taker_k2
                return

        # No merge — append as a new kernel
        self.kernels.append(list(kernel))
        self._delta_kernels.append((
            self._kernel_amplitude(kernel),
            self._kernel_center(kernel),
            self._kernel_sigma(kernel),
        ))


def _cached(name):
    """Host copy of device data, refreshed on read (DeviceKernelEstimator)."""
    def get(self):
        self._download()
        return self.__dict__[name]

    def set(self, value):
        self.__dict__[name] = value
    return property(get, set)


class DeviceKernelEstimator(KernelEstimator):
    """KernelEstimator whose kernel set, compression and normalisation run in a
    native CVBiasForce (plumm.native.CVBiasForce.depositKernel).

    Weight sums, the revision counter and Zed stay on the host. Kernels and
    deltas are downloaded only when read (checkpoints, outputs, evaluate); a
    restored state is uploaded before the next deposition. ``context`` must be
    set to the Context holding the force before depositing.
    """

    kernels = _cached("kernels")
    _delta_kernels = _cached("_delta_kernels")
    _np_centers = _cached("_np_centers")
    _np_sigmas = _cached("_np_sigmas")
    _np_amps = _cached("_np_amps")

    def __init__(self, variables, cutoff, compression_threshold, initial_weight, *, force, explore=False):
        self._device = force
        self.context = None
        self._count = self._delta_count = 0
        self._delta_sum = 0.0
        self._stale = self._upload = False
        super().__init__(variables, cutoff, compression_threshold, initial_weight, explore=explore)

    @property
    def kernel_count(self):
        return self._count

    @property
    def delta_count(self):
        return self._delta_count

    @property
    def delta_amplitude_sum(self):
        return self._delta_sum

    def _download(self):
        if not self._stale:
            return
        self._stale = False
        d = self.num_cvs
        rows = self._device.getKernelSet(self.context)
        deltas = self._device.getKernelSet(self.context, deltas=True)
        self.kernels = [[*row[:2*d].tolist(), float(row[2*d]), 1.0] for row in rows]
        self._delta_kernels = [(float(row[2*d]), row[:d].tolist(), row[d:2*d].tolist()) for row in deltas]
        self._build_numpy_cache()

    def upload(self):
        """Copy a restored kernel set to the device (deltas restart with the next deposition)."""
        if self._upload:
            d = self.num_cvs
            rows = np.array([[*k[:2*d], self._kernel_amplitude(k)] for k in self.kernels]).reshape(-1, 2*d+1)
            self._device.setKernelSet(self.context, rows)
            self._upload = False

    def deposit_batch(self, kernels, weights):
        if self.context is None:
            raise RuntimeError("DeviceKernelEstimator has no Context")
        self.upload()
        self._old_KDEnorm = self.normalization
        self._old_nker = self._count
        self._revision_before = self._kernel_revision
        self._add_weights(weights)
        self.sigma_vals = list(kernels[-1][1])
        self._kernel_revision += len(kernels)
        density = dict(cutoff2=self.kernel_cutoff2, value_at_cutoff=self.val_at_cutoff)
        rows = [[*values, *sigmas, amplitude] for values, sigmas, amplitude in kernels]
        zed, self._count, self._delta_count, self._delta_sum = self._device.depositKernels(
            self.context, rows, threshold2=self.compression_threshold2,
            old_normalization=self._old_KDEnorm, normalization=self.normalization, old_zed=self.Zed, **density)
        self._stale = True
        if not math.isfinite(zed) or zed <= 0:
            zed = self._device.computeKernelNormalization(self.context, normalization=self.normalization, **density)
        if not math.isfinite(zed) or zed <= 0:
            raise FloatingPointError("Invalid OPES normalisation")
        self.Zed = self.Zn = zed

    def restore(self, state):
        self._stale = False
        super().restore(state)
        self._count = len(self.kernels)
        self._delta_count = len(self._delta_kernels)
        self._delta_sum = KernelEstimator.delta_amplitude_sum.fget(self)
        self._upload = True
