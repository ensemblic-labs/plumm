// Scalar logic of device-resident deposition, shared verbatim by the device
// source (stringified by PLUMM_SOURCE) and the Reference platform (compiled as
// C++). It must not contain preprocessor directives. DEVICE and GLOBAL are the
// compute-API qualifiers on the device and empty/inline on the host.
//
// It mirrors plumm.OPES._process_update/_deposit/_rebuild_device_grid and
// plumm.Metadynamics.step/_deposit for one deposition, in their order of
// operations. Parameters are fixed per run (CVBiasForce::configureDeposition);
// the state holds the estimator scalars that plumm otherwise keeps in Python.
PLUMM_SOURCE(

enum PlummDepositionParameter {
    PLUMM_P_TYPE, PLUMM_P_PACE, PLUMM_P_KT, PLUMM_P_BIAS_FACTOR, PLUMM_P_PREFACTOR, PLUMM_P_EPSILON,
    PLUMM_P_CUTOFF2, PLUMM_P_VALUE_AT_CUTOFF, PLUMM_P_THRESHOLD2, PLUMM_P_ADAPTIVE_SIGMA, PLUMM_P_SIGMA_MODE,
    PLUMM_P_STRIDE, PLUMM_P_HEIGHT, PLUMM_P_STRETCH, PLUMM_P_NUM_EXCLUDED, PLUMM_P_SIGMA,
    PLUMM_P_SIZE = PLUMM_P_SIGMA+3
};

enum PlummDepositionType {
    PLUMM_DEPOSIT_NONE = 0, PLUMM_DEPOSIT_OPES = 1, PLUMM_DEPOSIT_OPES_EXPLORE = 2, PLUMM_DEPOSIT_METAD = 3
};

enum PlummDepositionState {
    PLUMM_S_COUNT, PLUMM_S_SUM_WEIGHTS, PLUMM_S_SUM_WEIGHTS_SQ, PLUMM_S_REVISION, PLUMM_S_ZED,
    PLUMM_S_ADAPTIVE_INITIALIZED, PLUMM_S_HAS_MAX, PLUMM_S_MAX, PLUMM_S_UPDATES, PLUMM_S_ERROR_BOUND,
    PLUMM_S_PROBABILITY_REVISION, PLUMM_S_ERROR, PLUMM_S_ERROR_INDEX, PLUMM_S_ERROR_VALUE, PLUMM_S_SKIP,
    PLUMM_S_OLD_NORMALIZATION, PLUMM_S_NORMALIZATION, PLUMM_S_OLD_ZED, PLUMM_S_USE_DELTA, PLUMM_S_NEED_FULL,
    PLUMM_S_PENDING_BOUND, PLUMM_S_DELTA_SUM, PLUMM_S_SIGMA0, PLUMM_S_SIGMA_MIN = PLUMM_S_SIGMA0+3,
    PLUMM_S_SIGMAS = PLUMM_S_SIGMA_MIN+3, PLUMM_S_SIZE = PLUMM_S_SIGMAS+3
};

enum PlummDepositionError {
    PLUMM_E_NONE, PLUMM_E_WEIGHT, PLUMM_E_WARMUP, PLUMM_E_ADAPTIVE_SIGMA, PLUMM_E_BANDWIDTH, PLUMM_E_NORMALIZATION,
    PLUMM_E_DOMAIN
};

// Records: [status (1 deposited, 0 skipped, -1 error), values (3), sigmas (3), amplitude or height,
// logweight (OPES) or bias energy (MetaD)].
enum PlummDepositionRecord {
    PLUMM_R_STATUS, PLUMM_R_VALUES, PLUMM_R_SIGMAS = PLUMM_R_VALUES+3, PLUMM_R_AMPLITUDE = PLUMM_R_SIGMAS+3,
    PLUMM_R_LOGWEIGHT, PLUMM_R_SIZE
};

DEVICE void plummDepositionError(GLOBAL double* S, GLOBAL double* record, int code, int index, double value) {
    S[PLUMM_S_ERROR] = code;
    S[PLUMM_S_ERROR_INDEX] = index;
    S[PLUMM_S_ERROR_VALUE] = value;
    record[PLUMM_R_STATUS] = -1;
}

/**
 * Wrapped CV values (plumm.Variable.normalize) with the domain check of
 * GridBias._observe. geometry holds [minima (3), maxima (3), spacings (3)].
 * Returns false after recording an error.
 */
DEVICE bool plummDepositionValues(GLOBAL double* S, GLOBAL const double* raw, const double* geometry, int dim,
        int periodic, double* values, GLOBAL double* record) {
    for (int i = 0; i < dim; i++) {
        const double minimum = geometry[i], maximum = geometry[3+i];
        double v = raw[i];
        if (periodic)
            v = minimum+plummFloorMod(v-minimum, maximum-minimum);
        values[i] = v;
        record[PLUMM_R_VALUES+i] = v;
        if (!isfinite(v) || (!periodic && !(minimum <= v && v <= maximum))) {
            plummDepositionError(S, record, PLUMM_E_DOMAIN, i, v);
            return false;
        }
    }
    return true;
}

/**
 * OPES deposition up to the new kernel row [center, sigma, amplitude]: weight,
 * bandwidth (with adaptive-sigma initialisation, which rescales m2) and the
 * weight sums; S[PLUMM_S_SKIP] stays 1 unless a kernel is to be added.
 * count is the tracker's sample count.
 */
DEVICE void plummPrepareOPES(GLOBAL const double* P, GLOBAL double* S, GLOBAL const double* raw, double energy,
        GLOBAL double* m2, double count, const double* geometry, int dim, int periodic,
        GLOBAL const double* excluded, GLOBAL double* record, GLOBAL double* row) {
    S[PLUMM_S_SKIP] = 1;
    record[PLUMM_R_STATUS] = 0;
    if (S[PLUMM_S_ERROR] != 0)
        return;
    double values[3];
    if (!plummDepositionValues(S, raw, geometry, dim, periodic, values, record))
        return;
    const bool explore = (P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_OPES_EXPLORE);
    const bool adaptive = (P[PLUMM_P_SIGMA_MODE] == 1);
    const double stride = P[PLUMM_P_STRIDE], biasFactor = P[PLUMM_P_BIAS_FACTOR];
    if (adaptive && count < stride && S[PLUMM_S_COUNT] == 0)
        return;  // Adaptive-sigma warmup.
    for (int b = 0; b < (int) P[PLUMM_P_NUM_EXCLUDED]; b++) {
        bool inside = true;
        for (int i = 0; i < dim; i++)
            inside = inside && excluded[2*(b*dim+i)] <= values[i] && values[i] < excluded[2*(b*dim+i)+1];
        if (inside)
            return;
    }
    const double logweight = energy/P[PLUMM_P_KT];
    const double weight = exp(logweight);
    if (!(isfinite(weight) && weight > 0)) {
        plummDepositionError(S, record, PLUMM_E_WEIGHT, 0, weight);
        return;
    }
    const double sumWeights = S[PLUMM_S_SUM_WEIGHTS], sumWeightsSq = S[PLUMM_S_SUM_WEIGHTS_SQ];
    const double neffRoot = 1+sumWeights+weight;
    const double neff = neffRoot*neffRoot/(1+sumWeightsSq+weight*weight);
    const double size = (explore ? S[PLUMM_S_COUNT]+2 : neff);
    const double factor = (P[PLUMM_P_ADAPTIVE_SIGMA] != 0 ? pow(size*(dim+2)/4, -1.0/(dim+4)) : 1.0);
    const bool initialized = (S[PLUMM_S_ADAPTIVE_INITIALIZED] != 0);
    double base[3], variance[3], initial[3], sigmas[3];
    for (int i = 0; i < dim; i++)
        base[i] = S[PLUMM_S_SIGMA0+i];
    if (adaptive) {
        if (count < stride) {
            plummDepositionError(S, record, PLUMM_E_WARMUP, 0, count);
            return;
        }
        const double divisor = (explore ? 1.0 : biasFactor);
        bool anyMinimum = false, small = false, tiny = false;
        for (int i = 0; i < dim; i++) {
            variance[i] = m2[i];
            if (!initialized)
                variance[i] *= biasFactor;
            base[i] = sqrt(fmax(variance[i], 0.0)/count/divisor);
            anyMinimum = anyMinimum || S[PLUMM_S_SIGMA_MIN+i] != 0;
            small = small || base[i] <= 1e-6;
            tiny = tiny || base[i] < 1e-6;
        }
        if (!initialized) {
            if (!anyMinimum && small) {
                plummDepositionError(S, record, PLUMM_E_ADAPTIVE_SIGMA, 0, 0);
                return;
            }
            for (int i = 0; i < dim; i++)
                initial[i] = fmax(base[i], S[PLUMM_S_SIGMA_MIN+i]);
        }
        else if (!anyMinimum && tiny)
            for (int i = 0; i < dim; i++)
                S[PLUMM_S_SIGMA_MIN+i] = 1e-6;
        for (int i = 0; i < dim; i++)
            base[i] = fmax(base[i], S[PLUMM_S_SIGMA_MIN+i]);
    }
    for (int i = 0; i < dim; i++) {
        sigmas[i] = fmax(base[i]*factor, S[PLUMM_S_SIGMA_MIN+i]);
        // Direct kernel evaluation resolves widths independently of the diagnostic grid.
    }
    if (adaptive && !initialized) {
        for (int i = 0; i < dim; i++) {
            m2[i] = variance[i];
            S[PLUMM_S_SIGMA0+i] = initial[i];
        }
        S[PLUMM_S_ADAPTIVE_INITIALIZED] = 1;
    }
    double ratio = 1;
    for (int i = 0; i < dim; i++)
        ratio = (i == 0 ? S[PLUMM_S_SIGMA0]/sigmas[0] : ratio*(S[PLUMM_S_SIGMA0+i]/sigmas[i]));
    const double amplitude = (explore ? 1.0 : weight)*ratio;
    // KernelEstimator.deposit (normalization: sample counter in EXPLORE, weight sum otherwise).
    const double revision = S[PLUMM_S_REVISION];
    S[PLUMM_S_OLD_NORMALIZATION] = (explore ? 1+revision : sumWeights);
    S[PLUMM_S_SUM_WEIGHTS] = sumWeights+weight;
    S[PLUMM_S_SUM_WEIGHTS_SQ] = sumWeightsSq+weight*weight;
    S[PLUMM_S_REVISION] = revision+1;
    S[PLUMM_S_NORMALIZATION] = (explore ? 1+(revision+1) : sumWeights+weight);
    S[PLUMM_S_OLD_ZED] = S[PLUMM_S_ZED];
    S[PLUMM_S_COUNT] += 1;
    for (int i = 0; i < dim; i++) {
        row[i] = values[i];
        row[dim+i] = sigmas[i];
        S[PLUMM_S_SIGMAS+i] = sigmas[i];
        record[PLUMM_R_SIGMAS+i] = sigmas[i];
    }
    row[2*dim] = amplitude;
    record[PLUMM_R_AMPLITUDE] = amplitude;
    record[PLUMM_R_LOGWEIGHT] = logweight;
    record[PLUMM_R_STATUS] = 1;
    S[PLUMM_S_SKIP] = 0;
}

/** Metadynamics hill row [center, sigma, height] (well-tempered height from the bias energy). */
DEVICE void plummPrepareMetad(GLOBAL const double* P, GLOBAL double* S, GLOBAL const double* raw, double energy,
        const double* geometry, int dim, int periodic, GLOBAL double* record, GLOBAL double* row) {
    S[PLUMM_S_SKIP] = 1;
    record[PLUMM_R_STATUS] = 0;
    if (S[PLUMM_S_ERROR] != 0)
        return;
    double values[3];
    if (!plummDepositionValues(S, raw, geometry, dim, periodic, values, record))
        return;
    double height = P[PLUMM_P_HEIGHT];
    const double biasFactor = P[PLUMM_P_BIAS_FACTOR];
    if (biasFactor > 0)
        height *= exp(-energy/(P[PLUMM_P_KT]*(biasFactor-1)));
    for (int i = 0; i < dim; i++) {
        row[i] = values[i];
        row[dim+i] = P[PLUMM_P_SIGMA+i];
        record[PLUMM_R_SIGMAS+i] = P[PLUMM_P_SIGMA+i];
    }
    row[2*dim] = height;
    record[PLUMM_R_AMPLITUDE] = height;
    record[PLUMM_R_LOGWEIGHT] = energy;
    record[PLUMM_R_STATUS] = 1;
    S[PLUMM_S_COUNT] += 1;
    S[PLUMM_S_SKIP] = 0;
}

/**
 * After Zed: record it (or an error) and take OPES._rebuild_device_grid's
 * incremental-versus-full decision. Returns false if the deposition stops.
 */
DEVICE bool plummDecideGrid(GLOBAL const double* P, GLOBAL double* S, GLOBAL double* record, double zed,
        int numKernels, int numDeltas, double deltaSum) {
    if (!(isfinite(zed) && zed > 0)) {
        plummDepositionError(S, record, PLUMM_E_NORMALIZATION, 0, zed);
        S[PLUMM_S_SKIP] = 1;
        return false;
    }
    S[PLUMM_S_ZED] = zed;
    S[PLUMM_S_DELTA_SUM] = deltaSum;
    bool useDelta = (S[PLUMM_S_HAS_MAX] != 0 && S[PLUMM_S_PROBABILITY_REVISION] == S[PLUMM_S_REVISION]-1 &&
                     S[PLUMM_S_UPDATES] < 128 && 0 < numDeltas && numDeltas < numKernels);
    double bound = 0;
    if (useDelta) {
        // Compensated (double-double) incremental updates: errors of order eps^2 (plumm.opes._incremental_error).
        const double eps = 2.220446049250313e-16;
        bound = S[PLUMM_S_ERROR_BOUND]+4*(numDeltas+2)*eps*eps*(S[PLUMM_S_MAX]+deltaSum);
        useDelta = (bound <= 1e-5*P[PLUMM_P_EPSILON]*S[PLUMM_S_NORMALIZATION]*zed);
    }
    S[PLUMM_S_USE_DELTA] = (useDelta ? 1 : 0);
    S[PLUMM_S_PENDING_BOUND] = bound;
    return true;
}

/** Bookkeeping after the probability grid update, with its new maximum. */
DEVICE void plummFinishGrid(GLOBAL double* S, double maximum) {
    S[PLUMM_S_MAX] = maximum;
    S[PLUMM_S_HAS_MAX] = 1;
    if (S[PLUMM_S_USE_DELTA] != 0) {
        S[PLUMM_S_UPDATES] += 1;
        S[PLUMM_S_ERROR_BOUND] = S[PLUMM_S_PENDING_BOUND];
    }
    else {
        S[PLUMM_S_UPDATES] = 0;
        S[PLUMM_S_ERROR_BOUND] = 0;
    }
    S[PLUMM_S_PROBABILITY_REVISION] = S[PLUMM_S_REVISION];
}

)
