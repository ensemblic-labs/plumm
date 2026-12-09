// Scalar logic of extended-system ABF (eABF, PLUMED DRR), shared verbatim by
// the device source (stringified by PLUMM_SOURCE) and the Reference platform
// (compiled as C++), as PlummDepositionLogic.inc. It must not contain
// preprocessor directives. DEVICE and GLOBAL are the compute-API qualifiers on
// the device and inline/empty on the host; PLUMM_U64 is a 64-bit unsigned type.
//
// It mirrors plumm.ExtendedABF._calculate and ._update, in their order of
// operations, so that the Reference platform reproduces the host backend.
// Parameters are set per Context (CVBiasForce::configureExtendedSystem); the
// state holds the extended system, the grids the ABF and CZAR accumulators.
PLUMM_SOURCE(

enum PlummExtendedParameter {
    PLUMM_X_MINIMUM, PLUMM_X_MAXIMUM, PLUMM_X_BINS, PLUMM_X_PERIODIC, PLUMM_X_KAPPA, PLUMM_X_MASS, PLUMM_X_C1,
    PLUMM_X_C2, PLUMM_X_MAX_FACTOR, PLUMM_X_WALL_LOWER, PLUMM_X_WALL_UPPER, PLUMM_X_WALL_KAPPA, PLUMM_X_STRIDE,
    PLUMM_X_FULL_SAMPLES = 3*PLUMM_X_STRIDE, PLUMM_X_DT, PLUMM_X_NUM_CVS, PLUMM_X_P_SIZE
};

enum PlummExtendedState {
    PLUMM_XS_INITIALIZED, PLUMM_XS_LAMBDA, PLUMM_XS_LAMBDA_FORCE = PLUMM_XS_LAMBDA+3,
    PLUMM_XS_VELOCITY = PLUMM_XS_LAMBDA_FORCE+3, PLUMM_XS_VELOCITY_LAST = PLUMM_XS_VELOCITY+3,
    PLUMM_XS_VELOCITY_REPORTED = PLUMM_XS_VELOCITY_LAST+3, PLUMM_XS_BIAS_FORCE = PLUMM_XS_VELOCITY_REPORTED+3,
    PLUMM_XS_SPRING_FORCE = PLUMM_XS_BIAS_FORCE+3, PLUMM_XS_ENERGY = PLUMM_XS_SPRING_FORCE+3, PLUMM_XS_SIZE
};

/** Python's floor modulo (a % b for b > 0), as plumm.Variable.normalize and difference use. */
DEVICE double plummExtendedMod(double a, double b) {
    double m = fmod(a, b);
    if (m != 0 && m < 0)
        m += b;
    return m;
}

/** plumm.Variable.difference(value, center). */
DEVICE double plummExtendedDifference(GLOBAL const double* P, int i, double value, double center) {
    double delta = value-center;
    if (P[i*PLUMM_X_STRIDE+PLUMM_X_PERIODIC] != 0) {
        const double width = P[i*PLUMM_X_STRIDE+PLUMM_X_MAXIMUM]-P[i*PLUMM_X_STRIDE+PLUMM_X_MINIMUM];
        delta = plummExtendedMod(delta+width/2, width)-width/2;
    }
    return delta;
}

/** plumm.Variable.normalize. */
DEVICE double plummExtendedNormalize(GLOBAL const double* P, int i, double value) {
    if (P[i*PLUMM_X_STRIDE+PLUMM_X_PERIODIC] == 0)
        return value;
    const double minimum = P[i*PLUMM_X_STRIDE+PLUMM_X_MINIMUM];
    return minimum+plummExtendedMod(value-minimum, P[i*PLUMM_X_STRIDE+PLUMM_X_MAXIMUM]-minimum);
}

DEVICE PLUMM_U64 plummSplitmix(PLUMM_U64 x) {
    x = x+0x9E3779B97F4A7C15;
    x = (x^(x >> 30))*0xBF58476D1CE4E5B9;
    x = (x^(x >> 27))*0x94D049BB133111EB;
    return x^(x >> 31);
}

/** plumm.abf.gaussian: normal deviate `index` of step `step`, counter-based (splitmix64, Box-Muller). */
DEVICE double plummExtendedNormal(PLUMM_U64 seed, PLUMM_U64 step, PLUMM_U64 index) {
    const PLUMM_U64 h = plummSplitmix(plummSplitmix(plummSplitmix(seed)^step)^index);
    const double u1 = (double) ((h >> 11)+1)*(1.0/9007199254740992.0);
    const double u2 = (double) (plummSplitmix(h) >> 11)*(1.0/9007199254740992.0);
    return sqrt(-2*log(u1))*cos(2*3.141592653589793*u2);
}

/** The bin of position (PLUMED DRR's sampleAddress), or -1 outside [min, max]. */
DEVICE long long plummExtendedAddress(GLOBAL const double* P, const double* position) {
    const int dim = (int) P[PLUMM_X_NUM_CVS];
    long long address = 0, shift = 1;
    for (int i = 0; i < dim; i++) {
        const double minimum = P[i*PLUMM_X_STRIDE+PLUMM_X_MINIMUM], maximum = P[i*PLUMM_X_STRIDE+PLUMM_X_MAXIMUM];
        const long long bins = (long long) P[i*PLUMM_X_STRIDE+PLUMM_X_BINS];
        if (position[i] < minimum || position[i] > maximum)
            return -1;
        long long index = (long long) floor((position[i]-minimum)/((maximum-minimum)/(double) bins));
        if (index == bins)
            index = bins-1;
        address += shift*index;
        shift *= bins;
    }
    return address;
}

/** CV values for this evaluation: raw values wrapped like the host's Variable.normalize. */
DEVICE void plummExtendedValues(GLOBAL const double* P, GLOBAL const double* raw, double* values) {
    const int dim = (int) P[PLUMM_X_NUM_CVS];
    for (int i = 0; i < dim; i++)
        values[i] = plummExtendedNormalize(P, i, raw[i]);
}

/**
 * Process one integration step (DRR calculate then update): spring forces from
 * values and lambda, the ABF sample at lambda's bin (ramped bias force), the
 * CZAR sample at the CV bin, then lambda's leapfrog/split-Langevin move.
 */
DEVICE void plummExtendedStep(GLOBAL const double* P, GLOBAL double* S, GLOBAL double* abfCounts,
        GLOBAL double* abfSums, GLOBAL double* czarCounts, GLOBAL double* czarSums, const double* values,
        PLUMM_U64 seed, PLUMM_U64 step) {
    const int dim = (int) P[PLUMM_X_NUM_CVS];
    if (S[PLUMM_XS_INITIALIZED] == 0) {
        for (int i = 0; i < dim; i++)
            S[PLUMM_XS_LAMBDA+i] = values[i];
        S[PLUMM_XS_INITIALIZED] = 1;
    }
    double energy = 0, lambda[3];
    for (int i = 0; i < dim; i++) {
        const double kappa = P[i*PLUMM_X_STRIDE+PLUMM_X_KAPPA];
        const double s = plummExtendedDifference(P, i, values[i], S[PLUMM_XS_LAMBDA+i]);
        S[PLUMM_XS_SPRING_FORCE+i] = kappa*s;
        energy += 0.5*kappa*s*s;
        lambda[i] = plummExtendedNormalize(P, i, S[PLUMM_XS_LAMBDA+i]);
        S[PLUMM_XS_LAMBDA+i] = lambda[i];
        S[PLUMM_XS_LAMBDA_FORCE+i] = lambda[i];
        S[PLUMM_XS_VELOCITY_REPORTED+i] = S[PLUMM_XS_VELOCITY_LAST+i];
    }
    S[PLUMM_XS_ENERGY] = energy;
    // ABF::store_getbias at lambda.
    long long address = plummExtendedAddress(P, lambda);
    if (address < 0) {
        for (int i = 0; i < dim; i++)
            S[PLUMM_XS_BIAS_FORCE+i] = 0;
    }
    else {
        const double count = abfCounts[address] += 1;
        double factor = 2*count/P[PLUMM_X_FULL_SAMPLES]-1;
        for (int i = 0; i < dim; i++)
            abfSums[address*dim+i] += S[PLUMM_XS_SPRING_FORCE+i];
        for (int i = 0; i < dim; i++) {
            factor = fmin(fmax(factor, 0.0), P[i*PLUMM_X_STRIDE+PLUMM_X_MAX_FACTOR]);
            S[PLUMM_XS_BIAS_FORCE+i] = -factor*abfSums[address*dim+i]/count;
        }
    }
    // CZAR at the CV.
    address = plummExtendedAddress(P, values);
    if (address >= 0) {
        czarCounts[address] += 1;
        for (int i = 0; i < dim; i++)
            czarSums[address*dim+i] += S[PLUMM_XS_SPRING_FORCE+i];
    }
    // Update.
    const double dt = P[PLUMM_X_DT];
    for (int i = 0; i < dim; i++) {
        GLOBAL const double* p = P+i*PLUMM_X_STRIDE;
        double wall = 0;
        if (p[PLUMM_X_WALL_KAPPA] != 0) {
            if (lambda[i] < p[PLUMM_X_WALL_LOWER])
                wall = -2*p[PLUMM_X_WALL_KAPPA]*(lambda[i]-p[PLUMM_X_WALL_LOWER]);
            else if (lambda[i] > p[PLUMM_X_WALL_UPPER])
                wall = -2*p[PLUMM_X_WALL_KAPPA]*(lambda[i]-p[PLUMM_X_WALL_UPPER]);
        }
        const double force = S[PLUMM_XS_SPRING_FORCE+i]+S[PLUMM_XS_BIAS_FORCE+i]+wall;
        const double half = 0.5*dt/p[PLUMM_X_MASS];
        double v = S[PLUMM_XS_VELOCITY+i]+force*half;
        for (int k = 0; k < 2; k++) {
            const double noise = (p[PLUMM_X_C2] != 0 ? plummExtendedNormal(seed, step, (PLUMM_U64) (2*i+k)) : 0.0);
            v = p[PLUMM_X_C1]*v+p[PLUMM_X_C2]*noise;
            if (k == 0)
                S[PLUMM_XS_VELOCITY_LAST+i] = v;
        }
        v = v+force*half;
        S[PLUMM_XS_VELOCITY+i] = v;
        S[PLUMM_XS_LAMBDA+i] = lambda[i]+v*dt;
    }
}

/** The spring on the CVs at the processed step's lambda: dV/ds into dVds, returning the energy. */
DEVICE double plummExtendedSpring(GLOBAL const double* P, GLOBAL const double* S, const double* values,
        GLOBAL double* dVds, int numCVs) {
    double energy = 0;
    for (int i = 0; i < numCVs; i++) {
        if (S[PLUMM_XS_INITIALIZED] == 0 || i >= (int) P[PLUMM_X_NUM_CVS]) {
            dVds[i] = 0;
            continue;
        }
        const double kappa = P[i*PLUMM_X_STRIDE+PLUMM_X_KAPPA];
        const double s = plummExtendedDifference(P, i, values[i], S[PLUMM_XS_LAMBDA_FORCE+i]);
        dVds[i] = kappa*s;
        energy += 0.5*kappa*s*s;
    }
    return energy;
}

)
