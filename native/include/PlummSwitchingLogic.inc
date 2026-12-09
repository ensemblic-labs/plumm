// PLUMED's RATIONAL switching function (tools/SwitchingFunction.cpp, PLUMED 2.10) and the minimum image of
// its Pbc::distance, shared verbatim by the device source (stringified by PLUMM_SOURCE) and the host
// (compiled as C++), as PlummPlumedRMSDLogic.inc. It must not contain preprocessor directives.
//
// A switching function is PLUMM_SWITCH_SIZE doubles (plummPrepareSwitch): 1/r0, 1/r0^2, d0, dmax, dmax^2,
// stretch, shift, nn, mm, simplified (2 nn = mm: 1/(1+x^nn)), fast (nn, mm even and d0 = 0: calculateSqr in
// x^2), and PLUMED's precomputed value, first and second derivatives at x = 1 (in x, then in x^2).
PLUMM_SOURCE(

/** Tools::fastpow: base^exp by squaring (exp >= 0). */
DEVICE double plummFastPow(double base, int exp) {
    double result = 1.0;
    while (exp) {
        if (exp & 1)
            result *= base;
        exp >>= 1;
        base *= base;
    }
    return result;
}

/**
 * rational::doRational: (1-x^n)/(1-x^m) and its derivative in dfunc, which holds the derivative at x = 1 on
 * entry; within 5e10 epsilon of x = 1, PLUMED's second-order expansion about it (result = its value there).
 */
DEVICE double plummRational(double rdist, double* dfunc, double secDev, int n, int m, int simplified,
                            double result) {
    if (simplified) {
        const double rNdist = plummFastPow(rdist, n-1);
        result = 1.0/(1.0+rNdist*rdist);
        *dfunc = -n*rNdist*result*result;
        return result;
    }
    const double eps = 2.220446049250313080847e-16;
    if (!((rdist > 1.0-5.0e10*eps) && (rdist < 1.0+5.0e10*eps))) {
        const double rNdist = plummFastPow(rdist, n-1);
        const double rMdist = plummFastPow(rdist, m-1);
        const double num = 1.0-rNdist*rdist;
        const double iden = 1.0/(1.0-rMdist*rdist);
        result = num*iden;
        *dfunc = ((m*result*rMdist)-(n*rNdist))*iden;
    }
    else {
        const double x = rdist-1.0;
        result = result+x*(*dfunc+0.5*x*secDev);
        *dfunc = *dfunc+x*secDev;
    }
    return result;
}

/** baseSwitch::calculate: s(distance), with dfunc = (ds/dr)/r; zero beyond dmax. */
DEVICE double plummSwitch(const double* sw, double distance, double* dfunc) {
    double res = 0.0;
    *dfunc = 0.0;
    if (distance <= sw[3]) {
        res = 1.0;
        const double rdist = (distance-sw[2])*sw[0];
        if (rdist > 0.0) {
            *dfunc = sw[12];
            res = plummRational(rdist, dfunc, sw[13], (int) sw[7], (int) sw[8], sw[9] != 0, sw[11]);
            *dfunc *= sw[0];
            *dfunc /= distance;
        }
        res = res*sw[5]+sw[6];
        *dfunc *= sw[5];
    }
    return res;
}

/** calculateSqr: from the squared distance, in x^2 when PLUMED's fast path applies. */
DEVICE double plummSwitchSqr(const double* sw, double distance2, double* dfunc) {
    if (sw[10] == 0)
        return plummSwitch(sw, sqrt(distance2), dfunc);
    double result = 0.0;
    *dfunc = 0.0;
    if (distance2 <= sw[4]) {
        const double rdist = distance2*sw[1];
        *dfunc = sw[14];
        result = plummRational(rdist, dfunc, sw[15], ((int) sw[7])/2, ((int) sw[8])/2, sw[9] != 0, sw[11]);
        *dfunc *= 2*sw[1];
        result = result*sw[5]+sw[6];
        *dfunc *= sw[5];
    }
    return result;
}

/**
 * The minimum image of d for OpenMM's reduced box vectors (box[3*i+k]: vector i; recip: 1/box[0], 1/box[4],
 * 1/box[8]), as PLUMED's Pbc::distance: the lattice reduction, then, for a triclinic box, the shortest of the
 * 27 neighbouring images.
 */
DEVICE void plummMinimumImage(double* d, const double* box, const double* recip) {
    double s = floor(d[2]*recip[2]+0.5);
    for (int k = 0; k < 3; k++)
        d[k] -= s*box[6+k];
    s = floor(d[1]*recip[1]+0.5);
    for (int k = 0; k < 3; k++)
        d[k] -= s*box[3+k];
    s = floor(d[0]*recip[0]+0.5);
    d[0] -= s*box[0];
    if (box[3] == 0 && box[6] == 0 && box[7] == 0)
        return;
    double best[3] = {d[0], d[1], d[2]};
    double bestNorm = d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
    for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++)
            for (int l = -1; l <= 1; l++) {
                double c[3];
                for (int k = 0; k < 3; k++)
                    c[k] = d[k]+i*box[k]+j*box[3+k]+l*box[6+k];
                const double norm = c[0]*c[0]+c[1]*c[1]+c[2]*c[2];
                if (norm < bestNorm) {
                    bestNorm = norm;
                    for (int k = 0; k < 3; k++)
                        best[k] = c[k];
                }
            }
    for (int k = 0; k < 3; k++)
        d[k] = best[k];
}

)
