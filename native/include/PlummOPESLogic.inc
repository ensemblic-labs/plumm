// Exact OPES KDE value and PLUMED's derivative. This derivative
// intentionally uses the cutoff-shifted kernel, independently of the energy.
PLUMM_SOURCE(
DEVICE double plummOPESBias(const double* raw, GLOBAL const double* rows, int count, int dim,
        int periodic, const double* widths, const double* parameters, double* derivs) {
    double probability = 0.0;
    for (int i = 0; i < dim; i++) derivs[i] = 0.0;
    const int stride = 2*dim+1;
    for (int k = 0; k < count; k++) {
        GLOBAL const double* kernel = rows+k*stride;
        double delta[3], q = 0.0;
        for (int i = 0; i < dim; i++) {
            delta[i] = raw[i]-kernel[i];
            if (periodic) delta[i] -= widths[i]*floor(delta[i]/widths[i]+0.5);
            q += (delta[i]/kernel[dim+i])*(delta[i]/kernel[dim+i]);
        }
        if (q >= parameters[3]) continue;
        const double value = kernel[2*dim]*(exp(-0.5*q)-parameters[4]);
        probability += value;
        for (int i = 0; i < dim; i++)
            derivs[i] -= delta[i]/(kernel[dim+i]*kernel[dim+i])*value;
    }
    const double denominator = probability+parameters[0]*parameters[2];
    for (int i = 0; i < dim; i++) derivs[i] *= parameters[1]/denominator;
    return parameters[1]*log(probability/parameters[0]+parameters[2]);
}
)
