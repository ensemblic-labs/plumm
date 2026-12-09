// Rotation of PLUMED's RMSD TYPE=OPTIMAL (tools/RMSD.cpp, optimalAlignment) and its derivative, shared
// verbatim by the device source (stringified by PLUMM_SOURCE) and the host (compiled as C++), as
// PlummDepositionLogic.inc. It must not contain preprocessor directives.
PLUMM_SOURCE(

/**
 * All eigenpairs of a symmetric 4x4 matrix by cyclic Jacobi rotations (overwrites a), eigenvalues
 * ascending; vectors[k][p] is component k of eigenvector p.
 */
DEVICE void plummEigen4All(double a[4][4], double* values, double vectors[4][4]) {
    double v[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = 0, diag = 0;
        for (int p = 0; p < 4; p++) {
            diag += a[p][p]*a[p][p];
            for (int r = p+1; r < 4; r++)
                off += a[p][r]*a[p][r];
        }
        if (off <= 1e-32*diag || off == 0)
            break;
        for (int p = 0; p < 3; p++)
            for (int r = p+1; r < 4; r++) {
                if (a[p][r] == 0)
                    continue;
                double theta = (a[r][r]-a[p][p])/(2*a[p][r]);
                double t = (theta >= 0 ? 1.0 : -1.0)/(fabs(theta)+sqrt(theta*theta+1));
                double c = 1/sqrt(t*t+1), s = t*c;
                for (int k = 0; k < 4; k++) {
                    double akp = a[k][p], akr = a[k][r];
                    a[k][p] = c*akp-s*akr;
                    a[k][r] = s*akp+c*akr;
                    double vkp = v[k][p], vkr = v[k][r];
                    v[k][p] = c*vkp-s*vkr;
                    v[k][r] = s*vkp+c*vkr;
                }
                for (int k = 0; k < 4; k++) {
                    double apk = a[p][k], ark = a[r][k];
                    a[p][k] = c*apk-s*ark;
                    a[r][k] = s*apk+c*ark;
                }
            }
    }
    int order[4] = {0, 1, 2, 3};
    for (int i = 1; i < 4; i++)
        for (int j = i; j > 0 && a[order[j]][order[j]] < a[order[j-1]][order[j-1]]; j--) {
            int swap = order[j];
            order[j] = order[j-1];
            order[j-1] = swap;
        }
    for (int p = 0; p < 4; p++) {
        values[p] = a[order[p]][order[p]];
        for (int k = 0; k < 4; k++)
            vectors[k][p] = v[k][order[p]];
    }
}

/** det of the 3x3 submatrix of a with rows r0 < r1 < r2 and columns c0 < c1 < c2. */
DEVICE double plummMinor3(double a[4][4], int r0, int r1, int r2, int c0, int c1, int c2) {
    return a[r0][c0]*(a[r1][c1]*a[r2][c2]-a[r1][c2]*a[r2][c1])-a[r0][c1]*(a[r1][c0]*a[r2][c2]-a[r1][c2]*a[r2][c0])+
           a[r0][c2]*(a[r1][c0]*a[r2][c1]-a[r1][c1]*a[r2][c0]);
}

/**
 * The lowest eigenvalue of a symmetric 4x4 matrix m (unchanged) and its unit eigenvector q: Newton's
 * method on the characteristic polynomial from below its smallest root (where it converges monotonically,
 * as in Theobald's QCP), then the largest row of the adjugate of m-lambda. A (nearly) degenerate lowest
 * eigenvalue, whose adjugate vanishes, falls back to Jacobi rotations.
 */
DEVICE double plummLowestEigen4(double m[4][4], double* q) {
    double b[4][4], mb[4][4], c[4], scale = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            b[i][j] = (i == j ? 1.0 : 0.0);
            scale += m[i][j]*m[i][j];
        }
    scale = sqrt(scale);
    if (scale == 0) {
        q[0] = 1;
        q[1] = q[2] = q[3] = 0;
        return 0;
    }
    // Faddeev-LeVerrier: det(lambda - m) = lambda^4 + c[3] lambda^3 + c[2] lambda^2 + c[1] lambda + c[0].
    for (int k = 1; k <= 4; k++) {
        double trace = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                double sum = 0;
                for (int l = 0; l < 4; l++)
                    sum += m[i][l]*b[l][j];
                mb[i][j] = sum;
            }
        for (int i = 0; i < 4; i++)
            trace += mb[i][i];
        c[4-k] = -trace/k;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                b[i][j] = mb[i][j]+(i == j ? c[4-k] : 0.0);
    }
    // The Frobenius norm bounds every eigenvalue, so -scale lies below the smallest root.
    double lambda = -scale;
    for (int iteration = 0; iteration < 100; iteration++) {
        double p = (((lambda+c[3])*lambda+c[2])*lambda+c[1])*lambda+c[0];
        double dp = ((4*lambda+3*c[3])*lambda+2*c[2])*lambda+c[1];
        if (!(dp < 0))
            break;
        double next = lambda-p/dp;
        if (!(next > lambda))
            break;
        lambda = next;
    }
    double a[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            a[i][j] = m[i][j]-(i == j ? lambda : 0.0);
    // Row i of the adjugate (symmetric): signed 3x3 minors without row j and column i.
    const int others[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    double best[4], bestNorm = 0;
    for (int i = 0; i < 4; i++) {
        double row[4], norm = 0;
        for (int j = 0; j < 4; j++) {
            const int* r = others[j];
            const int* cl = others[i];
            row[j] = ((i+j)%2 == 0 ? 1.0 : -1.0)*plummMinor3(a, r[0], r[1], r[2], cl[0], cl[1], cl[2]);
            norm += row[j]*row[j];
        }
        if (norm > bestNorm) {
            bestNorm = norm;
            for (int j = 0; j < 4; j++)
                best[j] = row[j];
        }
    }
    if (!(bestNorm > 1e-24*scale*scale*scale*scale*scale*scale)) {
        double values[4], vectors[4][4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                a[i][j] = m[i][j];
        plummEigen4All(a, values, vectors);
        for (int k = 0; k < 4; k++)
            q[k] = vectors[k][0];
        return values[0];
    }
    const double inverse = 1/sqrt(bestNorm);
    for (int k = 0; k < 4; k++)
        q[k] = best[k]*inverse;
    return lambda;
}

/**
 * PLUMED's quaternion matrix m from rr01[3*a+b] = sum_i align_i (x_i-c)_a ref_ib, its lowest eigenpair
 * (returned eigenvalue, q) and the rotation[3*a+b] bringing the reference onto the positions.
 */
DEVICE double plummPlumedRotation(const double* r, double* rotation, double* q, double m[4][4]) {
    m[0][0] = 2.0*(-r[0]-r[4]-r[8]);
    m[1][1] = 2.0*(-r[0]+r[4]+r[8]);
    m[2][2] = 2.0*(+r[0]-r[4]+r[8]);
    m[3][3] = 2.0*(+r[0]+r[4]-r[8]);
    m[0][1] = m[1][0] = 2.0*(-r[5]+r[7]);
    m[0][2] = m[2][0] = 2.0*(+r[2]-r[6]);
    m[0][3] = m[3][0] = 2.0*(-r[1]+r[3]);
    m[1][2] = m[2][1] = 2.0*(-r[1]-r[3]);
    m[1][3] = m[3][1] = 2.0*(-r[2]-r[6]);
    m[2][3] = m[3][2] = 2.0*(-r[5]-r[7]);
    const double lambda = plummLowestEigen4(m, q);
    rotation[0] = q[0]*q[0]+q[1]*q[1]-q[2]*q[2]-q[3]*q[3];
    rotation[4] = q[0]*q[0]-q[1]*q[1]+q[2]*q[2]-q[3]*q[3];
    rotation[8] = q[0]*q[0]-q[1]*q[1]-q[2]*q[2]+q[3]*q[3];
    rotation[1] = 2*(+q[0]*q[3]+q[1]*q[2]);
    rotation[2] = 2*(-q[0]*q[2]+q[1]*q[3]);
    rotation[5] = 2*(+q[0]*q[1]+q[2]*q[3]);
    rotation[3] = 2*(-q[0]*q[3]+q[1]*q[2]);
    rotation[6] = 2*(+q[0]*q[2]+q[1]*q[3]);
    rotation[7] = 2*(-q[0]*q[1]+q[2]*q[3]);
    return lambda;
}

/**
 * d(dist)/d(rr01) from g[3*a+b] = d(dist)/d(rotation[a][b]): PLUMED's first-order perturbation of the
 * lowest eigenvector (dq_dm, dm_drr01 for align != displace). Its sum over the other eigenvectors,
 * -(m-lambda)^+ applied to the part of d(dist)/dq orthogonal to q, solves (m-lambda+q q^T) y = -that part.
 */
DEVICE void plummPlumedRotationGradient(const double* g, const double* q, double lambda, double m[4][4],
                                        double* out) {
    double dq[4];
    dq[0] = 2*(g[0]*q[0]+g[4]*q[0]+g[8]*q[0]+g[1]*q[3]-g[2]*q[2]+g[5]*q[1]-g[3]*q[3]+g[6]*q[2]-g[7]*q[1]);
    dq[1] = 2*(g[0]*q[1]-g[4]*q[1]-g[8]*q[1]+g[1]*q[2]+g[2]*q[3]+g[5]*q[0]+g[3]*q[2]+g[6]*q[3]-g[7]*q[0]);
    dq[2] = 2*(-g[0]*q[2]+g[4]*q[2]-g[8]*q[2]+g[1]*q[1]-g[2]*q[0]+g[5]*q[3]+g[3]*q[1]+g[6]*q[0]+g[7]*q[3]);
    dq[3] = 2*(-g[0]*q[3]-g[4]*q[3]+g[8]*q[3]+g[1]*q[0]+g[2]*q[1]+g[5]*q[2]-g[3]*q[0]+g[6]*q[1]+g[7]*q[2]);
    const double along = dq[0]*q[0]+dq[1]*q[1]+dq[2]*q[2]+dq[3]*q[3];
    double a[4][5];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++)
            a[i][j] = m[i][j]-(i == j ? lambda : 0.0)+q[i]*q[j];
        a[i][4] = -(dq[i]-along*q[i]);
    }
    // Gaussian elimination with partial pivoting.
    for (int col = 0; col < 4; col++) {
        int pivot = col;
        for (int i = col+1; i < 4; i++)
            if (fabs(a[i][col]) > fabs(a[pivot][col]))
                pivot = i;
        for (int j = col; j < 5; j++) {
            double swap = a[col][j];
            a[col][j] = a[pivot][j];
            a[pivot][j] = swap;
        }
        for (int i = col+1; i < 4; i++) {
            const double factor = a[i][col]/a[col][col];
            for (int j = col; j < 5; j++)
                a[i][j] -= factor*a[col][j];
        }
    }
    double y[4];
    for (int i = 3; i >= 0; i--) {
        double sum = a[i][4];
        for (int j = i+1; j < 4; j++)
            sum -= a[i][j]*y[j];
        y[i] = sum/a[i][i];
    }
    double e[4][4];
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++)
            e[j][k] = y[j]*q[k];
    double s01 = e[0][1]+e[1][0], s02 = e[0][2]+e[2][0], s03 = e[0][3]+e[3][0];
    double s12 = e[1][2]+e[2][1], s13 = e[1][3]+e[3][1], s23 = e[2][3]+e[3][2];
    out[0] = 2*(-e[0][0]-e[1][1]+e[2][2]+e[3][3]);
    out[4] = 2*(-e[0][0]+e[1][1]-e[2][2]+e[3][3]);
    out[8] = 2*(-e[0][0]+e[1][1]+e[2][2]-e[3][3]);
    out[1] = 2*(-s03-s12);
    out[3] = 2*(s03-s12);
    out[2] = 2*(s02-s13);
    out[6] = 2*(-s02-s13);
    out[5] = 2*(-s01-s23);
    out[7] = 2*(s01-s23);
}

)
