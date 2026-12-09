#ifndef PLUMM_CV_BIAS_KERNELS_H_
#define PLUMM_CV_BIAS_KERNELS_H_

#include "PlummCVBias.h"
#include "PlummKernelSet.h"
#include "openmm/KernelImpl.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/Vec3.h"
#include "openmm/internal/SplineFitter.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace PlummPlugin {

/** What one force evaluation does beyond the bias (decided by CVBiasForceImpl). */
struct PlummStepActions {
    bool sample = false;     // Update the tracker statistics with denominator tau.
    double tau = 0;
    bool deposit = false;    // Deposit from this evaluation's CVs and bias, before its energy and forces.
    int record = 0;          // Record slot of the deposition.
    double count = 0;        // Tracker sample count after this evaluation's sample.
    bool extended = false;   // Process the extended system's step (eABF samples and lambda move).
    long long step = 0;      // The step being processed (keys the extended thermostat's random numbers).
};

/**
 * Platform kernel. Scheduling of tracking samples and depositions is decided by CVBiasForceImpl.
 */
class CalcCVBiasKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() {
        return "PlummCalcCVBias";
    }
    CalcCVBiasKernel(std::string name, const OpenMM::Platform& platform) : KernelImpl(name, platform) {
    }
    virtual void initialize(const OpenMM::System& system, const CVBiasForce& force) = 0;
    /**
     * Evaluate CVs, apply the grid bias (if any) and, if sample is true, update
     * the statistics with running-average denominator tau. Returns the energy
     * if the platform does not accumulate it on the device.
     */
    virtual double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy,
                           const PlummStepActions& actions) = 0;
    /** Parameters (PlummDepositionParameter) and excluded boxes [lo, hi] per CV of device-resident deposition. */
    virtual void configureDeposition(OpenMM::ContextImpl& context, const std::vector<double>& parameters,
                                     const std::vector<double>& excluded) = 0;
    virtual void setDepositionState(OpenMM::ContextImpl& context, const std::vector<double>& state) = 0;
    /** The state (PlummDepositionState) followed by [numKernels, numDeltas, size before the last deposition]. */
    virtual void getDepositionState(OpenMM::ContextImpl& context, std::vector<double>& state) = 0;
    /** The bias energy at the current coordinates, with no other effect. */
    virtual double getBiasEnergy(OpenMM::ContextImpl& context) = 0;
    /** The first numRecords deposition records (PLUMM_R_SIZE each). */
    virtual void getDepositionRecords(OpenMM::ContextImpl& context, int numRecords, std::vector<double>& records) = 0;
    virtual void getCVValues(OpenMM::ContextImpl& context, std::vector<double>& values) = 0;
    virtual void updateBiasGrid(OpenMM::ContextImpl& context, const std::vector<double>& values) = 0;
    /** See CVBiasForce::updateBiasFromKernels; returns max(P). */
    virtual double updateBiasFromKernels(OpenMM::ContextImpl& context, const std::vector<double>& centers,
                                         const std::vector<double>& sigmas, const std::vector<double>& amplitudes,
                                         int numKernels, bool reset, bool clampNegative, double normalization,
                                         double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff) = 0;
    /**
     * Add one or more kernel rows to the platform's kernel set in order
     * (PlummKernelSet::add, appending the deltas after the first) and update Zed
     * once (PlummKernelSet::normalization, or fullNormalization if full).
     * result receives [Zed, numKernels, numDeltas, sum |delta amplitude|].
     * With no rows (and full) only Zed is recomputed.
     */
    virtual void depositKernel(OpenMM::ContextImpl& context, const std::vector<double>& rows,
                               const PlummKernelParameters& parameters, bool full, std::vector<double>& result) = 0;
    /** updateBiasFromKernels with the platform's kernel set, or with its last deltas; returns max(P). */
    virtual double updateBiasFromKernelSet(OpenMM::ContextImpl& context, bool deltas, bool reset, bool clampNegative,
                                           double normalization, double prefactorKT, double epsilon, double cutoff2,
                                           double valueAtCutoff) = 0;
    virtual void getKernelSet(OpenMM::ContextImpl& context, bool deltas, std::vector<double>& rows) = 0;
    /** Replace the kernel set (rows as getKernelSet) and clear the deltas. */
    virtual void setKernelSet(OpenMM::ContextImpl& context, const std::vector<double>& rows) = 0;
    /** See CVBiasForce::addHillToBiasGrid. */
    virtual void addHill(OpenMM::ContextImpl& context, const std::vector<double>& center,
                         const std::vector<double>& sigma, double height, double cutoff, double valueAtCutoff,
                         double stretch) = 0;
    virtual void getBiasGrid(OpenMM::ContextImpl& context, std::vector<double>& values) = 0;
    /** The probability grid's high (or, if residual, low) part. */
    virtual void getProbabilityGrid(OpenMM::ContextImpl& context, bool residual, std::vector<double>& values) = 0;
    /** Set the high part and zero the low part, or (residual) set only the low part. */
    virtual void setProbabilityGrid(OpenMM::ContextImpl& context, const std::vector<double>& values, bool residual) = 0;
    /** Extended system (PlummExtendedLogic.inc): parameters and seed, state, and accumulator grids. */
    virtual void configureExtendedSystem(OpenMM::ContextImpl& context, const std::vector<double>& parameters,
                                         unsigned long long seed) = 0;
    virtual void getExtendedState(OpenMM::ContextImpl& context, std::vector<double>& state) = 0;
    virtual void setExtendedState(OpenMM::ContextImpl& context, const std::vector<double>& state) = 0;
    virtual void getExtendedGrids(OpenMM::ContextImpl& context, std::vector<double>& grids) = 0;
    virtual void setExtendedGrids(OpenMM::ContextImpl& context, const std::vector<double>& grids) = 0;
    virtual void getStatistics(OpenMM::ContextImpl& context, std::vector<double>& mean,
                               std::vector<double>& m2, std::vector<double>& values) = 0;
    virtual void setStatistics(OpenMM::ContextImpl& context, const std::vector<double>& mean,
                               const std::vector<double>& m2) = 0;
};

/**
 * Shared CV definitions for host implementations and tests. Periodic CVs are
 * wrapped like plumm.Variable.normalize/difference (Python floor modulo).
 */
inline double plummFloorMod(double a, double b) {
    double m = std::fmod(a, b);
    if (m != 0 && ((b < 0) != (m < 0)))
        m += b;
    return m;
}

// Device-resident deposition logic, shared with the device source (see PlummDepositionLogic.inc).
using std::exp;
using std::fmax;
using std::isfinite;
using std::pow;
using std::sqrt;
#define PLUMM_SOURCE(...) __VA_ARGS__
#define DEVICE inline
#define GLOBAL
#include "PlummDepositionLogic.inc"
using std::cos;
using std::floor;
using std::fmin;
using std::fmod;
using std::log;
#define PLUMM_U64 unsigned long long
#include "PlummExtendedLogic.inc"
#undef PLUMM_U64
using std::fabs;
#include "PlummPlumedRMSDLogic.inc"
using std::floor;
using std::sqrt;
#include "PlummSwitchingLogic.inc"
#undef GLOBAL
#undef DEVICE
#undef PLUMM_SOURCE

/** Periodic wrap used by OpenMM's reference tabulated functions. */
inline double plummWrap(double t, double minimum, double maximum) {
    double width = maximum-minimum;
    double s = (t-minimum)/width;
    return minimum+width*(s-std::floor(s));
}

/** Center RMSD reference positions on their centroid, as OpenMM's RMSDForce. */
inline std::vector<OpenMM::Vec3> plummCenterReference(const std::vector<OpenMM::Vec3>& reference, double& sumSquared) {
    OpenMM::Vec3 center;
    for (const OpenMM::Vec3& r : reference)
        center += r;
    center /= (double) reference.size();
    std::vector<OpenMM::Vec3> centered;
    sumSquared = 0;
    for (const OpenMM::Vec3& r : reference) {
        centered.push_back(r-center);
        sumSquared += centered.back().dot(centered.back());
    }
    return centered;
}

/**
 * Largest eigenvalue and its eigenvector of a symmetric 4x4 matrix (overwrites a), as the lowest of -a
 * (plummLowestEigen4, PlummPlumedRMSDLogic.inc). The device kernel does the same.
 */
inline double plummTopEigen4(double a[4][4], double q[4]) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            a[i][j] = -a[i][j];
    return -plummLowestEigen4(a, q);
}

/**
 * RMSD from the correlation matrix R[3*i+j] = sum x_i*ref_j of centered
 * coordinates (Coutsias et al., doi:10.1002/jcc.20110), with OpenMM
 * RMSDForce's rotation matrix in rotation[9] (row-major, as its buffer).
 * Returns 0, as RMSDForce, when the mean square deviation is below 1e-20.
 */
inline double plummRMSDFromCorrelation(const double* R, double sumSquared, double sumReference, int n,
                                       double* rotation) {
    double F[4][4] = {
        {R[0]+R[4]+R[8], R[5]-R[7], R[6]-R[2], R[1]-R[3]},
        {R[5]-R[7], R[0]-R[4]-R[8], R[1]+R[3], R[6]+R[2]},
        {R[6]-R[2], R[1]+R[3], -R[0]+R[4]-R[8], R[5]+R[7]},
        {R[1]-R[3], R[6]+R[2], R[5]+R[7], -R[0]-R[4]+R[8]}};
    double q[4];
    double msd = (sumSquared+sumReference-2*plummTopEigen4(F, q))/n;
    double q00 = q[0]*q[0], q01 = q[0]*q[1], q02 = q[0]*q[2], q03 = q[0]*q[3];
    double q11 = q[1]*q[1], q12 = q[1]*q[2], q13 = q[1]*q[3];
    double q22 = q[2]*q[2], q23 = q[2]*q[3], q33 = q[3]*q[3];
    const double b[9] = {q00+q11-q22-q33, 2*(q12-q03), 2*(q13+q02), 2*(q12+q03), q00-q11+q22-q33,
                         2*(q23-q01), 2*(q13-q02), 2*(q23+q01), q00-q11-q22+q33};
    for (int i = 0; i < 9; i++)
        rotation[i] = b[i];
    return (msd < 1e-20 ? 0.0 : std::sqrt(msd));
}

/** A PLUMED RMSD CV prepared as PLUMED's RMSD::set: normalized weights, reference centred with align. */
struct PlummPlumedRMSD {
    std::vector<OpenMM::Vec3> reference;
    std::vector<double> align, displace;
    bool optimal, squared, equal, pbc;
};

inline std::vector<double> plummNormalizedWeights(const std::vector<double>& weights) {
    double total = 0;
    for (double w : weights)
        total += w;
    std::vector<double> out(weights.size(), 1.0/weights.size());
    if (total > std::numeric_limits<double>::epsilon())
        for (int i = 0; i < (int) weights.size(); i++)
            out[i] = weights[i]/total;
    return out;
}

inline PlummPlumedRMSD plummPreparePlumedRMSD(const CVBiasForce& force, int index) {
    PlummPlumedRMSD cv;
    const std::vector<double>& w = force.getCVWeights(index);
    const int n = w.size()/2;
    cv.align = plummNormalizedWeights(std::vector<double>(w.begin(), w.begin()+n));
    cv.displace = plummNormalizedWeights(std::vector<double>(w.begin()+n, w.end()));
    cv.reference = force.getRMSDReferencePositions(index);
    OpenMM::Vec3 center;
    for (int i = 0; i < n; i++)
        center += cv.reference[i]*cv.align[i];
    for (OpenMM::Vec3& r : cv.reference)
        r -= center;
    cv.optimal = force.getCVParameters(index)[0] != 0;
    cv.squared = force.getCVParameters(index)[1] != 0;
    cv.equal = (cv.align == cv.displace);  // PLUMED compares the normalized vectors exactly.
    cv.pbc = force.getCVUsesPeriodicBoundaryConditions(index);
    return cv;
}

/**
 * PLUMED's RMSD (RMSD::calculate) at x, made whole in order first if pbc (box: OpenMM's reduced vectors);
 * forces receives -ds/dx.
 */
inline double plummPlumedRMSDValue(const PlummPlumedRMSD& cv, std::vector<OpenMM::Vec3> x, const OpenMM::Vec3* box,
                                   std::vector<OpenMM::Vec3>& forces) {
    const int n = x.size();
    if (cv.pbc)
        for (int i = 1; i < n; i++) {
            OpenMM::Vec3 d = x[i]-x[i-1];
            d -= box[2]*std::floor(d[2]/box[2][2]+0.5);
            d -= box[1]*std::floor(d[1]/box[1][1]+0.5);
            d -= box[0]*std::floor(d[0]/box[0][0]+0.5);
            x[i] = x[i-1]+d;
        }
    const std::vector<double>& a = cv.align;
    const std::vector<double>& w = cv.displace;
    const std::vector<OpenMM::Vec3>& ref = cv.reference;
    std::vector<OpenMM::Vec3> derivatives(n);
    OpenMM::Vec3 center;
    for (int i = 0; i < n; i++)
        center += x[i]*a[i];
    double dist = 0;
    if (!cv.optimal) {
        OpenMM::Vec3 aref, dpos, dref;
        for (int i = 0; i < n; i++) {
            aref += ref[i]*a[i];
            dpos += x[i]*w[i];
            dref += ref[i]*w[i];
        }
        OpenMM::Vec3 shift = (center-aref)-(dpos-dref);
        for (int i = 0; i < n; i++) {
            OpenMM::Vec3 displacement = (x[i]-center)-(ref[i]-aref);
            dist += w[i]*displacement.dot(displacement);
            derivatives[i] = (displacement*w[i]+shift*a[i])*2;
        }
    }
    else {
        double rr01[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, rotation[9], q[4], m[4][4];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 3; k++)
                    rr01[3*j+k] += a[i]*(x[i][j]-center[j])*ref[i][k];
        const double lambda = plummPlumedRotation(rr01, rotation, q, m);
        std::vector<OpenMM::Vec3> d(n);
        double g[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        OpenMM::Vec3 h;
        for (int i = 0; i < n; i++) {
            const OpenMM::Vec3& r = ref[i];
            d[i] = x[i]-center-OpenMM::Vec3(rotation[0]*r[0]+rotation[1]*r[1]+rotation[2]*r[2],
                                            rotation[3]*r[0]+rotation[4]*r[1]+rotation[5]*r[2],
                                            rotation[6]*r[0]+rotation[7]*r[1]+rotation[8]*r[2]);
            const double weight = (cv.equal ? a[i] : w[i]);
            dist += weight*d[i].dot(d[i]);
            derivatives[i] = d[i]*(2*weight);
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 3; k++)
                    g[3*j+k] -= 2*w[i]*d[i][j]*r[k];
            h -= d[i]*(2*w[i]);
        }
        if (!cv.equal) {
            // The rotation and centre depend on the alignment, which differs from the displacement weights.
            double drr01[9];
            plummPlumedRotationGradient(g, q, lambda, m, drr01);
            for (int i = 0; i < n; i++) {
                const OpenMM::Vec3& r = ref[i];
                derivatives[i] += (OpenMM::Vec3(drr01[0]*r[0]+drr01[1]*r[1]+drr01[2]*r[2],
                                                drr01[3]*r[0]+drr01[4]*r[1]+drr01[5]*r[2],
                                                drr01[6]*r[0]+drr01[7]*r[1]+drr01[8]*r[2])+h)*a[i];
            }
        }
    }
    double value = dist, scale = 1;
    if (!cv.squared) {
        value = std::sqrt(dist);
        scale = (value > 0 ? 0.5/value : 0.0);
    }
    forces.resize(n);
    for (int i = 0; i < n; i++)
        forces[i] = derivatives[i]*(-scale);
    return value;
}

/** Grid node coordinates as numpy.linspace computes them (plumm.Variable.axis). */
inline std::vector<double> plummLinspace(int size, double minimum, double maximum) {
    std::vector<double> axis(size);
    double step = (maximum-minimum)/(size-1);
    for (int i = 0; i < size; i++)
        axis[i] = i*step+minimum;
    axis[size-1] = maximum;
    return axis;
}

/**
 * Conservative node-index boxes [lo, hi] per kernel and axis, within which a
 * kernel can be inside its cutoff (|delta| < sqrt(cutoff2)*sigma), with a margin
 * of two nodes. Periodic boxes are unclamped and tested modulo size-1 (the last
 * node duplicates the first). Pruning with them is exact: nodes inside a box
 * still apply the full cutoff test.
 */
inline std::vector<int> plummKernelBoxes(const CVBiasForce& force, const std::vector<double>& centers,
                                        const std::vector<double>& sigmas, int numKernels, double cutoff2) {
    const std::vector<int>& sizes = force.getBiasGridSizes();
    const int dim = sizes.size();
    std::vector<int> boxes(2*dim*numKernels);
    for (int k = 0; k < numKernels; k++)
        for (int i = 0; i < dim; i++) {
            const double minimum = force.getBiasGridMinima()[i], maximum = force.getBiasGridMaxima()[i];
            const double spacing = (maximum-minimum)/(sizes[i]-1);
            const double reach = std::sqrt(cutoff2)*sigmas[k*dim+i];
            double lo = std::floor((centers[k*dim+i]-reach-minimum)/spacing)-2;
            double hi = std::ceil((centers[k*dim+i]+reach-minimum)/spacing)+2;
            // Kernels wider than the grid cover it entirely.
            lo = std::max(lo, -2.0*sizes[i]);
            hi = std::min(hi, 3.0*sizes[i]);
            if (!force.getBiasGridPeriodic()) {
                lo = std::max(lo, 0.0);
                hi = std::min(hi, sizes[i]-1.0);
            }
            boxes[2*(k*dim+i)] = (int) lo;
            boxes[2*(k*dim+i)+1] = (int) hi;
        }
    return boxes;
}

/** Whether node index j along an axis of the given size lies in [lo, hi] (see plummKernelBoxes). */
inline bool plummInBox(int j, int lo, int hi, int size, bool periodic) {
    if (!periodic)
        return j >= lo && j <= hi;
    const int period = size-1;
    if (hi-lo+1 >= period)
        return true;
    return (((j%period)-lo)%period+period)%period <= hi-lo;
}

/** Uniform spline axes, as OpenMM's reference tabulated functions build them. */
inline std::vector<double> plummGridAxis(int size, double minimum, double maximum) {
    std::vector<double> axis(size);
    for (int i = 0; i < size; i++)
        axis[i] = minimum+i*(maximum-minimum)/(size-1);
    return axis;
}

/**
 * One line of OpenMM's SplineFitter::createSpline (natural, or periodic by
 * Sherman-Morrison), with its arithmetic, for line values y (y[0] and y[n-1]
 * are separate inputs even when periodic). mode 0 returns the second
 * derivatives; mode 1 returns evaluateSplineDerivative at each node, as
 * create2DSpline/create3DSpline do for their derivative fields.
 */
inline std::vector<double> plummSplineLine(const std::vector<double>& x, const std::vector<double>& y, bool periodic,
                                           int mode) {
    const int n = x.size();
    std::vector<double> sol(n), gamma(n), z(n), out(n);
    if (periodic) {
        const int m = n-1;
        auto a = [&] (int i) { return i == 0 ? x[n-1]-x[n-2] : x[i]-x[i-1]; };
        auto b0 = [&] (int i) { return i == 0 ? 2.0*(x[1]-x[0]+x[n-1]-x[n-2]) : 2.0*(x[i+1]-x[i-1]); };
        auto c = [&] (int i) { return i == 0 ? x[1]-x[0] : x[i+1]-x[i]; };
        auto r = [&] (int i) {
            return i == 0 ? 6.0*((y[1]-y[0])/(x[1]-x[0]) - (y[n-1]-y[n-2])/(x[n-1]-x[n-2])) :
                            6.0*((y[i+1]-y[i])/(x[i+1]-x[i]) - (y[i]-y[i-1])/(x[i]-x[i-1]));
        };
        const double beta0 = a(0), alpha = c(m-1), gam = -b0(0);
        auto b = [&] (int i) { return i == 0 ? b0(0)-gam : (i == m-1 ? b0(i)-alpha*beta0/gam : b0(i)); };
        sol[0] = r(0)/b(0);
        double beta = b(0);
        for (int i = 1; i < m; i++) {
            gamma[i] = c(i-1)/beta;
            beta = b(i)-a(i)*gamma[i];
            sol[i] = (r(i)-a(i)*sol[i-1])/beta;
        }
        for (int i = m-2; i >= 0; i--)
            sol[i] -= gamma[i+1]*sol[i+1];
        z[0] = gam/b(0);
        beta = b(0);
        for (int i = 1; i < m; i++) {
            beta = b(i)-a(i)*gamma[i];
            z[i] = ((i == m-1 ? alpha : 0.0)-a(i)*z[i-1])/beta;
        }
        for (int i = m-2; i >= 0; i--)
            z[i] -= gamma[i+1]*z[i+1];
        const double scale = (sol[0]+beta0*sol[m-1]/gam)/(1.0+z[0]+beta0*z[m-1]/gam);
        for (int i = 0; i < m; i++)
            sol[i] -= scale*z[i];
        sol[m] = sol[0];
    }
    else {
        auto edge = [&] (int i) { return i == 0 || i == n-1; };
        auto a = [&] (int i) { return edge(i) ? 0.0 : x[i]-x[i-1]; };
        auto b = [&] (int i) { return edge(i) ? 1.0 : 2.0*(x[i+1]-x[i-1]); };
        auto c = [&] (int i) { return edge(i) ? 0.0 : x[i+1]-x[i]; };
        auto r = [&] (int i) {
            return edge(i) ? 0.0 : 6.0*((y[i+1]-y[i])/(x[i+1]-x[i]) - (y[i]-y[i-1])/(x[i]-x[i-1]));
        };
        sol[0] = r(0)/b(0);
        double beta = b(0);
        for (int i = 1; i < n; i++) {
            gamma[i] = c(i-1)/beta;
            beta = b(i)-a(i)*gamma[i];
            sol[i] = (r(i)-a(i)*sol[i-1])/beta;
        }
        for (int i = n-2; i >= 0; i--)
            sol[i] -= gamma[i+1]*sol[i+1];
    }
    if (mode == 0)
        return sol;
    for (int j = 0; j < n; j++) {
        // SplineFitter's interval search for t = x[j]: the last interval ends at x[n-1].
        const int lower = std::min(j, n-2), upper = lower+1;
        const double dx = x[upper]-x[lower];
        const double a = (x[upper]-x[j])/dx;
        const double b = 1.0-a;
        const double dadx = -1.0/dx;
        out[j] = dadx*y[lower]-dadx*y[upper]+((1.0-3.0*a*a)*sol[lower] + (3.0*b*b-1.0)*sol[upper])*dx/6.0;
    }
    return out;
}

/**
 * plummSplineLine is linear in y, so out = M*y for an n x n matrix shared by
 * every line along an axis. Appends M in compressed sparse rows (n+1 rowStart
 * entries indexing the shared columns/coefficients), dropping entries below
 * 1e-19*max|M[j][:]|. The inverse of the spline system decays geometrically
 * away from the diagonal, so rows keep a bounded number of entries.
 */
inline void plummSplineOperator(const std::vector<double>& x, bool periodic, int mode, std::vector<int>& rowStart, std::vector<int>& columns,
                                std::vector<double>& coefficients) {
    const int n = x.size();
    std::vector<std::vector<double> > matrix(n);
    std::vector<double> unit(n, 0.0);
    for (int k = 0; k < n; k++) {
        unit[k] = 1.0;
        std::vector<double> column = plummSplineLine(x, unit, periodic, mode);
        unit[k] = 0.0;
        for (int j = 0; j < n; j++)
            matrix[j].push_back(column[j]);
    }
    for (int j = 0; j < n; j++) {
        rowStart.push_back(columns.size());
        double largest = 0;
        for (double v : matrix[j])
            largest = std::max(largest, std::fabs(v));
        for (int k = 0; k < n; k++)
            if (matrix[j][k] != 0 && std::fabs(matrix[j][k]) >= 1e-19*largest) {
                columns.push_back(k);
                coefficients.push_back(matrix[j][k]);
            }
    }
    rowStart.push_back(columns.size());
}

/** Doubles per prepared switching function (PlummSwitchingLogic.inc). */
const int PLUMM_SWITCH_SIZE = 16;

/**
 * PLUMED's RATIONAL R_0 D_0 NN MM D_MAX (dmax 0: none) prepared as SwitchingFunction::set and the rational
 * constructor: MM = 0 means 2 NN; with D_MAX, stretched and shifted to 1 at r = 0 and 0 at D_MAX.
 */
inline std::vector<double> plummPrepareSwitch(double r0, double d0, int nn, int mm, double dmax) {
    if (mm == 0)
        mm = 2*nn;
    const double big = std::numeric_limits<double>::max();
    std::vector<double> sw(PLUMM_SWITCH_SIZE, 0.0);
    sw[0] = 1.0/r0;
    sw[1] = sw[0]*sw[0];
    sw[2] = d0;
    sw[3] = (dmax > 0 ? dmax : big);
    sw[4] = (dmax > 0 && dmax < std::sqrt(big) ? dmax*dmax : big);
    sw[5] = 1.0;
    sw[6] = 0.0;
    sw[7] = nn;
    sw[8] = mm;
    sw[9] = (2*nn == mm ? 1.0 : 0.0);
    sw[10] = (nn%2 == 0 && mm%2 == 0 && d0 == 0.0 ? 1.0 : 0.0);
    sw[11] = static_cast<double>(nn)/mm;
    sw[12] = 0.5*nn*(nn-mm)/static_cast<double>(mm);
    sw[13] = (nn*(mm*mm-3.0*mm*(-1+nn)+nn*(-3+2*nn)))/(6.0*mm);
    if (sw[10] != 0) {
        const int nnf = nn/2, mmf = mm/2;
        sw[14] = 0.5*nnf*(nnf-mmf)/static_cast<double>(mmf);
        sw[15] = (nnf*(mmf*mmf-3.0*mmf*(-1+nnf)+nnf*(-3+2*nnf)))/(6.0*mmf);
    }
    if (dmax > 0) {
        double dummy;
        const double s0 = plummSwitch(sw.data(), 0.0, &dummy), sd = plummSwitch(sw.data(), dmax, &dummy);
        sw[5] = 1.0/(s0-sd);
        sw[6] = -sd*sw[5];
    }
    return sw;
}

/** A switching-sum CV prepared for evaluation: switching functions, normalized centre weights. */
struct PlummSwitchingSum {
    CVBiasForce::SwitchingTerms terms;
    std::vector<double> switches;  // PLUMM_SWITCH_SIZE per switching function
    bool pbc;
};

inline PlummSwitchingSum plummPrepareSwitchingSum(const CVBiasForce& force, int index) {
    PlummSwitchingSum cv;
    cv.terms = force.getSwitchingTerms(index);
    cv.pbc = force.getCVUsesPeriodicBoundaryConditions(index);
    const std::vector<double>& s = cv.terms.switches;
    for (int k = 0; k < (int) s.size()/5; k++) {
        std::vector<double> sw = plummPrepareSwitch(s[5*k], s[5*k+1], (int) s[5*k+2], (int) s[5*k+3], s[5*k+4]);
        cv.switches.insert(cv.switches.end(), sw.begin(), sw.end());
    }
    std::vector<double>& w = cv.terms.centerWeights;
    for (int c = 0; c+1 < (int) cv.terms.centerStarts.size(); c++) {
        double total = 0;
        for (int j = cv.terms.centerStarts[c]; j < cv.terms.centerStarts[c+1]; j++)
            total += w[j];
        for (int j = cv.terms.centerStarts[c]; j < cv.terms.centerStarts[c+1]; j++)
            w[j] /= total;
    }
    return cv;
}

/** A switching sum at x (the CV's particles; box: OpenMM's reduced vectors); forces receives -ds/dx. */
inline double plummSwitchingSumValue(const PlummSwitchingSum& cv, const std::vector<OpenMM::Vec3>& x,
                                     const OpenMM::Vec3* box, std::vector<OpenMM::Vec3>& forces) {
    const CVBiasForce::SwitchingTerms& t = cv.terms;
    const double b[9] = {box[0][0], box[0][1], box[0][2], box[1][0], box[1][1], box[1][2],
                         box[2][0], box[2][1], box[2][2]};
    const double recip[3] = {1/b[0], 1/b[4], 1/b[8]};
    const int numCenters = (int) t.centerStarts.size()-1;
    std::vector<OpenMM::Vec3> centers(numCenters), centerForces(numCenters);
    for (int c = 0; c < numCenters; c++) {
        // CENTER: the members made whole in order, each at the minimum image of the previous one; the first
        // member plus the weighted offsets (the sum of the images of the steps before each member), as the
        // device computes it.
        const int begin = t.centerStarts[c];
        OpenMM::Vec3 offset, sum;
        for (int j = begin+1; j < t.centerStarts[c+1]; j++) {
            const OpenMM::Vec3 step = x[t.centerMembers[j]]-x[t.centerMembers[j-1]];
            double d[3] = {step[0], step[1], step[2]};
            if (cv.pbc)
                plummMinimumImage(d, b, recip);
            offset += OpenMM::Vec3(d[0], d[1], d[2]);
            sum += offset*t.centerWeights[j];
        }
        centers[c] = x[t.centerMembers[begin]]+sum;
    }
    forces.assign(x.size(), OpenMM::Vec3());
    double value = 0;
    for (int k = 0; k < (int) t.pairSwitches.size(); k++) {
        const int a = t.pairs[2*k], bb = t.pairs[2*k+1];
        const OpenMM::Vec3 pa = (a >= 0 ? x[a] : centers[-a-1]), pb = (bb >= 0 ? x[bb] : centers[-bb-1]);
        double d[3] = {pb[0]-pa[0], pb[1]-pa[1], pb[2]-pa[2]};
        if (cv.pbc)
            plummMinimumImage(d, b, recip);
        const double r2 = d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
        const double* sw = &cv.switches[PLUMM_SWITCH_SIZE*t.pairSwitches[k]];
        double dfunc;
        const double s = (t.squaredDistance ? plummSwitchSqr(sw, r2, &dfunc) : plummSwitch(sw, std::sqrt(r2), &dfunc));
        const double coord = t.pairWeights[k]*(s-t.pairReferences[k]);
        double factor = t.pairWeights[k]*dfunc;
        if (t.cmdist) {
            value += coord*coord;
            factor *= 2*coord;
        }
        else
            value += coord;
        // ds/d(pb) = factor*d, ds/d(pa) = -factor*d; forces are minus these.
        const OpenMM::Vec3 g(factor*d[0], factor*d[1], factor*d[2]);
        (a >= 0 ? forces[a] : centerForces[-a-1]) += g;
        (bb >= 0 ? forces[bb] : centerForces[-bb-1]) -= g;
    }
    for (int c = 0; c < numCenters; c++)
        for (int j = t.centerStarts[c]; j < t.centerStarts[c+1]; j++)
            forces[t.centerMembers[j]] += centerForces[c]*t.centerWeights[j];
    return value;
}

/** A frame CV prepared: normalized weights, the reference centred with them, its centre, the switch. */
struct PlummFrameCV {
    CVBiasForce::FrameTerms terms;
    std::vector<double> weights, pointWeights, switching;
    std::vector<OpenMM::Vec3> reference;
    OpenMM::Vec3 center;
    bool pbc;
};

inline PlummFrameCV plummPrepareFrameCV(const CVBiasForce& force, int index) {
    PlummFrameCV cv;
    cv.terms = force.getFrameTerms(index);
    cv.pbc = force.getCVUsesPeriodicBoundaryConditions(index);
    cv.weights = plummNormalizedWeights(cv.terms.weights);
    for (int j = 0; j < cv.terms.frameAtoms; j++) {
        cv.reference.push_back(OpenMM::Vec3(cv.terms.reference[3*j], cv.terms.reference[3*j+1],
                                            cv.terms.reference[3*j+2]));
        cv.center += cv.reference.back()*cv.weights[j];
    }
    for (OpenMM::Vec3& r : cv.reference)
        r -= cv.center;
    double total = 0;
    for (double w : cv.terms.pointWeights)
        total += w;
    for (double w : cv.terms.pointWeights)
        cv.pointWeights.push_back(w/total);
    if (cv.terms.mode == 1) {
        const std::vector<double>& p = cv.terms.switchParameters;
        cv.switching = plummPrepareSwitch(p[0], p[1], (int) p[2], (int) p[3], p[4]);
    }
    return cv;
}

/**
 * A frame CV at x (the CV's particles; box: OpenMM's reduced vectors); forces receives -ds/dx, including the
 * alignment's derivatives. expression(c, g) returns the mode-0 expression at the fitted-frame components c[3]
 * and stores its gradient in g[3].
 */
template <class Expression>
inline double plummFrameCVValue(const PlummFrameCV& cv, const std::vector<OpenMM::Vec3>& x, const OpenMM::Vec3* box,
                                std::vector<OpenMM::Vec3>& forces, Expression expression) {
    const CVBiasForce::FrameTerms& t = cv.terms;
    const double b[9] = {box[0][0], box[0][1], box[0][2], box[1][0], box[1][1], box[1][2],
                         box[2][0], box[2][1], box[2][2]};
    const double recip[3] = {1/b[0], 1/b[4], 1/b[8]};
    const int n = t.frameAtoms;
    // The template, made whole in order: each atom at the minimum image of the previous one.
    std::vector<OpenMM::Vec3> whole(x.begin(), x.begin()+n);
    for (int i = 1; i < n && t.framePbc; i++) {
        OpenMM::Vec3 step = x[i]-x[i-1];
        double d[3] = {step[0], step[1], step[2]};
        plummMinimumImage(d, b, recip);
        whole[i] = whole[i-1]+OpenMM::Vec3(d[0], d[1], d[2]);
    }
    OpenMM::Vec3 c;
    for (int i = 0; i < n; i++)
        c += whole[i]*cv.weights[i];
    double rr01[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < n; i++)
        for (int a = 0; a < 3; a++)
            for (int k = 0; k < 3; k++)
                rr01[3*a+k] += cv.weights[i]*(whole[i][a]-c[a])*cv.reference[i][k];
    double M[9], q[4], m[4][4];
    const double lambda = plummPlumedRotation(rr01, M, q, m);
    const OpenMM::Vec3 u = OpenMM::Vec3(t.origin[0], t.origin[1], t.origin[2])-cv.center;
    OpenMM::Vec3 origin = c;
    for (int j = 0; j < 3; j++)
        origin[j] += M[3*j]*u[0]+M[3*j+1]*u[1]+M[3*j+2]*u[2];
    forces.assign(x.size(), OpenMM::Vec3());
    double gM[9], value = 0;
    OpenMM::Vec3 gc;
    if (t.mode == 0) {
        OpenMM::Vec3 point, previous = x[t.pointMembers[0]], offset;
        point = previous*cv.pointWeights[0];
        for (int j = 1; j < (int) t.pointMembers.size(); j++) {
            OpenMM::Vec3 p = x[t.pointMembers[j]];
            if (t.pointPbc) {
                OpenMM::Vec3 step = p-x[t.pointMembers[j-1]];
                double d[3] = {step[0], step[1], step[2]};
                plummMinimumImage(d, b, recip);
                offset += OpenMM::Vec3(d[0], d[1], d[2]);
                p = previous+offset;
            }
            point += p*cv.pointWeights[j];
        }
        double d[3] = {point[0]-origin[0], point[1]-origin[1], point[2]-origin[2]};
        if (cv.pbc)
            plummMinimumImage(d, b, recip);
        double components[3], gf[3], h[3];
        for (int k = 0; k < 3; k++)
            components[k] = M[k]*d[0]+M[3+k]*d[1]+M[6+k]*d[2];
        value = expression(components, gf);
        for (int j = 0; j < 3; j++)
            h[j] = M[3*j]*gf[0]+M[3*j+1]*gf[1]+M[3*j+2]*gf[2];
        for (int j = 0; j < (int) t.pointMembers.size(); j++)
            forces[t.pointMembers[j]] -= OpenMM::Vec3(h[0], h[1], h[2])*cv.pointWeights[j];
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                gM[3*j+k] = d[j]*gf[k]-h[j]*u[k];
        gc = OpenMM::Vec3(-h[0], -h[1], -h[2]);
    }
    else {
        OpenMM::Vec3 H;
        for (int p : t.partners) {
            double d[3] = {x[p][0]-origin[0], x[p][1]-origin[1], x[p][2]-origin[2]};
            if (cv.pbc)
                plummMinimumImage(d, b, recip);
            double dfunc;
            value += plummSwitchSqr(cv.switching.data(), d[0]*d[0]+d[1]*d[1]+d[2]*d[2], &dfunc);
            const OpenMM::Vec3 g(dfunc*d[0], dfunc*d[1], dfunc*d[2]);
            forces[p] -= g;
            H -= g;
        }
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                gM[3*j+k] = H[j]*u[k];
        gc = H;
    }
    double out[9];
    plummPlumedRotationGradient(gM, q, lambda, m, out);
    for (int i = 0; i < n; i++)
        for (int a = 0; a < 3; a++) {
            const OpenMM::Vec3& r = cv.reference[i];
            forces[i][a] -= cv.weights[i]*(out[3*a]*r[0]+out[3*a+1]*r[1]+out[3*a+2]*r[2]+gc[a]);
        }
    return value;
}

} // namespace PlummPlugin

#endif
