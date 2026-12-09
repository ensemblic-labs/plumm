#ifndef PLUMM_CV_BIAS_H_
#define PLUMM_CV_BIAS_H_

#include "openmm/Context.h"
#include "openmm/Force.h"
#include "openmm/Vec3.h"
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace PlummPlugin {

/**
 * Device-resident CVs with an optional grid bias and adaptive-sigma tracking.
 *
 * CVs are evaluated on the platform in double precision, with OpenMM's
 * conventions: distances, angles and torsions; optimal-superposition RMSD (as
 * RMSDForce); radius of gyration (RGForce); the distance between two weighted
 * centroids (CustomCentroidBondForce with distance(g1,g2)); and pair sums over
 * two groups (CustomNonbondedForce with one interaction group and an energy
 * expression in r, e.g. CVPack's NumberOfContacts).
 *
 * Bias: when a grid is set, the force applies V(s) interpolated with the same
 * natural/periodic cubic splines as OpenMM's Continuous{1,2,3}DFunction
 * (SplineFitter), wrapping periodic arguments and returning zero energy and
 * force outside a nonperiodic grid, as CustomCVForce with a tabulated
 * function does. Without a grid the force contributes no energy or force.
 *
 * Tracking: when enabled and active, the first evaluation of each new
 * integration step inside [updateFrom, updateUntil) ps samples the CVs. As in
 * PLUMED OPES, the first eligible step only starts updates. Later samples
 * apply the running mean/M2 update with tau = min(count, stride), matching
 * plumm.OPES's host implementation. Statistics stay on the device until
 * getTrackerState() is called.
 */
class CVBiasForce : public OpenMM::Force {
public:
    enum CVType {
        Distance = 0,
        Torsion = 1,
        RMSD = 2,
        Angle = 3,
        RadiusOfGyration = 4,
        CentroidDistance = 5,
        PairSum = 6,
        PlumedRMSD = 7,
        SwitchingSum = 8,
        FrameCV = 9
    };
    /**
     * The terms of a SwitchingSum CV. A point is one of the CV's particles (code p >= 0: particles[p]) or the
     * weighted centre of some of them (code -c-1: centre c), as PLUMED's CENTER: weights normalized to sum to
     * one and, with pbc, the members first made whole in their order. Pair k joins points pairs[2k] and
     * pairs[2k+1] with switching function pairSwitches[k], weight pairWeights[k] and reference
     * pairReferences[k]. A switching function is five numbers: PLUMED's RATIONAL R_0, D_0, NN, MM (0: 2 NN)
     * and D_MAX (0: none).
     */
    struct SwitchingTerms {
        std::vector<int> centerStarts;      // centre c: members [centerStarts[c], centerStarts[c+1])
        std::vector<int> centerMembers;     // indices into the CV's particles
        std::vector<double> centerWeights;  // one per member, as given
        std::vector<int> pairs;
        std::vector<int> pairSwitches;
        std::vector<double> pairWeights, pairReferences;
        std::vector<double> switches;
        bool squaredDistance = false;       // COORDINATION: the switch from r^2 (calculateSqr)
        bool cmdist = false;                // CONTACTMAP CMDIST: the sum of squared terms
    };
    CVBiasForce();
    int addDistance(int atom1, int atom2, bool pbc);
    int addTorsion(int atom1, int atom2, int atom3, int atom4, bool pbc);
    /**
     * Optimal-superposition RMSD, as OpenMM's RMSDForce, without periodic
     * boundary conditions. referencePositions[i] belongs to particles[i].
     */
    int addRMSD(const std::vector<int>& particles, const std::vector<OpenMM::Vec3>& referencePositions);
    /**
     * PLUMED's RMSD (tools/RMSD.cpp): alignment weights align[i] (PLUMED's PDB
     * occupancy) and displacement weights displace[i] (beta), each normalized
     * to sum to one, or uniform if they sum to zero. optimal is TYPE=OPTIMAL
     * (Kearsley rotation fitted with align), otherwise TYPE=SIMPLE (centres
     * only); squared gives the mean square displacement. With pbc, the
     * particles are first made whole in their order, each at the minimum image
     * of the previous one (PLUMED's makeWhole). referencePositions[i] belongs
     * to particles[i].
     */
    int addPlumedRMSD(const std::vector<int>& particles, const std::vector<OpenMM::Vec3>& referencePositions,
                      const std::vector<double>& align, const std::vector<double>& displace, bool optimal,
                      bool squared, bool pbc);
    /**
     * PLUMED's COORDINATION or CONTACTMAP (SUM or CMDIST) with RATIONAL switching functions: the sum over
     * pairs of w*(s(r)-reference), or of its square with cmdist, where r is the distance between the pair's
     * points (the minimum image if pbc, as PLUMED's Pbc::distance) and s PLUMED's switching function,
     * evaluated from r^2 if squaredDistance (COORDINATION's calculateSqr) and from r otherwise.
     */
    int addSwitchingSum(const std::vector<int>& particles, const SwitchingTerms& terms, bool pbc);
    const SwitchingTerms& getSwitchingTerms(int index) const;
    /**
     * A CV in the frame of PLUMED's FIT_TO_TEMPLATE TYPE=OPTIMAL. The template is the CV's first frameAtoms
     * particles, with reference positions (nm) and alignment weights (normalized to sum to one); with framePbc
     * it is made whole in order first. A position x is seen as x' = R^T (x - c) + c_ref (c, c_ref: the weighted
     * centres; R: PLUMED's rotation bringing the reference onto the template). origin is a point fixed in that
     * frame (FIXEDATOM). Mode 0: expression (Lepton, in x, y, z) of the components of point - origin, the point
     * a weighted centre of pointMembers (indices into the particles; made whole in order with pointPbc).
     * Mode 1: PLUMED's COORDINATION of origin with the partners (indices into the particles), the switching
     * function (r0, d0, nn, mm, dmax as SwitchingTerms) evaluated from r^2. Distances are minimum images if
     * pbc. Forces include the alignment's derivatives (centre and rotation).
     */
    struct FrameTerms {
        int frameAtoms = 0;
        std::vector<double> reference;   // 3 per template atom
        std::vector<double> weights;     // one per template atom
        bool framePbc = true;
        int mode = 0;
        std::vector<double> origin;      // 3
        std::vector<int> pointMembers;
        std::vector<double> pointWeights;
        bool pointPbc = true;
        std::string expression;
        std::vector<int> partners;
        std::vector<double> switchParameters;  // 5
    };
    int addFrameCV(const std::vector<int>& particles, const FrameTerms& terms, bool pbc);
    const FrameTerms& getFrameTerms(int index) const;
    /** The angle at atom2, as CustomAngleForce's theta (radians). */
    int addAngle(int atom1, int atom2, int atom3, bool pbc);
    /**
     * sqrt(mean |r_i-c|^2) about the geometric center c, as OpenMM's RGForce (no
     * periodic boundary conditions), or its square if squared.
     */
    int addRadiusOfGyration(const std::vector<int>& particles, bool squared);
    /**
     * |c2-c1| for the weighted centroids c_k = sum w_i r_i / sum w_i of two groups,
     * as CustomCentroidBondForce's distance(g1,g2), with the minimum image if pbc.
     */
    int addCentroidDistance(const std::vector<int>& group1, const std::vector<double>& weights1,
                            const std::vector<int>& group2, const std::vector<double>& weights2, bool pbc);
    /**
     * Sum of E(r) over the distinct unordered pairs (i in group1, j in group2,
     * i != j, not excluded) with r < cutoff, as a CustomNonbondedForce with one
     * interaction group: the energy expression is in r only (Lepton syntax, with
     * ";" definitions), multiplied by OpenMM's switching function from
     * switchingDistance if it is positive, and r uses the minimum image if pbc.
     */
    int addPairSum(const std::vector<int>& group1, const std::vector<int>& group2,
                   const std::vector<std::pair<int, int> >& exclusions, const std::string& expression,
                   double cutoff, double switchingDistance, bool pbc);
    int getNumCVs() const {
        return types.size();
    }
    int getCVType(int index) const;
    /** The CV's atoms; for centroid distances and pair sums, group1 followed by group2. */
    std::vector<int> getCVAtoms(int index) const;
    /** For centroid distances and pair sums, the size of group1 (-1 otherwise). */
    int getCVGroupSplit(int index) const;
    /** Centroid weights in the order of getCVAtoms; for PLUMED RMSD, align then displace (empty for other CVs). */
    const std::vector<double>& getCVWeights(int index) const;
    /**
     * Pair-sum exclusions, pair-sum expression, and parameters: [squared] for Rg, [cutoff, switch] for pair
     * sums, [optimal, squared] for PLUMED RMSD.
     */
    const std::vector<std::pair<int, int> >& getCVExclusions(int index) const;
    const std::string& getCVExpression(int index) const;
    const std::vector<double>& getCVParameters(int index) const;
    bool getCVUsesPeriodicBoundaryConditions(int index) const;
    /** Reference positions of an RMSD or PLUMED RMSD CV, in the order of getCVAtoms(index). */
    const std::vector<OpenMM::Vec3>& getRMSDReferencePositions(int index) const;
    /**
     * Set the bias grid, one axis per CV. values has x fastest, as
     * Continuous2DFunction/Continuous3DFunction. All axes share periodicity.
     */
    void setBiasGrid(const std::vector<int>& sizes, const std::vector<double>& minima,
                     const std::vector<double>& maxima, const std::vector<double>& values, bool periodic);
    bool hasBiasGrid() const {
        return !gridSizes.empty();
    }
    /**
     * Use an analytic bias instead of a grid: a Lepton expression in s0, s1, ... (the CVs' raw values, in
     * order), evaluated on the platform with its derivatives (for walls and restraints). Not with a grid.
     */
    void setBiasExpression(const std::string& expression);
    bool hasBiasExpression() const {
        return !biasExpression.empty();
    }
    const std::string& getBiasExpression() const {
        return biasExpression;
    }
    const std::vector<int>& getBiasGridSizes() const {
        return gridSizes;
    }
    const std::vector<double>& getBiasGridMinima() const {
        return gridMinima;
    }
    const std::vector<double>& getBiasGridMaxima() const {
        return gridMaxima;
    }
    const std::vector<double>& getBiasGridValues() const {
        return gridValues;
    }
    bool getBiasGridPeriodic() const {
        return gridPeriodic;
    }
    /** Replace the grid values in a Context (sizes and bounds are fixed). */
    void updateBiasGridInContext(OpenMM::Context& context, const std::vector<double>& values) const;
    /**
     * OPES kernel density on the device. Adds sum_k a_k*(exp(-q_k/2)-valueAtCutoff),
     * q_k = sum_i ((s_i-c_ki)/sigma_ki)^2 < cutoff2, to the probability grid at every
     * node (if reset, sums plainly into a zeroed grid; otherwise adds each term
     * exactly to the double-double grid; then clamps it at zero if clampNegative), then sets the bias grid to prefactorKT*log(P/normalization+epsilon)
     * and rebuilds its splines. Node coordinates follow numpy.linspace and periodic
     * differences numpy.round, as plumm.OPES does on the host. centers and sigmas
     * hold one row of CV values per kernel. Returns max(P).
     */
    double updateBiasFromKernels(OpenMM::Context& context, const std::vector<double>& centers,
                                 const std::vector<double>& sigmas, const std::vector<double>& amplitudes,
                                 bool reset, bool clampNegative, double normalization, double prefactorKT,
                                 double epsilon, double cutoff2, double valueAtCutoff) const;
    /**
     * OPES kernel set held by the Context: add the kernel row [center, sigma,
     * amplitude], merging it into the nearest kernel within threshold2 (scaled
     * distance squared; 0 disables compression) and recursively, then update
     * the normalisation Zed incrementally from the removed and added kernels.
     * This follows plumm._opes_kernels.KernelEstimator (PLUMED OPES_METAD):
     * oldNormalization and normalization are the KDE denominators before and
     * after this deposition, and oldZed the previous Zed. Returns [Zed,
     * numKernels, numDeltas, sum |delta amplitude|].
     */
    std::vector<double> depositKernel(OpenMM::Context& context, const std::vector<double>& center,
                                      const std::vector<double>& sigma, double amplitude, double threshold2,
                                      double cutoff2, double valueAtCutoff, double oldNormalization,
                                      double normalization, double oldZed) const;
    /**
     * depositKernel for several kernels at once (multiple walkers): the rows
     * [center, sigma, amplitude] are added in order, each with compression,
     * and Zed is updated once from all their deltas, as PLUMED OPES_METAD with
     * WALKERS_MPI. The deltas of updateBiasFromKernelSet are those of the batch.
     */
    std::vector<double> depositKernels(OpenMM::Context& context, const std::vector<double>& rows, double threshold2,
                                       double cutoff2, double valueAtCutoff, double oldNormalization,
                                       double normalization, double oldZed) const;
    /** Zed of the current kernel set from the full double sum over kernel pairs. */
    double computeKernelNormalization(OpenMM::Context& context, double normalization, double cutoff2,
                                      double valueAtCutoff) const;
    /**
     * updateBiasFromKernels with the Context's kernel set, or, if deltas, with
     * the kernels removed and added by the last depositKernel. Returns max(P).
     */
    double updateBiasFromKernelSet(OpenMM::Context& context, bool deltas, bool reset, bool clampNegative,
                                   double normalization, double prefactorKT, double epsilon, double cutoff2,
                                   double valueAtCutoff) const;
    /** Kernel rows [center, sigma, amplitude] of the set (or of the last deltas). */
    std::vector<double> getKernelSet(OpenMM::Context& context, bool deltas=false) const;
    /** Replace the kernel set, e.g. on checkpoint restore. */
    void setKernelSet(OpenMM::Context& context, const std::vector<double>& rows) const;
    /**
     * Add a metadynamics hill to the bias grid in the Context and rebuild its
     * splines: height*stretch*(exp(-q)-valueAtCutoff) where q < cutoff, with
     * q = sum_i (d_i/sigma_i)^2/2 and d_i the difference from center at each
     * node (periodic: (d+w/2) mod w - w/2, as plumm.Variable.difference). Each
     * last periodic node receives the value of its first node.
     */
    void addHillToBiasGrid(OpenMM::Context& context, const std::vector<double>& center,
                           const std::vector<double>& sigma, double height, double cutoff, double valueAtCutoff,
                           double stretch) const;
    /** The bias grid node values in the Context (x fastest). */
    std::vector<double> getBiasGridInContext(OpenMM::Context& context) const;
    /**
     * Device-resident deposition: while active, the force itself
     * deposits every `pace` steps (parameters[PLUMM_P_PACE]) inside
     * [updateFrom, updateUntil) ps, with no host involvement. parameters and
     * the state follow PlummDepositionLogic.inc (OPES, OPES EXPLORE or
     * metadynamics); excluded holds [lo, hi] per CV for each excluded box.
     * A deposition happens at the first evaluation of a due step, from that
     * evaluation's CVs and the bias before it; that evaluation's energy and
     * forces already include it. (OpenMM's getState computes forces with every
     * energy, so a Monte Carlo barostat's trial evaluations see one bias.)
     */
    void configureDeposition(OpenMM::Context& context, const std::vector<double>& parameters,
                             const std::vector<double>& excluded, double updateFrom, double updateUntil) const;
    /** Replace the deposition state; started sets whether updates have started (PLUMED skips the first). */
    void setDepositionState(OpenMM::Context& context, const std::vector<double>& state, bool started) const;
    /** The deposition state, then [numKernels, numDeltas, size before the last deposition, started]. */
    std::vector<double> getDepositionState(OpenMM::Context& context) const;
    /** The bias energy at the current coordinates, without processing the step (e.g. before its deposition). */
    double getBiasEnergy(OpenMM::Context& context) const;
    /** Process the current step (tracking sample, deposition) if pending, without evaluating forces. */
    void processCurrentStep(OpenMM::Context& context) const;
    /**
     * Records of the depositions since the last call, each [time (ps), step,
     * record (PLUMM_R_SIZE values)], and forget them.
     */
    std::vector<double> getDepositionLog(OpenMM::Context& context) const;
    /**
     * The device probability grid (x fastest). P is held as a double-double
     * high+low, renormalised so that high is P rounded to double; incremental
     * updates (reset false) add kernel terms exactly with TwoSum. residual
     * selects the low part.
     */
    std::vector<double> getProbabilityGrid(OpenMM::Context& context, bool residual=false) const;
    /**
     * Replace the probability grid and zero its residual, e.g. on checkpoint
     * restore, or with residual only the residual. The bias grid is unchanged.
     */
    void setProbabilityGrid(OpenMM::Context& context, const std::vector<double>& values, bool residual=false) const;
    /** Evaluate the CVs at the Context's current coordinates (raw, unwrapped values). */
    std::vector<double> getCVValues(OpenMM::Context& context) const;
    void setTracking(int stride, double updateFrom=0.0, double updateUntil=std::numeric_limits<double>::infinity());
    /**
     * Extended-system ABF (eABF, PLUMED DRR; plumm.ExtendedABF) on every CV,
     * instead of a bias grid: the ABF and CZAR grids have bins[i] bins on
     * [minima[i], maxima[i]]. The rest is set per Context by
     * configureExtendedSystem (see PlummExtendedLogic.inc). While active, the
     * first evaluation of each step stores that step's samples and moves the
     * extended coordinates; every evaluation applies the spring
     * 0.5*kappa*(s-lambda)^2 at the processed step's lambda.
     */
    void setExtendedSystem(const std::vector<int>& bins, const std::vector<double>& minima,
                           const std::vector<double>& maxima);
    bool hasExtendedSystem() const {
        return !extendedBins.empty();
    }
    const std::vector<int>& getExtendedBins() const {
        return extendedBins;
    }
    const std::vector<double>& getExtendedMinima() const {
        return extendedMinima;
    }
    const std::vector<double>& getExtendedMaxima() const {
        return extendedMaxima;
    }
    /** Parameters (PlummExtendedParameter) and the seed of the extended thermostat's normal deviates. */
    void configureExtendedSystem(OpenMM::Context& context, const std::vector<double>& parameters,
                                 unsigned long long seed) const;
    /** The extended-system state (PlummExtendedState). */
    std::vector<double> getExtendedState(OpenMM::Context& context) const;
    void setExtendedState(OpenMM::Context& context, const std::vector<double>& state) const;
    /**
     * The accumulators: ABF counts and force sums (per bin, CV fastest), then
     * CZAR counts and sums; bins in PLUMED DRR's address order (CV 0 fastest).
     */
    std::vector<double> getExtendedGrids(OpenMM::Context& context) const;
    void setExtendedGrids(OpenMM::Context& context, const std::vector<double>& grids) const;
    bool getTracking() const {
        return stride > 0;
    }
    int getStride() const {
        return stride;
    }
    double getUpdateFrom() const {
        return updateFrom;
    }
    double getUpdateUntil() const {
        return updateUntil;
    }
    bool usesPeriodicBoundaryConditions() const;
    /**
     * Enable or disable sampling and deposition. When enabling, steps up to
     * the current step are treated as processed unless includeCurrentStep is true.
     */
    void setActive(OpenMM::Context& context, bool active, bool includeCurrentStep=false) const;
    /**
     * Process the current step if pending, then return
     * [count, started, startedStep, mean..., m2..., lastValues...].
     * startedStep is -1 unless updates started at a step seen by this Context.
     */
    std::vector<double> getTrackerState(OpenMM::Context& context) const;
    /**
     * Restore statistics, e.g. from a checkpoint or after OPES rescales M2.
     */
    void setTrackerState(OpenMM::Context& context, long long count, bool started,
                         const std::vector<double>& mean, const std::vector<double>& m2) const;
protected:
    OpenMM::ForceImpl* createImpl() const;
private:
    int stride;
    double updateFrom, updateUntil;
    int addCV(int type, const std::vector<int>& cvAtoms, bool usePbc);
    std::vector<int> types, splits;
    std::vector<std::vector<int> > atoms;
    std::vector<bool> pbc;
    std::vector<std::vector<OpenMM::Vec3> > references;
    std::vector<std::vector<double> > weights, parameters;
    std::vector<std::vector<std::pair<int, int> > > exclusions;
    std::vector<std::string> expressions;
    std::vector<SwitchingTerms> switchingTerms;
    std::vector<FrameTerms> frameTerms;
    std::string biasExpression;
    std::vector<int> gridSizes;
    std::vector<double> gridMinima, gridMaxima, gridValues;
    bool gridPeriodic;
    std::vector<int> extendedBins;
    std::vector<double> extendedMinima, extendedMaxima;
};

} // namespace PlummPlugin

#endif
