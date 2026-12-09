#ifndef COMMON_PLUMM_CV_BIAS_KERNELS_H_
#define COMMON_PLUMM_CV_BIAS_KERNELS_H_

#include "PlummCVBiasKernels.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/common/ComputeKernel.h"
#include <functional>
#include <memory>
#include <vector>

namespace PlummPlugin {

struct PlummSideQueue;

/** Makes the queue the CV forces' kernels overlap the rest of a force evaluation on (CUDA: a high-priority stream). */
typedef std::function<OpenMM::ComputeQueue(OpenMM::ComputeContext&)> PlummQueueFactory;

/**
 * Device implementation for any ComputeContext platform with double support.
 *
 * Each evaluation launches: CV values and unit forces (one thread per
 * distance/torsion), RMSD (one work group per CV), the spline bias (one
 * thread; energy into the energy buffer), force accumulation into the
 * fixed-point force buffer and, on sample steps, the statistics update.
 * Nothing is transferred to the host except by explicit queries.
 */
class CommonCalcCVBiasKernel : public CalcCVBiasKernel {
public:
    CommonCalcCVBiasKernel(std::string name, const OpenMM::Platform& platform, OpenMM::ComputeContext& cc,
                           PlummQueueFactory createQueue=nullptr) :
            CalcCVBiasKernel(name, platform), cc(cc), createQueue(createQueue) {
    }
    void initialize(const OpenMM::System& system, const CVBiasForce& force);
    /** Launches the bias evaluation: a work group for the direct OPES kernel, one thread for the grid. */
    void executeBias(OpenMM::ComputeKernel& evaluator);
    double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy,
                   const PlummStepActions& actions);
    void configureDeposition(OpenMM::ContextImpl& context, const std::vector<double>& parameters,
                             const std::vector<double>& excluded);
    void setDepositionState(OpenMM::ContextImpl& context, const std::vector<double>& state);
    void getDepositionState(OpenMM::ContextImpl& context, std::vector<double>& state);
    double getBiasEnergy(OpenMM::ContextImpl& context);
    void getDepositionRecords(OpenMM::ContextImpl& context, int numRecords, std::vector<double>& records);
    void getCVValues(OpenMM::ContextImpl& context, std::vector<double>& values);
    void updateBiasGrid(OpenMM::ContextImpl& context, const std::vector<double>& values);
    double updateBiasFromKernels(OpenMM::ContextImpl& context, const std::vector<double>& centers,
                                 const std::vector<double>& sigmas, const std::vector<double>& amplitudes,
                                 int numKernels, bool reset, bool clampNegative, double normalization,
                                 double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff);
    void depositKernel(OpenMM::ContextImpl& context, const std::vector<double>& rows,
                       const PlummKernelParameters& parameters, bool full, std::vector<double>& result);
    double updateBiasFromKernelSet(OpenMM::ContextImpl& context, bool deltas, bool reset, bool clampNegative,
                                   double normalization, double prefactorKT, double epsilon, double cutoff2,
                                   double valueAtCutoff);
    void getKernelSet(OpenMM::ContextImpl& context, bool deltas, std::vector<double>& rows);
    void setKernelSet(OpenMM::ContextImpl& context, const std::vector<double>& rows);
    void addHill(OpenMM::ContextImpl& context, const std::vector<double>& center, const std::vector<double>& sigma,
                 double height, double cutoff, double valueAtCutoff, double stretch);
    void getBiasGrid(OpenMM::ContextImpl& context, std::vector<double>& values);
    void getProbabilityGrid(OpenMM::ContextImpl& context, bool residual, std::vector<double>& values);
    void setProbabilityGrid(OpenMM::ContextImpl& context, const std::vector<double>& values, bool residual);
    void configureExtendedSystem(OpenMM::ContextImpl& context, const std::vector<double>& parameters,
                                 unsigned long long seed);
    void getExtendedState(OpenMM::ContextImpl& context, std::vector<double>& state);
    void setExtendedState(OpenMM::ContextImpl& context, const std::vector<double>& state);
    void getExtendedGrids(OpenMM::ContextImpl& context, std::vector<double>& grids);
    void setExtendedGrids(OpenMM::ContextImpl& context, const std::vector<double>& grids);
    void getStatistics(OpenMM::ContextImpl& context, std::vector<double>& mean,
                       std::vector<double>& m2, std::vector<double>& values);
    void setStatistics(OpenMM::ContextImpl& context, const std::vector<double>& mean,
                       const std::vector<double>& m2);
    void updateAtomOrder();
private:
    class ForceInfo;
    class ReorderListener;
    void computeCVs(bool withForces);
    void uploadBiasGrid(const std::vector<double>& values);
    void buildSplineFields();
    /** Accumulate P from kernel rows (boxes already in kernelBoxes), rebuild the bias; returns max(P). */
    double accumulateDensity(OpenMM::ComputeArray& rows, int numKernels, bool reset, bool clampNegative,
                             double normalization, double prefactorKT, double epsilon, double cutoff2,
                             double valueAtCutoff);
    void ensureKernelSetCapacity(int numKernels);
    void commitDepositionKernels();
    void refreshKernelCounts();
    OpenMM::ComputeContext& cc;
    PlummQueueFactory createQueue;
    /** The queue the Context's CV forces share to overlap the rest of a force evaluation (null: disabled). */
    std::shared_ptr<PlummSideQueue> sideQueue;
    const CVBiasForce* force = nullptr;
    static const int RMSD_BLOCK_SIZE = 128, KERNEL_SET_BLOCK = 128, KDE_BLOCK = 128;
    int kernelSetCapacity = 0, numSetKernels = 0, numSetDeltas = 0, lastOldSize = 0;
    static const int RECORD_CAPACITY = 256;
    int depositionType = 0, pendingRecord = 0, commitsSinceRefresh = 0;
    int numCVs = 0, numSimple = 0, numRMSD = 0;
    bool hasBias = false, hasDirectOPES = false;
    std::vector<int> originalAtoms, originalRMSDParticles, originalGroupParticles, originalPairParticles;
    /** A pair-sum CV: its entries [start1, start1+n1) and [start2, start2+n2), and excluded-pair range. */
    struct PairSumCV {
        int cv, start1, n1, start2, n2, exclusionStart, numExclusions;
    };
    std::vector<PairSumCV> pairSumCVs;
    // Switching sums (PLUMED COORDINATION/CONTACTMAP): their particles take pair-sum slots (unit forces and
    // values go the same way); pairs, switching functions and centres are concatenated over the CVs.
    struct SwitchingCV {
        int cv, pairStart, numPairs, flags;
    };
    std::vector<SwitchingCV> switchingCVs;
    int numSwitchingCenters = 0, numSwitchingMembers = 0;
    OpenMM::ComputeArray switchingPairs, switchingPairSwitch, switchingPairTerms, switchingParameters;
    OpenMM::ComputeArray switchingCenterInfo, switchingMembers, switchingMemberWeights, switchingMemberCenter;
    OpenMM::ComputeArray switchingCenters, switchingCenterForces;
    OpenMM::ComputeKernel switchingKernel, switchingCentersKernel, switchingDistributeKernel;
    // Frame CVs (FIT_TO_TEMPLATE): template atoms and points take group slots, coordination partners pair-sum
    // slots. FRAME_INFO ints and FRAME_STATE doubles per CV.
    struct FrameCV {
        int cv, mode, pairStart, numPairs;
    };
    std::vector<FrameCV> frameCVs;
    /**
     * The alignments of the templates of a Context's frame CVs, shared by its forces: a force evaluated later in
     * the same force evaluation (ComputeContext::getComputeForceCount) reuses an alignment of the same template
     * (atoms, reference, weights, periodicity) instead of recomputing it.
     */
    struct FrameCache;
    std::shared_ptr<FrameCache> frameCache;
    std::vector<int> frameCacheSlotVec;
    OpenMM::ComputeArray frameCacheSlots;
    int numFrameCoordinations = 0;
    bool hasExpression = false;  // An analytic bias (setBiasExpression) instead of a grid.
    OpenMM::ComputeArray frameInfo, frameConstants, frameState, frameSwitch, frameG, frameCoordinations;
    OpenMM::ComputeKernel frameAlignKernel, framePairsKernel, frameBackKernel;
    static const int FRAME_INFO = 12, FRAME_STATE = 40;
    int numGroupCVs = 0, pairStride = 1;
    OpenMM::ComputeArray groupParticles, groupParticleCV, groupWeights, groupInfo, groupForces, groupExtra, groupScratch;
    OpenMM::ComputeArray pairParticles, pairParticleCV, pairOriginal, pairInOther, pairExclusions, pairForces;
    OpenMM::ComputeArray pairPartials, pairCVIndex;
    OpenMM::ComputeKernel groupKernel, finalizePairKernel;
    std::vector<OpenMM::ComputeKernel> pairKernels;
    OpenMM::ComputeArray atoms, cvInfo, periodicInfo, rawValues, unitForces, mean, m2, values;
    OpenMM::ComputeArray rmsdParticles, rmsdParticleCV, rmsdStart, rmsdCV, rmsdReference, rmsdReferenceSum, rmsdForces;
    OpenMM::ComputeArray gridAxes, gridData, biasDerivatives, directOPESSettings;
    OpenMM::ComputeKernel directBiasKernel;
    OpenMM::ComputeArray splineRowStart, splineColumns, splineCoefficients;
    std::vector<int> splineRowOffsets;
    OpenMM::ComputeArray kdeAxes, probability, probabilityLow, kernelRows, kernelBoxes, probabilityMax, maxPartials;
    OpenMM::ComputeKernel cvKernel, rmsdKernel, biasKernel, forceKernel, statisticsKernel, splineKernel;
    OpenMM::ComputeKernel kdeKernel, densityBiasKernel, maxKernel, hillKernel;
    OpenMM::ComputeArray kernelSet, kernelDeltas, kernelSetCounts, normalizationPartials, kernelSetResult, newKernelRow;
    OpenMM::ComputeKernel addKernelKernel, normalizationTermsKernel, finalizeNormalizationKernel, boxesKernel;
    OpenMM::ComputeArray biasValue, depositionParameters, depositionState, depositionExcluded, depositionRecords;
    OpenMM::ComputeKernel prepareKernel, addDepositedKernel, termsDepositedKernel, finalizeDepositedKernel;
    OpenMM::ComputeKernel boxesDepositedKernel, kdeDepositedKernel, biasDepositedKernel, hillDepositedKernel;
    OpenMM::ComputeKernel finishKernel;
    // Extended-system ABF (PlummExtendedLogic.inc).
    bool hasExtended = false;
    unsigned long long extendedSeed = 0;
    OpenMM::ComputeArray extendedParameters, extendedState, abfCounts, abfSums, czarCounts, czarSums;
    OpenMM::ComputeKernel extendedKernel;
};

} // namespace PlummPlugin

#endif
