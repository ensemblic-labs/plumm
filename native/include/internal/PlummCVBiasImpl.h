#ifndef PLUMM_CV_BIAS_IMPL_H_
#define PLUMM_CV_BIAS_IMPL_H_

#include "PlummCVBias.h"
#include "PlummKernelSet.h"
#include "openmm/Kernel.h"
#include "openmm/internal/ForceImpl.h"
#include <map>
#include <string>
#include <vector>

namespace PlummPlugin {

class CVBiasForceImpl : public OpenMM::ForceImpl {
public:
    explicit CVBiasForceImpl(const CVBiasForce& owner);
    void initialize(OpenMM::ContextImpl& context);
    const CVBiasForce& getOwner() const {
        return owner;
    }
    void updateContextState(OpenMM::ContextImpl& context, bool& forcesInvalid) {
    }
    double calcForcesAndEnergy(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy, int groups);
    std::map<std::string, double> getDefaultParameters() {
        return std::map<std::string, double>();
    }
    std::vector<std::string> getKernelNames();
    void setActive(OpenMM::ContextImpl& context, bool active, bool includeCurrentStep);
    std::vector<double> getTrackerState(OpenMM::ContextImpl& context);
    void setTrackerState(OpenMM::ContextImpl& context, long long count, bool started,
                         const std::vector<double>& mean, const std::vector<double>& m2);
    std::vector<double> getCVValues(OpenMM::ContextImpl& context);
    void updateBiasGrid(OpenMM::ContextImpl& context, const std::vector<double>& values);
    double updateBiasFromKernels(OpenMM::ContextImpl& context, const std::vector<double>& centers,
                                 const std::vector<double>& sigmas, const std::vector<double>& amplitudes,
                                 bool reset, bool clampNegative, double normalization, double prefactorKT,
                                 double epsilon, double cutoff2, double valueAtCutoff);
    std::vector<double> depositKernel(OpenMM::ContextImpl& context, const std::vector<double>& rows,
                                      const PlummKernelParameters& parameters, bool full);
    double updateBiasFromKernelSet(OpenMM::ContextImpl& context, bool deltas, bool reset, bool clampNegative,
                                   double normalization, double prefactorKT, double epsilon, double cutoff2,
                                   double valueAtCutoff);
    std::vector<double> getKernelSet(OpenMM::ContextImpl& context, bool deltas);
    void setKernelSet(OpenMM::ContextImpl& context, const std::vector<double>& rows);
    void addHill(OpenMM::ContextImpl& context, const std::vector<double>& center, const std::vector<double>& sigma,
                 double height, double cutoff, double valueAtCutoff, double stretch);
    std::vector<double> getBiasGrid(OpenMM::ContextImpl& context);
    void configureDeposition(OpenMM::ContextImpl& context, const std::vector<double>& parameters,
                             const std::vector<double>& excluded, double updateFrom, double updateUntil);
    void setDepositionState(OpenMM::ContextImpl& context, const std::vector<double>& state, bool started);
    std::vector<double> getDepositionState(OpenMM::ContextImpl& context);
    double getBiasEnergy(OpenMM::ContextImpl& context);
    void processCurrentStep(OpenMM::ContextImpl& context);
    std::vector<double> getDepositionLog(OpenMM::ContextImpl& context);
    std::vector<double> getProbabilityGrid(OpenMM::ContextImpl& context, bool residual);
    void configureExtendedSystem(OpenMM::ContextImpl& context, const std::vector<double>& parameters,
                                 unsigned long long seed);
    std::vector<double> getExtendedState(OpenMM::ContextImpl& context);
    void setExtendedState(OpenMM::ContextImpl& context, const std::vector<double>& state);
    std::vector<double> getExtendedGrids(OpenMM::ContextImpl& context);
    void setExtendedGrids(OpenMM::ContextImpl& context, const std::vector<double>& grids);
    void setProbabilityGrid(OpenMM::ContextImpl& context, const std::vector<double>& values, bool residual);
private:
    /**
     * Host-side bookkeeping for the first evaluation of each step: whether it
     * samples (and its tau) and whether a deposition is due.
     */
    PlummStepActions processStep(OpenMM::ContextImpl& context);
    /** Move device records to the host when the record buffer is full. */
    void spillRecords(OpenMM::ContextImpl& context);
    const CVBiasForce& owner;
    OpenMM::Kernel kernel;
    bool active, started;
    long long lastProcessedStep, startedStep, count;
    int depositionType, depositionPace;
    double depositionFrom, depositionUntil;
    bool extendedConfigured;
    // Times and steps of the records on the device, and records already moved to the host.
    std::vector<double> recordTimes, recordSteps, spilledLog;
    static const int RECORD_CAPACITY = 256;
};

} // namespace PlummPlugin

#endif
