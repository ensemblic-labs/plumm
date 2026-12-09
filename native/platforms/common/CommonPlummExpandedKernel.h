#ifndef COMMON_PLUMM_EXPANDED_KERNEL_H_
#define COMMON_PLUMM_EXPANDED_KERNEL_H_

#include "PlummExpandedEnergy.h"
#include "openmm/Kernel.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/common/ComputeKernel.h"
#include <functional>

namespace PlummPlugin {

/**
 * ExpandedEnergyForce on a ComputeContext platform. The inner Context's forces
 * are evaluated as ContextImpl::calcForcesAndEnergy does, except that its
 * energy buffer is summed on the device instead of being downloaded: one
 * work group then computes V(U) and dV/dU, adds U + V to this Context's
 * energy and the scaled inner forces to its force buffer. Nothing is read
 * back to the host per evaluation.
 */
class CommonCalcExpandedEnergyKernel : public CalcExpandedEnergyKernel {
public:
    CommonCalcExpandedEnergyKernel(std::string name, const OpenMM::Platform& platform, OpenMM::ComputeContext& cc,
                                   std::function<OpenMM::ComputeContext&(OpenMM::ContextImpl&)> inner) :
            CalcExpandedEnergyKernel(name, platform), cc(cc), innerComputeContext(inner) {
    }
    ~CommonCalcExpandedEnergyKernel();
    void initialize(const OpenMM::System& system, const ExpandedEnergyForce& force, OpenMM::ContextImpl& innerContext);
    double execute(OpenMM::ContextImpl& context, OpenMM::ContextImpl& innerContext, bool includeForces,
                   bool includeEnergy);
    void setTemperatureParameters(OpenMM::ContextImpl& context, const std::vector<double>& slopes,
                                  const std::vector<double>& offsets);
    std::vector<double> getLastEnergies(OpenMM::ContextImpl& context);
private:
    class ForceInfo;
    class ReorderListener;
    void updateAtomMaps();
    OpenMM::ComputeContext& cc;
    OpenMM::ComputeContext* cc2 = nullptr;
    std::function<OpenMM::ComputeContext&(OpenMM::ContextImpl&)> innerComputeContext;
    OpenMM::Kernel innerForcesKernel;
    OpenMM::ComputeArray innerToOuter, outerToInner, parameters, results, partials;
    OpenMM::ComputeKernel copyStateKernel, reduceKernel, biasKernel, addForcesKernel;
    int slots = 0, count = 0, partialCount = 0;
    double kT = 0;
    bool hasInitializedListeners = false, hasInnerBox = false;
    OpenMM::Vec3 innerBox[3];
    static const int BLOCK = 128, ATOM_BLOCK = 256;
    /** At most this many work groups sum the inner energy buffer (tens of thousands of entries on a large GPU). */
    static const int PARTIALS = 128;
};

} // namespace PlummPlugin

#endif
