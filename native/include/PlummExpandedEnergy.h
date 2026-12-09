#ifndef PLUMM_EXPANDED_ENERGY_H_
#define PLUMM_EXPANDED_ENERGY_H_

#include "openmm/Context.h"
#include "openmm/Force.h"
#include "openmm/KernelImpl.h"
#include "openmm/System.h"
#include <cmath>
#include <string>
#include <vector>

namespace OpenMM {
class ContextImpl;
}

namespace PlummPlugin {

/**
 * The energy U of a set of forces, plus PLUMED OPES_EXPANDED's bias on it
 * (ECV_MULTITHERMAL):
 *
 *     V(U) = -kT log[(1/n) sum_k exp(f_k - d_k U)],
 *
 * with d_k = beta_k-beta and f_k = DeltaF_k/kT set per Context by
 * setTemperatureParameters (n = 0: V = 0). Its energy is U + V(U) and its
 * forces those of the forces it holds, scaled by 1 + dV/dU. The forces are
 * evaluated in a linked inner Context (as CustomCVForce's); on GPU platforms
 * U, V and the scaling stay on the device, with no transfer to the host per
 * evaluation. V is computed as PLUMED's calculate(), shifting by the largest
 * exponent.
 */
class ExpandedEnergyForce : public OpenMM::Force {
public:
    /** slots: the most temperatures setTemperatureParameters can set. */
    ExpandedEnergyForce(int slots, double kT);
    ~ExpandedEnergyForce();
    /** Add a force whose energy is part of U; this takes ownership of it. */
    int addEnergyForce(OpenMM::Force* force);
    int getNumEnergyForces() const {
        return forces.size();
    }
    const OpenMM::Force& getEnergyForce(int index) const;
    int getNumSlots() const {
        return slots;
    }
    double getKT() const {
        return kT;
    }
    /** Set d_k and f_k for the first count slots (count <= slots) in a Context. */
    void setTemperatureParameters(OpenMM::Context& context, const std::vector<double>& slopes,
                                  const std::vector<double>& offsets) const;
    /** [U, V, dV/dU] at the Context's last evaluation of this force. */
    std::vector<double> getLastEnergies(OpenMM::Context& context) const;
    bool usesPeriodicBoundaryConditions() const;
protected:
    OpenMM::ForceImpl* createImpl() const;
private:
    std::vector<OpenMM::Force*> forces;
    int slots;
    double kT;
};

/** Platform kernel of ExpandedEnergyForce. */
class CalcExpandedEnergyKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() {
        return "PlummCalcExpandedEnergy";
    }
    CalcExpandedEnergyKernel(std::string name, const OpenMM::Platform& platform) : KernelImpl(name, platform) {
    }
    virtual void initialize(const OpenMM::System& system, const ExpandedEnergyForce& force,
                            OpenMM::ContextImpl& innerContext) = 0;
    /** Add U + V to the energy and (1 + dV/dU) times the inner forces to the forces; return host energy. */
    virtual double execute(OpenMM::ContextImpl& context, OpenMM::ContextImpl& innerContext, bool includeForces,
                           bool includeEnergy) = 0;
    virtual void setTemperatureParameters(OpenMM::ContextImpl& context, const std::vector<double>& slopes,
                                          const std::vector<double>& offsets) = 0;
    virtual std::vector<double> getLastEnergies(OpenMM::ContextImpl& context) = 0;
};

/**
 * PLUMED's V(U) and dV/dU (OPESexpanded::calculate), for the host
 * implementations and tests; 0 and 0 when count is 0.
 */
inline void plummExpandedBias(double energy, const double* slopes, const double* offsets, int count, double kT,
                              double& bias, double& derivative) {
    bias = derivative = 0;
    if (count == 0)
        return;
    double top = -1e308;
    for (int k = 0; k < count; k++)
        top = (offsets[k]-slopes[k]*energy > top ? offsets[k]-slopes[k]*energy : top);
    double sum = 0, weighted = 0;
    for (int k = 0; k < count; k++) {
        double term = std::exp(offsets[k]-slopes[k]*energy-top);
        sum += term;
        weighted += slopes[k]*term;
    }
    bias = -kT*(top+std::log(sum/count));
    derivative = kT*weighted/sum;
}

} // namespace PlummPlugin

#endif
