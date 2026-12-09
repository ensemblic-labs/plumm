#include "CommonPlummExpandedKernel.h"
#include "openmm/OpenMMException.h"
#include "openmm/common/BondedUtilities.h"
#include "openmm/common/ComputeForceInfo.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/common/IntegrationUtilities.h"
#include "openmm/common/NonbondedUtilities.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/kernels.h"
#include <map>
#include <string>

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

static const char* expandedSource = R"(
/**
 * Copy this Context's positions into the inner Context, in its atom order (as CustomCVForce's copyState), keeping
 * the inner w: a NonbondedForce stores the charges there once, and this Context's w holds other values (zero
 * when it has no NonbondedForce of its own). One thread per inner atom, so that the writes are contiguous and
 * only the reads follow the permutation.
 */
KERNEL void copyState(GLOBAL const real4* RESTRICT posq, GLOBAL real4* RESTRICT innerPosq,
#ifdef USE_MIXED_PRECISION
        GLOBAL const real4* RESTRICT posqCorrection, GLOBAL real4* RESTRICT innerPosqCorrection,
#endif
        GLOBAL const int* RESTRICT innerToOuter, int numAtoms) {
    for (int index = GLOBAL_ID; index < numAtoms; index += GLOBAL_SIZE) {
        const int i = innerToOuter[index];
        const real4 p = posq[i];
        innerPosq[index] = make_real4(p.x, p.y, p.z, innerPosq[index].w);
#ifdef USE_MIXED_PRECISION
        innerPosqCorrection[index] = posqCorrection[i];
#endif
    }
}

/** Sum the inner energy buffer in EXPANDED_PARTIALS work groups, one partial sum each. */
KERNEL void reduceInnerEnergy(GLOBAL const mixed* RESTRICT innerEnergy, int bufferSize,
        GLOBAL double* RESTRICT partials) {
    LOCAL double partial[EXPANDED_BLOCK];
    double sum = 0;
    for (int i = GLOBAL_ID; i < bufferSize; i += GLOBAL_SIZE)
        sum += innerEnergy[i];
    partial[LOCAL_ID] = sum;
    SYNC_THREADS;
    for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step)
            partial[LOCAL_ID] += partial[LOCAL_ID+step];
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0)
        partials[GROUP_ID] = partial[0];
}

/**
 * One work group: U = the partial sums + hostEnergy, then PLUMED's V(U) and dV/dU (OPESexpanded::calculate,
 * shifting by the largest exponent) into results [U, V, dV/dU], and U + V into this Context's energy. The slots
 * are spread over the work group (a multithermal ensemble has tens to hundreds; one thread took ~15 us a step in
 * FP64 on a GeForce card).
 */
KERNEL void expandedBias(GLOBAL const double* RESTRICT partials, double hostEnergy,
        GLOBAL const double* RESTRICT parameters, int count, int slots, double kT, GLOBAL double* RESTRICT results,
        GLOBAL mixed* RESTRICT energy, int includeEnergy) {
    LOCAL double partial[EXPANDED_BLOCK];
    LOCAL double other[EXPANDED_BLOCK];
    double sum = 0;
    for (int i = LOCAL_ID; i < EXPANDED_PARTIALS; i += LOCAL_SIZE)
        sum += partials[i];
    partial[LOCAL_ID] = sum;
    SYNC_THREADS;
    for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step)
            partial[LOCAL_ID] += partial[LOCAL_ID+step];
        SYNC_THREADS;
    }
    const double u = partial[0]+hostEnergy;
    double bias = 0, derivative = 0;
    if (count > 0) {
        double top = -1e308;
        for (int k = LOCAL_ID; k < count; k += LOCAL_SIZE)
            top = fmax(top, parameters[slots+k]-parameters[k]*u);
        SYNC_THREADS;  // every thread has read partial[0]
        partial[LOCAL_ID] = top;
        SYNC_THREADS;
        for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
            if (LOCAL_ID < step)
                partial[LOCAL_ID] = fmax(partial[LOCAL_ID], partial[LOCAL_ID+step]);
            SYNC_THREADS;
        }
        top = partial[0];
        double total = 0, weighted = 0;
        for (int k = LOCAL_ID; k < count; k += LOCAL_SIZE) {
            const double term = exp(parameters[slots+k]-parameters[k]*u-top);
            total += term;
            weighted += parameters[k]*term;
        }
        SYNC_THREADS;  // every thread has read partial[0]
        partial[LOCAL_ID] = total;
        other[LOCAL_ID] = weighted;
        SYNC_THREADS;
        for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
            if (LOCAL_ID < step) {
                partial[LOCAL_ID] += partial[LOCAL_ID+step];
                other[LOCAL_ID] += other[LOCAL_ID+step];
            }
            SYNC_THREADS;
        }
        bias = -kT*(top+log(partial[0]/count));
        derivative = kT*other[0]/partial[0];
    }
    if (LOCAL_ID != 0)
        return;
    results[0] = u;
    results[1] = bias;
    results[2] = derivative;
    if (includeEnergy)
        energy[0] += (mixed) (u+bias);
}

/**
 * Add (1 + dV/dU) times the inner forces, mapped to this Context's atom order: one thread per atom of this
 * Context, so that the adds are contiguous. Atomic, as every other force's: the CV forces may be adding to the
 * same buffer at the same time from their own queue (CommonPlummCVBiasKernels.cpp, PlummSideQueue).
 */
KERNEL void addScaledForces(GLOBAL mm_ulong* RESTRICT forces, GLOBAL const mm_long* RESTRICT innerForces,
        GLOBAL const int* RESTRICT outerToInner, GLOBAL const double* RESTRICT results, int numAtoms,
        int paddedNumAtoms) {
    const double scale = 1+results[2];
    for (int i = GLOBAL_ID; i < numAtoms; i += GLOBAL_SIZE) {
        const int index = outerToInner[i];
        for (int k = 0; k < 3; k++)
            ATOMIC_ADD(&forces[i+k*paddedNumAtoms], (mm_ulong) ((mm_long) (innerForces[index+k*paddedNumAtoms]*scale)));
    }
}
)";

class CommonCalcExpandedEnergyKernel::ForceInfo : public ComputeForceInfo {
public:
    explicit ForceInfo(ComputeForceInfo& force) : force(force) {
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        return force.areParticlesIdentical(particle1, particle2);
    }
    int getNumParticleGroups() {
        return force.getNumParticleGroups();
    }
    void getParticlesInGroup(int index, vector<int>& particles) {
        force.getParticlesInGroup(index, particles);
    }
    bool areGroupsIdentical(int group1, int group2) {
        return force.areGroupsIdentical(group1, group2);
    }
private:
    ComputeForceInfo& force;
};

/** Either Context reordering its atoms: the maps between the two orders are rebuilt. */
class CommonCalcExpandedEnergyKernel::ReorderListener : public ComputeContext::ReorderListener {
public:
    explicit ReorderListener(CommonCalcExpandedEnergyKernel& kernel) : kernel(kernel) {
    }
    void execute() {
        kernel.updateAtomMaps();
    }
private:
    CommonCalcExpandedEnergyKernel& kernel;
};

void CommonCalcExpandedEnergyKernel::updateAtomMaps() {
    // Maps between the two Contexts' atom orders, one lookup each way, for the per-atom kernels.
    const vector<int>& outer = cc.getAtomIndex();
    const vector<int>& inner = cc2->getAtomIndex();
    vector<int> invOuter(cc.getPaddedNumAtoms(), 0), toOuter(cc.getPaddedNumAtoms(), 0), toInner(cc.getPaddedNumAtoms(), 0);
    for (int i = 0; i < (int) outer.size(); i++)
        invOuter[outer[i]] = i;
    for (int index = 0; index < (int) inner.size(); index++) {
        toOuter[index] = invOuter[inner[index]];
        toInner[toOuter[index]] = index;
    }
    innerToOuter.upload(toOuter);
    outerToInner.upload(toInner);
}

CommonCalcExpandedEnergyKernel::~CommonCalcExpandedEnergyKernel() {
}

void CommonCalcExpandedEnergyKernel::initialize(const System& system, const ExpandedEnergyForce& force,
                                                ContextImpl& innerContext) {
    ContextSelector selector(cc);
    if (!cc.getSupportsDoublePrecision())
        throw OpenMMException("ExpandedEnergyForce requires a device with double precision support");
    cc2 = &innerComputeContext(innerContext);
    slots = force.getNumSlots();
    kT = force.getKT();
    // A kernel of the inner Context's own type drives its force evaluation (its initialize does nothing).
    innerForcesKernel = innerContext.getPlatform().createKernel(CalcForcesAndEnergyKernel::Name(), innerContext);
    innerForcesKernel.getAs<CalcForcesAndEnergyKernel>().initialize(innerContext.getSystem());
    innerToOuter.initialize<int>(cc, cc.getPaddedNumAtoms(), "plummExpandedInnerToOuter");
    outerToInner.initialize<int>(cc, cc.getPaddedNumAtoms(), "plummExpandedOuterToInner");
    parameters.initialize<double>(cc, 2*slots, "plummExpandedParameters");
    parameters.upload(vector<double>(2*slots, 0.0));
    results.initialize<double>(cc, 3, "plummExpandedResults");
    results.upload(vector<double>(3, 0.0));
    // OpenMM launches at most getNumThreadBlocks() work groups: every partial sum must have a group to write it.
    partialCount = min(PARTIALS, cc.getNumThreadBlocks());
    partials.initialize<double>(cc, partialCount, "plummExpandedPartials");
    partials.upload(vector<double>(partialCount, 0.0));
    map<string, string> defines;
    defines["EXPANDED_BLOCK"] = to_string(BLOCK);
    defines["EXPANDED_PARTIALS"] = to_string(partialCount);
    ComputeProgram program = cc.compileProgram(expandedSource, defines);
    copyStateKernel = program->createKernel("copyState");
    copyStateKernel->addArg(cc.getPosq());
    copyStateKernel->addArg(cc2->getPosq());
    if (cc.getUseMixedPrecision()) {
        copyStateKernel->addArg(cc.getPosqCorrection());
        copyStateKernel->addArg(cc2->getPosqCorrection());
    }
    copyStateKernel->addArg(innerToOuter);
    copyStateKernel->addArg(cc.getNumAtoms());
    reduceKernel = program->createKernel("reduceInnerEnergy");
    reduceKernel->addArg(cc2->getEnergyBuffer());
    reduceKernel->addArg((int) cc2->getEnergyBuffer().getSize());
    reduceKernel->addArg(partials);
    biasKernel = program->createKernel("expandedBias");
    biasKernel->addArg(partials);
    biasKernel->addArg(0.0);
    biasKernel->addArg(parameters);
    biasKernel->addArg(0);
    biasKernel->addArg(slots);
    biasKernel->addArg(kT);
    biasKernel->addArg(results);
    biasKernel->addArg(cc.getEnergyBuffer());
    biasKernel->addArg(0);
    addForcesKernel = program->createKernel("addScaledForces");
    addForcesKernel->addArg(cc.getLongForceBuffer());
    addForcesKernel->addArg(cc2->getLongForceBuffer());
    addForcesKernel->addArg(outerToInner);
    addForcesKernel->addArg(results);
    addForcesKernel->addArg(cc.getNumAtoms());
    addForcesKernel->addArg(cc.getPaddedNumAtoms());
    // Atom reordering here must respect the molecules of the inner Context's forces.
    for (ComputeForceInfo* info : cc2->getForceInfos())
        cc.addForce(new ForceInfo(*info));
}

double CommonCalcExpandedEnergyKernel::execute(ContextImpl& context, ContextImpl& innerContext, bool includeForces,
                                               bool includeEnergy) {
    ContextSelector selector(cc);
    if (!hasInitializedListeners) {
        hasInitializedListeners = true;
        cc.addReorderListener(new ReorderListener(*this));
        cc2->addReorderListener(new ReorderListener(*this));
        updateAtomMaps();
    }
    // The inner Context gets this one's box before it may reorder its atoms: reordering wraps molecules into the
    // box, so with a barostat a reorder against the previous box scrambles positions for one evaluation (a sudden
    // energy jump, then NaN). OpenMM's ATMForce sets the box first for the same reason (openmm#4851). Only when the box changed (a barostat move):
    // setting it scans every atom's cell offset on the host, and unwraps and uploads the positions when any is set.
    Vec3 box[3];
    context.getPeriodicBoxVectors(box[0], box[1], box[2]);
    if (!hasInnerBox || box[0] != innerBox[0] || box[1] != innerBox[1] || box[2] != innerBox[2]) {
        innerContext.setPeriodicBoxVectors(box[0], box[1], box[2]);
        for (int i = 0; i < 3; i++)
            innerBox[i] = box[i];
        hasInnerBox = true;
    }
    innerContext.setTime(context.getTime());
    // OpenMM reorders atoms for locality at the end of each integration step, which the inner Context never
    // takes: give it the chance here (OpenMM's heuristics decide when; its listener updates the atom map), before
    // the positions are copied in. Without it the inner nonbonded kernels lose locality as the solvent moves.
    cc2->reorderAtoms();
    // Large work groups for the two per-atom kernels: OpenMM caps the number of groups, and their gathers
    // through the atom maps need many threads in flight.
    copyStateKernel->execute(cc.getNumAtoms(), ATOM_BLOCK);
    for (auto& parameter : innerContext.getParameters())
        innerContext.setParameter(parameter.first, context.getParameter(parameter.first));
    // ContextImpl::calcForcesAndEnergy for the inner Context, with energies but without the host reduction that
    // ends finishComputation: what forces return to the host (constants such as PME self energies) is added
    // to U on the device.
    CalcForcesAndEnergyKernel& forces = innerForcesKernel.getAs<CalcForcesAndEnergyKernel>();
    double hostEnergy;
    do {
        forces.beginComputation(innerContext, true, true, -1);
        hostEnergy = 0;
        for (ForceImpl* impl : innerContext.getForceImpls())
            hostEnergy += impl->calcForcesAndEnergy(innerContext, true, true, -1);
        cc2->getBondedUtilities().computeInteractions(-1);
        cc2->getNonbondedUtilities().computeInteractions(-1, true, true);
        for (auto computation : cc2->getPostComputations())
            hostEnergy += computation->computeForceAndEnergy(true, true, -1);
        cc2->getIntegrationUtilities().distributeForcesFromVirtualSites();
    } while (!cc2->getForcesValid());
    // The linked inner Context shares this one's device context and stream: the kernels below follow its own.
    // The inner energy buffer can grow after initialization (e.g. when its nonbonded interactions are set up).
    reduceKernel->setArg(1, (int) cc2->getEnergyBuffer().getSize());
    reduceKernel->execute(partialCount*BLOCK, BLOCK);
    biasKernel->setArg(1, hostEnergy);
    biasKernel->setArg(3, count);
    biasKernel->setArg(8, includeEnergy ? 1 : 0);
    biasKernel->execute(BLOCK, BLOCK);
    if (includeForces)
        addForcesKernel->execute(cc.getNumAtoms(), ATOM_BLOCK);
    return 0.0;
}

void CommonCalcExpandedEnergyKernel::setTemperatureParameters(ContextImpl& context, const vector<double>& slopes,
                                                              const vector<double>& offsets) {
    ContextSelector selector(cc);
    vector<double> values(2*slots, 0.0);
    for (int k = 0; k < (int) slopes.size(); k++) {
        values[k] = slopes[k];
        values[slots+k] = offsets[k];
    }
    parameters.upload(values);
    count = slopes.size();
}

vector<double> CommonCalcExpandedEnergyKernel::getLastEnergies(ContextImpl& context) {
    ContextSelector selector(cc);
    vector<double> values;
    results.download(values);
    return values;
}
