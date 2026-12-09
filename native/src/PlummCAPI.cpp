/**
 * C entry points for Python (ctypes). Forces are created from XML through
 * OpenMM's serializer, so only Context-dependent calls are needed here. The
 * pointers are the C++ objects behind OpenMM's Python Force and Context.
 * Each call returns a nonnegative value on success or -1 after recording a
 * message for plummLastError(); no C++ exception crosses the boundary.
 */

#include "PlummCVBias.h"
#include "PlummCVBiasKernels.h"
#include "PlummExpandedEnergy.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <exception>
#include <string>
#include <vector>

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

static thread_local string lastError;

template <class F>
static int guarded(F function) {
    try {
        return function();
    }
    catch (const exception& e) {
        lastError = e.what();
        return -1;
    }
}

static CVBiasForce& cvBias(void* force) {
    CVBiasForce* result = dynamic_cast<CVBiasForce*>(reinterpret_cast<Force*>(force));
    if (result == nullptr)
        throw OpenMMException("PLUMM: the Force is not a CVBiasForce");
    return *result;
}

static ExpandedEnergyForce& expanded(void* force) {
    ExpandedEnergyForce* result = dynamic_cast<ExpandedEnergyForce*>(reinterpret_cast<Force*>(force));
    if (result == nullptr)
        throw OpenMMException("PLUMM: the Force is not an ExpandedEnergyForce");
    return *result;
}

static Context& asContext(void* context) {
    if (context == nullptr)
        throw OpenMMException("PLUMM: null Context");
    return *reinterpret_cast<Context*>(context);
}

static int copyOut(const vector<double>& values, double* out, int capacity) {
    if (values.size() > (size_t) capacity)
        throw OpenMMException("PLUMM: output buffer is too small");
    for (int i = 0; i < values.size(); i++)
        out[i] = values[i];
    return values.size();
}

extern "C" {

OPENMM_EXPORT const char* plummLastError() {
    return lastError.c_str();
}

OPENMM_EXPORT int plummIsCVBiasForce(void* force) {
    return dynamic_cast<CVBiasForce*>(reinterpret_cast<Force*>(force)) != nullptr ? 1 : 0;
}

OPENMM_EXPORT int plummSetActive(void* force, void* context, int active, int includeCurrentStep) {
    return guarded([&] {
        cvBias(force).setActive(asContext(context), active != 0, includeCurrentStep != 0);
        return 0;
    });
}

OPENMM_EXPORT int plummGetTrackerState(void* force, void* context, double* out, int capacity) {
    return guarded([&] { return copyOut(cvBias(force).getTrackerState(asContext(context)), out, capacity); });
}

OPENMM_EXPORT int plummSetTrackerState(void* force, void* context, long long count, int started,
                                       const double* mean, const double* m2, int numCVs) {
    return guarded([&] {
        cvBias(force).setTrackerState(asContext(context), count, started != 0, vector<double>(mean, mean+numCVs),
                                      vector<double>(m2, m2+numCVs));
        return 0;
    });
}

OPENMM_EXPORT int plummGetCVValues(void* force, void* context, double* out, int capacity) {
    return guarded([&] { return copyOut(cvBias(force).getCVValues(asContext(context)), out, capacity); });
}

OPENMM_EXPORT int plummUpdateBiasFromKernels(void* force, void* context, const double* centers, const double* sigmas,
        const double* amplitudes, int numKernels, int numCVs, int reset, int clampNegative, double normalization,
        double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff, double* maximum) {
    return guarded([&] {
        *maximum = cvBias(force).updateBiasFromKernels(asContext(context),
            vector<double>(centers, centers+numKernels*numCVs), vector<double>(sigmas, sigmas+numKernels*numCVs),
            vector<double>(amplitudes, amplitudes+numKernels), reset != 0, clampNegative != 0, normalization,
            prefactorKT, epsilon, cutoff2, valueAtCutoff);
        return 0;
    });
}

OPENMM_EXPORT int plummDepositKernels(void* force, void* context, const double* rows, int numRows, double threshold2,
        double cutoff2, double valueAtCutoff, double oldNormalization, double normalization, double oldZed,
        double* result) {
    return guarded([&] {
        const int size = numRows*(2*cvBias(force).getNumCVs()+1);
        return copyOut(cvBias(force).depositKernels(asContext(context), vector<double>(rows, rows+size), threshold2,
            cutoff2, valueAtCutoff, oldNormalization, normalization, oldZed), result, 4);
    });
}

OPENMM_EXPORT int plummComputeKernelNormalization(void* force, void* context, double normalization, double cutoff2,
                                                  double valueAtCutoff, double* zed) {
    return guarded([&] {
        *zed = cvBias(force).computeKernelNormalization(asContext(context), normalization, cutoff2, valueAtCutoff);
        return 0;
    });
}

OPENMM_EXPORT int plummUpdateBiasFromKernelSet(void* force, void* context, int deltas, int reset, int clampNegative,
        double normalization, double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff,
        double* maximum) {
    return guarded([&] {
        *maximum = cvBias(force).updateBiasFromKernelSet(asContext(context), deltas != 0, reset != 0,
            clampNegative != 0, normalization, prefactorKT, epsilon, cutoff2, valueAtCutoff);
        return 0;
    });
}

/** With a null out, returns the number of values without copying them. */
OPENMM_EXPORT int plummGetKernelSet(void* force, void* context, int deltas, double* out, int capacity) {
    return guarded([&] {
        vector<double> rows = cvBias(force).getKernelSet(asContext(context), deltas != 0);
        return (out == nullptr ? (int) rows.size() : copyOut(rows, out, capacity));
    });
}

OPENMM_EXPORT int plummSetKernelSet(void* force, void* context, const double* rows, long long size) {
    return guarded([&] {
        cvBias(force).setKernelSet(asContext(context), vector<double>(rows, rows+size));
        return 0;
    });
}

OPENMM_EXPORT int plummAddHill(void* force, void* context, const double* center, const double* sigma, int numCVs,
                               double height, double cutoff, double valueAtCutoff, double stretch) {
    return guarded([&] {
        cvBias(force).addHillToBiasGrid(asContext(context), vector<double>(center, center+numCVs),
            vector<double>(sigma, sigma+numCVs), height, cutoff, valueAtCutoff, stretch);
        return 0;
    });
}

OPENMM_EXPORT int plummGetBiasGrid(void* force, void* context, double* out, int capacity) {
    return guarded([&] { return copyOut(cvBias(force).getBiasGridInContext(asContext(context)), out, capacity); });
}

/** Sizes of the deposition parameters, state and records, to check the Python layout. */
OPENMM_EXPORT int plummDepositionLayout(int* out) {
    out[0] = PLUMM_P_SIZE;
    out[1] = PLUMM_S_SIZE;
    out[2] = PLUMM_R_SIZE;
    return 0;
}

OPENMM_EXPORT int plummConfigureDeposition(void* force, void* context, const double* parameters, int numParameters,
        const double* excluded, int numExcluded, double updateFrom, double updateUntil) {
    return guarded([&] {
        cvBias(force).configureDeposition(asContext(context), vector<double>(parameters, parameters+numParameters),
            vector<double>(excluded, excluded+numExcluded), updateFrom, updateUntil);
        return 0;
    });
}

OPENMM_EXPORT int plummSetDepositionState(void* force, void* context, const double* state, int size, int started) {
    return guarded([&] {
        cvBias(force).setDepositionState(asContext(context), vector<double>(state, state+size), started != 0);
        return 0;
    });
}

OPENMM_EXPORT int plummGetDepositionState(void* force, void* context, double* out, int capacity) {
    return guarded([&] { return copyOut(cvBias(force).getDepositionState(asContext(context)), out, capacity); });
}

OPENMM_EXPORT int plummExtendedLayout(int* out) {
    out[0] = PLUMM_X_P_SIZE;
    out[1] = PLUMM_XS_SIZE;
    out[2] = PLUMM_X_STRIDE;
    return 0;
}

OPENMM_EXPORT int plummConfigureExtendedSystem(void* force, void* context, const double* parameters, int size,
                                               unsigned long long seed) {
    return guarded([&] {
        cvBias(force).configureExtendedSystem(asContext(context), vector<double>(parameters, parameters+size), seed);
        return 0;
    });
}

OPENMM_EXPORT int plummGetExtendedState(void* force, void* context, double* out, int capacity) {
    return guarded([&] { return copyOut(cvBias(force).getExtendedState(asContext(context)), out, capacity); });
}

OPENMM_EXPORT int plummSetExtendedState(void* force, void* context, const double* state, int size) {
    return guarded([&] {
        cvBias(force).setExtendedState(asContext(context), vector<double>(state, state+size));
        return 0;
    });
}

OPENMM_EXPORT int plummGetExtendedGrids(void* force, void* context, double* out, long long capacity) {
    return guarded([&] {
        vector<double> grids = cvBias(force).getExtendedGrids(asContext(context));
        if (grids.size() > (size_t) capacity)
            throw OpenMMException("PLUMM: output buffer is too small");
        copy(grids.begin(), grids.end(), out);
        return 0;
    });
}

OPENMM_EXPORT int plummSetExtendedGrids(void* force, void* context, const double* grids, long long size) {
    return guarded([&] {
        cvBias(force).setExtendedGrids(asContext(context), vector<double>(grids, grids+size));
        return 0;
    });
}

OPENMM_EXPORT int plummGetBiasEnergy(void* force, void* context, double* energy) {
    return guarded([&] {
        *energy = cvBias(force).getBiasEnergy(asContext(context));
        return 0;
    });
}

OPENMM_EXPORT int plummProcessCurrentStep(void* force, void* context) {
    return guarded([&] {
        cvBias(force).processCurrentStep(asContext(context));
        return 0;
    });
}

/** Moves the log out of the force; the caller passes a buffer of at least out_size values. */
OPENMM_EXPORT int plummGetDepositionLog(void* force, void* context, double** out, int* size) {
    static thread_local vector<double> log;
    return guarded([&] {
        log = cvBias(force).getDepositionLog(asContext(context));
        *out = log.data();
        *size = log.size();
        return 0;
    });
}

OPENMM_EXPORT int plummGetProbabilityGrid(void* force, void* context, double* out, int capacity, int residual) {
    return guarded([&] {
        return copyOut(cvBias(force).getProbabilityGrid(asContext(context), residual != 0), out, capacity);
    });
}

OPENMM_EXPORT int plummSetProbabilityGrid(void* force, void* context, const double* values, long long size,
                                          int residual) {
    return guarded([&] {
        cvBias(force).setProbabilityGrid(asContext(context), vector<double>(values, values+size), residual != 0);
        return 0;
    });
}

OPENMM_EXPORT int plummUpdateBiasGrid(void* force, void* context, const double* values, long long size) {
    return guarded([&] {
        cvBias(force).updateBiasGridInContext(asContext(context), vector<double>(values, values+size));
        return 0;
    });
}


OPENMM_EXPORT int plummExpandedSetParameters(void* force, void* context, const double* slopes, const double* offsets,
                                             int count) {
    return guarded([&] {
        expanded(force).setTemperatureParameters(asContext(context), vector<double>(slopes, slopes+count),
                                                 vector<double>(offsets, offsets+count));
        return 0;
    });
}

OPENMM_EXPORT int plummExpandedGetEnergies(void* force, void* context, double* out) {
    return guarded([&] {
        return copyOut(expanded(force).getLastEnergies(asContext(context)), out, 3);
    });
}

}
