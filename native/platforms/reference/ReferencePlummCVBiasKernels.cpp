#include "PlummCVBiasKernels.h"
#include "PlummExpandedEnergy.h"
#include "ReferencePlatform.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/SplineFitter.h"
#include "openmm/KernelFactory.h"
#include "openmm/Platform.h"
#include "lepton/ExpressionProgram.h"
#include "lepton/ParsedExpression.h"
#include "lepton/Parser.h"
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

namespace {

#define PLUMM_SOURCE(...) __VA_ARGS__
#define DEVICE inline
#define GLOBAL
#include "PlummOPESLogic.inc"
#undef GLOBAL
#undef DEVICE
#undef PLUMM_SOURCE

Vec3 periodicDelta(const Vec3& a, const Vec3& b, bool pbc, const Vec3* box) {
    Vec3 d = a-b;
    if (pbc) {
        d -= box[2]*floor(d[2]/box[2][2]+0.5);
        d -= box[1]*floor(d[1]/box[1][1]+0.5);
        d -= box[0]*floor(d[0]/box[0][0]+0.5);
    }
    return d;
}

/**
 * Host implementation used by the Reference and CPU platforms, in double
 * precision. The bias is evaluated with OpenMM's SplineFitter, exactly as the
 * reference tabulated functions used by CustomCVForce.
 */
class ReferenceCalcCVBiasKernel : public CalcCVBiasKernel {
public:
    ReferenceCalcCVBiasKernel(string name, const Platform& platform) : CalcCVBiasKernel(name, platform) {
    }
    void initialize(const System& system, const CVBiasForce& force) {
        this->force = &force;
        for (int i = 0; i < force.getNumCVs(); i++) {
            types.push_back(force.getCVType(i));
            atoms.push_back(force.getCVAtoms(i));
            pbc.push_back(force.getCVUsesPeriodicBoundaryConditions(i));
            double sumSquared = 0;
            references.push_back(types.back() == CVBiasForce::RMSD ?
                plummCenterReference(force.getRMSDReferencePositions(i), sumSquared) : vector<Vec3>());
            referenceSums.push_back(sumSquared);
            plumedRMSD.push_back(types.back() == CVBiasForce::PlumedRMSD ? plummPreparePlumedRMSD(force, i)
                                                                        : PlummPlumedRMSD());
            if (types.back() == CVBiasForce::SwitchingSum)
                switchingSums.emplace(i, plummPrepareSwitchingSum(force, i));
            if (types.back() == CVBiasForce::FrameCV) {
                frameCVs.emplace(i, plummPrepareFrameCV(force, i));
                if (force.getFrameTerms(i).mode == 0) {
                    Lepton::ParsedExpression parsed = Lepton::Parser::parse(force.getFrameTerms(i).expression).optimize();
                    vector<Lepton::ExpressionProgram> programs = {parsed.createProgram()};
                    for (const char* v : {"x", "y", "z"})
                        programs.push_back(parsed.differentiate(v).optimize().createProgram());
                    frameExpressions.emplace(i, programs);
                }
            }
            if (types.back() == CVBiasForce::PairSum) {
                Lepton::ParsedExpression parsed = Lepton::Parser::parse(force.getCVExpression(i)).optimize();
                pairExpressions.emplace(piecewise_construct, forward_as_tuple(i),
                                        forward_as_tuple(parsed, parsed.differentiate("r").optimize()));
            }
        }
        int n = types.size();
        mean.assign(n, 0.0);
        m2.assign(n, 0.0);
        values.assign(n, 0.0);
        if (force.hasExtendedSystem()) {
            size_t bins = 1;
            for (int b : force.getExtendedBins())
                bins *= b;
            extendedParameters.assign(PLUMM_X_P_SIZE, 0.0);
            extendedState.assign(PLUMM_XS_SIZE, 0.0);
            abfCounts.assign(bins, 0.0);
            czarCounts.assign(bins, 0.0);
            abfSums.assign(bins*n, 0.0);
            czarSums.assign(bins*n, 0.0);
        }
        if (force.hasBiasExpression()) {
            Lepton::ParsedExpression parsed = Lepton::Parser::parse(force.getBiasExpression()).optimize();
            biasPrograms.push_back(parsed.createProgram());
            for (int i = 0; i < n; i++)
                biasPrograms.push_back(parsed.differentiate("s"+to_string(i)).optimize().createProgram());
        }
        if (force.hasBiasGrid()) {
            for (int i = 0; i < n; i++) {
                axes.push_back(plummGridAxis(force.getBiasGridSizes()[i], force.getBiasGridMinima()[i],
                                             force.getBiasGridMaxima()[i]));
                kdeAxes.push_back(plummLinspace(force.getBiasGridSizes()[i], force.getBiasGridMinima()[i],
                                                force.getBiasGridMaxima()[i]));
            }
            setGrid(force.getBiasGridValues());
            probability.assign(grid.size(), 0.0);
            probabilityLow.assign(grid.size(), 0.0);
            vector<double> widths;
            for (const vector<double>& axis : kdeAxes)
                widths.push_back(axis.back()-axis.front());
            kernelSet = PlummKernelSet(n, force.getBiasGridPeriodic(), force.getBiasGridMinima(), widths);
        }
    }
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy, const PlummStepActions& actions) {
        ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        vector<double> raw;
        vector<vector<Vec3> > unitForces;
        computeCVs(*data->positions, data->periodicBoxVectors, raw, &unitForces);
        if (actions.sample)
            updateStatistics(raw, actions.tau);
        if (force->hasExtendedSystem()) {
            double extendedValues[3] = {0, 0, 0};
            const double* P = extendedParameters.data();
            plummExtendedValues(P, raw.data(), extendedValues);
            if (actions.extended)
                plummExtendedStep(P, extendedState.data(), abfCounts.data(), abfSums.data(), czarCounts.data(),
                                  czarSums.data(), extendedValues, extendedSeed, (unsigned long long) actions.step);
            vector<double> derivs(types.size());
            double energy = plummExtendedSpring(P, extendedState.data(), extendedValues, derivs.data(), types.size());
            if (includeForces) {
                vector<Vec3>& forces = *data->forces;
                for (int i = 0; i < types.size(); i++)
                    for (int j = 0; j < unitForces[i].size(); j++)
                        forces[atoms[i][j]] += unitForces[i][j]*derivs[i];
            }
            return includeEnergy ? energy : 0.0;
        }
        if (!force->hasBiasGrid() && !force->hasBiasExpression())
            return 0.0;
        if (actions.deposit) {
            // From the bias before the deposition; this evaluation's energy and forces include it.
            vector<double> unused;
            prepareDeposition(raw, evaluateBias(raw, unused), actions);
            commitDeposition(context);
        }
        if (!(includeForces || includeEnergy))
            return 0.0;
        vector<double> derivs;
        double energy = evaluateBias(raw, derivs);
        if (includeForces) {
            vector<Vec3>& forces = *data->forces;
            for (int i = 0; i < types.size(); i++)
                for (int j = 0; j < unitForces[i].size(); j++)
                    forces[atoms[i][j]] += unitForces[i][j]*derivs[i];
        }
        return includeEnergy ? energy : 0.0;
    }
    void configureDeposition(ContextImpl& context, const vector<double>& parameters, const vector<double>& excluded) {
        depositionParameters = parameters;
        depositionExcluded = excluded;
        depositionState.assign(PLUMM_S_SIZE, 0.0);
    }
    void setDepositionState(ContextImpl& context, const vector<double>& state) {
        depositionState = state;
    }
    void getDepositionState(ContextImpl& context, vector<double>& state) {
        state = depositionState;
        state.push_back(kernelSet.size());
        state.push_back(kernelSet.numDeltas());
        state.push_back(lastOldSize);
    }
    double getBiasEnergy(ContextImpl& context) {
        ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        vector<double> raw, derivs;
        computeCVs(*data->positions, data->periodicBoxVectors, raw, nullptr);
        return evaluateBias(raw, derivs);
    }
    void commitDeposition(ContextImpl& context) {
        // The commit stage of a deposition, after prepareDeposition.
        const vector<double>& P = depositionParameters;
        vector<double>& S = depositionState;
        if (S[PLUMM_S_SKIP] != 0)
            return;
        S[PLUMM_S_SKIP] = 1;
        const int dim = axes.size();
        if (P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_METAD) {
            addHill(context, vector<double>(pendingRow.begin(), pendingRow.begin()+dim),
                    vector<double>(pendingRow.begin()+dim, pendingRow.begin()+2*dim), pendingRow[2*dim],
                    P[PLUMM_P_CUTOFF2], P[PLUMM_P_VALUE_AT_CUTOFF], P[PLUMM_P_STRETCH]);
            return;
        }
        lastOldSize = kernelSet.size();
        kernelSet.add(pendingRow.data(), P[PLUMM_P_THRESHOLD2]);
        PlummKernelParameters parameters = {P[PLUMM_P_THRESHOLD2], P[PLUMM_P_CUTOFF2], P[PLUMM_P_VALUE_AT_CUTOFF],
                                            S[PLUMM_S_OLD_NORMALIZATION], S[PLUMM_S_NORMALIZATION], S[PLUMM_S_OLD_ZED]};
        double zed = kernelSet.normalization(parameters, lastOldSize);
        if (!(isfinite(zed) && zed > 0))
            zed = kernelSet.fullNormalization(parameters);
        double deltaSum = 0;
        for (int d = 0; d < kernelSet.numDeltas(); d++)
            deltaSum += fabs(kernelSet.deltas[d*kernelSet.rowSize()+2*dim]);
        if (!plummDecideGrid(P.data(), S.data(), &records[pendingRecord*PLUMM_R_SIZE], zed, kernelSet.size(),
                             kernelSet.numDeltas(), deltaSum))
            return;
        const bool useDelta = (S[PLUMM_S_USE_DELTA] != 0);
        double maximum = updateBiasFromKernelSet(context, useDelta, !useDelta, useDelta,
            S[PLUMM_S_NORMALIZATION]*S[PLUMM_S_ZED], P[PLUMM_P_PREFACTOR]*P[PLUMM_P_KT], P[PLUMM_P_EPSILON],
            P[PLUMM_P_CUTOFF2], P[PLUMM_P_VALUE_AT_CUTOFF]);
        plummFinishGrid(S.data(), maximum);
    }
    void getDepositionRecords(ContextImpl& context, int numRecords, vector<double>& out) {
        out.assign(records.begin(), records.begin()+numRecords*PLUMM_R_SIZE);
    }
    void getCVValues(ContextImpl& context, vector<double>& result) {
        ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        computeCVs(*data->positions, data->periodicBoxVectors, result, NULL);
    }
    void updateBiasGrid(ContextImpl& context, const vector<double>& gridValues) {
        directOPES.clear();
        setGrid(gridValues);
    }
    double updateBiasFromKernels(ContextImpl& context, const vector<double>& centers, const vector<double>& sigmas,
                                 const vector<double>& amplitudes, int numKernels, bool reset, bool clampNegative,
                                 double normalization, double prefactorKT, double epsilon, double cutoff2,
                                 double valueAtCutoff) {
        // Same order of operations as the device kernel (see CommonPlummCVBiasKernels.cpp).
        const int dim = axes.size(), points = grid.size();
        const bool periodic = force->getBiasGridPeriodic();
        vector<int> sizes;
        for (const vector<double>& axis : kdeAxes)
            sizes.push_back(axis.size());
        vector<double> values(points);
        vector<int> boxes = plummKernelBoxes(*force, centers, sigmas, numKernels, cutoff2);
        double maximum = 0;
        for (int node = 0; node < points; node++) {
            int index[3], remaining = node;
            double s[3];
            for (int i = 0; i < dim; i++) {
                index[i] = remaining%sizes[i];
                remaining /= sizes[i];
                s[i] = kdeAxes[i][index[i]];
            }
            // As the device kernel: a plain sum when resetting, else exact TwoSum steps on high+low.
            double high = (reset ? 0.0 : probability[node]), low = (reset ? 0.0 : probabilityLow[node]), sum = 0;
            for (int k = 0; k < numKernels; k++) {
                bool candidate = true;
                for (int i = 0; i < dim && candidate; i++)
                    candidate = plummInBox(index[i], boxes[2*(k*dim+i)], boxes[2*(k*dim+i)+1], sizes[i], periodic);
                if (!candidate)
                    continue;
                double q = 0;
                bool inside = true;
                for (int i = 0; i < dim && inside; i++) {
                    double delta = s[i]-centers[k*dim+i];
                    if (periodic) {
                        double width = kdeAxes[i].back()-kdeAxes[i].front();
                        delta -= width*std::rint(delta/width);
                    }
                    double t = delta/sigmas[k*dim+i];
                    inside = (t*t < cutoff2);
                    q += t*t;
                }
                if (inside && q < cutoff2) {
                    const double term = amplitudes[k]*(exp(-0.5*q)-valueAtCutoff);
                    if (reset)
                        sum += term;
                    else {
                        const double total = high+term, virtualTerm = total-high;
                        low += (high-(total-virtualTerm))+(term-virtualTerm);
                        high = total;
                    }
                }
            }
            if (reset)
                high = sum;
            else {
                const double total = high+low, virtualLow = total-high;
                low = (high-(total-virtualLow))+(low-virtualLow);
                high = total;
            }
            if (clampNegative && high < 0) {
                high = 0;
                low = 0;
            }
            probability[node] = high;
            probabilityLow[node] = low;
            const double p = high;
            maximum = (node == 0 ? p : max(maximum, p));
        }
        for (int node = 0; node < points; node++) {
            int source = 0, remaining = node, stride = 1;
            for (int i = 0; i < dim; i++) {
                int j = remaining%sizes[i];
                remaining /= sizes[i];
                if (periodic && j == sizes[i]-1)
                    j = 0;
                source += j*stride;
                stride *= sizes[i];
            }
            values[node] = prefactorKT*log(probability[source]/normalization+epsilon);
        }
        setGrid(values);
        return maximum;
    }
    void depositKernel(ContextImpl& context, const vector<double>& rows, const PlummKernelParameters& parameters,
                       bool full, vector<double>& result) {
        int oldSize = kernelSet.size();
        if (!full)
            for (int k = 0; k < (int) rows.size()/kernelSet.rowSize(); k++)
                kernelSet.add(&rows[k*kernelSet.rowSize()], parameters.threshold2, k > 0);
        double zed = (full ? kernelSet.fullNormalization(parameters) : kernelSet.normalization(parameters, oldSize));
        double deltaSum = 0;
        for (int d = 0; d < kernelSet.numDeltas(); d++)
            deltaSum += fabs(kernelSet.deltas[d*kernelSet.rowSize()+kernelSet.rowSize()-1]);
        result = {zed, (double) kernelSet.size(), (double) kernelSet.numDeltas(), deltaSum};
    }
    double updateBiasFromKernelSet(ContextImpl& context, bool deltas, bool reset, bool clampNegative,
                                   double normalization, double prefactorKT, double epsilon, double cutoff2,
                                   double valueAtCutoff) {
        directOPES = {normalization, prefactorKT, epsilon, cutoff2, valueAtCutoff};
        const vector<double>& rows = (deltas ? kernelSet.deltas : kernelSet.rows);
        const int dim = axes.size(), r = 2*dim+1, n = rows.size()/r;
        vector<double> centers, sigmas, amplitudes;
        for (int k = 0; k < n; k++) {
            centers.insert(centers.end(), rows.begin()+k*r, rows.begin()+k*r+dim);
            sigmas.insert(sigmas.end(), rows.begin()+k*r+dim, rows.begin()+k*r+2*dim);
            amplitudes.push_back(rows[k*r+2*dim]);
        }
        return updateBiasFromKernels(context, centers, sigmas, amplitudes, n, reset, clampNegative, normalization,
                                     prefactorKT, epsilon, cutoff2, valueAtCutoff);
    }
    void getKernelSet(ContextImpl& context, bool deltas, vector<double>& rows) {
        rows = (deltas ? kernelSet.deltas : kernelSet.rows);
    }
    void setKernelSet(ContextImpl& context, const vector<double>& rows) {
        kernelSet.rows = rows;
        kernelSet.deltas.clear();
    }
    void addHill(ContextImpl& context, const vector<double>& center, const vector<double>& sigma, double height,
                 double cutoff, double valueAtCutoff, double stretch) {
        // Same order of operations as the device kernel (see CommonPlummCVBiasKernels.cpp).
        const int dim = axes.size(), points = grid.size();
        const bool periodic = force->getBiasGridPeriodic();
        vector<double> values = grid;
        for (int node = 0; node < points; node++) {
            int remaining = node;
            double q = 0;
            for (int i = 0; i < dim; i++) {
                const int size = kdeAxes[i].size();
                int j = remaining%size;
                remaining /= size;
                if (periodic && j == size-1)
                    j = 0;  // The last periodic node repeats the first.
                double d = kdeAxes[i][j]-center[i];
                if (periodic) {
                    const double width = kdeAxes[i].back()-kdeAxes[i].front();
                    d = plummFloorMod(d+width/2, width)-width/2;
                }
                const double t = d/sigma[i];
                q += 0.5*(t*t);
            }
            if (q < cutoff)
                values[node] += height*(stretch*(exp(-q)-valueAtCutoff));
        }
        setGrid(values);
    }
    void getBiasGrid(ContextImpl& context, vector<double>& values) {
        values = grid;
    }
    void getProbabilityGrid(ContextImpl& context, bool residual, vector<double>& values) {
        values = (residual ? probabilityLow : probability);
    }
    void setProbabilityGrid(ContextImpl& context, const vector<double>& values, bool residual) {
        if (residual)
            probabilityLow = values;
        else {
            probability = values;
            probabilityLow.assign(values.size(), 0.0);
        }
    }
    void configureExtendedSystem(ContextImpl& context, const vector<double>& parameters, unsigned long long seed) {
        extendedParameters = parameters;
        extendedSeed = seed;
    }
    void getExtendedState(ContextImpl& context, vector<double>& state) {
        state = extendedState;
    }
    void setExtendedState(ContextImpl& context, const vector<double>& state) {
        extendedState = state;
    }
    void getExtendedGrids(ContextImpl& context, vector<double>& grids) {
        grids = abfCounts;
        grids.insert(grids.end(), abfSums.begin(), abfSums.end());
        grids.insert(grids.end(), czarCounts.begin(), czarCounts.end());
        grids.insert(grids.end(), czarSums.begin(), czarSums.end());
    }
    void setExtendedGrids(ContextImpl& context, const vector<double>& grids) {
        size_t bins = abfCounts.size(), sums = abfSums.size();
        auto at = grids.begin();
        abfCounts.assign(at, at+bins);
        abfSums.assign(at+bins, at+bins+sums);
        czarCounts.assign(at+bins+sums, at+2*bins+sums);
        czarSums.assign(at+2*bins+sums, at+2*bins+2*sums);
    }
    void getStatistics(ContextImpl& context, vector<double>& meanOut, vector<double>& m2Out, vector<double>& valuesOut) {
        meanOut = mean;
        m2Out = m2;
        valuesOut = values;
    }
    void setStatistics(ContextImpl& context, const vector<double>& meanIn, const vector<double>& m2In) {
        mean = meanIn;
        m2 = m2In;
    }
private:
    /** CustomNonbondedForce semantics: distinct unordered pairs over group1 x group2, not excluded, r < cutoff. */
    double pairSum(int i, const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& f) {
        const vector<int>& a = atoms[i];
        const int split = force->getCVGroupSplit(i);
        const double cutoff = force->getCVParameters(i)[0], switching = force->getCVParameters(i)[1];
        PairExpression& expression = pairExpressions.at(i);
        set<int> group1(a.begin(), a.begin()+split), group2(a.begin()+split, a.end());
        set<pair<int, int> > excluded;
        for (const pair<int, int>& e : force->getCVExclusions(i))
            excluded.insert(make_pair(min(e.first, e.second), max(e.first, e.second)));
        f.assign(a.size(), Vec3());
        double sum = 0;
        for (int p = 0; p < split; p++)
            for (int q = split; q < a.size(); q++) {
                const int x = a[p], y = a[q];
                if (x == y || (group2.count(x) && group1.count(y) && x > y) ||
                        excluded.count(make_pair(min(x, y), max(x, y))))
                    continue;
                Vec3 delta = periodicDelta(pos[y], pos[x], pbc[i], box);
                const double r = sqrt(delta.dot(delta));
                if (r >= cutoff)
                    continue;
                expression.variables["r"] = r;
                double energy = expression.energyProgram.evaluate(expression.variables);
                double dEdr = expression.derivativeProgram.evaluate(expression.variables);
                if (switching > 0 && r > switching) {
                    // OpenMM's switching function.
                    const double t = (r-switching)/(cutoff-switching);
                    const double value = 1+t*t*t*(-10+t*(15-t*6));
                    const double slope = t*t*(-30+t*(60-t*30))/(cutoff-switching);
                    dEdr = dEdr*value+energy*slope;
                    energy *= value;
                }
                sum += energy;
                f[p] += delta*(dEdr/r);
                f[q] -= delta*(dEdr/r);
            }
        return sum;
    }
    void prepareDeposition(const vector<double>& raw, double energy, const PlummStepActions& actions) {
        const int dim = axes.size();
        const vector<double>& P = depositionParameters;
        double geometry[9];
        for (int i = 0; i < dim; i++) {
            geometry[i] = force->getBiasGridMinima()[i];
            geometry[3+i] = force->getBiasGridMaxima()[i];
            geometry[6+i] = (geometry[3+i]-geometry[i])/(force->getBiasGridSizes()[i]-1);
        }
        if (records.size() < (actions.record+1)*PLUMM_R_SIZE)
            records.resize((actions.record+1)*PLUMM_R_SIZE);
        double* record = &records[actions.record*PLUMM_R_SIZE];
        std::fill(record, record+PLUMM_R_SIZE, 0.0);
        pendingRow.assign(2*dim+1, 0.0);
        pendingRecord = actions.record;
        const int periodic = force->getBiasGridPeriodic() ? 1 : 0;
        if (P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_METAD)
            plummPrepareMetad(P.data(), depositionState.data(), raw.data(), energy, geometry, dim, periodic, record,
                              pendingRow.data());
        else
            plummPrepareOPES(P.data(), depositionState.data(), raw.data(), energy, m2.data(), actions.count, geometry,
                             dim, periodic, depositionExcluded.data(), record, pendingRow.data());
    }
    void setGrid(const vector<double>& gridValues) {
        grid = gridValues;
        bool periodic = force->getBiasGridPeriodic();
        if (axes.size() == 1)
            SplineFitter::createSpline(axes[0], grid, periodic, splineDerivs);
        else if (axes.size() == 2)
            SplineFitter::create2DSpline(axes[0], axes[1], grid, periodic, coefficients);
        else
            SplineFitter::create3DSpline(axes[0], axes[1], axes[2], grid, periodic, coefficients);
    }
    /** Raw CV values and, optionally, forces on each CV atom for dE/ds = 1. */
    void computeCVs(const vector<Vec3>& pos, const Vec3* box, vector<double>& raw, vector<vector<Vec3> >* unitForces) {
        raw.resize(types.size());
        if (unitForces != NULL)
            unitForces->assign(types.size(), vector<Vec3>());
        for (int i = 0; i < types.size(); i++) {
            const vector<int>& a = atoms[i];
            vector<Vec3> f;
            if (types[i] == CVBiasForce::Distance) {
                Vec3 delta = periodicDelta(pos[a[1]], pos[a[0]], pbc[i], box);
                double r = sqrt(delta.dot(delta));
                raw[i] = r;
                Vec3 unit = (r > 0 ? delta/r : Vec3());
                f = {unit, -unit};
            }
            else if (types[i] == CVBiasForce::Torsion) {
                Vec3 v0 = periodicDelta(pos[a[0]], pos[a[1]], pbc[i], box);
                Vec3 v1 = periodicDelta(pos[a[2]], pos[a[1]], pbc[i], box);
                Vec3 v2 = periodicDelta(pos[a[2]], pos[a[3]], pbc[i], box);
                Vec3 cp0 = v0.cross(v1), cp1 = v1.cross(v2);
                double cosangle = cp0.dot(cp1)/(sqrt(cp0.dot(cp0))*sqrt(cp1.dot(cp1)));
                double theta;
                if (cosangle > 0.99 || cosangle < -0.99) {
                    Vec3 c = cp0.cross(cp1);
                    theta = asin(sqrt(c.dot(c)/(cp0.dot(cp0)*cp1.dot(cp1))));
                    if (cosangle < 0)
                        theta = M_PI-theta;
                }
                else
                    theta = acos(cosangle);
                raw[i] = (v0.dot(cp1) >= 0 ? theta : -theta);
                // OpenMM's torsion force with dE/dtheta = 1.
                double normBC = sqrt(v1.dot(v1));
                Vec3 force1 = cp0*(-normBC/cp0.dot(cp0));
                Vec3 force4 = cp1*(normBC/cp1.dot(cp1));
                Vec3 s = force1*(v0.dot(v1)/v1.dot(v1))-force4*(v2.dot(v1)/v1.dot(v1));
                f = {force1, s-force1, -s-force4, force4};
            }
            else if (types[i] == CVBiasForce::Angle) {
                // OpenMM's angle (acos, or asin of the cross product near 0 and pi), dE/dtheta = 1.
                Vec3 v0 = periodicDelta(pos[a[0]], pos[a[1]], pbc[i], box);
                Vec3 v1 = periodicDelta(pos[a[2]], pos[a[1]], pbc[i], box);
                Vec3 cp = v0.cross(v1);
                double r0 = v0.dot(v0), r1 = v1.dot(v1);
                double cosine = v0.dot(v1)/sqrt(r0*r1);
                double theta;
                if (cosine > 0.99 || cosine < -0.99) {
                    theta = asin(sqrt(cp.dot(cp)/(r0*r1)));
                    if (cosine < 0)
                        theta = M_PI-theta;
                }
                else
                    theta = acos(cosine);
                raw[i] = theta;
                double rp = std::max(sqrt(cp.dot(cp)), 1e-6);
                Vec3 f0 = v0.cross(cp)*(-1/(r0*rp)), f2 = v1.cross(cp)*(1/(r1*rp));
                f = {f0, -f0-f2, f2};
            }
            else if (types[i] == CVBiasForce::RadiusOfGyration) {
                Vec3 center;
                for (int atom : a)
                    center += pos[atom];
                center /= (double) a.size();
                double sum = 0;
                for (int atom : a)
                    sum += (pos[atom]-center).dot(pos[atom]-center);
                const bool squared = (force->getCVParameters(i)[0] != 0);
                const double rg = sqrt(sum/a.size());
                raw[i] = (squared ? rg*rg : rg);
                // As RGForce: d(rg)/dr_i = (r_i-c)/(n*rg); the centroid terms cancel.
                const double scale = (squared ? 2.0/a.size() : (rg > 0 ? 1/(a.size()*rg) : 0.0));
                for (int atom : a)
                    f.push_back((pos[atom]-center)*(-scale));
            }
            else if (types[i] == CVBiasForce::CentroidDistance) {
                const vector<double>& w = force->getCVWeights(i);
                const int split = force->getCVGroupSplit(i);
                Vec3 c[2];
                double total[2] = {0, 0};
                for (int j = 0; j < a.size(); j++) {
                    c[j < split ? 0 : 1] += pos[a[j]]*w[j];
                    total[j < split ? 0 : 1] += w[j];
                }
                Vec3 delta = periodicDelta(c[1]/total[1], c[0]/total[0], pbc[i], box);
                double r = sqrt(delta.dot(delta));
                raw[i] = r;
                Vec3 unit = (r > 0 ? delta/r : Vec3());
                for (int j = 0; j < a.size(); j++)
                    f.push_back(j < split ? unit*(w[j]/total[0]) : unit*(-w[j]/total[1]));
            }
            else if (types[i] == CVBiasForce::PairSum)
                raw[i] = pairSum(i, pos, box, f);
            else if (types[i] == CVBiasForce::PlumedRMSD) {
                vector<Vec3> x;
                for (int atom : a)
                    x.push_back(pos[atom]);
                raw[i] = plummPlumedRMSDValue(plumedRMSD[i], x, box, f);
            }
            else if (types[i] == CVBiasForce::SwitchingSum) {
                vector<Vec3> x;
                for (int atom : a)
                    x.push_back(pos[atom]);
                raw[i] = plummSwitchingSumValue(switchingSums.at(i), x, box, f);
            }
            else if (types[i] == CVBiasForce::FrameCV) {
                vector<Vec3> x;
                for (int atom : a)
                    x.push_back(pos[atom]);
                auto expression = [&] (const double* c, double* g) {
                    vector<Lepton::ExpressionProgram>& programs = frameExpressions.at(i);
                    map<string, double> variables = {{"x", c[0]}, {"y", c[1]}, {"z", c[2]}};
                    for (int k = 0; k < 3; k++)
                        g[k] = programs[k+1].evaluate(variables);
                    return programs[0].evaluate(variables);
                };
                raw[i] = plummFrameCVValue(frameCVs.at(i), x, box, f, expression);
            }
            else {
                Vec3 center;
                for (int atom : a)
                    center += pos[atom];
                center /= (double) a.size();
                double R[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, sumSquared = 0;
                for (int j = 0; j < a.size(); j++) {
                    Vec3 d = pos[a[j]]-center;
                    const Vec3& r = references[i][j];
                    for (int k = 0; k < 3; k++)
                        for (int l = 0; l < 3; l++)
                            R[3*k+l] += d[k]*r[l];
                    sumSquared += d.dot(d);
                }
                double b[9];
                double rmsd = plummRMSDFromCorrelation(R, sumSquared, referenceSums[i], a.size(), b);
                raw[i] = rmsd;
                f.assign(a.size(), Vec3());
                if (rmsd > 0)
                    for (int j = 0; j < a.size(); j++) {
                        const Vec3& r = references[i][j];
                        Vec3 rotated(b[0]*r[0]+b[3]*r[1]+b[6]*r[2], b[1]*r[0]+b[4]*r[1]+b[7]*r[2],
                                     b[2]*r[0]+b[5]*r[1]+b[8]*r[2]);
                        f[j] = (rotated-(pos[a[j]]-center))/(rmsd*a.size());
                    }
            }
            if (unitForces != NULL)
                (*unitForces)[i] = f;
        }
    }
    void updateStatistics(const vector<double>& raw, double tau) {
        for (int i = 0; i < types.size(); i++) {
            double value = raw[i];
            bool periodic = (types[i] == CVBiasForce::Torsion);
            const double minimum = -M_PI, width = 2*M_PI;
            if (periodic)
                value = minimum+plummFloorMod(value-minimum, width);
            values[i] = value;
            double delta = value-mean[i];
            if (periodic)
                delta = plummFloorMod(delta+width/2, width)-width/2;
            mean[i] += delta/tau;
            double after = value-mean[i];
            if (periodic)
                after = plummFloorMod(after+width/2, width)-width/2;
            m2[i] += delta*after;
        }
    }
    double evaluateBias(const vector<double>& raw, vector<double>& derivs) {
        if (force->hasBiasExpression()) {
            map<string, double> variables;
            for (int i = 0; i < (int) raw.size(); i++)
                variables["s"+to_string(i)] = raw[i];
            derivs.resize(raw.size());
            for (int i = 0; i < (int) raw.size(); i++)
                derivs[i] = biasPrograms[i+1].evaluate(variables);
            return biasPrograms[0].evaluate(variables);
        }
        int n = axes.size();
        derivs.assign(n, 0.0);
        bool deviceOPES = !depositionParameters.empty() && (depositionParameters[PLUMM_P_TYPE] == PLUMM_DEPOSIT_OPES ||
                         depositionParameters[PLUMM_P_TYPE] == PLUMM_DEPOSIT_OPES_EXPLORE);
        if (deviceOPES || !directOPES.empty()) {
            vector<double> parameters = directOPES;
            if (deviceOPES) {
                const vector<double>& P = depositionParameters;
                const vector<double>& S = depositionState;
                double norm = (P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_OPES_EXPLORE ? 1+S[PLUMM_S_COUNT] : S[PLUMM_S_SUM_WEIGHTS]);
                parameters = {norm*S[PLUMM_S_ZED], P[PLUMM_P_PREFACTOR]*P[PLUMM_P_KT],
                              P[PLUMM_P_EPSILON], P[PLUMM_P_CUTOFF2], P[PLUMM_P_VALUE_AT_CUTOFF]};
            }
            double widths[3];
            for (int i = 0; i < n; i++) widths[i] = axes[i].back()-axes[i].front();
            return plummOPESBias(raw.data(), kernelSet.rows.data(), kernelSet.size(), n,
                                 force->getBiasGridPeriodic(), widths, parameters.data(), derivs.data());
        }
        double s[3];
        for (int i = 0; i < n; i++) {
            double lo = axes[i].front(), hi = axes[i].back();
            s[i] = force->getBiasGridPeriodic() ? plummWrap(raw[i], lo, hi) : raw[i];
            if (s[i] < lo || s[i] > hi)
                return 0.0;  // As OpenMM's tabulated functions outside the grid.
        }
        if (n == 1) {
            derivs[0] = SplineFitter::evaluateSplineDerivative(axes[0], grid, splineDerivs, s[0]);
            return SplineFitter::evaluateSpline(axes[0], grid, splineDerivs, s[0]);
        }
        if (n == 2) {
            SplineFitter::evaluate2DSplineDerivatives(axes[0], axes[1], grid, coefficients, s[0], s[1], derivs[0], derivs[1]);
            return SplineFitter::evaluate2DSpline(axes[0], axes[1], grid, coefficients, s[0], s[1]);
        }
        SplineFitter::evaluate3DSplineDerivatives(axes[0], axes[1], axes[2], grid, coefficients, s[0], s[1], s[2],
                                                  derivs[0], derivs[1], derivs[2]);
        return SplineFitter::evaluate3DSpline(axes[0], axes[1], axes[2], grid, coefficients, s[0], s[1], s[2]);
    }
    const CVBiasForce* force;
    vector<int> types;
    vector<vector<int> > atoms;
    vector<bool> pbc;
    vector<vector<Vec3> > references;
    /**
     * E(r) and dE/dr of a pair sum as Lepton programs. (CompiledExpression's layout depends on how OpenMM was
     * built, so plugins must not instantiate it.)
     */
    struct PairExpression {
        PairExpression(const Lepton::ParsedExpression& e, const Lepton::ParsedExpression& d) :
                energyProgram(e.createProgram()), derivativeProgram(d.createProgram()) {
        }
        Lepton::ExpressionProgram energyProgram, derivativeProgram;
        map<string, double> variables = {{"r", 0.0}};
    };
    map<int, PairExpression> pairExpressions;
    vector<double> referenceSums;
    vector<PlummPlumedRMSD> plumedRMSD;
    map<int, PlummSwitchingSum> switchingSums;
    map<int, PlummFrameCV> frameCVs;
    vector<Lepton::ExpressionProgram> biasPrograms;
    map<int, vector<Lepton::ExpressionProgram> > frameExpressions;
    vector<double> mean, m2, values;
    vector<vector<double> > axes, kdeAxes;
    vector<double> grid, splineDerivs, probability, probabilityLow, directOPES;
    vector<vector<double> > coefficients;
    PlummKernelSet kernelSet;
    vector<double> depositionParameters, depositionExcluded, depositionState, records, pendingRow;
    int pendingRecord = 0, lastOldSize = 0;
    vector<double> extendedParameters, extendedState, abfCounts, abfSums, czarCounts, czarSums;
    unsigned long long extendedSeed = 0;
};

/**
 * ExpandedEnergyForce on the host: the inner Context's energy and forces, then PLUMED's V(U) and the scaling.
 */
class ReferenceCalcExpandedEnergyKernel : public CalcExpandedEnergyKernel {
public:
    ReferenceCalcExpandedEnergyKernel(string name, const Platform& platform) : CalcExpandedEnergyKernel(name, platform) {
    }
    void initialize(const System& system, const ExpandedEnergyForce& force, ContextImpl& innerContext) {
        kT = force.getKT();
        last.assign(3, 0.0);
    }
    double execute(ContextImpl& context, ContextImpl& innerContext, bool includeForces, bool includeEnergy) {
        ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        Vec3 a, b, c;
        context.getPeriodicBoxVectors(a, b, c);
        innerContext.setPeriodicBoxVectors(a, b, c);
        innerContext.setPositions(*data->positions);
        innerContext.setTime(context.getTime());
        for (auto& parameter : innerContext.getParameters())
            innerContext.setParameter(parameter.first, context.getParameter(parameter.first));
        double energy = innerContext.calcForcesAndEnergy(true, true, -1), bias, derivative;
        plummExpandedBias(energy, slopes.data(), offsets.data(), slopes.size(), kT, bias, derivative);
        last = {energy, bias, derivative};
        if (includeForces) {
            vector<Vec3> innerForces;
            innerContext.getForces(innerForces);
            vector<Vec3>& forces = *data->forces;
            for (int i = 0; i < (int) forces.size(); i++)
                forces[i] += innerForces[i]*(1+derivative);
        }
        return includeEnergy ? energy+bias : 0.0;
    }
    void setTemperatureParameters(ContextImpl& context, const vector<double>& newSlopes,
                                  const vector<double>& newOffsets) {
        slopes = newSlopes;
        offsets = newOffsets;
    }
    vector<double> getLastEnergies(ContextImpl& context) {
        return last;
    }
private:
    double kT;
    vector<double> slopes, offsets, last;
};

class ReferenceCVBiasKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(string name, const Platform& platform, ContextImpl& context) const {
        if (name == CalcCVBiasKernel::Name())
            return new ReferenceCalcCVBiasKernel(name, platform);
        if (name == CalcExpandedEnergyKernel::Name())
            return new ReferenceCalcExpandedEnergyKernel(name, platform);
        throw OpenMMException((string("Tried to create kernel with illegal kernel name '")+name+"'").c_str());
    }
};

} // namespace

extern "C" OPENMM_EXPORT void registerPlatforms() {
}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    // The CPU platform shares ReferencePlatform::PlatformData positions and forces.
    for (const string name : {"Reference", "CPU"}) {
        try {
            Platform& platform = Platform::getPlatformByName(name);
            platform.registerKernelFactory(CalcCVBiasKernel::Name(), new ReferenceCVBiasKernelFactory());
            platform.registerKernelFactory(CalcExpandedEnergyKernel::Name(), new ReferenceCVBiasKernelFactory());
        }
        catch (const OpenMMException&) {
        }
    }
}
