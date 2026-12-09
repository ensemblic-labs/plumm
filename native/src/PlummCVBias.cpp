#include "PlummCVBias.h"
#include "PlummCVBiasKernels.h"
#include "internal/PlummCVBiasImpl.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/AssertionUtilities.h"
#include "openmm/internal/ContextImpl.h"
#include "lepton/Exception.h"
#include "lepton/Operation.h"
#include "lepton/ParsedExpression.h"
#include "lepton/Parser.h"
#include <algorithm>
#include <cmath>
#include <set>

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

CVBiasForce::CVBiasForce() : stride(0), updateFrom(0.0), updateUntil(numeric_limits<double>::infinity()),
        gridPeriodic(false) {
}

static void checkAtoms(const vector<int>& atoms) {
    if (*min_element(atoms.begin(), atoms.end()) < 0)
        throw OpenMMException("CVBiasForce: atom indices must be nonnegative");
    if (set<int>(atoms.begin(), atoms.end()).size() != atoms.size())
        throw OpenMMException("CVBiasForce: CV atoms must be distinct");
}

// Variables of a Lepton expression. (CompiledExpression's layout depends on how OpenMM was built, so plugins
// must not instantiate it.)
static void collectVariables(const Lepton::ExpressionTreeNode& node, set<string>& variables) {
    if (node.getOperation().getId() == Lepton::Operation::VARIABLE)
        variables.insert(node.getOperation().getName());
    for (const Lepton::ExpressionTreeNode& child : node.getChildren())
        collectVariables(child, variables);
}

int CVBiasForce::addCV(int type, const vector<int>& cvAtoms, bool usePbc) {
    types.push_back(type);
    atoms.push_back(cvAtoms);
    pbc.push_back(usePbc);
    splits.push_back(-1);
    references.emplace_back();
    weights.emplace_back();
    parameters.emplace_back();
    exclusions.emplace_back();
    expressions.emplace_back();
    switchingTerms.emplace_back();
    frameTerms.emplace_back();
    return types.size()-1;
}

int CVBiasForce::addDistance(int atom1, int atom2, bool usePbc) {
    vector<int> cvAtoms = {atom1, atom2};
    checkAtoms(cvAtoms);
    return addCV(Distance, cvAtoms, usePbc);
}

int CVBiasForce::addTorsion(int atom1, int atom2, int atom3, int atom4, bool usePbc) {
    vector<int> cvAtoms = {atom1, atom2, atom3, atom4};
    checkAtoms(cvAtoms);
    return addCV(Torsion, cvAtoms, usePbc);
}

int CVBiasForce::addRMSD(const vector<int>& particles, const vector<Vec3>& referencePositions) {
    if (particles.empty())
        throw OpenMMException("CVBiasForce: an RMSD needs at least one particle");
    if (particles.size() != referencePositions.size())
        throw OpenMMException("CVBiasForce: expected one reference position per RMSD particle");
    checkAtoms(particles);
    for (const Vec3& r : referencePositions)
        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || !std::isfinite(r[2]))
            throw OpenMMException("CVBiasForce: RMSD reference positions must be finite");
    int index = addCV(RMSD, particles, false);
    references[index] = referencePositions;
    return index;
}

int CVBiasForce::addPlumedRMSD(const vector<int>& particles, const vector<Vec3>& referencePositions,
                               const vector<double>& align, const vector<double>& displace, bool optimal,
                               bool squared, bool usePbc) {
    if (particles.empty())
        throw OpenMMException("CVBiasForce: an RMSD needs at least one particle");
    if (particles.size() != referencePositions.size() || particles.size() != align.size() ||
            particles.size() != displace.size())
        throw OpenMMException("CVBiasForce: expected one reference position and two weights per RMSD particle");
    checkAtoms(particles);
    for (const Vec3& r : referencePositions)
        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || !std::isfinite(r[2]))
            throw OpenMMException("CVBiasForce: RMSD reference positions must be finite");
    for (const vector<double>* w : {&align, &displace})
        for (double x : *w)
            if (!std::isfinite(x) || x < 0)
                throw OpenMMException("CVBiasForce: RMSD weights must be finite and nonnegative");
    int index = addCV(PlumedRMSD, particles, usePbc);
    references[index] = referencePositions;
    weights[index] = align;
    weights[index].insert(weights[index].end(), displace.begin(), displace.end());
    parameters[index] = {optimal ? 1.0 : 0.0, squared ? 1.0 : 0.0};
    return index;
}

int CVBiasForce::addSwitchingSum(const vector<int>& particles, const SwitchingTerms& terms, bool usePbc) {
    if (particles.empty())
        throw OpenMMException("CVBiasForce: a switching sum needs at least one particle");
    checkAtoms(particles);
    const int n = particles.size(), centers = (int) terms.centerStarts.size()-1;
    if (centers < 0 || terms.centerStarts[0] != 0 || terms.centerStarts.back() != (int) terms.centerMembers.size() ||
            terms.centerWeights.size() != terms.centerMembers.size())
        throw OpenMMException("CVBiasForce: malformed switching-sum centres");
    for (int c = 0; c < centers; c++) {
        if (terms.centerStarts[c+1] <= terms.centerStarts[c])
            throw OpenMMException("CVBiasForce: a switching-sum centre needs at least one member");
        double total = 0;
        for (int j = terms.centerStarts[c]; j < terms.centerStarts[c+1]; j++) {
            if (terms.centerMembers[j] < 0 || terms.centerMembers[j] >= n)
                throw OpenMMException("CVBiasForce: switching-sum centre member out of range");
            if (!std::isfinite(terms.centerWeights[j]))
                throw OpenMMException("CVBiasForce: switching-sum centre weights must be finite");
            total += terms.centerWeights[j];
        }
        if (total == 0)
            throw OpenMMException("CVBiasForce: switching-sum centre weights must not sum to zero");
    }
    const int numPairs = terms.pairSwitches.size(), numSwitches = terms.switches.size()/5;
    if (terms.pairs.size() != 2*numPairs || terms.pairWeights.size() != numPairs ||
            terms.pairReferences.size() != numPairs || terms.switches.size() != 5*numSwitches)
        throw OpenMMException("CVBiasForce: malformed switching-sum pairs");
    for (int k = 0; k < numPairs; k++) {
        for (int e = 0; e < 2; e++) {
            const int code = terms.pairs[2*k+e];
            if (code >= n || code < -centers)
                throw OpenMMException("CVBiasForce: switching-sum pair point out of range");
        }
        if (terms.pairSwitches[k] < 0 || terms.pairSwitches[k] >= numSwitches)
            throw OpenMMException("CVBiasForce: switching-sum switch index out of range");
        if (!std::isfinite(terms.pairWeights[k]) || !std::isfinite(terms.pairReferences[k]))
            throw OpenMMException("CVBiasForce: switching-sum weights and references must be finite");
    }
    for (int s = 0; s < numSwitches; s++) {
        const double r0 = terms.switches[5*s], d0 = terms.switches[5*s+1], dmax = terms.switches[5*s+4];
        const double nn = terms.switches[5*s+2], mm = terms.switches[5*s+3];
        if (!(r0 > 0) || !(d0 >= 0) || !std::isfinite(r0) || !std::isfinite(d0) || nn != floor(nn) || nn < 1 ||
                mm != floor(mm) || mm < 0 || !(dmax >= 0) || !std::isfinite(dmax) || (dmax > 0 && dmax <= d0))
            throw OpenMMException("CVBiasForce: invalid rational switching function");
    }
    int index = addCV(SwitchingSum, particles, usePbc);
    switchingTerms[index] = terms;
    return index;
}

const CVBiasForce::SwitchingTerms& CVBiasForce::getSwitchingTerms(int index) const {
    ASSERT_VALID_INDEX(index, switchingTerms);
    if (types[index] != SwitchingSum)
        throw OpenMMException("CVBiasForce: CV is not a switching sum");
    return switchingTerms[index];
}

int CVBiasForce::addFrameCV(const vector<int>& particles, const FrameTerms& terms, bool usePbc) {
    if (particles.empty())
        throw OpenMMException("CVBiasForce: a frame CV needs particles");
    checkAtoms(particles);
    const int n = particles.size(), frame = terms.frameAtoms;
    if (frame < 1 || frame > n || terms.reference.size() != 3*frame || terms.weights.size() != frame)
        throw OpenMMException("CVBiasForce: a frame CV needs a reference position and a weight per template atom");
    double total = 0;
    for (double w : terms.weights) {
        if (!std::isfinite(w) || w < 0)
            throw OpenMMException("CVBiasForce: frame weights must be finite and nonnegative");
        total += w;
    }
    if (total == 0)
        throw OpenMMException("CVBiasForce: frame weights must not sum to zero");
    for (double r : terms.reference)
        if (!std::isfinite(r))
            throw OpenMMException("CVBiasForce: frame reference positions must be finite");
    if (terms.origin.size() != 3 || !std::isfinite(terms.origin[0]) || !std::isfinite(terms.origin[1]) ||
            !std::isfinite(terms.origin[2]))
        throw OpenMMException("CVBiasForce: a frame CV needs a finite origin");
    if (terms.mode == 0) {
        if (terms.pointMembers.empty() || terms.pointWeights.size() != terms.pointMembers.size())
            throw OpenMMException("CVBiasForce: a frame distance needs a point with one weight per member");
        for (int j : terms.pointMembers)
            if (j < 0 || j >= n)
                throw OpenMMException("CVBiasForce: frame point member out of range");
        try {
            Lepton::ParsedExpression expression = Lepton::Parser::parse(terms.expression);
            set<string> variables;
            collectVariables(expression.getRootNode(), variables);
            for (const string& v : variables)
                if (v != "x" && v != "y" && v != "z")
                    throw OpenMMException("CVBiasForce: a frame expression may only use x, y and z, not "+v);
        }
        catch (const Lepton::Exception& e) {
            throw OpenMMException(string("CVBiasForce: invalid frame expression: ")+e.what());
        }
    }
    else if (terms.mode == 1) {
        if (terms.partners.empty() || terms.switchParameters.size() != 5)
            throw OpenMMException("CVBiasForce: a frame coordination needs partners and a switching function");
        for (int j : terms.partners)
            if (j < 0 || j >= n)
                throw OpenMMException("CVBiasForce: frame partner out of range");
        const vector<double>& s = terms.switchParameters;
        if (!(s[0] > 0) || !(s[1] >= 0) || s[2] != floor(s[2]) || s[2] < 1 || s[3] != floor(s[3]) || s[3] < 0 ||
                !(s[4] >= 0) || (s[4] > 0 && s[4] <= s[1]))
            throw OpenMMException("CVBiasForce: invalid rational switching function");
    }
    else
        throw OpenMMException("CVBiasForce: unknown frame CV mode");
    int index = addCV(FrameCV, particles, usePbc);
    frameTerms[index] = terms;
    return index;
}

void CVBiasForce::setBiasExpression(const string& expression) {
    if (hasBiasGrid())
        throw OpenMMException("CVBiasForce: a bias expression cannot be combined with a bias grid");
    try {
        set<string> variables;
        collectVariables(Lepton::Parser::parse(expression).getRootNode(), variables);
        for (const string& v : variables) {
            bool known = false;
            for (int i = 0; i < getNumCVs(); i++)
                known = known || v == "s"+to_string(i);
            if (!known)
                throw OpenMMException("CVBiasForce: the bias expression uses "+v+", not a CV (s0, s1, ...)");
        }
    }
    catch (const Lepton::Exception& e) {
        throw OpenMMException(string("CVBiasForce: invalid bias expression: ")+e.what());
    }
    biasExpression = expression;
}

const CVBiasForce::FrameTerms& CVBiasForce::getFrameTerms(int index) const {
    ASSERT_VALID_INDEX(index, frameTerms);
    if (types[index] != FrameCV)
        throw OpenMMException("CVBiasForce: CV is not a frame CV");
    return frameTerms[index];
}

int CVBiasForce::addAngle(int atom1, int atom2, int atom3, bool usePbc) {
    vector<int> cvAtoms = {atom1, atom2, atom3};
    checkAtoms(cvAtoms);
    return addCV(Angle, cvAtoms, usePbc);
}

int CVBiasForce::addRadiusOfGyration(const vector<int>& particles, bool squared) {
    if (particles.empty())
        throw OpenMMException("CVBiasForce: a radius of gyration needs at least one particle");
    checkAtoms(particles);
    int index = addCV(RadiusOfGyration, particles, false);
    parameters[index] = {squared ? 1.0 : 0.0};
    return index;
}

int CVBiasForce::addCentroidDistance(const vector<int>& group1, const vector<double>& weights1,
                                     const vector<int>& group2, const vector<double>& weights2, bool usePbc) {
    if (group1.empty() || group2.empty())
        throw OpenMMException("CVBiasForce: centroid groups must not be empty");
    if (weights1.size() != group1.size() || weights2.size() != group2.size())
        throw OpenMMException("CVBiasForce: expected one weight per centroid particle");
    checkAtoms(group1);
    checkAtoms(group2);
    double total1 = 0, total2 = 0;
    for (double w : weights1)
        total1 += w;
    for (double w : weights2)
        total2 += w;
    for (const vector<double>* w : {&weights1, &weights2})
        for (double x : *w)
            if (!std::isfinite(x) || x < 0)
                throw OpenMMException("CVBiasForce: centroid weights must be finite and nonnegative");
    if (!(total1 > 0) || !(total2 > 0))
        throw OpenMMException("CVBiasForce: centroid weights must not sum to zero");
    vector<int> cvAtoms(group1);
    cvAtoms.insert(cvAtoms.end(), group2.begin(), group2.end());
    int index = addCV(CentroidDistance, cvAtoms, usePbc);
    splits[index] = group1.size();
    weights[index] = weights1;
    weights[index].insert(weights[index].end(), weights2.begin(), weights2.end());
    return index;
}

int CVBiasForce::addPairSum(const vector<int>& group1, const vector<int>& group2,
                            const vector<pair<int, int> >& pairExclusions, const string& expression,
                            double cutoff, double switchingDistance, bool usePbc) {
    if (group1.empty() || group2.empty())
        throw OpenMMException("CVBiasForce: pair-sum groups must not be empty");
    checkAtoms(group1);
    checkAtoms(group2);
    if (!(cutoff > 0) || !std::isfinite(cutoff) || !std::isfinite(switchingDistance) || switchingDistance >= cutoff)
        throw OpenMMException("CVBiasForce: a pair sum needs a positive cutoff and a smaller switching distance");
    try {
        set<string> variables;
        collectVariables(Lepton::Parser::parse(expression).optimize().getRootNode(), variables);
        for (const string& variable : variables)
            if (variable != "r")
                throw OpenMMException("CVBiasForce: a pair-sum expression may only use r, not "+variable);
    }
    catch (const Lepton::Exception& error) {
        throw OpenMMException(string("CVBiasForce: invalid pair-sum expression: ")+error.what());
    }
    vector<int> cvAtoms(group1);
    cvAtoms.insert(cvAtoms.end(), group2.begin(), group2.end());
    int index = addCV(PairSum, cvAtoms, usePbc);
    splits[index] = group1.size();
    exclusions[index] = pairExclusions;
    expressions[index] = expression;
    parameters[index] = {cutoff, switchingDistance};
    return index;
}

int CVBiasForce::getCVType(int index) const {
    ASSERT_VALID_INDEX(index, types);
    return types[index];
}

vector<int> CVBiasForce::getCVAtoms(int index) const {
    ASSERT_VALID_INDEX(index, atoms);
    return atoms[index];
}

int CVBiasForce::getCVGroupSplit(int index) const {
    ASSERT_VALID_INDEX(index, splits);
    return splits[index];
}

const vector<double>& CVBiasForce::getCVWeights(int index) const {
    ASSERT_VALID_INDEX(index, weights);
    return weights[index];
}

const vector<pair<int, int> >& CVBiasForce::getCVExclusions(int index) const {
    ASSERT_VALID_INDEX(index, exclusions);
    return exclusions[index];
}

const string& CVBiasForce::getCVExpression(int index) const {
    ASSERT_VALID_INDEX(index, expressions);
    return expressions[index];
}

const vector<double>& CVBiasForce::getCVParameters(int index) const {
    ASSERT_VALID_INDEX(index, parameters);
    return parameters[index];
}

bool CVBiasForce::getCVUsesPeriodicBoundaryConditions(int index) const {
    ASSERT_VALID_INDEX(index, pbc);
    return pbc[index];
}

const vector<Vec3>& CVBiasForce::getRMSDReferencePositions(int index) const {
    ASSERT_VALID_INDEX(index, references);
    if (types[index] != RMSD && types[index] != PlumedRMSD)
        throw OpenMMException("CVBiasForce: CV is not an RMSD");
    return references[index];
}

/**
 * As SplineFitter::createPeriodicSpline requires: along every axis, the first and
 * last points of each grid line must be equal (to its 1e-15 tolerance).
 */
static void checkPeriodicGrid(const vector<int>& sizes, const vector<double>& values) {
    int dims[3] = {sizes[0], sizes.size() > 1 ? sizes[1] : 1, sizes.size() > 2 ? sizes[2] : 1};
    int strides[3] = {1, dims[0], dims[0]*dims[1]};
    for (int axis = 0; axis < sizes.size(); axis++)
        for (int index = 0; index < values.size(); index++) {
            if ((index/strides[axis])%dims[axis] != 0)
                continue;
            double first = values[index], last = values[index+(dims[axis]-1)*strides[axis]];
            if (fabs(first-last) > 1e-15+1e-15*fabs(last))
                throw OpenMMException("CVBiasForce: a periodic bias grid needs equal first and last points on every axis");
        }
}

void CVBiasForce::setBiasGrid(const vector<int>& sizes, const vector<double>& minima, const vector<double>& maxima,
                              const vector<double>& values, bool periodic) {
    if (hasBiasExpression())
        throw OpenMMException("CVBiasForce: a bias grid cannot be combined with a bias expression");
    if (sizes.empty() || sizes.size() > 3 || minima.size() != sizes.size() || maxima.size() != sizes.size())
        throw OpenMMException("CVBiasForce: a bias grid needs one to three axes with sizes and bounds");
    size_t total = 1;
    for (int i = 0; i < sizes.size(); i++) {
        if (sizes[i] < (sizes.size() == 1 ? 2 : 3) || !(maxima[i] > minima[i]))
            throw OpenMMException("CVBiasForce: invalid bias grid axis");
        total *= sizes[i];
    }
    if (values.size() != total)
        throw OpenMMException("CVBiasForce: bias grid values do not match its sizes");
    if (periodic)
        checkPeriodicGrid(sizes, values);
    gridSizes = sizes;
    gridMinima = minima;
    gridMaxima = maxima;
    gridValues = values;
    gridPeriodic = periodic;
}

void CVBiasForce::setExtendedSystem(const vector<int>& bins, const vector<double>& minima,
                                    const vector<double>& maxima) {
    if (bins.empty() || bins.size() > 3 || minima.size() != bins.size() ||
            maxima.size() != bins.size())
        throw OpenMMException("CVBiasForce: the extended system needs bins and bounds for each of 1-3 CVs");
    long long total = 1;
    for (int i = 0; i < bins.size(); i++) {
        if (bins[i] < 1 || !(maxima[i] > minima[i]) || !std::isfinite(minima[i]) || !std::isfinite(maxima[i]))
            throw OpenMMException("CVBiasForce: invalid extended-system axis");
        total *= bins[i];
    }
    if (total > 64*1024*1024)
        throw OpenMMException("CVBiasForce: the extended-system grids are too large");
    extendedBins = bins;
    extendedMinima = minima;
    extendedMaxima = maxima;
}

void CVBiasForce::setTracking(int newStride, double from, double until) {
    if (newStride <= 0)
        throw OpenMMException("CVBiasForce: stride must be positive");
    if (!std::isfinite(from) || std::isnan(until) || until < from)
        throw OpenMMException("CVBiasForce: require finite updateFrom <= updateUntil");
    stride = newStride;
    updateFrom = from;
    updateUntil = until;
}

bool CVBiasForce::usesPeriodicBoundaryConditions() const {
    return find(pbc.begin(), pbc.end(), true) != pbc.end();
}

ForceImpl* CVBiasForce::createImpl() const {
    if (types.empty())
        throw OpenMMException("CVBiasForce: add at least one CV");
    if (hasBiasGrid() && gridSizes.size() != types.size())
        throw OpenMMException("CVBiasForce: the bias grid needs one axis per CV");
    if (hasExtendedSystem() && (extendedBins.size() != types.size() || hasBiasGrid() || getTracking()))
        throw OpenMMException("CVBiasForce: the extended system needs one axis per CV, and no bias grid or tracking");
    return new CVBiasForceImpl(*this);
}

static CVBiasForceImpl& impl(const CVBiasForce& force, OpenMM::ForceImpl& base) {
    return dynamic_cast<CVBiasForceImpl&>(base);
}

void CVBiasForce::setActive(Context& context, bool active, bool includeCurrentStep) const {
    impl(*this, getImplInContext(context)).setActive(getContextImpl(context), active, includeCurrentStep);
}

vector<double> CVBiasForce::getTrackerState(Context& context) const {
    return impl(*this, getImplInContext(context)).getTrackerState(getContextImpl(context));
}

void CVBiasForce::setTrackerState(Context& context, long long count, bool started,
                                  const vector<double>& mean, const vector<double>& m2) const {
    impl(*this, getImplInContext(context)).setTrackerState(getContextImpl(context), count, started, mean, m2);
}

double CVBiasForce::updateBiasFromKernels(Context& context, const vector<double>& centers, const vector<double>& sigmas,
                                          const vector<double>& amplitudes, bool reset, bool clampNegative,
                                          double normalization, double prefactorKT, double epsilon, double cutoff2,
                                          double valueAtCutoff) const {
    return impl(*this, getImplInContext(context)).updateBiasFromKernels(getContextImpl(context), centers, sigmas,
        amplitudes, reset, clampNegative, normalization, prefactorKT, epsilon, cutoff2, valueAtCutoff);
}

vector<double> CVBiasForce::depositKernel(Context& context, const vector<double>& center, const vector<double>& sigma,
                                          double amplitude, double threshold2, double cutoff2, double valueAtCutoff,
                                          double oldNormalization, double normalization, double oldZed) const {
    if (center.size() != getNumCVs() || sigma.size() != getNumCVs())
        throw OpenMMException("CVBiasForce: expected one center and width per CV");
    vector<double> row(center);
    row.insert(row.end(), sigma.begin(), sigma.end());
    row.push_back(amplitude);
    return depositKernels(context, row, threshold2, cutoff2, valueAtCutoff, oldNormalization, normalization, oldZed);
}

vector<double> CVBiasForce::depositKernels(Context& context, const vector<double>& rows, double threshold2,
                                           double cutoff2, double valueAtCutoff, double oldNormalization,
                                           double normalization, double oldZed) const {
    PlummKernelParameters parameters = {threshold2, cutoff2, valueAtCutoff, oldNormalization, normalization, oldZed};
    return impl(*this, getImplInContext(context)).depositKernel(getContextImpl(context), rows, parameters, false);
}

double CVBiasForce::computeKernelNormalization(Context& context, double normalization, double cutoff2,
                                               double valueAtCutoff) const {
    PlummKernelParameters parameters = {0.0, cutoff2, valueAtCutoff, 0.0, normalization, 0.0};
    return impl(*this, getImplInContext(context)).depositKernel(getContextImpl(context), vector<double>(),
                                                                 parameters, true)[0];
}

double CVBiasForce::updateBiasFromKernelSet(Context& context, bool deltas, bool reset, bool clampNegative,
                                            double normalization, double prefactorKT, double epsilon, double cutoff2,
                                            double valueAtCutoff) const {
    return impl(*this, getImplInContext(context)).updateBiasFromKernelSet(getContextImpl(context), deltas, reset,
        clampNegative, normalization, prefactorKT, epsilon, cutoff2, valueAtCutoff);
}

vector<double> CVBiasForce::getKernelSet(Context& context, bool deltas) const {
    return impl(*this, getImplInContext(context)).getKernelSet(getContextImpl(context), deltas);
}

void CVBiasForce::setKernelSet(Context& context, const vector<double>& rows) const {
    impl(*this, getImplInContext(context)).setKernelSet(getContextImpl(context), rows);
}

void CVBiasForce::addHillToBiasGrid(Context& context, const vector<double>& center, const vector<double>& sigma,
                                    double height, double cutoff, double valueAtCutoff, double stretch) const {
    impl(*this, getImplInContext(context)).addHill(getContextImpl(context), center, sigma, height, cutoff,
                                                    valueAtCutoff, stretch);
}

vector<double> CVBiasForce::getBiasGridInContext(Context& context) const {
    return impl(*this, getImplInContext(context)).getBiasGrid(getContextImpl(context));
}

void CVBiasForce::configureDeposition(Context& context, const vector<double>& parameters, const vector<double>& excluded,
                                      double updateFrom, double updateUntil) const {
    impl(*this, getImplInContext(context)).configureDeposition(getContextImpl(context), parameters, excluded,
                                                                updateFrom, updateUntil);
}

void CVBiasForce::setDepositionState(Context& context, const vector<double>& state, bool started) const {
    impl(*this, getImplInContext(context)).setDepositionState(getContextImpl(context), state, started);
}

vector<double> CVBiasForce::getDepositionState(Context& context) const {
    return impl(*this, getImplInContext(context)).getDepositionState(getContextImpl(context));
}

void CVBiasForce::configureExtendedSystem(Context& context, const vector<double>& parameters,
                                          unsigned long long seed) const {
    impl(*this, getImplInContext(context)).configureExtendedSystem(getContextImpl(context), parameters, seed);
}

vector<double> CVBiasForce::getExtendedState(Context& context) const {
    return impl(*this, getImplInContext(context)).getExtendedState(getContextImpl(context));
}

void CVBiasForce::setExtendedState(Context& context, const vector<double>& state) const {
    impl(*this, getImplInContext(context)).setExtendedState(getContextImpl(context), state);
}

vector<double> CVBiasForce::getExtendedGrids(Context& context) const {
    return impl(*this, getImplInContext(context)).getExtendedGrids(getContextImpl(context));
}

void CVBiasForce::setExtendedGrids(Context& context, const vector<double>& grids) const {
    impl(*this, getImplInContext(context)).setExtendedGrids(getContextImpl(context), grids);
}

double CVBiasForce::getBiasEnergy(Context& context) const {
    return impl(*this, getImplInContext(context)).getBiasEnergy(getContextImpl(context));
}

void CVBiasForce::processCurrentStep(Context& context) const {
    impl(*this, getImplInContext(context)).processCurrentStep(getContextImpl(context));
}

vector<double> CVBiasForce::getDepositionLog(Context& context) const {
    return impl(*this, getImplInContext(context)).getDepositionLog(getContextImpl(context));
}

vector<double> CVBiasForce::getProbabilityGrid(Context& context, bool residual) const {
    return impl(*this, getImplInContext(context)).getProbabilityGrid(getContextImpl(context), residual);
}

void CVBiasForce::setProbabilityGrid(Context& context, const vector<double>& values, bool residual) const {
    impl(*this, getImplInContext(context)).setProbabilityGrid(getContextImpl(context), values, residual);
}

vector<double> CVBiasForce::getCVValues(Context& context) const {
    return impl(*this, getImplInContext(context)).getCVValues(getContextImpl(context));
}

void CVBiasForce::updateBiasGridInContext(Context& context, const vector<double>& values) const {
    impl(*this, getImplInContext(context)).updateBiasGrid(getContextImpl(context), values);
}

CVBiasForceImpl::CVBiasForceImpl(const CVBiasForce& owner) : owner(owner), active(false), started(false),
        lastProcessedStep(0), startedStep(-1), count(0), depositionType(PLUMM_DEPOSIT_NONE), depositionPace(0),
        depositionFrom(0), depositionUntil(0), extendedConfigured(false) {
}

void CVBiasForceImpl::initialize(ContextImpl& context) {
    int numParticles = context.getSystem().getNumParticles();
    for (int i = 0; i < owner.getNumCVs(); i++)
        for (int atom : owner.getCVAtoms(i))
            if (atom >= numParticles)
                throw OpenMMException("CVBiasForce: atom index exceeds the number of particles");
    kernel = context.getPlatform().createKernel(CalcCVBiasKernel::Name(), context);
    kernel.getAs<CalcCVBiasKernel>().initialize(context.getSystem(), owner);
}

vector<string> CVBiasForceImpl::getKernelNames() {
    return {CalcCVBiasKernel::Name()};
}

double CVBiasForceImpl::calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) {
    if ((groups & (1<<owner.getForceGroup())) == 0)
        return 0.0;
    PlummStepActions actions = processStep(context);
    const bool applies = owner.hasBiasGrid() || owner.hasBiasExpression() || owner.hasExtendedSystem();
    if (!applies && !actions.sample)
        return 0.0;
    return kernel.getAs<CalcCVBiasKernel>().execute(context, includeForces && applies, includeEnergy && applies,
                                                    actions);
}

PlummStepActions CVBiasForceImpl::processStep(ContextImpl& context) {
    // Host-side bookkeeping only; no device synchronisation per step.
    PlummStepActions actions;
    const bool depositing = (depositionType != PLUMM_DEPOSIT_NONE);
    if (!active || !(owner.getTracking() || depositing || owner.hasExtendedSystem()))
        return actions;
    long long step = context.getStepCount();
    if (step <= lastProcessedStep)
        return actions;
    lastProcessedStep = step;
    if (owner.hasExtendedSystem()) {
        // Every step, from the first (PLUMED DRR samples at every calculate).
        actions.extended = true;
        actions.step = step;
        return actions;
    }
    double time = context.getTime();
    const double from = (owner.getTracking() ? owner.getUpdateFrom() : depositionFrom);
    const double until = (owner.getTracking() ? owner.getUpdateUntil() : depositionUntil);
    if (time < from || time >= until)
        return actions;
    if (!started) {
        // PLUMED skips the first update call.
        started = true;
        startedStep = step;
        return actions;
    }
    if (owner.getTracking()) {
        count++;
        actions.sample = true;
        actions.tau = (double) min<long long>(count, owner.getStride());
    }
    if (depositing && step%depositionPace == 0) {
        spillRecords(context);
        actions.deposit = true;
        actions.record = recordTimes.size();
        actions.count = count;
        recordTimes.push_back(time);
        recordSteps.push_back(step);
    }
    return actions;
}

void CVBiasForceImpl::spillRecords(ContextImpl& context) {
    if (recordTimes.size() < RECORD_CAPACITY)
        return;
    vector<double> records;
    kernel.getAs<CalcCVBiasKernel>().getDepositionRecords(context, recordTimes.size(), records);
    for (int i = 0; i < (int) recordTimes.size(); i++) {
        spilledLog.push_back(recordTimes[i]);
        spilledLog.push_back(recordSteps[i]);
        spilledLog.insert(spilledLog.end(), records.begin()+i*PLUMM_R_SIZE, records.begin()+(i+1)*PLUMM_R_SIZE);
    }
    recordTimes.clear();
    recordSteps.clear();
}

void CVBiasForceImpl::setActive(ContextImpl& context, bool isActive, bool includeCurrentStep) {
    if (isActive && !owner.getTracking() && depositionType == PLUMM_DEPOSIT_NONE && !owner.hasExtendedSystem())
        throw OpenMMException("CVBiasForce: neither tracking nor deposition is enabled");
    if (isActive && owner.hasExtendedSystem() && !extendedConfigured)
        throw OpenMMException("CVBiasForce: call configureExtendedSystem first");
    active = isActive;
    if (active)
        lastProcessedStep = context.getStepCount()-(includeCurrentStep ? 1 : 0);
}

void CVBiasForceImpl::processCurrentStep(ContextImpl& context) {
    PlummStepActions actions = processStep(context);
    if (actions.sample || actions.deposit || actions.extended)
        kernel.getAs<CalcCVBiasKernel>().execute(context, false, false, actions);
}

void CVBiasForceImpl::configureExtendedSystem(ContextImpl& context, const vector<double>& parameters,
                                              unsigned long long seed) {
    if (!owner.hasExtendedSystem())
        throw OpenMMException("CVBiasForce: no extended system (setExtendedSystem)");
    const int numCVs = owner.getNumCVs();
    if (parameters.size() != PLUMM_X_P_SIZE || parameters[PLUMM_X_NUM_CVS] != numCVs)
        throw OpenMMException("CVBiasForce: wrong extended-system parameters");
    for (double p : parameters)
        if (std::isnan(p))
            throw OpenMMException("CVBiasForce: extended-system parameters must not be NaN");
    for (int i = 0; i < numCVs; i++) {
        const double* p = &parameters[i*PLUMM_X_STRIDE];
        if (p[PLUMM_X_MINIMUM] != owner.getExtendedMinima()[i] || p[PLUMM_X_MAXIMUM] != owner.getExtendedMaxima()[i] ||
                p[PLUMM_X_BINS] != owner.getExtendedBins()[i])
            throw OpenMMException("CVBiasForce: extended-system parameters do not match the force's grids");
        if (!(p[PLUMM_X_KAPPA] > 0) || !(p[PLUMM_X_MASS] > 0) || !(p[PLUMM_X_C1] >= 0) || !(p[PLUMM_X_C2] >= 0) ||
                !(p[PLUMM_X_MAX_FACTOR] >= 0) || !(p[PLUMM_X_WALL_KAPPA] >= 0))
            throw OpenMMException("CVBiasForce: invalid extended-system parameters");
    }
    if (!(parameters[PLUMM_X_FULL_SAMPLES] > 0) || !(parameters[PLUMM_X_DT] > 0))
        throw OpenMMException("CVBiasForce: full samples and the time step must be positive");
    kernel.getAs<CalcCVBiasKernel>().configureExtendedSystem(context, parameters, seed);
    extendedConfigured = true;
}

vector<double> CVBiasForceImpl::getExtendedState(ContextImpl& context) {
    if (!owner.hasExtendedSystem())
        throw OpenMMException("CVBiasForce: no extended system");
    vector<double> state;
    kernel.getAs<CalcCVBiasKernel>().getExtendedState(context, state);
    return state;
}

void CVBiasForceImpl::setExtendedState(ContextImpl& context, const vector<double>& state) {
    if (!owner.hasExtendedSystem() || state.size() != PLUMM_XS_SIZE)
        throw OpenMMException("CVBiasForce: wrong extended-system state");
    kernel.getAs<CalcCVBiasKernel>().setExtendedState(context, state);
}

static long long extendedGridSize(const CVBiasForce& force) {
    long long n = 1;
    for (int bins : force.getExtendedBins())
        n *= bins;
    return 2*n*(1+force.getNumCVs());
}

vector<double> CVBiasForceImpl::getExtendedGrids(ContextImpl& context) {
    if (!owner.hasExtendedSystem())
        throw OpenMMException("CVBiasForce: no extended system");
    vector<double> grids;
    kernel.getAs<CalcCVBiasKernel>().getExtendedGrids(context, grids);
    return grids;
}

void CVBiasForceImpl::setExtendedGrids(ContextImpl& context, const vector<double>& grids) {
    if (!owner.hasExtendedSystem() || grids.size() != extendedGridSize(owner))
        throw OpenMMException("CVBiasForce: wrong extended-system grid size");
    kernel.getAs<CalcCVBiasKernel>().setExtendedGrids(context, grids);
}

void CVBiasForceImpl::configureDeposition(ContextImpl& context, const vector<double>& parameters,
                                          const vector<double>& excluded, double updateFrom, double updateUntil) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: deposition needs a bias grid");
    const int numCVs = owner.getNumCVs();
    if (parameters.size() != PLUMM_P_SIZE)
        throw OpenMMException("CVBiasForce: wrong number of deposition parameters");
    for (double p : parameters)
        if (std::isnan(p))
            throw OpenMMException("CVBiasForce: deposition parameters must not be NaN");
    const int type = (int) parameters[PLUMM_P_TYPE];
    if (type < PLUMM_DEPOSIT_OPES || type > PLUMM_DEPOSIT_METAD || parameters[PLUMM_P_TYPE] != type)
        throw OpenMMException("CVBiasForce: unknown deposition type");
    const double pace = parameters[PLUMM_P_PACE];
    if (!(pace >= 1) || pace != (int) pace)
        throw OpenMMException("CVBiasForce: the deposition pace must be a positive integer");
    if (!(parameters[PLUMM_P_KT] > 0) || !std::isfinite(parameters[PLUMM_P_KT]))
        throw OpenMMException("CVBiasForce: kT must be positive");
    const int numExcluded = (int) parameters[PLUMM_P_NUM_EXCLUDED];
    if (numExcluded < 0 || excluded.size() != 2*numExcluded*numCVs)
        throw OpenMMException("CVBiasForce: excluded regions need [lo, hi] per CV for each region");
    if (type == PLUMM_DEPOSIT_METAD) {
        for (int i = 0; i < numCVs; i++)
            if (!(parameters[PLUMM_P_SIGMA+i] > 0) || !std::isfinite(parameters[PLUMM_P_SIGMA+i]))
                throw OpenMMException("CVBiasForce: hill widths must be positive and finite");
    }
    else {
        if (!(parameters[PLUMM_P_CUTOFF2] > 0) || !(parameters[PLUMM_P_EPSILON] > 0))
            throw OpenMMException("CVBiasForce: invalid OPES parameters");
        if (parameters[PLUMM_P_SIGMA_MODE] == 1 && (!owner.getTracking() || owner.getStride() != parameters[PLUMM_P_STRIDE]))
            throw OpenMMException("CVBiasForce: adaptive sigma needs tracking with the same stride");
    }
    if (owner.getTracking() && (updateFrom != owner.getUpdateFrom() || updateUntil != owner.getUpdateUntil()))
        throw OpenMMException("CVBiasForce: the deposition window must equal the tracking window");
    if (!(updateFrom >= 0) || !(updateUntil >= updateFrom))
        throw OpenMMException("CVBiasForce: invalid deposition window");
    kernel.getAs<CalcCVBiasKernel>().configureDeposition(context, parameters, excluded);
    depositionType = type;
    depositionPace = (int) pace;
    depositionFrom = updateFrom;
    depositionUntil = updateUntil;
    recordTimes.clear();
    recordSteps.clear();
    spilledLog.clear();
}

void CVBiasForceImpl::setDepositionState(ContextImpl& context, const vector<double>& state, bool newStarted) {
    if (depositionType == PLUMM_DEPOSIT_NONE)
        throw OpenMMException("CVBiasForce: deposition is not configured");
    if (state.size() != PLUMM_S_SIZE)
        throw OpenMMException("CVBiasForce: wrong deposition state size");
    kernel.getAs<CalcCVBiasKernel>().setDepositionState(context, state);
    started = newStarted;
    startedStep = -1;
}

vector<double> CVBiasForceImpl::getDepositionState(ContextImpl& context) {
    if (depositionType == PLUMM_DEPOSIT_NONE)
        throw OpenMMException("CVBiasForce: deposition is not configured");
    vector<double> state;
    kernel.getAs<CalcCVBiasKernel>().getDepositionState(context, state);
    state.push_back(started ? 1.0 : 0.0);
    return state;
}

double CVBiasForceImpl::getBiasEnergy(ContextImpl& context) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    return kernel.getAs<CalcCVBiasKernel>().getBiasEnergy(context);
}

vector<double> CVBiasForceImpl::getDepositionLog(ContextImpl& context) {
    vector<double> log;
    log.swap(spilledLog);
    if (!recordTimes.empty()) {
        vector<double> records;
        kernel.getAs<CalcCVBiasKernel>().getDepositionRecords(context, recordTimes.size(), records);
        for (int i = 0; i < (int) recordTimes.size(); i++) {
            log.push_back(recordTimes[i]);
            log.push_back(recordSteps[i]);
            log.insert(log.end(), records.begin()+i*PLUMM_R_SIZE, records.begin()+(i+1)*PLUMM_R_SIZE);
        }
    }
    recordTimes.clear();
    recordSteps.clear();
    return log;
}

vector<double> CVBiasForceImpl::getTrackerState(ContextImpl& context) {
    if (!owner.getTracking())
        throw OpenMMException("CVBiasForce: tracking is not enabled");
    processCurrentStep(context);
    vector<double> mean, m2, values;
    kernel.getAs<CalcCVBiasKernel>().getStatistics(context, mean, m2, values);
    vector<double> result = {(double) count, started ? 1.0 : 0.0, (double) startedStep};
    result.insert(result.end(), mean.begin(), mean.end());
    result.insert(result.end(), m2.begin(), m2.end());
    result.insert(result.end(), values.begin(), values.end());
    return result;
}

void CVBiasForceImpl::setTrackerState(ContextImpl& context, long long newCount, bool newStarted,
                                      const vector<double>& mean, const vector<double>& m2) {
    if (!owner.getTracking())
        throw OpenMMException("CVBiasForce: tracking is not enabled");
    if (newCount < 0)
        throw OpenMMException("CVBiasForce: sample count must be nonnegative");
    if (mean.size() != owner.getNumCVs() || m2.size() != owner.getNumCVs())
        throw OpenMMException("CVBiasForce: expected one mean and M2 value per CV");
    kernel.getAs<CalcCVBiasKernel>().setStatistics(context, mean, m2);
    count = newCount;
    started = newStarted;
    startedStep = -1;
}

double CVBiasForceImpl::updateBiasFromKernels(ContextImpl& context, const vector<double>& centers,
        const vector<double>& sigmas, const vector<double>& amplitudes, bool reset, bool clampNegative,
        double normalization, double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    int numCVs = owner.getNumCVs();
    if (centers.size() != amplitudes.size()*numCVs || sigmas.size() != centers.size())
        throw OpenMMException("CVBiasForce: expected one center and width per CV for each kernel");
    for (double s : sigmas)
        if (!(s > 0) || !std::isfinite(s))
            throw OpenMMException("CVBiasForce: kernel widths must be positive and finite");
    if (!(normalization > 0) || !(epsilon > 0) || !std::isfinite(prefactorKT) || !(cutoff2 > 0))
        throw OpenMMException("CVBiasForce: invalid kernel density parameters");
    return kernel.getAs<CalcCVBiasKernel>().updateBiasFromKernels(context, centers, sigmas, amplitudes,
        amplitudes.size(), reset, clampNegative, normalization, prefactorKT, epsilon, cutoff2, valueAtCutoff);
}

vector<double> CVBiasForceImpl::depositKernel(ContextImpl& context, const vector<double>& rows,
                                              const PlummKernelParameters& parameters, bool full) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    const int numCVs = owner.getNumCVs(), rowSize = 2*numCVs+1;
    if (!full) {
        if (rows.empty() || rows.size()%rowSize != 0)
            throw OpenMMException("CVBiasForce: expected whole kernel rows");
        for (int i = 0; i < (int) rows.size(); i++) {
            if (!std::isfinite(rows[i]))
                throw OpenMMException("CVBiasForce: kernel rows must be finite");
            if (i%rowSize >= numCVs && i%rowSize < 2*numCVs && !(rows[i] > 0))
                throw OpenMMException("CVBiasForce: kernel widths must be positive and finite");
        }
        if (!(parameters.threshold2 >= 0) || !std::isfinite(parameters.threshold2))
            throw OpenMMException("CVBiasForce: invalid compression threshold");
    }
    if (!(parameters.cutoff2 > 0) || !std::isfinite(parameters.cutoff2))
        throw OpenMMException("CVBiasForce: invalid kernel cutoff");
    vector<double> result;
    kernel.getAs<CalcCVBiasKernel>().depositKernel(context, rows, parameters, full, result);
    return result;
}

double CVBiasForceImpl::updateBiasFromKernelSet(ContextImpl& context, bool deltas, bool reset, bool clampNegative,
        double normalization, double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    if (!(normalization > 0) || !(epsilon > 0) || !std::isfinite(prefactorKT) || !(cutoff2 > 0))
        throw OpenMMException("CVBiasForce: invalid kernel density parameters");
    return kernel.getAs<CalcCVBiasKernel>().updateBiasFromKernelSet(context, deltas, reset, clampNegative,
        normalization, prefactorKT, epsilon, cutoff2, valueAtCutoff);
}

vector<double> CVBiasForceImpl::getKernelSet(ContextImpl& context, bool deltas) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    vector<double> rows;
    kernel.getAs<CalcCVBiasKernel>().getKernelSet(context, deltas, rows);
    return rows;
}

void CVBiasForceImpl::setKernelSet(ContextImpl& context, const vector<double>& rows) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    const int numCVs = owner.getNumCVs();
    if (rows.size()%(2*numCVs+1) != 0)
        throw OpenMMException("CVBiasForce: kernel rows must have 2*numCVs+1 values");
    for (int k = 0; k < (int) rows.size(); k++) {
        int field = k%(2*numCVs+1);
        if (!std::isfinite(rows[k]) || (field >= numCVs && field < 2*numCVs && !(rows[k] > 0)))
            throw OpenMMException("CVBiasForce: kernel rows must be finite with positive widths");
    }
    kernel.getAs<CalcCVBiasKernel>().setKernelSet(context, rows);
}

void CVBiasForceImpl::addHill(ContextImpl& context, const vector<double>& center, const vector<double>& sigma,
                              double height, double cutoff, double valueAtCutoff, double stretch) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    if (center.size() != owner.getNumCVs() || sigma.size() != owner.getNumCVs())
        throw OpenMMException("CVBiasForce: expected one center and width per CV");
    for (int i = 0; i < owner.getNumCVs(); i++)
        if (!std::isfinite(center[i]) || !(sigma[i] > 0) || !std::isfinite(sigma[i]))
            throw OpenMMException("CVBiasForce: hill centers must be finite and widths positive and finite");
    if (!std::isfinite(height) || !(cutoff > 0) || !std::isfinite(cutoff) || !std::isfinite(valueAtCutoff) ||
            !std::isfinite(stretch))
        throw OpenMMException("CVBiasForce: invalid hill parameters");
    kernel.getAs<CalcCVBiasKernel>().addHill(context, center, sigma, height, cutoff, valueAtCutoff, stretch);
}

vector<double> CVBiasForceImpl::getBiasGrid(ContextImpl& context) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    vector<double> values;
    kernel.getAs<CalcCVBiasKernel>().getBiasGrid(context, values);
    return values;
}

vector<double> CVBiasForceImpl::getProbabilityGrid(ContextImpl& context, bool residual) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    vector<double> values;
    kernel.getAs<CalcCVBiasKernel>().getProbabilityGrid(context, residual, values);
    return values;
}

void CVBiasForceImpl::setProbabilityGrid(ContextImpl& context, const vector<double>& values, bool residual) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    if (values.size() != owner.getBiasGridValues().size())
        throw OpenMMException("CVBiasForce: probability grid values do not match the grid size");
    kernel.getAs<CalcCVBiasKernel>().setProbabilityGrid(context, values, residual);
}

vector<double> CVBiasForceImpl::getCVValues(ContextImpl& context) {
    vector<double> values;
    kernel.getAs<CalcCVBiasKernel>().getCVValues(context, values);
    return values;
}

void CVBiasForceImpl::updateBiasGrid(ContextImpl& context, const vector<double>& values) {
    if (!owner.hasBiasGrid())
        throw OpenMMException("CVBiasForce: no bias grid was set before creating the Context");
    if (values.size() != owner.getBiasGridValues().size())
        throw OpenMMException("CVBiasForce: bias grid values do not match its sizes");
    for (double v : values)
        if (!std::isfinite(v))
            throw OpenMMException("CVBiasForce: bias grid values must be finite");
    if (owner.getBiasGridPeriodic())
        checkPeriodicGrid(owner.getBiasGridSizes(), values);
    kernel.getAs<CalcCVBiasKernel>().updateBiasGrid(context, values);
}
