#include "CommonPlummCVBiasKernels.h"
#include "PlummSplineTables.h"
#include "openmm/OpenMMException.h"
#include "openmm/common/ComputeForceInfo.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/common/ExpressionUtilities.h"
#include "lepton/ParsedExpression.h"
#include "lepton/Parser.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

struct CommonCalcCVBiasKernel::FrameCache {
    ComputeArray state;             // FRAME_STATE doubles per template: q, lambda, m, M, centre
    vector<vector<double>> keys;    // the template: atoms, reference, weights, periodicity
    vector<int> computed;           // the force evaluation each slot's alignment is from (-1: none)

    /** The cache of a Context, shared by the kernels of its forces for as long as any of them lives. */
    static shared_ptr<FrameCache> of(ComputeContext& cc) {
        static mutex guard;
        static map<ComputeContext*, weak_ptr<FrameCache>> caches;
        lock_guard<mutex> lock(guard);
        shared_ptr<FrameCache> cache = caches[&cc].lock();
        if (!cache) {
            cache = make_shared<FrameCache>();
            caches[&cc] = cache;
        }
        return cache;
    }

    int slot(ComputeContext& cc, const vector<double>& key) {
        for (int i = 0; i < (int) keys.size(); i++)
            if (keys[i] == key)
                return i;
        keys.push_back(key);
        computed.push_back(-1);
        // Kernels hold the array itself, not its pointer: a resize reaches the forces initialized before.
        if (!state.isInitialized())
            state.initialize<double>(cc, FRAME_STATE*keys.size(), "plummFrameCache");
        else
            state.resize(FRAME_STATE*keys.size());
        return keys.size()-1;
    }
};

/**
 * The queue a Context's CV forces enqueue their kernels on in a force evaluation without energy, so that they run
 * beside the rest of it (the nonbonded work above all): CV and bias kernels are small and latency-bound, each on a
 * few multiprocessors, and in order with the rest they leave the device mostly idle. A pre-computation forks the
 * queue from the Context's after the buffers are cleared (it runs before any force, so the fork does not wait for
 * forces enqueued before the CV forces), and a post-computation joins it back before the forces are used. Forces
 * reach the force buffer by atomic adds, so they commute with the others; the energy buffer's element 0, which the
 * bias kernels add to, is not written atomically by OpenMM's kernels, so evaluations with energy stay in order.
 * The forces share one queue, in order: the frame cache still sees the alignments of the forces before.
 * PLUMM_OVERLAP=0 disables it.
 */
struct PlummPlugin::PlummSideQueue {
    ComputeQueue queue, main;
    ComputeEvent forked, joined;
    bool open = false, used = false;

    static shared_ptr<PlummSideQueue> of(ComputeContext& cc, const PlummQueueFactory& create);
};

namespace {

class SideFork : public ComputeContext::ForcePreComputation {
public:
    SideFork(ComputeContext& cc, shared_ptr<PlummSideQueue> side) : cc(cc), side(side) {
    }
    void computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        side->main = cc.getCurrentQueue();
        side->forked->enqueue();
        side->forked->queueWait(side->queue);
        side->open = true;
        side->used = false;
    }
private:
    ComputeContext& cc;
    shared_ptr<PlummSideQueue> side;
};

class SideJoin : public ComputeContext::ForcePostComputation {
public:
    SideJoin(ComputeContext& cc, shared_ptr<PlummSideQueue> side) : cc(cc), side(side) {
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        if (side->open && side->used) {
            cc.setCurrentQueue(side->queue);
            side->joined->enqueue();
            cc.setCurrentQueue(side->main);
            side->joined->queueWait(side->main);
        }
        side->open = false;
        side->main.reset();
        return 0.0;
    }
private:
    ComputeContext& cc;
    shared_ptr<PlummSideQueue> side;
};

/** The CV forces' kernels on the side queue for the rest of a scope, when the force evaluation has it open. */
class OnSideQueue {
public:
    OnSideQueue(ComputeContext& cc, PlummSideQueue* side) : cc(cc), side(side && side->open ? side : nullptr) {
        if (this->side) {
            previous = cc.getCurrentQueue();
            cc.setCurrentQueue(this->side->queue);
            this->side->used = true;
        }
    }
    ~OnSideQueue() {
        if (side)
            cc.setCurrentQueue(previous);
    }
private:
    ComputeContext& cc;
    PlummSideQueue* side;
    ComputeQueue previous;
};

} // namespace

shared_ptr<PlummSideQueue> PlummSideQueue::of(ComputeContext& cc, const PlummQueueFactory& create) {
    static mutex guard;
    static map<ComputeContext*, weak_ptr<PlummSideQueue>> queues;
    lock_guard<mutex> lock(guard);
    shared_ptr<PlummSideQueue> side = queues[&cc].lock();
    if (!side) {
        // The pre- and post-computations own it with the ComputeContext, which deletes them before its device
        // context: the queue and events outlive every force evaluation and are released while still valid.
        side = make_shared<PlummSideQueue>();
        side->queue = create ? create(cc) : cc.createQueue();
        side->forked = cc.createEvent();
        side->joined = cc.createEvent();
        cc.addPreComputation(new SideFork(cc, side));
        cc.addPostComputation(new SideJoin(cc, side));
        queues[&cc] = side;
    }
    return side;
}

// The rotation of PLUMED's RMSD, shared with the host (PlummCVBiasKernels.h), stringified; computeGroupCVs uses it.
#define PLUMM_SOURCE(...) #__VA_ARGS__
static const char* plumedRMSDLogicSource =
#include "PlummPlumedRMSDLogic.inc"
;
#undef PLUMM_SOURCE

#define PLUMM_SOURCE(...) #__VA_ARGS__
static const char* switchingLogicSource =
#include "PlummSwitchingLogic.inc"
;
#undef PLUMM_SOURCE

/**
 * Switching sums (PLUMED's COORDINATION and CONTACTMAP). Pair points are pair-sum slots (codes >= 0) or
 * centres (code -c-1), whose positions switchingCenters computes first. Unit forces accumulate as 64-bit
 * fixed point, as for pair sums; centre forces go to their members afterwards.
 */
static const char* switchingSource = R"(
/**
 * PLUMED's CENTER: one work group per centre. Making the members whole in order puts each at the first plus
 * the sum of the minimum images of the steps before it: the steps in parallel, then a scan, PLUMM_RMSD_BLOCK
 * members at a time. The centre is the first member plus the weighted offsets (the weights sum to one).
 */
KERNEL void switchingCenters(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT particles, GLOBAL const int* RESTRICT centerInfo, GLOBAL const int* RESTRICT members,
        GLOBAL const double* RESTRICT memberWeights, GLOBAL double* RESTRICT centers, int numCenters,
        double ax, double bx, double by, double cx, double cy, double cz, double rx, double ry, double rz) {
    LOCAL double scan[3*PLUMM_RMSD_BLOCK];
    LOCAL volatile double temp[PLUMM_RMSD_BLOCK];
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz}, recip[3] = {rx, ry, rz};
    for (int c = GROUP_ID; c < numCenters; c += NUM_GROUPS) {
        const int begin = centerInfo[3*c], end = centerInfo[3*c+1], usePbc = centerInfo[3*c+2];
        double sum[3] = {0, 0, 0}, carry[3] = {0, 0, 0};
        for (int chunk = begin+1; chunk < end; chunk += LOCAL_SIZE) {
            const int j = chunk+LOCAL_ID;
            double d[3] = {0, 0, 0};
            if (j < end) {
                double p[3], q[3];
                PLUMM_LOAD(particles[members[j]], p);
                PLUMM_LOAD(particles[members[j-1]], q);
                for (int k = 0; k < 3; k++)
                    d[k] = p[k]-q[k];
                if (usePbc)
                    plummMinimumImage(d, box, recip);
            }
            // Inclusive Hillis-Steele scan of the steps.
            for (int k = 0; k < 3; k++)
                scan[3*LOCAL_ID+k] = d[k];
            SYNC_THREADS;
            for (int offset = 1; offset < LOCAL_SIZE; offset *= 2) {
                double add[3] = {0, 0, 0};
                if (LOCAL_ID >= offset)
                    for (int k = 0; k < 3; k++)
                        add[k] = scan[3*(LOCAL_ID-offset)+k];
                SYNC_THREADS;
                for (int k = 0; k < 3; k++)
                    scan[3*LOCAL_ID+k] += add[k];
                SYNC_THREADS;
            }
            if (j < end)
                for (int k = 0; k < 3; k++)
                    sum[k] += memberWeights[j]*(carry[k]+scan[3*LOCAL_ID+k]);
            for (int k = 0; k < 3; k++)
                carry[k] += scan[3*(LOCAL_SIZE-1)+k];
            SYNC_THREADS;
        }
        double first[3];
        PLUMM_LOAD(particles[members[begin]], first);
        for (int k = 0; k < 3; k++) {
            const double total = plummReduce(sum[k], temp);
            if (LOCAL_ID == 0)
                centers[3*c+k] = first[k]+total;
        }
    }
}

/** One switching-sum CV: block partial sums of its terms (count last), as computePairSum. */
KERNEL void computeSwitchingSum(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT particles, GLOBAL const int* RESTRICT pairs, GLOBAL const int* RESTRICT pairSwitch,
        GLOBAL const double* RESTRICT pairTerms, GLOBAL const double* RESTRICT switches,
        GLOBAL const double* RESTRICT centers, GLOBAL double* RESTRICT partials, GLOBAL mm_ulong* RESTRICT pairForces,
        GLOBAL mm_ulong* RESTRICT centerForces, int pairStart, int numPairs, int partialStart, int stride, int flags,
        int withForces, double ax, double bx, double by, double cx, double cy, double cz, double rx, double ry,
        double rz) {
    LOCAL volatile double temp[PLUMM_RMSD_BLOCK];
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz}, recip[3] = {rx, ry, rz};
    const int usePbc = flags&1, squaredDistance = flags&2, cmdist = flags&4, commonA = flags&8;
    double sum = 0, forceA[3] = {0, 0, 0};
    for (int item = GLOBAL_ID; item < numPairs; item += GLOBAL_SIZE) {
        const int k = pairStart+item, a = pairs[2*k], b = pairs[2*k+1];
        double pa[3], pb[3], d[3], sw[PLUMM_SWITCH_SIZE];
        if (a >= 0)
            PLUMM_LOAD(particles[a], pa);
        else
            for (int j = 0; j < 3; j++)
                pa[j] = centers[3*(-a-1)+j];
        if (b >= 0)
            PLUMM_LOAD(particles[b], pb);
        else
            for (int j = 0; j < 3; j++)
                pb[j] = centers[3*(-b-1)+j];
        for (int j = 0; j < 3; j++)
            d[j] = pb[j]-pa[j];
        if (usePbc)
            plummMinimumImage(d, box, recip);
        const double r2 = d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
        for (int j = 0; j < PLUMM_SWITCH_SIZE; j++)
            sw[j] = switches[PLUMM_SWITCH_SIZE*pairSwitch[k]+j];
        double dfunc;
        const double s = (squaredDistance ? plummSwitchSqr(sw, r2, &dfunc) : plummSwitch(sw, sqrt(r2), &dfunc));
        const double w = pairTerms[2*k], coord = w*(s-pairTerms[2*k+1]);
        double factor = w*dfunc;
        if (cmdist) {
            sum += coord*coord;
            factor *= 2*coord;
        }
        else
            sum += coord;
        // ds/d(pb) = factor*d = -ds/d(pa); the unit forces are minus these.
        if (withForces && factor != 0)
            for (int j = 0; j < 3; j++) {
                const mm_long g = (mm_long) (factor*d[j]*0x100000000);
                if (commonA)
                    forceA[j] += factor*d[j];
                else
                    ATOMIC_ADD(a >= 0 ? &pairForces[3*a+j] : &centerForces[3*(-a-1)+j], (mm_ulong) g);
                ATOMIC_ADD(b >= 0 ? &pairForces[3*b+j] : &centerForces[3*(-b-1)+j], (mm_ulong) (-g));
            }
    }
    if (commonA && withForces) {
        // Every pair starts at the same point (e.g. COORDINATION of a centre with a group): one atomic add per
        // block instead of one per pair.
        const int a = pairs[2*pairStart];
        for (int j = 0; j < 3; j++) {
            const double total = plummReduce(forceA[j], temp);
            if (LOCAL_ID == 0)
                ATOMIC_ADD(a >= 0 ? &pairForces[3*a+j] : &centerForces[3*(-a-1)+j],
                           (mm_ulong) ((mm_long) (total*0x100000000)));
        }
    }
    sum = plummReduce(sum, temp);
    if (LOCAL_ID == 0)
        partials[partialStart+GROUP_ID] = sum;
    if (GLOBAL_ID == 0)
        partials[partialStart+stride-1] = NUM_GROUPS;
}

/** Centre unit forces to the centres' members, by weight; one thread per member. */
KERNEL void distributeSwitchingCenters(GLOBAL const int* RESTRICT members, GLOBAL const double* RESTRICT memberWeights,
        GLOBAL const int* RESTRICT memberCenter, GLOBAL const mm_long* RESTRICT centerForces,
        GLOBAL mm_ulong* RESTRICT pairForces, int numMembers) {
    for (int j = GLOBAL_ID; j < numMembers; j += GLOBAL_SIZE) {
        const int c = memberCenter[j];
        for (int k = 0; k < 3; k++) {
            const double f = centerForces[3*c+k]/(double) 0x100000000;
            ATOMIC_ADD(&pairForces[3*members[j]+k], (mm_ulong) ((mm_long) (f*memberWeights[j]*0x100000000)));
        }
    }
}
)";

static const char* frameSource = R"(/**
 * Frame CVs (PLUMED's FIT_TO_TEMPLATE TYPE=OPTIMAL). frameAlign: one work group per CV makes the template whole
 * (the minimum images of the steps between atoms, scanned), finds its centre, correlation matrix and PLUMED's
 * rotation M (the reference onto the template), and the origin's lab position M u + c. For a function of the
 * components of point - origin (mode 0) it also evaluates the CV and all its forces. For a coordination of the
 * origin (mode 1), framePairs sums the pairs and the force on the origin; frameBack then passes that force through
 * the alignment to the template atoms. frameInfo: template start, size, point start, size, mode, expression,
 * flags (1 template whole, 2 pbc, 4 point whole), CV, -, -, -, -. frameState: q, lambda, m, M, c, origin.
 */
DEVICE void plummFrameTemplateForces(GLOBAL const double* RESTRICT extra, GLOBAL double* RESTRICT groupForces,
        int start, int n, const double* out, const double* gc) {
    for (int i = LOCAL_ID; i < n; i += LOCAL_SIZE) {
        const int j = start+i;
        const double w = extra[4*j+3];
        for (int a = 0; a < 3; a++)
            groupForces[3*j+a] = -w*(out[3*a]*extra[4*j]+out[3*a+1]*extra[4*j+1]+out[3*a+2]*extra[4*j+2]+gc[a]);
    }
}

KERNEL void frameAlign(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT particles, GLOBAL const int* RESTRICT info, GLOBAL const double* RESTRICT extra,
        GLOBAL double* RESTRICT scratch, GLOBAL const double* RESTRICT constants, GLOBAL double* RESTRICT state,
        GLOBAL double* RESTRICT rawValues, GLOBAL double* RESTRICT groupForces, int numFrames, int withForces,
        double ax, double bx, double by, double cx, double cy, double cz, double rx, double ry, double rz,
        GLOBAL double* RESTRICT cacheState, GLOBAL const int* RESTRICT cacheSlots, int cachedMask, int writeMask) {
    LOCAL double scan[3*PLUMM_RMSD_BLOCK];
    LOCAL volatile double many[9*PLUMM_RMSD_BLOCK];
    LOCAL double shared[24];
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz}, recip[3] = {rx, ry, rz};
    for (int k = GROUP_ID; k < numFrames; k += NUM_GROUPS) {
        GLOBAL const int* in = info+FRAME_INFO*k;
        const int start = in[0], n = in[1], pointStart = in[2], numPoint = in[3], mode = in[4], expression = in[5];
        const int flags = in[6], cv = in[7];
        // The alignment of this template at these positions may be in the cache, from a force evaluated earlier
        // in the same force evaluation (bit k of cachedMask); the first to compute it writes it (writeMask).
        const int cached = (k < 32 && ((cachedMask>>k)&1)), writes = (k < 32 && ((writeMask>>k)&1));
        double center[3] = {0, 0, 0}, r[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (!cached) {
            double first[3], total[3] = {0, 0, 0}, whole[3];
            PLUMM_LOAD(particles[start], first);
            // The template made whole in order (the minimum images of the steps between atoms summed), into
            // scratch, and its weighted centre. Each thread sums the steps of its own run of atoms, one block scan
            // places the runs, then each thread walks its run again: one scan for the template, not one per
            // LOCAL_SIZE atoms.
            const int run = (n+LOCAL_SIZE-1)/LOCAL_SIZE;
            const int lo = min(n, LOCAL_ID*run), hi = min(n, lo+run);
            for (int i = max(lo, 1); i < hi; i++) {
                double p[3], q[3], d[3];
                PLUMM_LOAD(particles[start+i], p);
                PLUMM_LOAD(particles[start+i-1], q);
                for (int c = 0; c < 3; c++)
                    d[c] = p[c]-q[c];
                if (flags&1)
                    plummMinimumImage(d, box, recip);
                for (int c = 0; c < 3; c++) {
                    scratch[3*(start+i)+c] = d[c];
                    total[c] += d[c];
                }
            }
            for (int c = 0; c < 3; c++)
                scan[3*LOCAL_ID+c] = total[c];
            SYNC_THREADS;
            for (int offset = 1; offset < LOCAL_SIZE; offset *= 2) {
                double add[3] = {0, 0, 0};
                if (LOCAL_ID >= offset)
                    for (int c = 0; c < 3; c++)
                        add[c] = scan[3*(LOCAL_ID-offset)+c];
                SYNC_THREADS;
                for (int c = 0; c < 3; c++)
                    scan[3*LOCAL_ID+c] += add[c];
                SYNC_THREADS;
            }
            for (int c = 0; c < 3; c++)
                whole[c] = first[c]+scan[3*LOCAL_ID+c]-total[c];  // the runs before this one
            for (int i = lo; i < hi; i++)
                for (int c = 0; c < 3; c++) {
                    if (i > 0)
                        whole[c] += scratch[3*(start+i)+c];
                    scratch[3*(start+i)+c] = whole[c];
                    center[c] += extra[4*(start+i)+3]*whole[c];
                }
            plummReduceMany(center, 3, many);
            for (int i = LOCAL_ID; i < n; i += LOCAL_SIZE) {
                const int j = start+i;
                const double w = extra[4*j+3];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        r[3*a+b] += w*(scratch[3*j+a]-center[a])*extra[4*j+b];
            }
            plummReduceMany(r, 9, many);
        }
        GLOBAL double* st = state+FRAME_STATE*k;
        if (LOCAL_ID == 0) {
            double M[9], q[4], m[4][4], lambda;
            GLOBAL const double* u = constants+3*k;
            if (cached) {
                GLOBAL const double* cs = cacheState+FRAME_STATE*cacheSlots[k];
                for (int c = 0; c < 33; c++)
                    st[c] = cs[c];
                for (int c = 0; c < 4; c++)
                    q[c] = st[c];
                lambda = st[4];
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        m[a][b] = st[5+4*a+b];
                for (int c = 0; c < 9; c++)
                    M[c] = st[21+c];
                for (int c = 0; c < 3; c++)
                    center[c] = st[30+c];
            }
            else {
                lambda = plummPlumedRotation(r, M, q, m);
                for (int c = 0; c < 4; c++)
                    st[c] = q[c];
                st[4] = lambda;
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        st[5+4*a+b] = m[a][b];
                for (int c = 0; c < 9; c++)
                    st[21+c] = M[c];
                for (int c = 0; c < 3; c++)
                    st[30+c] = center[c];
                if (writes) {
                    GLOBAL double* cs = cacheState+FRAME_STATE*cacheSlots[k];
                    for (int c = 0; c < 33; c++)
                        cs[c] = st[c];
                }
            }
            // The origin is the CV's own (its offset u from the template's centre): not part of the cache.
            for (int c = 0; c < 3; c++)
                st[33+c] = center[c]+M[3*c]*u[0]+M[3*c+1]*u[1]+M[3*c+2]*u[2];
            if (mode == 0) {
                // The point (made whole in order), its distance from the origin in the fitted frame, the CV.
                double previous[3], offset[3] = {0, 0, 0}, point[3];
                PLUMM_LOAD(particles[pointStart], previous);
                for (int c = 0; c < 3; c++)
                    point[c] = extra[4*pointStart+3]*previous[c];
                for (int j = 1; j < numPoint; j++) {
                    double p[3], q[3], d[3];
                    PLUMM_LOAD(particles[pointStart+j], p);
                    if (flags&4) {
                        PLUMM_LOAD(particles[pointStart+j-1], q);
                        for (int c = 0; c < 3; c++)
                            d[c] = p[c]-q[c];
                        plummMinimumImage(d, box, recip);
                        for (int c = 0; c < 3; c++) {
                            offset[c] += d[c];
                            p[c] = previous[c]+offset[c];
                        }
                    }
                    for (int c = 0; c < 3; c++)
                        point[c] += extra[4*(pointStart+j)+3]*p[c];
                }
                double d[3], comp[3], gf[3], h[3];
                for (int c = 0; c < 3; c++)
                    d[c] = point[c]-st[33+c];
                if (flags&2)
                    plummMinimumImage(d, box, recip);
                for (int c = 0; c < 3; c++)
                    comp[c] = M[c]*d[0]+M[3+c]*d[1]+M[6+c]*d[2];
                rawValues[cv] = plummFrameExpression(expression, comp[0], comp[1], comp[2], gf);
                for (int c = 0; c < 3; c++)
                    h[c] = M[3*c]*gf[0]+M[3*c+1]*gf[1]+M[3*c+2]*gf[2];
                double gM[9];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        gM[3*a+b] = d[a]*gf[b]-h[a]*u[b];
                plummPlumedRotationGradient(gM, q, lambda, m, shared);
                for (int c = 0; c < 3; c++)
                    shared[9+c] = -h[c];
                if (withForces)
                    for (int j = 0; j < numPoint; j++)
                        for (int c = 0; c < 3; c++)
                            groupForces[3*(pointStart+j)+c] = -extra[4*(pointStart+j)+3]*h[c];
            }
        }
        SYNC_THREADS;
        if (mode == 0 && withForces) {
            double out[9], gc[3];
            for (int c = 0; c < 9; c++)
                out[c] = shared[c];
            for (int c = 0; c < 3; c++)
                gc[c] = shared[9+c];
            plummFrameTemplateForces(extra, groupForces, start, n, out, gc);
        }
        SYNC_THREADS;
    }
}

/** A frame coordination: block partial sums (count last), partner unit forces, the force on the origin. */
KERNEL void framePairs(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT particles, GLOBAL const double* RESTRICT state, GLOBAL const double* RESTRICT switches,
        GLOBAL double* RESTRICT partials, GLOBAL mm_ulong* RESTRICT pairForces, GLOBAL mm_ulong* RESTRICT frameG,
        int frame, int coordination, int pairStart, int numPairs, int partialStart, int stride, int usePbc,
        int withForces, double ax, double bx, double by, double cx, double cy, double cz, double rx, double ry,
        double rz) {
    LOCAL volatile double temp[PLUMM_RMSD_BLOCK];
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz}, recip[3] = {rx, ry, rz};
    double sw[PLUMM_SWITCH_SIZE], origin[3], sum = 0, H[3] = {0, 0, 0};
    for (int j = 0; j < PLUMM_SWITCH_SIZE; j++)
        sw[j] = switches[PLUMM_SWITCH_SIZE*coordination+j];
    for (int c = 0; c < 3; c++)
        origin[c] = state[FRAME_STATE*frame+33+c];
    for (int item = GLOBAL_ID; item < numPairs; item += GLOBAL_SIZE) {
        const int slot = pairStart+item;
        double p[3], d[3];
        PLUMM_LOAD(particles[slot], p);
        for (int c = 0; c < 3; c++)
            d[c] = p[c]-origin[c];
        if (usePbc)
            plummMinimumImage(d, box, recip);
        double dfunc;
        sum += plummSwitchSqr(sw, d[0]*d[0]+d[1]*d[1]+d[2]*d[2], &dfunc);
        if (withForces && dfunc != 0)
            for (int c = 0; c < 3; c++) {
                ATOMIC_ADD(&pairForces[3*slot+c], (mm_ulong) ((mm_long) (-dfunc*d[c]*0x100000000)));
                H[c] -= dfunc*d[c];
            }
    }
    if (withForces)
        for (int c = 0; c < 3; c++) {
            const double total = plummReduce(H[c], temp);
            if (LOCAL_ID == 0)
                ATOMIC_ADD(&frameG[3*coordination+c], (mm_ulong) ((mm_long) (total*0x100000000)));
        }
    sum = plummReduce(sum, temp);
    if (LOCAL_ID == 0)
        partials[partialStart+GROUP_ID] = sum;
    if (GLOBAL_ID == 0)
        partials[partialStart+stride-1] = NUM_GROUPS;
}

/** The force on a coordination's origin, through the alignment to the template atoms; one work group per CV. */
KERNEL void frameBack(GLOBAL const int* RESTRICT info, GLOBAL const double* RESTRICT extra,
        GLOBAL const double* RESTRICT constants, GLOBAL const double* RESTRICT state, GLOBAL const mm_long* RESTRICT frameG,
        GLOBAL const int* RESTRICT coordinations, GLOBAL double* RESTRICT groupForces, int numCoordinations) {
    LOCAL double shared[12];
    for (int index = GROUP_ID; index < numCoordinations; index += NUM_GROUPS) {
        const int k = coordinations[index];
        GLOBAL const double* st = state+FRAME_STATE*k;
        if (LOCAL_ID == 0) {
            double q[4], m[4][4], gM[9], H[3];
            for (int c = 0; c < 4; c++)
                q[c] = st[c];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++)
                    m[a][b] = st[5+4*a+b];
            for (int c = 0; c < 3; c++)
                H[c] = frameG[3*index+c]/(double) 0x100000000;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    gM[3*a+b] = H[a]*constants[3*k+b];
            plummPlumedRotationGradient(gM, q, st[4], m, shared);
            for (int c = 0; c < 3; c++)
                shared[9+c] = H[c];
        }
        SYNC_THREADS;
        double out[9], gc[3];
        for (int c = 0; c < 9; c++)
            out[c] = shared[c];
        for (int c = 0; c < 3; c++)
            gc[c] = shared[9+c];
        plummFrameTemplateForces(extra, groupForces, info[FRAME_INFO*k], info[FRAME_INFO*k+1], out, gc);
        SYNC_THREADS;
    }
}
)";

static const char* cvBiasSource = R"(
DEVICE double plummFloorMod(double a, double b) {
    double m = fmod(a, b);
    if (m != 0 && ((b < 0) != (m < 0)))
        m += b;
    return m;
}

DEVICE void plummLoad(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
                      GLOBAL const real4* RESTRICT posqCorrection,
#endif
                      int index, double* p) {
    real4 q = posq[index];
    p[0] = q.x;
    p[1] = q.y;
    p[2] = q.z;
#ifdef PLUMM_MIXED
    real4 c = posqCorrection[index];
    p[0] += c.x;
    p[1] += c.y;
    p[2] += c.z;
#endif
}

#ifdef PLUMM_MIXED
#define PLUMM_LOAD(index, p) plummLoad(posq, posqCorrection, index, p)
#else
#define PLUMM_LOAD(index, p) plummLoad(posq, index, p)
#endif

// Same reduced-box minimum image order as OpenMM's APPLY_PERIODIC_TO_DELTA.
DEVICE void plummDelta(const double* a, const double* b, int pbc, const double* box, double* d) {
    for (int k = 0; k < 3; k++)
        d[k] = a[k]-b[k];
    if (pbc) {
        double s = floor(d[2]/box[8]+0.5);
        d[0] -= s*box[6];
        d[1] -= s*box[7];
        d[2] -= s*box[8];
        s = floor(d[1]/box[4]+0.5);
        d[0] -= s*box[3];
        d[1] -= s*box[4];
        s = floor(d[0]/box[0]+0.5);
        d[0] -= s*box[0];
    }
}

DEVICE void plummCross(const double* a, const double* b, double* c) {
    c[0] = a[1]*b[2]-a[2]*b[1];
    c[1] = a[2]*b[0]-a[0]*b[2];
    c[2] = a[0]*b[1]-a[1]*b[0];
}

DEVICE double plummDot(const double* a, const double* b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

/**
 * Distance and torsion values, and the forces on their atoms for dE/ds = 1
 * (OpenMM's bond and torsion force formulas), in double precision.
 */
KERNEL void computeCVs(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT atoms, GLOBAL const int* RESTRICT cvInfo, GLOBAL double* RESTRICT rawValues,
        GLOBAL double* RESTRICT unitForces, int numCVs, double ax, double bx, double by, double cx, double cy, double cz) {
    const int cv = GLOBAL_ID;
    if (cv >= numCVs)
        return;
    const int type = cvInfo[2*cv];
    if (type != 0 && type != 1 && type != 3)
        return;  // RMSD, group and pair-sum CVs have their own kernels.
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
    double p[4][3], f[4][3];
    const int numAtoms = (type == 0 ? 2 : (type == 3 ? 3 : 4));
    for (int i = 0; i < numAtoms; i++)
        PLUMM_LOAD(atoms[4*cv+i], p[i]);
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 3; k++)
            f[i][k] = 0;
    const int pbc = cvInfo[2*cv+1];
    double value;
    if (cvInfo[2*cv] == 0) {
        double d[3];
        plummDelta(p[1], p[0], pbc, box, d);
        value = sqrt(plummDot(d, d));
        if (value > 0)
            for (int k = 0; k < 3; k++) {
                f[0][k] = d[k]/value;
                f[1][k] = -d[k]/value;
            }
    }
    else if (type == 3) {
        // OpenMM's angle: acos, or asin of the cross product near 0 and pi; forces for dE/dtheta = 1.
        double v0[3], v1[3], cp[3], c0[3], c2[3];
        plummDelta(p[0], p[1], pbc, box, v0);
        plummDelta(p[2], p[1], pbc, box, v1);
        plummCross(v0, v1, cp);
        const double r0 = plummDot(v0, v0), r1 = plummDot(v1, v1);
        const double cosine = plummDot(v0, v1)/sqrt(r0*r1);
        if (cosine > 0.99 || cosine < -0.99) {
            value = asin(sqrt(plummDot(cp, cp)/(r0*r1)));
            if (cosine < 0)
                value = 3.14159265358979323846-value;
        }
        else
            value = acos(cosine);
        const double rp = fmax(sqrt(plummDot(cp, cp)), 1e-6);
        plummCross(v0, cp, c0);
        plummCross(v1, cp, c2);
        for (int k = 0; k < 3; k++) {
            f[0][k] = -c0[k]/(r0*rp);
            f[2][k] = c2[k]/(r1*rp);
            f[1][k] = -f[0][k]-f[2][k];
        }
    }
    else {
        double v0[3], v1[3], v2[3], cp0[3], cp1[3];
        plummDelta(p[0], p[1], pbc, box, v0);
        plummDelta(p[2], p[1], pbc, box, v1);
        plummDelta(p[2], p[3], pbc, box, v2);
        plummCross(v0, v1, cp0);
        plummCross(v1, v2, cp1);
        double n0 = sqrt(plummDot(cp0, cp0)), n1 = sqrt(plummDot(cp1, cp1));
        double cosangle = plummDot(cp0, cp1)/(n0*n1);
        if (cosangle > 0.99 || cosangle < -0.99) {
            double c[3];
            plummCross(cp0, cp1, c);
            value = asin(sqrt(plummDot(c, c)/(plummDot(cp0, cp0)*plummDot(cp1, cp1))));
            if (cosangle < 0)
                value = 3.14159265358979323846-value;
        }
        else
            value = acos(cosangle);
        value = (plummDot(v0, cp1) >= 0 ? value : -value);
        double normSqrBC = plummDot(v1, v1), normBC = sqrt(normSqrBC);
        double a0 = -normBC/plummDot(cp0, cp0), a3 = normBC/plummDot(cp1, cp1);
        double y = plummDot(v0, v1)/normSqrBC, z = plummDot(v2, v1)/normSqrBC;
        for (int k = 0; k < 3; k++) {
            double force1 = a0*cp0[k], force4 = a3*cp1[k];
            double s = y*force1-z*force4;
            f[0][k] = force1;
            f[1][k] = s-force1;
            f[2][k] = -s-force4;
            f[3][k] = force4;
        }
    }
    rawValues[cv] = value;
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 3; k++)
            unitForces[12*cv+3*i+k] = f[i][k];
}

DEVICE double plummReduce(double value, LOCAL_ARG volatile double* temp) {
    SYNC_THREADS;
    temp[LOCAL_ID] = value;
    SYNC_THREADS;
    for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step)
            temp[LOCAL_ID] += temp[LOCAL_ID+step];
        SYNC_THREADS;
    }
    return temp[0];
}

/**
 * plummReduce for count values at once (temp holds count*LOCAL_SIZE): the same sums, in the same order,
 * with one set of barriers. Every thread receives the totals in values.
 */
DEVICE void plummReduceMany(double* values, int count, LOCAL_ARG volatile double* temp) {
    SYNC_THREADS;
    for (int c = 0; c < count; c++)
        temp[c*LOCAL_SIZE+LOCAL_ID] = values[c];
    SYNC_THREADS;
    for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step)
            for (int c = 0; c < count; c++)
                temp[c*LOCAL_SIZE+LOCAL_ID] += temp[c*LOCAL_SIZE+LOCAL_ID+step];
        SYNC_THREADS;
    }
    for (int c = 0; c < count; c++)
        values[c] = temp[c*LOCAL_SIZE];
}

// As plummTopEigen4 in PlummCVBiasKernels.h: the lowest eigenpair of -a (overwrites a).
DEVICE double plummTopEigen4(double a[4][4], double* q) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            a[i][j] = -a[i][j];
    return -plummLowestEigen4(a, q);
}

/**
 * One work group per RMSD CV: centroid, correlation matrix, largest
 * quaternion eigenpair (Coutsias et al.) and, if requested, the RMSDForce
 * forces for dE/ds = 1, all in double precision on the device.
 */
KERNEL void computeRMSD(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT particles, GLOBAL const int* RESTRICT start, GLOBAL const int* RESTRICT rmsdCV,
        GLOBAL const double* RESTRICT reference, GLOBAL const double* RESTRICT referenceSum,
        GLOBAL double* RESTRICT rawValues, GLOBAL double* RESTRICT rmsdForces, int withForces) {
    LOCAL volatile double temp[10*PLUMM_RMSD_BLOCK];
    LOCAL double shared[13];
    const int r = GROUP_ID;
    const int begin = start[r], end = start[r+1], n = end-begin;
    double center[3] = {0, 0, 0}, p[3];
    for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
        PLUMM_LOAD(particles[i], p);
        for (int k = 0; k < 3; k++)
            center[k] += p[k];
    }
    plummReduceMany(center, 3, temp);
    for (int k = 0; k < 3; k++)
        center[k] /= n;
    // R, then the sum of squares.
    double R[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
        PLUMM_LOAD(particles[i], p);
        for (int k = 0; k < 3; k++)
            p[k] -= center[k];
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 3; l++)
                R[3*k+l] += p[k]*reference[3*i+l];
        R[9] += plummDot(p, p);
    }
    plummReduceMany(R, 10, temp);
    const double sum = R[9];
    if (LOCAL_ID == 0) {
        double F[4][4] = {
            {R[0]+R[4]+R[8], R[5]-R[7], R[6]-R[2], R[1]-R[3]},
            {R[5]-R[7], R[0]-R[4]-R[8], R[1]+R[3], R[6]+R[2]},
            {R[6]-R[2], R[1]+R[3], -R[0]+R[4]-R[8], R[5]+R[7]},
            {R[1]-R[3], R[6]+R[2], R[5]+R[7], -R[0]-R[4]+R[8]}};
        double q[4];
        double msd = (sum+referenceSum[r]-2*plummTopEigen4(F, q))/n;
        double rmsd = (msd < 1e-20 ? 0.0 : sqrt(msd));
        rawValues[rmsdCV[r]] = rmsd;
        double q00 = q[0]*q[0], q01 = q[0]*q[1], q02 = q[0]*q[2], q03 = q[0]*q[3];
        double q11 = q[1]*q[1], q12 = q[1]*q[2], q13 = q[1]*q[3];
        double q22 = q[2]*q[2], q23 = q[2]*q[3], q33 = q[3]*q[3];
        shared[0] = q00+q11-q22-q33;
        shared[1] = 2*(q12-q03);
        shared[2] = 2*(q13+q02);
        shared[3] = 2*(q12+q03);
        shared[4] = q00-q11+q22-q33;
        shared[5] = 2*(q23-q01);
        shared[6] = 2*(q13-q02);
        shared[7] = 2*(q23+q01);
        shared[8] = q00-q11-q22+q33;
        shared[9] = (rmsd > 0 ? 1/(rmsd*n) : 0.0);
    }
    if (!withForces)
        return;
    SYNC_THREADS;
    const double scale = shared[9];
    for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
        PLUMM_LOAD(particles[i], p);
        const double rx = reference[3*i], ry = reference[3*i+1], rz = reference[3*i+2];
        const double rotated[3] = {shared[0]*rx+shared[3]*ry+shared[6]*rz, shared[1]*rx+shared[4]*ry+shared[7]*rz,
                                   shared[2]*rx+shared[5]*ry+shared[8]*rz};
        for (int k = 0; k < 3; k++)
            rmsdForces[3*i+k] = (rotated[k]-(p[k]-center[k]))*scale;
    }
}

/**
 * Radius of gyration (type 4, RGForce: geometric center), centroid distance
 * (type 5, CustomCentroidBondForce distance(g1,g2)) and PLUMED's RMSD (type 7),
 * one work group per CV. info per CV: [begin, split, end, cv, type, flag (squared
 * or pbc; for type 7 the bits optimal 1, squared 2, align == displace 4, pbc 8)].
 * For type 7, weights hold the normalized alignment weights and extra [reference
 * (centred with them), displacement weight] per entry; scratch receives the
 * positions made whole. groupForces receives -ds/dx for each entry.
 */
KERNEL void computeGroupCVs(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT particles, GLOBAL const double* RESTRICT weights, GLOBAL const int* RESTRICT info,
        GLOBAL double* RESTRICT rawValues, GLOBAL double* RESTRICT groupForces, GLOBAL const double* RESTRICT extra,
        GLOBAL double* RESTRICT scratch, int withForces,
        double ax, double bx, double by, double cx, double cy, double cz) {
    LOCAL volatile double temp[PLUMM_RMSD_BLOCK];
    LOCAL volatile double many[13*PLUMM_RMSD_BLOCK];
    LOCAL double shared[18];
    const int g = GROUP_ID;
    const int begin = info[6*g], split = info[6*g+1], end = info[6*g+2], cv = info[6*g+3];
    const int type = info[6*g+4], flag = info[6*g+5];
    double p[3];
    if (type == 7) {
        const int optimal = flag&1, squared = flag&2, equal = flag&4, usePbc = flag&8;
        const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
        // PLUMED's makeWhole: each atom at the minimum image of the previous one. Each thread sums the
        // lattice shifts of a contiguous chunk; a scan over the threads then offsets each chunk by the
        // shifts before it.
        const int n = end-begin, chunk = (n+LOCAL_SIZE-1)/LOCAL_SIZE;
        const int first = begin+LOCAL_ID*chunk, last = min(end, first+chunk);
        double shift[3] = {0, 0, 0};
        for (int i = first; i < last; i++) {
            PLUMM_LOAD(particles[i], p);
            if (usePbc && i > begin) {
                double previous[3], d[3];
                PLUMM_LOAD(particles[i-1], previous);
                for (int k = 0; k < 3; k++)
                    d[k] = p[k]-previous[k];
                double s = floor(d[2]/box[8]+0.5);
                for (int k = 0; k < 3; k++) {
                    d[k] -= s*box[6+k];
                    shift[k] -= s*box[6+k];
                }
                s = floor(d[1]/box[4]+0.5);
                for (int k = 0; k < 2; k++) {
                    d[k] -= s*box[3+k];
                    shift[k] -= s*box[3+k];
                }
                s = floor(d[0]/box[0]+0.5);
                shift[0] -= s*box[0];
            }
            for (int k = 0; k < 3; k++)
                scratch[3*i+k] = p[k]+shift[k];
        }
        if (usePbc && chunk > 0) {
            // Inclusive scan of the chunk shifts (Hillis-Steele), then each chunk adds the exclusive part.
            for (int k = 0; k < 3; k++)
                many[3*LOCAL_ID+k] = shift[k];
            SYNC_THREADS;
            for (int offset = 1; offset < LOCAL_SIZE; offset *= 2) {
                double earlier[3] = {0, 0, 0};
                if (LOCAL_ID >= offset)
                    for (int k = 0; k < 3; k++)
                        earlier[k] = many[3*(LOCAL_ID-offset)+k];
                SYNC_THREADS;
                for (int k = 0; k < 3; k++)
                    many[3*LOCAL_ID+k] += earlier[k];
                SYNC_THREADS;
            }
            for (int i = first; i < last; i++)
                for (int k = 0; k < 3; k++)
                    scratch[3*i+k] += many[3*LOCAL_ID+k]-shift[k];
        }
        SYNC_THREADS;
        double sums[13];
        for (int k = 0; k < 3; k++)
            sums[k] = 0;
        for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE)
            for (int k = 0; k < 3; k++)
                sums[k] += weights[i]*scratch[3*i+k];
        plummReduceMany(sums, 3, many);
        const double center[3] = {sums[0], sums[1], sums[2]};
        double dist, shiftSimple[3] = {0, 0, 0}, h[3] = {0, 0, 0}, q[4], m[4][4], lambda = 0;
        if (!optimal) {
            // sums: aref, dpos, dref, then dist.
            for (int k = 0; k < 9; k++)
                sums[k] = 0;
            for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE)
                for (int k = 0; k < 3; k++) {
                    sums[k] += weights[i]*extra[4*i+k];
                    sums[3+k] += extra[4*i+3]*scratch[3*i+k];
                    sums[6+k] += extra[4*i+3]*extra[4*i+k];
                }
            plummReduceMany(sums, 9, many);
            for (int k = 0; k < 3; k++) {
                h[k] = sums[k];  // The alignment centre of the reference.
                shiftSimple[k] = (center[k]-sums[k])-(sums[3+k]-sums[6+k]);
            }
            sums[0] = 0;
            for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE)
                for (int k = 0; k < 3; k++) {
                    const double displacement = (scratch[3*i+k]-center[k])-(extra[4*i+k]-h[k]);
                    sums[0] += extra[4*i+3]*displacement*displacement;
                }
            plummReduceMany(sums, 1, many);
            dist = sums[0];
        }
        else {
            for (int k = 0; k < 9; k++)
                sums[k] = 0;
            for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 3; k++)
                        sums[3*j+k] += weights[i]*(scratch[3*i+j]-center[j])*extra[4*i+k];
            plummReduceMany(sums, 9, many);
            if (LOCAL_ID == 0) {
                double rotation[9];
                lambda = plummPlumedRotation(sums, rotation, q, m);
                for (int k = 0; k < 9; k++)
                    shared[k] = rotation[k];
            }
            SYNC_THREADS;
            // sums: dist, then (align != displace) d(dist)/d(rotation) and d(dist)/d(centre).
            const int count = (equal ? 1 : 13);
            for (int k = 0; k < count; k++)
                sums[k] = 0;
            for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
                double d[3];
                const double weight = (equal ? weights[i] : extra[4*i+3]);
                for (int j = 0; j < 3; j++)
                    d[j] = scratch[3*i+j]-center[j]-(shared[3*j]*extra[4*i]+shared[3*j+1]*extra[4*i+1]+
                                                     shared[3*j+2]*extra[4*i+2]);
                sums[0] += weight*plummDot(d, d);
                if (!equal)
                    for (int j = 0; j < 3; j++) {
                        for (int k = 0; k < 3; k++)
                            sums[1+3*j+k] -= 2*weight*d[j]*extra[4*i+k];
                        sums[10+j] -= 2*weight*d[j];
                    }
            }
            plummReduceMany(sums, count, many);
            dist = sums[0];
            if (!equal) {
                for (int k = 0; k < 3; k++)
                    h[k] = sums[10+k];
                if (LOCAL_ID == 0) {
                    double drr01[9];
                    plummPlumedRotationGradient(sums+1, q, lambda, m, drr01);
                    for (int k = 0; k < 9; k++)
                        shared[9+k] = drr01[k];
                }
                SYNC_THREADS;
            }
        }
        const double value = (squared ? dist : sqrt(dist));
        if (LOCAL_ID == 0)
            rawValues[cv] = value;
        if (!withForces)
            return;
        const double scale = (squared ? 1.0 : (value > 0 ? 0.5/value : 0.0));
        for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
            const double a = weights[i], w = extra[4*i+3];
            double derivative[3];
            if (!optimal)
                for (int k = 0; k < 3; k++)
                    derivative[k] = 2*(w*((scratch[3*i+k]-center[k])-(extra[4*i+k]-h[k]))+a*shiftSimple[k]);
            else {
                const double weight = (equal ? a : w);
                for (int j = 0; j < 3; j++) {
                    const double d = scratch[3*i+j]-center[j]-(shared[3*j]*extra[4*i]+shared[3*j+1]*extra[4*i+1]+
                                                               shared[3*j+2]*extra[4*i+2]);
                    derivative[j] = 2*weight*d;
                    if (!equal)
                        derivative[j] += a*(shared[9+3*j]*extra[4*i]+shared[9+3*j+1]*extra[4*i+1]+
                                            shared[9+3*j+2]*extra[4*i+2]+h[j]);
                }
            }
            for (int k = 0; k < 3; k++)
                groupForces[3*i+k] = -derivative[k]*scale;
        }
    }
    else if (type == 4) {
        const int n = end-begin;
        double center[3] = {0, 0, 0};
        for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
            PLUMM_LOAD(particles[i], p);
            for (int k = 0; k < 3; k++)
                center[k] += p[k];
        }
        for (int k = 0; k < 3; k++)
            center[k] = plummReduce(center[k], temp)/n;
        double sum = 0;
        for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
            PLUMM_LOAD(particles[i], p);
            for (int k = 0; k < 3; k++)
                p[k] -= center[k];
            sum += plummDot(p, p);
        }
        sum = plummReduce(sum, temp);
        const double rg = sqrt(sum/n);
        if (LOCAL_ID == 0)
            rawValues[cv] = (flag ? rg*rg : rg);
        if (!withForces)
            return;
        const double scale = (flag ? 2.0/n : (rg > 0 ? 1/(n*rg) : 0.0));
        for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
            PLUMM_LOAD(particles[i], p);
            for (int k = 0; k < 3; k++)
                groupForces[3*i+k] = -(p[k]-center[k])*scale;
        }
    }
    else {
        double c1[3] = {0, 0, 0}, c2[3] = {0, 0, 0}, w1 = 0, w2 = 0;
        for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
            PLUMM_LOAD(particles[i], p);
            const double w = weights[i];
            for (int k = 0; k < 3; k++) {
                if (i < split)
                    c1[k] += w*p[k];
                else
                    c2[k] += w*p[k];
            }
            if (i < split)
                w1 += w;
            else
                w2 += w;
        }
        for (int k = 0; k < 3; k++) {
            c1[k] = plummReduce(c1[k], temp);
            c2[k] = plummReduce(c2[k], temp);
        }
        w1 = plummReduce(w1, temp);
        w2 = plummReduce(w2, temp);
        for (int k = 0; k < 3; k++) {
            c1[k] /= w1;
            c2[k] /= w2;
        }
        const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
        double d[3];
        plummDelta(c2, c1, flag, box, d);
        const double r = sqrt(plummDot(d, d));
        if (LOCAL_ID == 0)
            rawValues[cv] = r;
        if (!withForces)
            return;
        for (int i = begin+LOCAL_ID; i < end; i += LOCAL_SIZE) {
            const double scale = (r > 0 ? (i < split ? weights[i]/w1 : -weights[i]/w2)/r : 0.0);
            for (int k = 0; k < 3; k++)
                groupForces[3*i+k] = d[k]*scale;
        }
    }
}

/** Pair-sum values: the block partial sums of each pair-sum CV, in a fixed order; one thread per CV. */
KERNEL void finalizePairSums(GLOBAL const double* RESTRICT partials, GLOBAL const int* RESTRICT pairCV,
        GLOBAL double* RESTRICT rawValues, int numPairCVs, int stride) {
    for (int k = GLOBAL_ID; k < numPairCVs; k += GLOBAL_SIZE) {
        GLOBAL const double* part = partials+k*stride;
        const int count = (int) part[stride-1];
        double sum = 0;
        for (int g = 0; g < count; g++)
            sum += part[g];
        rawValues[pairCV[k]] = sum;
    }
}

#ifdef PLUMM_BIAS
DEVICE int plummInterval(GLOBAL const double* RESTRICT x, int n, double t);

/**
 * One spline pass along axis (0, 1, 2 = x, y, z): out = M*in along every grid
 * line, with M from plummSplineOperator (rows of that axis start at rowOffset).
 * data holds the node values followed by the derivative fields; inField and
 * outField index them (0 = values). One thread per grid node.
 */
KERNEL void splinePass(GLOBAL const int* RESTRICT rowStart, GLOBAL const int* RESTRICT columns,
        GLOBAL const double* RESTRICT coefficients, GLOBAL double* data, int axis, int rowOffset, int inField,
        int outField) {
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int strides[3] = {1, GRID_SIZE_X, GRID_SIZE_X*GRID_SIZE_Y};
    const int points = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    const int stride = strides[axis];
    GLOBAL const double* in = data+inField*points;
    for (int node = GLOBAL_ID; node < points; node += GLOBAL_SIZE) {
        const int j = (node/stride)%sizes[axis];
        const int base = node-j*stride;
        double sum = 0;
        for (int e = rowStart[rowOffset+j]; e < rowStart[rowOffset+j+1]; e++)
            sum += coefficients[e]*in[base+columns[e]*stride];
        data[outField*points+node] = sum;
    }
}

/** Grid node coordinates (numpy.linspace axes) from a node index, x fastest. */
DEVICE void plummNodeCoordinates(GLOBAL const double* RESTRICT axes, int node, double* s, int* index) {
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int offsets[3] = {0, GRID_SIZE_X, GRID_SIZE_X+GRID_SIZE_Y};
    for (int i = 0; i < 3; i++) {
        index[i] = node%sizes[i];
        node /= sizes[i];
        if (i < GRID_DIM)
            s[i] = axes[offsets[i]+index[i]];
    }
}

/**
 * OPES kernel density gathered at each grid node: kernels in index order, with
 * the same per-dimension (delta/sigma)^2 accumulation and cutoff as
 * plumm.OPES._accumulate_grid (numpy.round for periodic differences). Each
 * kernel row is [center (GRID_DIM), sigma (GRID_DIM), amplitude].
 *
 * reset: P = the plain sum, low part zero (a full rebuild). Otherwise each term
 * is added exactly to the double-double P = high+low with TwoSum and the pair
 * renormalised (plumm.OPES._accumulate_compensated), so incremental updates
 * accumulate errors of order eps^2. Each work group also writes the maximum of
 * its nodes' P to maxPartials (count in maxPartials[MAX_PARTIALS]).
 */
DEVICE void plummAccumulateKDE(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT probability,
        GLOBAL const double* RESTRICT kernels, GLOBAL const int* RESTRICT boxes, int numKernels, int reset,
        int clampNegative, double cutoff2, double valueAtCutoff, GLOBAL double* RESTRICT probabilityLow,
        GLOBAL double* RESTRICT maxPartials, LOCAL_ARG double* temp) {
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int offsets[3] = {0, GRID_SIZE_X, GRID_SIZE_X+GRID_SIZE_Y};
    double widths[3];
    for (int i = 0; i < GRID_DIM; i++)
        widths[i] = kdeAxes[offsets[i]+sizes[i]-1]-kdeAxes[offsets[i]];
    const int row = 2*GRID_DIM+1;
    double localMax = -1.7976931348623157e308;
    for (int node = GLOBAL_ID; node < GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z; node += GLOBAL_SIZE) {
        double s[3];
        int index[3];
        plummNodeCoordinates(kdeAxes, node, s, index);
        double high = (reset ? 0.0 : probability[node]), low = (reset ? 0.0 : probabilityLow[node]), sum = 0;
        for (int k = 0; k < numKernels; k++) {
            // Integer index boxes (plummKernelBoxes) exclude most kernels without FP64 work.
            bool candidate = true;
            for (int i = 0; i < GRID_DIM && candidate; i++) {
                const int lo = boxes[2*(k*GRID_DIM+i)], hi = boxes[2*(k*GRID_DIM+i)+1];
#ifdef GRID_PERIODIC
                const int period = sizes[i]-1;
                candidate = (hi-lo+1 >= period || ((((index[i]%period)-lo)%period+period)%period <= hi-lo));
#else
                candidate = (index[i] >= lo && index[i] <= hi);
#endif
            }
            if (!candidate)
                continue;
            GLOBAL const double* kernel = kernels+k*row;
            double q = 0;
            bool inside = true;
            for (int i = 0; i < GRID_DIM && inside; i++) {
                double delta = s[i]-kernel[i];
#ifdef GRID_PERIODIC
                delta -= widths[i]*rint(delta/widths[i]);
#endif
                const double t = delta/kernel[GRID_DIM+i];
                // q only grows, so one dimension beyond the cutoff excludes the kernel.
                inside = (t*t < cutoff2);
                q += t*t;
            }
            if (inside && q < cutoff2) {
                const double term = kernel[2*GRID_DIM]*(exp(-0.5*q)-valueAtCutoff);
                if (reset)
                    sum += term;
                else {
                    // TwoSum: high+term == total+error exactly.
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
        localMax = fmax(localMax, high);
    }
    temp[LOCAL_ID] = localMax;
    SYNC_THREADS;
    for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step)
            temp[LOCAL_ID] = fmax(temp[LOCAL_ID], temp[LOCAL_ID+step]);
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0)
        maxPartials[GROUP_ID] = temp[0];
    if (GLOBAL_ID == 0)
        maxPartials[MAX_PARTIALS] = NUM_GROUPS;
}

KERNEL void accumulateKDE(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT probability,
        GLOBAL const double* RESTRICT kernels, GLOBAL const int* RESTRICT boxes, int numKernels, int reset,
        int clampNegative, double cutoff2, double valueAtCutoff, GLOBAL double* RESTRICT probabilityLow,
        GLOBAL double* RESTRICT maxPartials) {
    LOCAL double temp[KDE_BLOCK];
    plummAccumulateKDE(kdeAxes, probability, kernels, boxes, numKernels, reset, clampNegative, cutoff2, valueAtCutoff,
                       probabilityLow, maxPartials, temp);
}

/**
 * Bias grid V = prefactorKT*log(P/normalization+epsilon), with the last node of
 * each periodic axis copied from the first, as plumm.OPES._rebuild_grid does.
 */
DEVICE void plummBiasFromProbability(GLOBAL const double* RESTRICT probability, GLOBAL double* RESTRICT data,
        double normalization, double prefactorKT, double epsilon) {
    for (int node = GLOBAL_ID; node < GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z; node += GLOBAL_SIZE) {
        int source = node;
#ifdef GRID_PERIODIC
        const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
        int remaining = node, stride = 1;
        source = 0;
        for (int i = 0; i < 3; i++) {
            int j = remaining%sizes[i];
            remaining /= sizes[i];
            if (i < GRID_DIM && j == sizes[i]-1)
                j = 0;
            source += j*stride;
            stride *= sizes[i];
        }
#endif
        data[node] = prefactorKT*log(probability[source]/normalization+epsilon);
    }
}

KERNEL void biasFromProbability(GLOBAL const double* RESTRICT probability, GLOBAL double* RESTRICT data,
        double normalization, double prefactorKT, double epsilon) {
    plummBiasFromProbability(probability, data, normalization, prefactorKT, epsilon);
}

/**
 * Metadynamics hill added to the bias node values, as plumm.Metadynamics._deposit:
 * q = sum_i (d_i/sigma_i)^2/2 with Variable.difference's periodic convention,
 * at the coordinates of each node's periodic source (so last nodes repeat
 * first nodes, which hold equal values before the update).
 */
DEVICE void plummAddHill(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT data, double c0, double c1,
        double c2, double s0, double s1, double s2, double height, double cutoff, double valueAtCutoff,
        double stretch) {
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int offsets[3] = {0, GRID_SIZE_X, GRID_SIZE_X+GRID_SIZE_Y};
    const double centers[3] = {c0, c1, c2}, sigmas[3] = {s0, s1, s2};
    for (int node = GLOBAL_ID; node < GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z; node += GLOBAL_SIZE) {
        int remaining = node;
        double q = 0;
        for (int i = 0; i < GRID_DIM; i++) {
            int j = remaining%sizes[i];
            remaining /= sizes[i];
            double d;
#ifdef GRID_PERIODIC
            if (j == sizes[i]-1)
                j = 0;
            const double width = kdeAxes[offsets[i]+sizes[i]-1]-kdeAxes[offsets[i]];
            d = plummFloorMod(kdeAxes[offsets[i]+j]-centers[i]+width/2, width)-width/2;
#else
            d = kdeAxes[offsets[i]+j]-centers[i];
#endif
            const double t = d/sigmas[i];
            q += 0.5*(t*t);
        }
        if (q < cutoff)
            data[node] += height*(stretch*(exp(-q)-valueAtCutoff));
    }
}

KERNEL void addHill(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT data, double c0, double c1,
        double c2, double s0, double s1, double s2, double height, double cutoff, double valueAtCutoff,
        double stretch) {
    plummAddHill(kdeAxes, data, c0, c1, c2, s0, s1, s2, height, cutoff, valueAtCutoff, stretch);
}

/** max(P) from the per-group maxima written by the accumulation; one thread. */
KERNEL void probabilityMaximum(GLOBAL const double* RESTRICT maxPartials, GLOBAL double* RESTRICT result) {
    if (GLOBAL_ID != 0)
        return;
    const int count = (int) maxPartials[MAX_PARTIALS];
    double m = maxPartials[0];
    for (int g = 1; g < count; g++)
        m = fmax(m, maxPartials[g]);
    result[0] = m;
}

/** Binary search used by OpenMM's SplineFitter on a grid axis. */
DEVICE int plummInterval(GLOBAL const double* RESTRICT x, int n, double t) {
    int lower = 0, upper = n-1;
    while (upper-lower > 1) {
        int middle = (upper+lower)/2;
        if (x[middle] > t)
            upper = middle;
        else
            lower = middle;
    }
    return lower;
}

/**
 * The spline bias V(s) and dV/ds, ported from OpenMM's SplineFitter
 * evaluation, with the reference tabulated functions' periodic wrapping and
 * zero outside a nonperiodic grid. One thread.
 */
KERNEL void computeBias(GLOBAL const double* RESTRICT rawValues, GLOBAL const double* RESTRICT axes,
        GLOBAL const double* RESTRICT data, GLOBAL double* RESTRICT dVds, GLOBAL mixed* RESTRICT energyBuffer,
        int includeEnergy, GLOBAL double* RESTRICT biasValue) {
    // Node values, then the derivative fields (1D: d2y/dx2; 2D: d1, d2, d12;
    // 3D: d1, d2, d3, d12, d13, d23, d123).
    const int N = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    GLOBAL const double* gridValues = data;
    GLOBAL const double* fields = data+N;
    if (GLOBAL_ID != 0)
        return;
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int offsets[3] = {0, GRID_SIZE_X, GRID_SIZE_X+GRID_SIZE_Y};
    double s[3];
    bool inside = true;
    for (int i = 0; i < GRID_DIM; i++) {
        GLOBAL const double* x = axes+offsets[i];
        double lo = x[0], hi = x[sizes[i]-1];
        s[i] = rawValues[i];
#ifdef GRID_PERIODIC
        double width = hi-lo, w = (s[i]-lo)/width;
        s[i] = lo+width*(w-floor(w));
#endif
        if (s[i] < lo || s[i] > hi)
            inside = false;
    }
    double value = 0, d[3] = {0, 0, 0};
    if (inside) {
#if GRID_DIM == 1
        GLOBAL const double* x = axes;
        const int lower = plummInterval(x, GRID_SIZE_X, s[0]), upper = lower+1;
        GLOBAL const double* y = gridValues;
        GLOBAL const double* deriv = fields;
        double dx = x[upper]-x[lower];
        double a = (x[upper]-s[0])/dx;
        double b = 1.0-a;
        value = a*y[lower]+b*y[upper]+((a*a*a-a)*deriv[lower] + (b*b*b-b)*deriv[upper])*dx*dx/6.0;
        double dadx = -1.0/dx;
        d[0] = dadx*y[lower]-dadx*y[upper]+((1.0-3.0*a*a)*deriv[lower] + (3.0*b*b-1.0)*deriv[upper])*dx/6.0;
#elif GRID_DIM == 2
        GLOBAL const double* x = axes;
        GLOBAL const double* y = axes+GRID_SIZE_X;
        const int lx = plummInterval(x, GRID_SIZE_X, s[0]), ly = plummInterval(y, GRID_SIZE_Y, s[1]);
        double deltax = x[lx+1]-x[lx], deltay = y[ly+1]-y[ly];
        double da = (s[0]-x[lx])/deltax, db = (s[1]-y[ly])/deltay;
        // The cell's coefficients, as SplineFitter::create2DSpline computes them.
        const int X = GRID_SIZE_X;
        const int corner[4] = {lx+ly*X, lx+1+ly*X, lx+1+(ly+1)*X, lx+(ly+1)*X};
        double rhs[16], coeff[16];
        for (int k = 0; k < 4; k++) {
            rhs[k] = gridValues[corner[k]];
            rhs[k+4] = fields[corner[k]]*deltax;
            rhs[k+8] = fields[N+corner[k]]*deltay;
            rhs[k+12] = fields[2*N+corner[k]]*deltax*deltay;
        }
        for (int k = 0; k < 16; k++) {
            double sum = 0.0;
            for (int m = 0; m < 16; m++)
                sum += plummWeight2(k+16*m)*rhs[m];
            coeff[k] = sum;
        }
        for (int i = 3; i >= 0; i--) {
            value = da*value + ((coeff[i*4+3]*db + coeff[i*4+2])*db + coeff[i*4+1])*db + coeff[i*4+0];
            d[0] = db*d[0] + (3.0*coeff[i+3*4]*da + 2.0*coeff[i+2*4])*da + coeff[i+1*4];
            d[1] = da*d[1] + (3.0*coeff[i*4+3]*db + 2.0*coeff[i*4+2])*db + coeff[i*4+1];
        }
        d[0] /= deltax;
        d[1] /= deltay;
#else
        GLOBAL const double* x = axes;
        GLOBAL const double* y = axes+GRID_SIZE_X;
        GLOBAL const double* z = axes+GRID_SIZE_X+GRID_SIZE_Y;
        const int lx = plummInterval(x, GRID_SIZE_X, s[0]), ly = plummInterval(y, GRID_SIZE_Y, s[1]);
        const int lz = plummInterval(z, GRID_SIZE_Z, s[2]);
        double deltax = x[lx+1]-x[lx], deltay = y[ly+1]-y[ly], deltaz = z[lz+1]-z[lz];
        double da = (s[0]-x[lx])/deltax, db = (s[1]-y[ly])/deltay, dc = (s[2]-z[lz])/deltaz;
        // The cell's coefficients, as SplineFitter::create3DSpline computes them.
        const int X = GRID_SIZE_X, XY = GRID_SIZE_X*GRID_SIZE_Y;
        const int corner[8] = {lx+ly*X+lz*XY, lx+1+ly*X+lz*XY, lx+(ly+1)*X+lz*XY, lx+1+(ly+1)*X+lz*XY,
                               lx+ly*X+(lz+1)*XY, lx+1+ly*X+(lz+1)*XY, lx+(ly+1)*X+(lz+1)*XY, lx+1+(ly+1)*X+(lz+1)*XY};
        double rhs[64], coeff[64];
        for (int m = 0; m < 8; m++) {
            rhs[m] = gridValues[corner[m]];
            rhs[m+8] = fields[corner[m]]*deltax;
            rhs[m+16] = fields[N+corner[m]]*deltay;
            rhs[m+24] = fields[2*N+corner[m]]*deltaz;
            rhs[m+32] = fields[3*N+corner[m]]*deltax*deltay;
            rhs[m+40] = fields[4*N+corner[m]]*deltax*deltaz;
            rhs[m+48] = fields[5*N+corner[m]]*deltay*deltaz;
            rhs[m+56] = fields[6*N+corner[m]]*deltax*deltay*deltaz;
        }
        for (int m = 0, index = 0; m < 64; m++) {
            double sum = 0.0;
            const int numElements = plummWeight3(index++);
            for (int e = 0; e < numElements; e++) {
                const int column = plummWeight3(index++);
                sum += plummWeight3(index++)*rhs[column];
            }
            coeff[m] = sum;
        }
        double val[4] = {0, 0, 0, 0}, dxv[4] = {0, 0, 0, 0}, dyv[4] = {0, 0, 0, 0};
        for (int i = 3; i >= 0; i--) {
            for (int j = 0; j < 4; j++) {
                int base = 4*i + 16*j;
                val[j] = db*val[j] + ((coeff[base+3]*da + coeff[base+2])*da + coeff[base+1])*da + coeff[base];
                dxv[j] = db*dxv[j] + (3.0*coeff[base+3]*da + 2.0*coeff[base+2])*da + coeff[base+1];
                base = i + 16*j;
                dyv[j] = da*dyv[j] + (3.0*coeff[base+12]*db + 2.0*coeff[base+8])*db + coeff[base+4];
            }
        }
        value = val[0] + dc*(val[1] + dc*(val[2] + dc*val[3]));
        d[0] = (dxv[0] + dc*(dxv[1] + dc*(dxv[2] + dc*dxv[3])))/deltax;
        d[1] = (dyv[0] + dc*(dyv[1] + dc*(dyv[2] + dc*dyv[3])))/deltay;
        d[2] = (val[1] + dc*(2.0*val[2] + 3.0*dc*val[3]))/deltaz;
#endif
    }
    for (int i = 0; i < GRID_DIM; i++)
        dVds[i] = d[i];
    if (includeEnergy)
        energyBuffer[0] += (mixed) value;
    biasValue[0] = value;  // The bias before a deposition prepared in this evaluation.
}
#endif

/** Accumulate -dV/ds * ds/dx into OpenMM's fixed-point force buffer. */
KERNEL void applyForces(GLOBAL const int* RESTRICT atoms, GLOBAL const int* RESTRICT cvInfo,
        GLOBAL const double* RESTRICT unitForces, GLOBAL const int* RESTRICT rmsdParticles,
        GLOBAL const int* RESTRICT rmsdParticleCV, GLOBAL const double* RESTRICT rmsdForces,
        GLOBAL const double* RESTRICT dVds, GLOBAL mm_ulong* RESTRICT forceBuffers, int numCVs,
        int numRMSDParticles, int paddedNumAtoms, GLOBAL const int* RESTRICT groupParticles,
        GLOBAL const int* RESTRICT groupParticleCV, GLOBAL const double* RESTRICT groupForces, int numGroupParticles,
        GLOBAL const int* RESTRICT pairParticles, GLOBAL const int* RESTRICT pairParticleCV,
        GLOBAL const mm_long* RESTRICT pairForces, int numPairParticles) {
    const int total = 4*numCVs+numRMSDParticles+numGroupParticles+numPairParticles;
    for (int index = GLOBAL_ID; index < total; index += GLOBAL_SIZE) {
        int atom;
        double scale, f[3];
        if (index < 4*numCVs) {
            const int cv = index/4, slot = index%4;
            const int type = cvInfo[2*cv];
            if ((type != 0 && type != 1 && type != 3) || (type == 0 && slot > 1) || (type == 3 && slot > 2))
                continue;
            atom = atoms[index];
            scale = dVds[cv];
            for (int k = 0; k < 3; k++)
                f[k] = unitForces[3*index+k];
        }
        else if (index < 4*numCVs+numRMSDParticles) {
            const int i = index-4*numCVs;
            atom = rmsdParticles[i];
            scale = dVds[rmsdParticleCV[i]];
            for (int k = 0; k < 3; k++)
                f[k] = rmsdForces[3*i+k];
        }
        else if (index < 4*numCVs+numRMSDParticles+numGroupParticles) {
            const int i = index-4*numCVs-numRMSDParticles;
            atom = groupParticles[i];
            scale = dVds[groupParticleCV[i]];
            for (int k = 0; k < 3; k++)
                f[k] = groupForces[3*i+k];
        }
        else {
            // Pair-sum unit forces accumulate as 64-bit fixed point (2^32 scale), like OpenMM's forces.
            const int i = index-4*numCVs-numRMSDParticles-numGroupParticles;
            atom = pairParticles[i];
            scale = dVds[pairParticleCV[i]];
            for (int k = 0; k < 3; k++)
                f[k] = pairForces[3*i+k]/(double) 0x100000000;
        }
        if (scale == 0)
            continue;
        for (int k = 0; k < 3; k++)
            ATOMIC_ADD(&forceBuffers[atom+k*paddedNumAtoms], (mm_ulong) ((mm_long) (f[k]*scale*0x100000000)));
    }
}

/** Running mean/M2 recurrence of plumm.OPES._sample_sigma; one thread per CV. */
KERNEL void updateStatistics(GLOBAL const double* RESTRICT rawValues, GLOBAL const double* RESTRICT periodicInfo,
        GLOBAL double* RESTRICT mean, GLOBAL double* RESTRICT m2, GLOBAL double* RESTRICT values, int numCVs, double tau) {
    const int cv = GLOBAL_ID;
    if (cv >= numCVs)
        return;
    double value = rawValues[cv];
    const double periodic = periodicInfo[3*cv], minimum = periodicInfo[3*cv+1], width = periodicInfo[3*cv+2];
    if (periodic != 0)
        value = minimum+plummFloorMod(value-minimum, width);
    values[cv] = value;
    double delta = value-mean[cv];
    if (periodic != 0)
        delta = plummFloorMod(delta+width/2, width)-width/2;
    mean[cv] += delta/tau;
    double after = value-mean[cv];
    if (periodic != 0)
        after = plummFloorMod(after+width/2, width)-width/2;
    m2[cv] += delta*after;
}
)";

/**
 * OPES kernel set on the device, following PlummKernelSet (PlummKernelSet.h)
 * step by step. Rows are [center (GRID_DIM), sigma (GRID_DIM), amplitude];
 * counts holds [numKernels, numDeltas, size before the last deposition,
 * number of normalisation partial sums].
 */
static const char* kernelSetSource = R"(
#define ROW (2*GRID_DIM+1)

DEVICE void plummSetGeometry(GLOBAL const double* RESTRICT kdeAxes, double* minima, double* widths) {
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int offsets[3] = {0, GRID_SIZE_X, GRID_SIZE_X+GRID_SIZE_Y};
    for (int i = 0; i < GRID_DIM; i++) {
        minima[i] = kdeAxes[offsets[i]];
        widths[i] = kdeAxes[offsets[i]+sizes[i]-1]-minima[i];
    }
}

DEVICE double plummSetDifference(double a, double b, double width) {
    double d = a-b;
#ifdef GRID_PERIODIC
    d -= width*rint(d/width);
#endif
    return d;
}

/** sum_i ((point_i-c_i)/sigma_i)^2 for a kernel row. */
DEVICE double plummSetDistance2(const double* point, GLOBAL const double* RESTRICT kernel, const double* widths) {
    double q = 0;
    for (int i = 0; i < GRID_DIM; i++) {
        const double t = plummSetDifference(point[i], kernel[i], widths[i])/kernel[GRID_DIM+i];
        q += t*t;
    }
    return q;
}

/**
 * Index of the first kernel with the smallest distance to point (numpy.argmin
 * order), skipping exclude, or -1 if none is below threshold2. All threads of
 * the work group call it and receive the same answer.
 */
DEVICE int plummNearestKernel(const double* point, GLOBAL const double* RESTRICT rows, int n, int exclude,
        double threshold2, const double* widths, LOCAL_ARG double* bestQ, LOCAL_ARG int* bestK) {
    double q = 1.7976931348623157e308;
    int k = 0x7fffffff;
    for (int j = LOCAL_ID; j < n; j += LOCAL_SIZE) {
        if (j == exclude)
            continue;
        const double qj = plummSetDistance2(point, rows+j*ROW, widths);
        if (qj < q) {
            q = qj;
            k = j;
        }
    }
    SYNC_THREADS;
    bestQ[LOCAL_ID] = q;
    bestK[LOCAL_ID] = k;
    SYNC_THREADS;
    for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step) {
            const double q2 = bestQ[LOCAL_ID+step];
            const int k2 = bestK[LOCAL_ID+step];
            if (q2 < bestQ[LOCAL_ID] || (q2 == bestQ[LOCAL_ID] && k2 < bestK[LOCAL_ID])) {
                bestQ[LOCAL_ID] = q2;
                bestK[LOCAL_ID] = k2;
            }
        }
        SYNC_THREADS;
    }
    return (bestQ[0] < threshold2 ? bestK[0] : -1);
}

/** PlummKernelSet::merge: amplitudes add; centers and widths keep the first two moments. */
DEVICE void plummMergeKernels(GLOBAL double* RESTRICT target, GLOBAL const double* RESTRICT source,
        const double* minima, const double* widths) {
    const double h1 = target[2*GRID_DIM], h2 = source[2*GRID_DIM], total = h1+h2;
    for (int i = 0; i < GRID_DIM; i++) {
        double c1 = target[i];
        const double c2 = source[i], s1 = target[GRID_DIM+i], s2 = source[GRID_DIM+i];
#ifdef GRID_PERIODIC
        c1 = c2+plummSetDifference(c1, c2, widths[i]);
#endif
        double c = (h1*c1+h2*c2)/total;
        const double ss = (h1/total)*s1*s1+(h2/total)*s2*s2+(h1/total)*(h2/total)*(c2-c1)*(c2-c1);
#ifdef GRID_PERIODIC
        c = minima[i]+plummFloorMod(c-minima[i], widths[i]);
#endif
        target[i] = c;
        target[GRID_DIM+i] = sqrt(fmax(ss, 1e-16));
    }
    target[2*GRID_DIM] = total;
}

DEVICE void plummPushDelta(GLOBAL double* RESTRICT deltas, int index, GLOBAL const double* RESTRICT row, double sign) {
    for (int i = 0; i < 2*GRID_DIM; i++)
        deltas[index*ROW+i] = row[i];
    deltas[index*ROW+2*GRID_DIM] = sign*row[2*GRID_DIM];
}

/**
 * PlummKernelSet::add with one work group; only thread 0 writes rows and deltas, except to close gaps.
 * With append, the deltas (and the size before the first add) of earlier adds are kept.
 */
DEVICE void plummAddKernelToSet(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT rows,
        GLOBAL double* RESTRICT deltas, GLOBAL int* RESTRICT counts, GLOBAL const double* RESTRICT newRow,
        double threshold2, int append, LOCAL_ARG double* bestQ, LOCAL_ARG int* bestK) {
    double minima[GRID_DIM], widths[GRID_DIM], point[GRID_DIM];
    plummSetGeometry(kdeAxes, minima, widths);
    int n = counts[0];
    const int base = (append ? counts[1] : 0), oldSize = (append ? counts[2] : n);
    for (int i = 0; i < GRID_DIM; i++)
        point[i] = newRow[i];
    int taker = (threshold2 > 0 && n > 0 ? plummNearestKernel(point, rows, n, -1, threshold2, widths, bestQ, bestK) : -1);
    if (taker < 0) {
        if (LOCAL_ID == 0) {
            for (int i = 0; i < ROW; i++)
                rows[n*ROW+i] = newRow[i];
            plummPushDelta(deltas, base, newRow, 1.0);
            counts[2] = oldSize;
            counts[0] = n+1;
            counts[1] = base+1;
        }
        return;
    }
    int numDeltas = base+2;
    if (LOCAL_ID == 0) {
        plummPushDelta(deltas, base, rows+taker*ROW, -1.0);
        plummMergeKernels(rows+taker*ROW, newRow, minima, widths);
        plummPushDelta(deltas, base+1, rows+taker*ROW, 1.0);
    }
    int giver = taker;
    while (true) {
        SYNC_THREADS;
        for (int i = 0; i < GRID_DIM; i++)
            point[i] = rows[giver*ROW+i];
        int taker2 = plummNearestKernel(point, rows, n, giver, threshold2, widths, bestQ, bestK);
        if (taker2 < 0)
            break;
        const int lower = min(taker2, giver), upper = max(taker2, giver);
        if (LOCAL_ID == 0) {
            // Replace the last (added) delta: the merged kernel is merged again.
            plummPushDelta(deltas, numDeltas-1, rows+taker2*ROW, -1.0);
            plummMergeKernels(rows+lower*ROW, rows+upper*ROW, minima, widths);
            plummPushDelta(deltas, numDeltas, rows+lower*ROW, 1.0);
        }
        numDeltas++;
        // Remove row upper, keeping the order, in tiles: all reads of a tile precede its writes.
        for (int start = upper; start < n-1; start += LOCAL_SIZE) {
            const int j = start+LOCAL_ID;
            double moved[ROW];
            SYNC_THREADS;
            if (j < n-1)
                for (int i = 0; i < ROW; i++)
                    moved[i] = rows[(j+1)*ROW+i];
            SYNC_THREADS;
            if (j < n-1)
                for (int i = 0; i < ROW; i++)
                    rows[j*ROW+i] = moved[i];
        }
        n--;
        giver = lower;
    }
    if (LOCAL_ID == 0) {
        counts[2] = oldSize;
        counts[0] = n;
        counts[1] = numDeltas;
    }
}

KERNEL void addKernelToSet(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT rows,
        GLOBAL double* RESTRICT deltas, GLOBAL int* RESTRICT counts, GLOBAL const double* RESTRICT newRow,
        double threshold2, int append) {
    LOCAL double bestQ[KERNEL_SET_BLOCK];
    LOCAL int bestK[KERNEL_SET_BLOCK];
    plummAddKernelToSet(kdeAxes, rows, deltas, counts, newRow, threshold2, append, bestQ, bestK);
}

/** Whether PlummKernelSet::normalization takes the full double sum. */
DEVICE bool plummFullNormalization(int n, int numDeltas, int oldSize, double oldNormalization, int forceFull) {
    const bool fewKernels = ((double) n*n < 3.0*n*numDeltas+2.0*numDeltas*numDeltas+100);
    return forceFull || oldSize == 0 || !(oldNormalization > 0) || numDeltas == 0 || fewKernels;
}

/**
 * Pair terms of the normalisation: the full double sum over kernels, or parts A
 * and B of the incremental update (each delta against each kernel). Each work
 * group writes one partial sum.
 */
DEVICE void plummNormalizationTerms(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT rows,
        GLOBAL const double* RESTRICT deltas, GLOBAL int* RESTRICT counts, GLOBAL double* RESTRICT partials,
        double cutoff2, double valueAtCutoff, int forceFull, double oldNormalization, LOCAL_ARG double* temp) {
    double minima[GRID_DIM], widths[GRID_DIM], point[GRID_DIM];
    plummSetGeometry(kdeAxes, minima, widths);
    const int n = counts[0], numDeltas = counts[1];
    const bool full = plummFullNormalization(n, numDeltas, counts[2], oldNormalization, forceFull);
    const mm_long numPairs = (mm_long) (full ? n : numDeltas)*n;
    double sum = 0;
    for (mm_long pair = GLOBAL_ID; pair < numPairs; pair += GLOBAL_SIZE) {
        const int outer = (int) (pair/n), k = (int) (pair%n);
        GLOBAL const double* kernel = rows+k*ROW;
        if (full) {
            for (int i = 0; i < GRID_DIM; i++)
                point[i] = rows[outer*ROW+i];
            const double q = plummSetDistance2(point, kernel, widths);
            if (q < cutoff2)
                sum += kernel[2*GRID_DIM]*(exp(-0.5*q)-valueAtCutoff);
        }
        else {
            GLOBAL const double* delta = deltas+outer*ROW;
            const double sign = (delta[2*GRID_DIM] >= 0 ? 1.0 : -1.0);
            for (int i = 0; i < GRID_DIM; i++)
                point[i] = kernel[i];
            double q = plummSetDistance2(point, delta, widths);
            if (q < cutoff2)
                sum += delta[2*GRID_DIM]*(exp(-0.5*q)-valueAtCutoff);
            for (int i = 0; i < GRID_DIM; i++)
                point[i] = delta[i];
            q = plummSetDistance2(point, kernel, widths);
            if (q < cutoff2)
                sum += sign*kernel[2*GRID_DIM]*(exp(-0.5*q)-valueAtCutoff);
        }
    }
    temp[LOCAL_ID] = sum;
    SYNC_THREADS;
    for (int step = LOCAL_SIZE/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step)
            temp[LOCAL_ID] += temp[LOCAL_ID+step];
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0)
        partials[GROUP_ID] = temp[0];
    if (GLOBAL_ID == 0)
        counts[3] = NUM_GROUPS;
}

KERNEL void normalizationTerms(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT rows,
        GLOBAL const double* RESTRICT deltas, GLOBAL int* RESTRICT counts, GLOBAL double* RESTRICT partials,
        double cutoff2, double valueAtCutoff, int forceFull, double oldNormalization) {
    LOCAL double temp[KERNEL_SET_BLOCK];
    plummNormalizationTerms(kdeAxes, rows, deltas, counts, partials, cutoff2, valueAtCutoff, forceFull,
                            oldNormalization, temp);
}

/** Zed from the partial sums, with part C of the incremental update; one thread. Sets *deltaSum. */
DEVICE double plummNormalizationZed(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT deltas,
        GLOBAL const int* RESTRICT counts, GLOBAL const double* RESTRICT partials, double cutoff2,
        double valueAtCutoff, int forceFull, double oldNormalization, double normalization, double oldZed,
        double* deltaSumOut) {
    double minima[GRID_DIM], widths[GRID_DIM], point[GRID_DIM];
    plummSetGeometry(kdeAxes, minima, widths);
    const int n = counts[0], numDeltas = counts[1], oldSize = counts[2];
    double sum = 0, deltaSum = 0;
    for (int g = 0; g < counts[3]; g++)
        sum += partials[g];
    for (int d = 0; d < numDeltas; d++)
        deltaSum += fabs(deltas[d*ROW+2*GRID_DIM]);
    double zed;
    if (n == 0 || !(normalization > 0))
        zed = 1.0;
    else if (plummFullNormalization(n, numDeltas, oldSize, oldNormalization, forceFull))
        zed = sum/normalization/n;
    else {
        for (int d = 0; d < numDeltas; d++) {
            const double sign = (deltas[d*ROW+2*GRID_DIM] >= 0 ? 1.0 : -1.0);
            for (int i = 0; i < GRID_DIM; i++)
                point[i] = deltas[d*ROW+i];
            for (int e = 0; e < numDeltas; e++) {
                const double q = plummSetDistance2(point, deltas+e*ROW, widths);
                if (q < cutoff2)
                    sum -= sign*deltas[e*ROW+2*GRID_DIM]*(exp(-0.5*q)-valueAtCutoff);
            }
        }
        zed = (oldZed*oldNormalization*oldSize+sum)/normalization/n;
    }
    *deltaSumOut = deltaSum;
    return zed;
}

KERNEL void finalizeNormalization(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT deltas,
        GLOBAL const int* RESTRICT counts, GLOBAL const double* RESTRICT partials, GLOBAL double* RESTRICT result,
        double cutoff2, double valueAtCutoff, int forceFull, double oldNormalization, double normalization,
        double oldZed) {
    if (GLOBAL_ID != 0)
        return;
    double deltaSum;
    result[0] = plummNormalizationZed(kdeAxes, deltas, counts, partials, cutoff2, valueAtCutoff, forceFull,
                                      oldNormalization, normalization, oldZed, &deltaSum);
    result[1] = counts[0];
    result[2] = counts[1];
    result[3] = deltaSum;
}

/** plummKernelBoxes for device kernel rows; one thread per kernel and axis. */
DEVICE void plummKernelBoxesFromRows(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT rows,
        GLOBAL int* RESTRICT boxes, int numKernels, double cutoff2) {
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int offsets[3] = {0, GRID_SIZE_X, GRID_SIZE_X+GRID_SIZE_Y};
    for (int index = GLOBAL_ID; index < numKernels*GRID_DIM; index += GLOBAL_SIZE) {
        const int k = index/GRID_DIM, i = index%GRID_DIM;
        const double minimum = kdeAxes[offsets[i]], maximum = kdeAxes[offsets[i]+sizes[i]-1];
        const double spacing = (maximum-minimum)/(sizes[i]-1);
        const double reach = sqrt(cutoff2)*rows[k*ROW+GRID_DIM+i];
        double lo = floor((rows[k*ROW+i]-reach-minimum)/spacing)-2;
        double hi = ceil((rows[k*ROW+i]+reach-minimum)/spacing)+2;
        lo = fmax(lo, -2.0*sizes[i]);
        hi = fmin(hi, 3.0*sizes[i]);
#ifndef GRID_PERIODIC
        lo = fmax(lo, 0.0);
        hi = fmin(hi, sizes[i]-1.0);
#endif
        boxes[2*index] = (int) lo;
        boxes[2*index+1] = (int) hi;
    }
}

KERNEL void kernelBoxesFromRows(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT rows,
        GLOBAL int* RESTRICT boxes, int numKernels, double cutoff2) {
    plummKernelBoxesFromRows(kdeAxes, rows, boxes, numKernels, cutoff2);
}
)";

// The scalar deposition logic shared with the Reference platform, stringified.
#define PLUMM_SOURCE(...) #__VA_ARGS__
static const char* depositionLogicSource =
#include "PlummDepositionLogic.inc"
;
#undef PLUMM_SOURCE

#define PLUMM_SOURCE(...) #__VA_ARGS__
static const char* opesLogicSource =
#include "PlummOPESLogic.inc"
;
#undef PLUMM_SOURCE
static const char* directOPESSource = R"(
/**
 * The direct OPES bias (plummOPESBias) with one work group of KERNEL_SET_BLOCK threads: each thread sums a strided
 * share of the kernels, then a fixed-order tree reduction combines them, so the result is deterministic. A single
 * thread walking every kernel made each step cost O(number of kernels) of serial FP64 work.
 */
KERNEL void computeDirectOPES(GLOBAL const double* raw, GLOBAL const double* axes,
        GLOBAL const double* rows, GLOBAL double* derivatives, GLOBAL mixed* energyBuffer,
        int includeEnergy, GLOBAL double* biasValue, GLOBAL const int* counts,
        GLOBAL const double* settings, GLOBAL const double* P, GLOBAL const double* S) {
    LOCAL double sums[4*KERNEL_SET_BLOCK];
    double parameters[5], widths[3], values[3];
    for (int i = 0; i < 5; i++) parameters[i] = settings[i];
    if (P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_OPES || P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_OPES_EXPLORE) {
        double norm = (P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_OPES_EXPLORE ? 1+S[PLUMM_S_COUNT] : S[PLUMM_S_SUM_WEIGHTS]);
        parameters[0] = norm*S[PLUMM_S_ZED];
        parameters[1] = P[PLUMM_P_PREFACTOR]*P[PLUMM_P_KT];
        parameters[2] = P[PLUMM_P_EPSILON];
        parameters[3] = P[PLUMM_P_CUTOFF2];
        parameters[4] = P[PLUMM_P_VALUE_AT_CUTOFF];
    }
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    int offset = 0;
    for (int i = 0; i < GRID_DIM; i++) {
        widths[i] = axes[offset+sizes[i]-1]-axes[offset];
        offset += sizes[i];
        values[i] = raw[i];
    }
    // The per-kernel terms of plummOPESBias, summed over this thread's kernels.
    double probability = 0.0, derivs[3] = {0.0, 0.0, 0.0};
    const int count = counts[0];
    for (int k = LOCAL_ID; k < count; k += LOCAL_SIZE) {
        GLOBAL const double* kernel = rows+k*(2*GRID_DIM+1);
        double delta[3], q = 0.0;
        for (int i = 0; i < GRID_DIM; i++) {
            delta[i] = values[i]-kernel[i];
#ifdef GRID_PERIODIC
            delta[i] -= widths[i]*floor(delta[i]/widths[i]+0.5);
#endif
            q += (delta[i]/kernel[GRID_DIM+i])*(delta[i]/kernel[GRID_DIM+i]);
        }
        if (q >= parameters[3]) continue;
        const double value = kernel[2*GRID_DIM]*(exp(-0.5*q)-parameters[4]);
        probability += value;
        for (int i = 0; i < GRID_DIM; i++)
            derivs[i] -= delta[i]/(kernel[GRID_DIM+i]*kernel[GRID_DIM+i])*value;
    }
    sums[LOCAL_ID] = probability;
    for (int i = 0; i < 3; i++)
        sums[(i+1)*KERNEL_SET_BLOCK+LOCAL_ID] = derivs[i];
    SYNC_THREADS;
    for (int step = KERNEL_SET_BLOCK/2; step > 0; step >>= 1) {
        if (LOCAL_ID < step)
            for (int j = 0; j < 4; j++)
                sums[j*KERNEL_SET_BLOCK+LOCAL_ID] += sums[j*KERNEL_SET_BLOCK+LOCAL_ID+step];
        SYNC_THREADS;
    }
    if (LOCAL_ID != 0) return;
    probability = sums[0];
    const double denominator = probability+parameters[0]*parameters[2];
    for (int i = 0; i < GRID_DIM; i++) derivatives[i] = sums[(i+1)*KERNEL_SET_BLOCK]*(parameters[1]/denominator);
    const double energy = parameters[1]*log(probability/parameters[0]+parameters[2]);
    if (includeEnergy) energyBuffer[0] += (mixed) energy;
    biasValue[0] = energy;
}
)";

// The extended-system (eABF) logic shared with the Reference platform, stringified.
#define PLUMM_SOURCE(...) #__VA_ARGS__
static const char* extendedLogicSource =
#include "PlummExtendedLogic.inc"
;
#undef PLUMM_SOURCE

/** Extended-system ABF (PlummExtendedLogic.inc): process the step if due, then dV/ds of the spring. One thread. */
static const char* extendedSource = R"(
KERNEL void extendedSystem(GLOBAL const double* RESTRICT rawValues, GLOBAL const double* RESTRICT P,
        GLOBAL double* RESTRICT S, GLOBAL double* RESTRICT abfCounts, GLOBAL double* RESTRICT abfSums,
        GLOBAL double* RESTRICT czarCounts, GLOBAL double* RESTRICT czarSums, GLOBAL double* RESTRICT dVds,
        GLOBAL mixed* RESTRICT energyBuffer, int numCVs, int process, int includeEnergy, mm_ulong seed,
        mm_ulong step) {
    if (GLOBAL_ID != 0)
        return;
    double values[3] = {0, 0, 0};
    plummExtendedValues(P, rawValues, values);
    if (process)
        plummExtendedStep(P, S, abfCounts, abfSums, czarCounts, czarSums, values, seed, step);
    const double energy = plummExtendedSpring(P, S, values, dVds, numCVs);
    if (includeEnergy)
        energyBuffer[0] += (mixed) energy;
}
)";

/**
 * Device-resident deposition: prepare (one thread, PlummDepositionLogic.inc)
 * at the first evaluation of a due step, then commit through the same kernel
 * set, density and spline code as host-driven deposition, with every launch
 * reading its parameters and the skip flag from device memory.
 */
static const char* depositionSource = R"(
DEVICE void plummDepositionGeometry(GLOBAL const double* RESTRICT kdeAxes, double* geometry) {
    const int sizes[3] = {GRID_SIZE_X, GRID_SIZE_Y, GRID_SIZE_Z};
    const int offsets[3] = {0, GRID_SIZE_X, GRID_SIZE_X+GRID_SIZE_Y};
    for (int i = 0; i < GRID_DIM; i++) {
        geometry[i] = kdeAxes[offsets[i]];
        geometry[3+i] = kdeAxes[offsets[i]+sizes[i]-1];
        geometry[6+i] = (geometry[3+i]-geometry[i])/(sizes[i]-1);
    }
}

KERNEL void prepareDeposition(GLOBAL const double* RESTRICT P, GLOBAL double* RESTRICT S,
        GLOBAL const double* RESTRICT rawValues, GLOBAL const double* RESTRICT biasValue, GLOBAL double* RESTRICT m2,
        GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT excluded, GLOBAL double* RESTRICT records,
        GLOBAL double* RESTRICT row, int recordIndex, double count) {
    if (GLOBAL_ID != 0)
        return;
    double geometry[9];
    plummDepositionGeometry(kdeAxes, geometry);
    GLOBAL double* record = records+recordIndex*PLUMM_R_SIZE;
    for (int i = 0; i < PLUMM_R_SIZE; i++)
        record[i] = 0;
#ifdef GRID_PERIODIC
    const int periodic = 1;
#else
    const int periodic = 0;
#endif
    if (P[PLUMM_P_TYPE] == PLUMM_DEPOSIT_METAD)
        plummPrepareMetad(P, S, rawValues, biasValue[0], geometry, GRID_DIM, periodic, record, row);
    else
        plummPrepareOPES(P, S, rawValues, biasValue[0], m2, count, geometry, GRID_DIM, periodic, excluded, record,
                         row);
}

KERNEL void addKernelDeposited(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT rows,
        GLOBAL double* RESTRICT deltas, GLOBAL int* RESTRICT counts, GLOBAL const double* RESTRICT row,
        GLOBAL const double* RESTRICT P, GLOBAL const double* RESTRICT S) {
    LOCAL double bestQ[KERNEL_SET_BLOCK];
    LOCAL int bestK[KERNEL_SET_BLOCK];
    if (S[PLUMM_S_SKIP] != 0)
        return;
    plummAddKernelToSet(kdeAxes, rows, deltas, counts, row, P[PLUMM_P_THRESHOLD2], 0, bestQ, bestK);
}

/** stage 0: Zed as _updateZn; stage 1: the full sum, only if stage 0 gave an invalid Zed. */
KERNEL void normalizationTermsDeposited(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT rows,
        GLOBAL const double* RESTRICT deltas, GLOBAL int* RESTRICT counts, GLOBAL double* RESTRICT partials,
        GLOBAL const double* RESTRICT P, GLOBAL const double* RESTRICT S, int stage) {
    LOCAL double temp[KERNEL_SET_BLOCK];
    if (S[PLUMM_S_SKIP] != 0 || (stage == 1 && S[PLUMM_S_NEED_FULL] == 0))
        return;
    plummNormalizationTerms(kdeAxes, rows, deltas, counts, partials, P[PLUMM_P_CUTOFF2], P[PLUMM_P_VALUE_AT_CUTOFF],
                            stage, S[PLUMM_S_OLD_NORMALIZATION], temp);
}

KERNEL void finalizeDeposited(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT deltas,
        GLOBAL const int* RESTRICT counts, GLOBAL const double* RESTRICT partials, GLOBAL const double* RESTRICT P,
        GLOBAL double* RESTRICT S, GLOBAL double* RESTRICT records, int recordIndex, int stage) {
    if (GLOBAL_ID != 0 || S[PLUMM_S_SKIP] != 0 || (stage == 1 && S[PLUMM_S_NEED_FULL] == 0))
        return;
    double deltaSum;
    const double zed = plummNormalizationZed(kdeAxes, deltas, counts, partials, P[PLUMM_P_CUTOFF2],
        P[PLUMM_P_VALUE_AT_CUTOFF], stage, S[PLUMM_S_OLD_NORMALIZATION], S[PLUMM_S_NORMALIZATION], S[PLUMM_S_OLD_ZED],
        &deltaSum);
    if (stage == 0 && !(isfinite(zed) && zed > 0)) {
        S[PLUMM_S_NEED_FULL] = 1;
        return;
    }
    S[PLUMM_S_NEED_FULL] = 0;
    plummDecideGrid(P, S, records+recordIndex*PLUMM_R_SIZE, zed, counts[0], counts[1], deltaSum);
}

KERNEL void kernelBoxesDeposited(GLOBAL const double* RESTRICT kdeAxes, GLOBAL const double* RESTRICT rows,
        GLOBAL const double* RESTRICT deltas, GLOBAL const int* RESTRICT counts, GLOBAL int* RESTRICT boxes,
        GLOBAL const double* RESTRICT P, GLOBAL const double* RESTRICT S) {
    if (S[PLUMM_S_SKIP] != 0)
        return;
    const bool useDelta = (S[PLUMM_S_USE_DELTA] != 0);
    plummKernelBoxesFromRows(kdeAxes, useDelta ? deltas : rows, boxes, counts[useDelta ? 1 : 0], P[PLUMM_P_CUTOFF2]);
}

/** Incremental (deltas, clamped at zero) or full (the whole set, reset) accumulation, as decided. */
KERNEL void accumulateKDEDeposited(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT probability,
        GLOBAL const double* RESTRICT rows, GLOBAL const double* RESTRICT deltas, GLOBAL const int* RESTRICT counts,
        GLOBAL const int* RESTRICT boxes, GLOBAL const double* RESTRICT P, GLOBAL const double* RESTRICT S,
        GLOBAL double* RESTRICT probabilityLow, GLOBAL double* RESTRICT maxPartials) {
    LOCAL double temp[KDE_BLOCK];
    if (S[PLUMM_S_SKIP] != 0)
        return;
    const bool useDelta = (S[PLUMM_S_USE_DELTA] != 0);
    plummAccumulateKDE(kdeAxes, probability, useDelta ? deltas : rows, boxes, counts[useDelta ? 1 : 0],
                       useDelta ? 0 : 1, useDelta ? 1 : 0, P[PLUMM_P_CUTOFF2], P[PLUMM_P_VALUE_AT_CUTOFF],
                       probabilityLow, maxPartials, temp);
}

KERNEL void biasFromProbabilityDeposited(GLOBAL const double* RESTRICT probability, GLOBAL double* RESTRICT data,
        GLOBAL const double* RESTRICT P, GLOBAL const double* RESTRICT S) {
    if (S[PLUMM_S_SKIP] != 0)
        return;
    plummBiasFromProbability(probability, data, S[PLUMM_S_NORMALIZATION]*S[PLUMM_S_ZED], P[PLUMM_P_PREFACTOR]*P[PLUMM_P_KT],
                             P[PLUMM_P_EPSILON]);
}

KERNEL void addHillDeposited(GLOBAL const double* RESTRICT kdeAxes, GLOBAL double* RESTRICT data,
        GLOBAL const double* RESTRICT row, GLOBAL const double* RESTRICT P, GLOBAL const double* RESTRICT S) {
    if (S[PLUMM_S_SKIP] != 0)
        return;
    double c[3] = {0, 0, 0}, sigma[3] = {1, 1, 1};
    for (int i = 0; i < GRID_DIM; i++) {
        c[i] = row[i];
        sigma[i] = row[GRID_DIM+i];
    }
    plummAddHill(kdeAxes, data, c[0], c[1], c[2], sigma[0], sigma[1], sigma[2], row[2*GRID_DIM], P[PLUMM_P_CUTOFF2],
                 P[PLUMM_P_VALUE_AT_CUTOFF], P[PLUMM_P_STRETCH]);
}

/** Probability bookkeeping with the new max(P); marks the deposition committed. */
KERNEL void finishDeposition(GLOBAL const double* RESTRICT P, GLOBAL double* RESTRICT S,
        GLOBAL const double* RESTRICT probabilityMax) {
    if (GLOBAL_ID != 0 || S[PLUMM_S_SKIP] != 0)
        return;
    if (P[PLUMM_P_TYPE] != PLUMM_DEPOSIT_METAD)
        plummFinishGrid(S, probabilityMax[0]);
    S[PLUMM_S_SKIP] = 1;
}
)";

/**
 * Pair sum PAIRK (CustomNonbondedForce semantics): a grid-stride loop over the
 * group1 x group2 pairs, then the excluded pairs, which are subtracted. Pairs
 * appearing in both orders count once (lower original index first); self pairs
 * are skipped. Each block writes a partial sum (count last); unit forces
 * accumulate as 64-bit fixed point. PAIR_CODE computes PAIR_E and PAIR_DE.
 */
static const char* pairSumTemplate = R"(
DEVICE void plummPairExpressionPAIRK(double r, double* energy, double* derivative) {
    double PAIR_E, PAIR_DE;
    PAIR_CODE
    *energy = PAIR_E;
    *derivative = PAIR_DE;
}

KERNEL void computePairSumPAIRK(GLOBAL const real4* RESTRICT posq,
#ifdef PLUMM_MIXED
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        GLOBAL const int* RESTRICT particles, GLOBAL const int* RESTRICT original, GLOBAL const int* RESTRICT inOther,
        GLOBAL const int* RESTRICT exclusions, GLOBAL double* RESTRICT partials, GLOBAL mm_ulong* RESTRICT pairForces,
        int withForces, double ax, double bx, double by, double cx, double cy, double cz) {
    LOCAL volatile double temp[PLUMM_RMSD_BLOCK];
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
    const int start1 = PAIR_START1, n1 = PAIR_N1, start2 = PAIR_START2, n2 = PAIR_N2;
    const mm_long numPairs = (mm_long) n1*n2, total = numPairs+PAIR_NUM_EXCLUSIONS;
    double sum = 0;
    for (mm_long item = GLOBAL_ID; item < total; item += GLOBAL_SIZE) {
        int p, q;
        double sign = 1;
        if (item < numPairs) {
            p = start1+(int) (item/n2);
            q = start2+(int) (item%n2);
            const int x = original[p], y = original[q];
            if (x == y || (inOther[p] && inOther[q] && x > y))
                continue;
        }
        else {
            const int e = (int) (item-numPairs);
            p = exclusions[2*(PAIR_EXCLUSION_START+e)];
            q = exclusions[2*(PAIR_EXCLUSION_START+e)+1];
            sign = -1;
        }
        double a[3], b[3], d[3];
        PLUMM_LOAD(particles[p], a);
        PLUMM_LOAD(particles[q], b);
        plummDelta(b, a, PAIR_PBC, box, d);
        const double r2 = plummDot(d, d);
        if (r2 >= PAIR_CUTOFF*PAIR_CUTOFF)
            continue;
        const double r = sqrt(r2);
        double energy, dEdr;
        plummPairExpressionPAIRK(r, &energy, &dEdr);
        if (PAIR_SWITCHING > 0 && r > PAIR_SWITCHING) {
            const double t = (r-PAIR_SWITCHING)/(PAIR_CUTOFF-PAIR_SWITCHING);
            const double value = 1+t*t*t*(-10+t*(15-t*6));
            const double slope = t*t*(-30+t*(60-t*30))/(PAIR_CUTOFF-PAIR_SWITCHING);
            dEdr = dEdr*value+energy*slope;
            energy *= value;
        }
        sum += sign*energy;
        if (withForces && r > 0)
            for (int k = 0; k < 3; k++) {
                const mm_long g = (mm_long) (sign*d[k]*dEdr/r*0x100000000);
                ATOMIC_ADD(&pairForces[3*p+k], (mm_ulong) g);
                ATOMIC_ADD(&pairForces[3*q+k], (mm_ulong) (-g));
            }
    }
    sum = plummReduce(sum, temp);
    if (LOCAL_ID == 0)
        partials[PAIR_PARTIALS+GROUP_ID] = sum;
    if (GLOBAL_ID == 0)
        partials[PAIR_PARTIALS+PAIR_STRIDE-1] = NUM_GROUPS;
}
)";

class CommonCalcCVBiasKernel::ForceInfo : public ComputeForceInfo {
public:
    explicit ForceInfo(const CVBiasForce& force) {
        // Each CV's atoms stay in one image (a centroid group each); pair sums use the minimum image per pair
        // and are not grouped, which would merge, e.g., a protein with all its solvent for reordering.
        for (int i = 0; i < force.getNumCVs(); i++) {
            vector<int> atoms = force.getCVAtoms(i);
            const int type = force.getCVType(i), split = force.getCVGroupSplit(i);
            // A periodic switching sum depends only on minimum images (its centres are rebuilt from the steps
            // between members), and the reorder listener follows atoms that move: its atoms, often a whole
            // solvent, stay free to reorder, which keeps the nonbonded kernels' locality.
            if (type == CVBiasForce::SwitchingSum && force.getCVUsesPeriodicBoundaryConditions(i))
                continue;
            if (type == CVBiasForce::FrameCV && force.getCVUsesPeriodicBoundaryConditions(i) &&
                    force.getFrameTerms(i).framePbc && (force.getFrameTerms(i).pointPbc ||
                                                        force.getFrameTerms(i).pointMembers.size() < 2))
                continue;
            tracked.insert(atoms.begin(), atoms.end());
            if (type == CVBiasForce::PairSum || type == CVBiasForce::SwitchingSum || type == CVBiasForce::FrameCV)
                continue;
            if (type == CVBiasForce::CentroidDistance) {
                groups.push_back(vector<int>(atoms.begin(), atoms.begin()+split));
                groups.push_back(vector<int>(atoms.begin()+split, atoms.end()));
            }
            else
                groups.push_back(atoms);
        }
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        return particle1 == particle2 || (tracked.count(particle1) == 0 && tracked.count(particle2) == 0);
    }
    int getNumParticleGroups() {
        return groups.size();
    }
    void getParticlesInGroup(int index, vector<int>& particles) {
        particles = groups[index];
    }
    bool areGroupsIdentical(int group1, int group2) {
        return group1 == group2;
    }
private:
    vector<vector<int> > groups;
    set<int> tracked;
};

class CommonCalcCVBiasKernel::ReorderListener : public ComputeContext::ReorderListener {
public:
    explicit ReorderListener(CommonCalcCVBiasKernel& owner) : owner(owner) {
    }
    void execute() {
        owner.updateAtomOrder();
    }
private:
    CommonCalcCVBiasKernel& owner;
};

void CommonCalcCVBiasKernel::initialize(const System& system, const CVBiasForce& force) {
    if (!cc.getSupportsDoublePrecision())
        throw OpenMMException("CVBiasForce requires a device with double precision support");
    ContextSelector selector(cc);
    this->force = &force;
    const char* overlap = getenv("PLUMM_OVERLAP");
    if (overlap && string(overlap) != "0" && string(overlap) != "1")
        throw OpenMMException("PLUMM_OVERLAP must be 0 or 1");
    if (!overlap || string(overlap) == "1")
        sideQueue = PlummSideQueue::of(cc, createQueue);
    numCVs = force.getNumCVs();
    hasBias = force.hasBiasGrid();
    hasExpression = force.hasBiasExpression();
    vector<int> infoVec, startVec = {0}, rmsdVec, particleCVVec;
    vector<double> periodicVec, referenceVec, referenceSumVec;
    for (int i = 0; i < numCVs; i++) {
        vector<int> cvAtoms = force.getCVAtoms(i);
        int type = force.getCVType(i);
        if (type == CVBiasForce::RMSD) {
            double sumSquared;
            for (const Vec3& r : plummCenterReference(force.getRMSDReferencePositions(i), sumSquared))
                referenceVec.insert(referenceVec.end(), {r[0], r[1], r[2]});
            referenceSumVec.push_back(sumSquared);
            originalRMSDParticles.insert(originalRMSDParticles.end(), cvAtoms.begin(), cvAtoms.end());
            particleCVVec.resize(originalRMSDParticles.size(), i);
            startVec.push_back(originalRMSDParticles.size());
            rmsdVec.push_back(i);
        }
        else
            numSimple++;
        cvAtoms.resize(4, cvAtoms[0]);
        originalAtoms.insert(originalAtoms.end(), cvAtoms.begin(), cvAtoms.end());
        infoVec.push_back(type);
        infoVec.push_back(force.getCVUsesPeriodicBoundaryConditions(i) ? 1 : 0);
        // CVPack torsions are periodic on [-pi, pi); distances and RMSD are not periodic.
        periodicVec.push_back(type == CVBiasForce::Torsion ? 1.0 : 0.0);
        periodicVec.push_back(type == CVBiasForce::Torsion ? -M_PI : 0.0);
        periodicVec.push_back(type == CVBiasForce::Torsion ? 2*M_PI : 0.0);
    }
    numRMSD = rmsdVec.size();
    atoms.initialize<int>(cc, 4*numCVs, "plummAtoms");
    cvInfo.initialize<int>(cc, 2*numCVs, "plummCVInfo");
    periodicInfo.initialize<double>(cc, 3*numCVs, "plummPeriodicInfo");
    rawValues.initialize<double>(cc, numCVs, "plummRawValues");
    unitForces.initialize<double>(cc, 12*numCVs, "plummUnitForces");
    mean.initialize<double>(cc, numCVs, "plummMean");
    m2.initialize<double>(cc, numCVs, "plummM2");
    values.initialize<double>(cc, numCVs, "plummValues");
    cvInfo.upload(infoVec);
    periodicInfo.upload(periodicVec);
    vector<double> zeros(numCVs, 0.0);
    for (ComputeArray* array : {&rawValues, &mean, &m2, &values})
        array->upload(zeros);
    unitForces.upload(vector<double>(12*numCVs, 0.0));
    // Arrays need at least one element even when unused.
    int numParticles = max<int>(1, originalRMSDParticles.size());
    rmsdParticles.initialize<int>(cc, numParticles, "plummRMSDParticles");
    rmsdParticleCV.initialize<int>(cc, numParticles, "plummRMSDParticleCV");
    rmsdStart.initialize<int>(cc, startVec.size(), "plummRMSDStart");
    rmsdCV.initialize<int>(cc, max(1, numRMSD), "plummRMSDCV");
    rmsdReference.initialize<double>(cc, 3*numParticles, "plummRMSDReference");
    rmsdReferenceSum.initialize<double>(cc, max(1, numRMSD), "plummRMSDReferenceSum");
    rmsdForces.initialize<double>(cc, 3*numParticles, "plummRMSDForces");
    rmsdStart.upload(startVec);
    if (numRMSD > 0) {
        rmsdParticleCV.upload(particleCVVec);
        rmsdCV.upload(rmsdVec);
        rmsdReference.upload(referenceVec);
        rmsdReferenceSum.upload(referenceSumVec);
    }
    // Group CVs (radius of gyration, centroid distance): entries in CV order, info per CV.
    vector<int> groupInfoVec, groupCVVec, pairCVVec, pairOriginalVec, pairInOtherVec, pairExclusionVec;
    vector<double> groupWeightVec, groupExtraVec;
    vector<int> switchingPairVec, switchingPairSwitchVec, switchingCenterInfoVec, switchingMemberVec;
    vector<int> switchingMemberCenterVec;
    vector<double> switchingPairTermVec, switchingParameterVec, switchingMemberWeightVec;
    vector<int> frameInfoVec, frameCoordinationVec;
    vector<double> frameConstantVec, frameSwitchVec;
    for (int i = 0; i < numCVs; i++) {
        const int type = force.getCVType(i);
        const vector<int> cvAtoms = force.getCVAtoms(i);
        if (type == CVBiasForce::RadiusOfGyration || type == CVBiasForce::CentroidDistance) {
            const int begin = originalGroupParticles.size();
            const int split = (type == CVBiasForce::CentroidDistance ? begin+force.getCVGroupSplit(i) : begin+cvAtoms.size());
            const double flag = (type == CVBiasForce::RadiusOfGyration ? force.getCVParameters(i)[0] :
                                 (force.getCVUsesPeriodicBoundaryConditions(i) ? 1 : 0));
            originalGroupParticles.insert(originalGroupParticles.end(), cvAtoms.begin(), cvAtoms.end());
            groupCVVec.resize(originalGroupParticles.size(), i);
            if (type == CVBiasForce::CentroidDistance)
                groupWeightVec.insert(groupWeightVec.end(), force.getCVWeights(i).begin(), force.getCVWeights(i).end());
            else
                groupWeightVec.resize(originalGroupParticles.size(), 1.0);
            groupInfoVec.insert(groupInfoVec.end(), {begin, split, (int) originalGroupParticles.size(), i, type,
                                                     (int) flag});
            groupExtraVec.resize(4*originalGroupParticles.size(), 0.0);
            numGroupCVs++;
        }
        else if (type == CVBiasForce::PlumedRMSD) {
            const PlummPlumedRMSD rmsd = plummPreparePlumedRMSD(force, i);
            const int begin = originalGroupParticles.size();
            originalGroupParticles.insert(originalGroupParticles.end(), cvAtoms.begin(), cvAtoms.end());
            groupCVVec.resize(originalGroupParticles.size(), i);
            groupWeightVec.insert(groupWeightVec.end(), rmsd.align.begin(), rmsd.align.end());
            for (int j = 0; j < (int) cvAtoms.size(); j++)
                groupExtraVec.insert(groupExtraVec.end(), {rmsd.reference[j][0], rmsd.reference[j][1],
                                                           rmsd.reference[j][2], rmsd.displace[j]});
            const int flag = (rmsd.optimal ? 1 : 0)+(rmsd.squared ? 2 : 0)+(rmsd.equal ? 4 : 0)+(rmsd.pbc ? 8 : 0);
            groupInfoVec.insert(groupInfoVec.end(), {begin, (int) originalGroupParticles.size(),
                                                     (int) originalGroupParticles.size(), i, type, flag});
            numGroupCVs++;
        }
        else if (type == CVBiasForce::PairSum) {
            PairSumCV pairCV;
            pairCV.cv = i;
            const int split = force.getCVGroupSplit(i);
            pairCV.start1 = originalPairParticles.size();
            pairCV.n1 = split;
            pairCV.start2 = pairCV.start1+split;
            pairCV.n2 = cvAtoms.size()-split;
            set<int> group1(cvAtoms.begin(), cvAtoms.begin()+split), group2(cvAtoms.begin()+split, cvAtoms.end());
            map<int, int> entry1, entry2;
            for (int j = 0; j < (int) cvAtoms.size(); j++) {
                const int atom = cvAtoms[j];
                originalPairParticles.push_back(atom);
                pairOriginalVec.push_back(atom);
                pairInOtherVec.push_back(j < split ? (int) group2.count(atom) : (int) group1.count(atom));
                (j < split ? entry1 : entry2)[atom] = pairCV.start1+j;
            }
            pairCVVec.resize(originalPairParticles.size(), i);
            // Excluded pairs that the pair loop counts, once each, in the order it counts them.
            set<pair<int, int> > excluded;
            for (const pair<int, int>& e : force.getCVExclusions(i))
                if (e.first != e.second)
                    excluded.insert(make_pair(min(e.first, e.second), max(e.first, e.second)));
            pairCV.exclusionStart = pairExclusionVec.size()/2;
            for (const pair<int, int>& e : excluded) {
                const int x = e.first, y = e.second;
                const bool forward = group1.count(x) && group2.count(y), backward = group1.count(y) && group2.count(x);
                if (forward)
                    pairExclusionVec.insert(pairExclusionVec.end(), {entry1[x], entry2[y]});
                else if (backward)
                    pairExclusionVec.insert(pairExclusionVec.end(), {entry1[y], entry2[x]});
            }
            pairCV.numExclusions = pairExclusionVec.size()/2-pairCV.exclusionStart;
            pairSumCVs.push_back(pairCV);
        }
        else if (type == CVBiasForce::SwitchingSum) {
            const PlummSwitchingSum prepared = plummPrepareSwitchingSum(force, i);
            const CVBiasForce::SwitchingTerms& terms = prepared.terms;
            const int base = originalPairParticles.size(), centerBase = switchingCenterInfoVec.size()/3;
            const int switchBase = switchingParameterVec.size()/PLUMM_SWITCH_SIZE;
            const bool usePbc = force.getCVUsesPeriodicBoundaryConditions(i);
            for (int atom : cvAtoms) {
                originalPairParticles.push_back(atom);
                pairOriginalVec.push_back(atom);
                pairInOtherVec.push_back(0);
            }
            pairCVVec.resize(originalPairParticles.size(), i);
            for (int c = 0; c+1 < (int) terms.centerStarts.size(); c++) {
                const int start = switchingMemberVec.size();
                for (int j = terms.centerStarts[c]; j < terms.centerStarts[c+1]; j++) {
                    switchingMemberVec.push_back(base+terms.centerMembers[j]);
                    switchingMemberWeightVec.push_back(terms.centerWeights[j]);
                    switchingMemberCenterVec.push_back(centerBase+c);
                }
                switchingCenterInfoVec.insert(switchingCenterInfoVec.end(),
                                              {start, (int) switchingMemberVec.size(), usePbc ? 1 : 0});
            }
            SwitchingCV switching;
            switching.cv = i;
            switching.pairStart = switchingPairSwitchVec.size();
            switching.numPairs = terms.pairSwitches.size();
            bool commonA = switching.numPairs > 1;
            for (int k = 1; k < switching.numPairs && commonA; k++)
                commonA = (terms.pairs[2*k] == terms.pairs[0]);
            switching.flags = (usePbc ? 1 : 0)+(terms.squaredDistance ? 2 : 0)+(terms.cmdist ? 4 : 0)+(commonA ? 8 : 0);
            for (int k = 0; k < switching.numPairs; k++) {
                for (int e = 0; e < 2; e++) {
                    const int code = terms.pairs[2*k+e];
                    switchingPairVec.push_back(code >= 0 ? base+code : -(centerBase-code-1)-1);
                }
                switchingPairSwitchVec.push_back(switchBase+terms.pairSwitches[k]);
                switchingPairTermVec.insert(switchingPairTermVec.end(), {terms.pairWeights[k], terms.pairReferences[k]});
            }
            switchingParameterVec.insert(switchingParameterVec.end(), prepared.switches.begin(), prepared.switches.end());
            switchingCVs.push_back(switching);
        }
        else if (type == CVBiasForce::FrameCV) {
            const PlummFrameCV prepared = plummPrepareFrameCV(force, i);
            const CVBiasForce::FrameTerms& terms = prepared.terms;
            const int start = originalGroupParticles.size(), n = terms.frameAtoms;
            for (int j = 0; j < n; j++) {
                originalGroupParticles.push_back(cvAtoms[j]);
                const Vec3& r = prepared.reference[j];
                groupExtraVec.insert(groupExtraVec.end(), {r[0], r[1], r[2], prepared.weights[j]});
            }
            const int pointStart = originalGroupParticles.size();
            for (int j = 0; j < (int) terms.pointMembers.size(); j++) {
                originalGroupParticles.push_back(cvAtoms[terms.pointMembers[j]]);
                groupExtraVec.insert(groupExtraVec.end(), {0.0, 0.0, 0.0, prepared.pointWeights[j]});
            }
            groupCVVec.resize(originalGroupParticles.size(), i);
            groupWeightVec.resize(originalGroupParticles.size(), 0.0);
            FrameCV frame;
            frame.cv = i;
            frame.mode = terms.mode;
            frame.pairStart = originalPairParticles.size();
            frame.numPairs = 0;
            if (terms.mode == 1) {
                for (int j : terms.partners) {
                    originalPairParticles.push_back(cvAtoms[j]);
                    pairOriginalVec.push_back(cvAtoms[j]);
                    pairInOtherVec.push_back(0);
                }
                pairCVVec.resize(originalPairParticles.size(), i);
                frame.numPairs = terms.partners.size();
                frameSwitchVec.insert(frameSwitchVec.end(), prepared.switching.begin(), prepared.switching.end());
                frameCoordinationVec.push_back(frameCVs.size());
            }
            const bool usePbc = force.getCVUsesPeriodicBoundaryConditions(i);
            const int flags = (terms.framePbc ? 1 : 0)+(usePbc ? 2 : 0)+(terms.pointPbc ? 4 : 0);
            int expression = 0;
            for (const FrameCV& other : frameCVs)
                expression += (other.mode == 0 ? 1 : 0);
            frameInfoVec.insert(frameInfoVec.end(), {start, n, pointStart, (int) terms.pointMembers.size(), terms.mode,
                                                     expression, flags, i, 0, 0, 0, 0});
            for (int c = 0; c < 3; c++)
                frameConstantVec.push_back(terms.origin[c]-prepared.center[c]);
            // The template's slot in the Context's alignment cache.
            vector<double> key;
            for (int j = 0; j < n; j++)
                key.push_back(cvAtoms[j]);
            key.insert(key.end(), groupExtraVec.begin()+4*start, groupExtraVec.begin()+4*(start+n));
            key.push_back(terms.framePbc ? 1.0 : 0.0);
            if (!frameCache)
                frameCache = FrameCache::of(cc);
            frameCacheSlotVec.push_back(frameCache->slot(cc, key));
            frameCVs.push_back(frame);
        }
    }
    const int numGroupParticles = max<int>(1, originalGroupParticles.size());
    groupParticles.initialize<int>(cc, numGroupParticles, "plummGroupParticles");
    groupParticleCV.initialize<int>(cc, numGroupParticles, "plummGroupParticleCV");
    groupWeights.initialize<double>(cc, numGroupParticles, "plummGroupWeights");
    groupInfo.initialize<int>(cc, max<int>(6, groupInfoVec.size()), "plummGroupInfo");
    groupForces.initialize<double>(cc, 3*numGroupParticles, "plummGroupForces");
    groupForces.upload(vector<double>(3*numGroupParticles, 0.0));
    groupExtra.initialize<double>(cc, 4*numGroupParticles, "plummGroupExtra");
    groupScratch.initialize<double>(cc, 3*numGroupParticles, "plummGroupScratch");
    if (!originalGroupParticles.empty()) {
        groupExtra.upload(groupExtraVec);
        groupParticleCV.upload(groupCVVec);
        groupWeights.upload(groupWeightVec);
    }
    if (numGroupCVs > 0)
        groupInfo.upload(groupInfoVec);
    const int numPairParticles = max<int>(1, originalPairParticles.size());
    pairParticles.initialize<int>(cc, numPairParticles, "plummPairParticles");
    pairParticleCV.initialize<int>(cc, numPairParticles, "plummPairParticleCV");
    pairOriginal.initialize<int>(cc, numPairParticles, "plummPairOriginal");
    pairInOther.initialize<int>(cc, numPairParticles, "plummPairInOther");
    pairExclusions.initialize<int>(cc, max<int>(2, pairExclusionVec.size()), "plummPairExclusions");
    pairForces.initialize<long long>(cc, 3*numPairParticles, "plummPairForces");
    pairForces.upload(vector<long long>(3*numPairParticles, 0));
    pairStride = cc.getNumThreadBlocks()+1;
    // Partial sums: pair sums, then switching sums.
    numFrameCoordinations = frameCoordinationVec.size();
    const int numPairValues = pairSumCVs.size()+switchingCVs.size()+numFrameCoordinations;
    pairPartials.initialize<double>(cc, max<int>(1, numPairValues)*pairStride, "plummPairPartials");
    pairCVIndex.initialize<int>(cc, max<int>(1, numPairValues), "plummPairCVIndex");
    if (numPairValues > 0) {
        pairParticleCV.upload(pairCVVec);
        pairOriginal.upload(pairOriginalVec);
        pairInOther.upload(pairInOtherVec);
        if (!pairExclusionVec.empty())
            pairExclusions.upload(pairExclusionVec);
        vector<int> indices;
        for (const PairSumCV& pairCV : pairSumCVs)
            indices.push_back(pairCV.cv);
        for (const SwitchingCV& switching : switchingCVs)
            indices.push_back(switching.cv);
        for (int k : frameCoordinationVec)
            indices.push_back(frameCVs[k].cv);
        pairCVIndex.upload(indices);
    }
    const int numFrames = frameCVs.size();
    frameInfo.initialize<int>(cc, max<int>(FRAME_INFO, frameInfoVec.size()), "plummFrameInfo");
    frameConstants.initialize<double>(cc, max<int>(3, frameConstantVec.size()), "plummFrameConstants");
    frameState.initialize<double>(cc, FRAME_STATE*max(1, numFrames), "plummFrameState");
    frameSwitch.initialize<double>(cc, max<int>(1, frameSwitchVec.size()), "plummFrameSwitch");
    frameG.initialize<long long>(cc, 3*max(1, numFrameCoordinations), "plummFrameG");
    frameCoordinations.initialize<int>(cc, max(1, numFrameCoordinations), "plummFrameCoordinations");
    frameG.upload(vector<long long>(3*max(1, numFrameCoordinations), 0));
    frameCacheSlots.initialize<int>(cc, max(1, numFrames), "plummFrameCacheSlots");
    if (numFrames > 0) {
        frameInfo.upload(frameInfoVec);
        frameConstants.upload(frameConstantVec);
        frameState.upload(vector<double>(FRAME_STATE*numFrames, 0.0));
        frameCacheSlots.upload(frameCacheSlotVec);
    }
    if (numFrameCoordinations > 0) {
        frameSwitch.upload(frameSwitchVec);
        frameCoordinations.upload(frameCoordinationVec);
    }
    numSwitchingCenters = switchingCenterInfoVec.size()/3;
    numSwitchingMembers = switchingMemberVec.size();
    switchingPairs.initialize<int>(cc, max<int>(2, switchingPairVec.size()), "plummSwitchingPairs");
    switchingPairSwitch.initialize<int>(cc, max<int>(1, switchingPairSwitchVec.size()), "plummSwitchingPairSwitch");
    switchingPairTerms.initialize<double>(cc, max<int>(2, switchingPairTermVec.size()), "plummSwitchingPairTerms");
    switchingParameters.initialize<double>(cc, max<int>(1, switchingParameterVec.size()), "plummSwitchingParameters");
    switchingCenterInfo.initialize<int>(cc, max<int>(3, switchingCenterInfoVec.size()), "plummSwitchingCenterInfo");
    switchingMembers.initialize<int>(cc, max<int>(1, numSwitchingMembers), "plummSwitchingMembers");
    switchingMemberWeights.initialize<double>(cc, max<int>(1, numSwitchingMembers), "plummSwitchingMemberWeights");
    switchingMemberCenter.initialize<int>(cc, max<int>(1, numSwitchingMembers), "plummSwitchingMemberCenter");
    switchingCenters.initialize<double>(cc, 3*max<int>(1, numSwitchingCenters), "plummSwitchingCenters");
    switchingCenterForces.initialize<long long>(cc, 3*max<int>(1, numSwitchingCenters), "plummSwitchingCenterForces");
    switchingCenters.upload(vector<double>(3*max<int>(1, numSwitchingCenters), 0.0));
    switchingCenterForces.upload(vector<long long>(3*max<int>(1, numSwitchingCenters), 0));
    if (!switchingPairVec.empty()) {
        switchingPairs.upload(switchingPairVec);
        switchingPairSwitch.upload(switchingPairSwitchVec);
        switchingPairTerms.upload(switchingPairTermVec);
    }
    if (!switchingParameterVec.empty())
        switchingParameters.upload(switchingParameterVec);
    if (numSwitchingCenters > 0) {
        switchingCenterInfo.upload(switchingCenterInfoVec);
        switchingMembers.upload(switchingMemberVec);
        switchingMemberWeights.upload(switchingMemberWeightVec);
        switchingMemberCenter.upload(switchingMemberCenterVec);
    }
    updateAtomOrder();

    map<string, string> defines;
    defines["PLUMM_RMSD_BLOCK"] = to_string(RMSD_BLOCK_SIZE);
    if (cc.getUseMixedPrecision())
        defines["PLUMM_MIXED"] = "1";
    hasExtended = force.hasExtendedSystem();
    if (hasExtended) {
        size_t bins = 1;
        for (int b : force.getExtendedBins())
            bins *= b;
        defines["PLUMM_U64"] = "mm_ulong";
        extendedParameters.initialize<double>(cc, PLUMM_X_P_SIZE, "plummExtendedParameters");
        extendedParameters.upload(vector<double>(PLUMM_X_P_SIZE, 0.0));
        extendedState.initialize<double>(cc, PLUMM_XS_SIZE, "plummExtendedState");
        extendedState.upload(vector<double>(PLUMM_XS_SIZE, 0.0));
        abfCounts.initialize<double>(cc, bins, "plummABFCounts");
        czarCounts.initialize<double>(cc, bins, "plummCZARCounts");
        abfSums.initialize<double>(cc, bins*numCVs, "plummABFSums");
        czarSums.initialize<double>(cc, bins*numCVs, "plummCZARSums");
        abfCounts.upload(vector<double>(bins, 0.0));
        czarCounts.upload(vector<double>(bins, 0.0));
        abfSums.upload(vector<double>(bins*numCVs, 0.0));
        czarSums.upload(vector<double>(bins*numCVs, 0.0));
        biasDerivatives.initialize<double>(cc, numCVs, "plummBiasDerivatives");
        biasDerivatives.upload(vector<double>(numCVs, 0.0));
    }
    if (hasBias) {
        const vector<int>& sizes = force.getBiasGridSizes();
        vector<double> axisValues;
        for (int i = 0; i < sizes.size(); i++) {
            vector<double> axis = plummGridAxis(sizes[i], force.getBiasGridMinima()[i], force.getBiasGridMaxima()[i]);
            axisValues.insert(axisValues.end(), axis.begin(), axis.end());
        }
        size_t points = force.getBiasGridValues().size();
        int numFields = (sizes.size() == 1 ? 1 : (sizes.size() == 2 ? 3 : 7));
        // Node values and derivative fields.
        if ((1+numFields)*points*sizeof(double) > (size_t) 512*1024*1024)
            throw OpenMMException("CVBiasForce: the bias grid needs more than 512 MB of device memory");
        defines["PLUMM_BIAS"] = "1";
        defines["GRID_DIM"] = to_string(sizes.size());
        defines["KDE_BLOCK"] = to_string(KDE_BLOCK);
        defines["MAX_PARTIALS"] = to_string(cc.getNumThreadBlocks());
        defines["GRID_SIZE_X"] = to_string(sizes[0]);
        defines["GRID_SIZE_Y"] = to_string(sizes.size() > 1 ? sizes[1] : 1);
        defines["GRID_SIZE_Z"] = to_string(sizes.size() > 2 ? sizes[2] : 1);
        if (force.getBiasGridPeriodic())
            defines["GRID_PERIODIC"] = "1";
        gridAxes.initialize<double>(cc, axisValues.size(), "plummGridAxes");
        gridAxes.upload(axisValues);
        gridData.initialize<double>(cc, (1+numFields)*points, "plummGridData");
        // Spline passes as sparse per-axis operators (natural: second derivatives in 1D, else derivatives).
        vector<int> rowStartVec, columnVec;
        vector<double> coefficientVec;
        for (int i = 0; i < sizes.size(); i++) {
            splineRowOffsets.push_back(rowStartVec.size());
            plummSplineOperator(plummGridAxis(sizes[i], force.getBiasGridMinima()[i], force.getBiasGridMaxima()[i]),
                                force.getBiasGridPeriodic(), sizes.size() == 1 ? 0 : 1, rowStartVec, columnVec,
                                coefficientVec);
        }
        splineRowStart.initialize<int>(cc, rowStartVec.size(), "plummSplineRowStart");
        splineColumns.initialize<int>(cc, columnVec.size(), "plummSplineColumns");
        splineCoefficients.initialize<double>(cc, coefficientVec.size(), "plummSplineCoefficients");
        splineRowStart.upload(rowStartVec);
        splineColumns.upload(columnVec);
        splineCoefficients.upload(coefficientVec);
        // Device OPES kernel density: probability grid, numpy.linspace node axes, kernel rows.
        vector<double> kdeAxisValues;
        for (int i = 0; i < sizes.size(); i++) {
            vector<double> axis = plummLinspace(sizes[i], force.getBiasGridMinima()[i], force.getBiasGridMaxima()[i]);
            kdeAxisValues.insert(kdeAxisValues.end(), axis.begin(), axis.end());
        }
        kdeAxes.initialize<double>(cc, kdeAxisValues.size(), "plummKDEAxes");
        kdeAxes.upload(kdeAxisValues);
        probability.initialize<double>(cc, points, "plummProbability");
        probability.upload(vector<double>(points, 0.0));
        kernelRows.initialize<double>(cc, 64*(2*sizes.size()+1), "plummKernelRows");
        kernelBoxes.initialize<int>(cc, 64*2*sizes.size(), "plummKernelBoxes");
        probabilityMax.initialize<double>(cc, 1, "plummProbabilityMax");
        // Low parts of the double-double probability grid, and per-group maxima (count last).
        probabilityLow.initialize<double>(cc, points, "plummProbabilityLow");
        probabilityLow.upload(vector<double>(points, 0.0));
        maxPartials.initialize<double>(cc, cc.getNumThreadBlocks()+1, "plummMaxPartials");
        maxPartials.upload(vector<double>(cc.getNumThreadBlocks()+1, 0.0));
        biasValue.initialize<double>(cc, 1, "plummBiasValue");
        biasDerivatives.initialize<double>(cc, numCVs, "plummBiasDerivatives");
        biasDerivatives.upload(zeros);
    }
    if (hasExpression) {
        biasValue.initialize<double>(cc, 1, "plummBiasValue");
        biasDerivatives.initialize<double>(cc, numCVs, "plummBiasDerivatives");
        biasDerivatives.upload(zeros);
    }
    defines["KERNEL_SET_BLOCK"] = to_string(KERNEL_SET_BLOCK);
    // One generated expression function and kernel per pair-sum CV (OpenMM's expression code generator).
    string pairSource;
    for (int k = 0; k < (int) pairSumCVs.size(); k++) {
        const PairSumCV& pairCV = pairSumCVs[k];
        Lepton::ParsedExpression energy = Lepton::Parser::parse(force.getCVExpression(pairCV.cv)).optimize();
        map<string, Lepton::ParsedExpression> expressions = {{"PAIR_E = ", energy},
                                                             {"PAIR_DE = ", energy.differentiate("r").optimize()}};
        map<string, string> variables = {{"r", "r"}};
        string code = cc.getExpressionUtilities().createExpressions(expressions, variables, {}, {}, "pair"+to_string(k)+"_",
                                                                    "double");
        const vector<double>& parameters = force.getCVParameters(pairCV.cv);
        auto number = [] (double x) {
            stringstream out;
            out.precision(17);
            out << scientific << x;
            return out.str();
        };
        map<string, string> replacements = {
            {"PAIRK", to_string(k)}, {"PAIR_CODE", code}, {"PAIR_START1", to_string(pairCV.start1)},
            {"PAIR_N1", to_string(pairCV.n1)}, {"PAIR_START2", to_string(pairCV.start2)},
            {"PAIR_N2", to_string(pairCV.n2)}, {"PAIR_NUM_EXCLUSIONS", to_string(pairCV.numExclusions)},
            {"PAIR_EXCLUSION_START", to_string(pairCV.exclusionStart)},
            {"PAIR_PBC", force.getCVUsesPeriodicBoundaryConditions(pairCV.cv) ? "1" : "0"},
            {"PAIR_CUTOFF", number(parameters[0])}, {"PAIR_SWITCHING", number(parameters[1])},
            {"PAIR_PARTIALS", to_string(k*pairStride)}, {"PAIR_STRIDE", to_string(pairStride)}};
        // Plain substring replacement: PAIRK is a suffix of identifiers, which replaceStrings would not match.
        string source = pairSumTemplate;
        for (const auto& replacement : replacements)
            for (size_t at = source.find(replacement.first); at != string::npos;
                 at = source.find(replacement.first, at+replacement.second.size()))
                source.replace(at, replacement.first.size(), replacement.second);
        pairSource += source;
    }
    string cvSource = string(plumedRMSDLogicSource)+cvBiasSource;
    if (!switchingCVs.empty() || !frameCVs.empty()) {
        defines["PLUMM_SWITCH_SIZE"] = to_string(PLUMM_SWITCH_SIZE);
        cvSource += string(switchingLogicSource)+switchingSource;
    }
    if (!frameCVs.empty()) {
        defines["FRAME_INFO"] = to_string(FRAME_INFO);
        defines["FRAME_STATE"] = to_string(FRAME_STATE);
        // The mode-0 expressions and their gradients (OpenMM's expression code generator), by index.
        string code = "DEVICE double plummFrameExpression(int k, double x, double y, double z, double* g) {\n"
                      "    double FRAME_E = 0, FRAME_DX = 0, FRAME_DY = 0, FRAME_DZ = 0;\n";
        int index = 0;
        for (const FrameCV& frame : frameCVs) {
            if (frame.mode != 0)
                continue;
            Lepton::ParsedExpression e = Lepton::Parser::parse(force.getFrameTerms(frame.cv).expression).optimize();
            map<string, Lepton::ParsedExpression> expressions = {{"FRAME_E = ", e},
                {"FRAME_DX = ", e.differentiate("x").optimize()}, {"FRAME_DY = ", e.differentiate("y").optimize()},
                {"FRAME_DZ = ", e.differentiate("z").optimize()}};
            map<string, string> variables = {{"x", "x"}, {"y", "y"}, {"z", "z"}};
            code += string(index == 0 ? "    if" : "    else if")+" (k == "+to_string(index)+") {\n"+
                    cc.getExpressionUtilities().createExpressions(expressions, variables, {}, {},
                                                                  "frame"+to_string(index)+"_", "double")+"    }\n";
            index++;
        }
        code += "    g[0] = FRAME_DX;\n    g[1] = FRAME_DY;\n    g[2] = FRAME_DZ;\n    return FRAME_E;\n}\n";
        cvSource += code+frameSource;
    }
    if (hasExpression) {
        // The analytic bias and its derivatives (OpenMM's expression code generator), with computeBias's
        // arguments (the grid ones unused).
        Lepton::ParsedExpression e = Lepton::Parser::parse(force.getBiasExpression()).optimize();
        map<string, Lepton::ParsedExpression> expressions = {{"BIAS_E = ", e}};
        map<string, string> variables;
        string declarations = "    double BIAS_E = 0", stores;
        for (int i = 0; i < numCVs; i++) {
            const string name = "s"+to_string(i);
            expressions["BIAS_D"+to_string(i)+" = "] = e.differentiate(name).optimize();
            variables[name] = "rawValues["+to_string(i)+"]";
            declarations += ", BIAS_D"+to_string(i)+" = 0";
            stores += "    dVds["+to_string(i)+"] = BIAS_D"+to_string(i)+";\n";
        }
        cvSource += "KERNEL void computeBias(GLOBAL const double* RESTRICT rawValues, GLOBAL const double* RESTRICT axes,\n"
                    "        GLOBAL const double* RESTRICT data, GLOBAL double* RESTRICT dVds, GLOBAL mixed* RESTRICT energyBuffer,\n"
                    "        int includeEnergy, GLOBAL double* RESTRICT biasValue) {\n"
                    "    if (GLOBAL_ID != 0)\n        return;\n"+declarations+";\n"+
                    cc.getExpressionUtilities().createExpressions(expressions, variables, {}, {}, "bias_", "double")+
                    stores+"    if (includeEnergy)\n        energyBuffer[0] += (mixed) BIAS_E;\n"
                    "    biasValue[0] = BIAS_E;\n}\n";
    }
    ComputeProgram program = cc.compileProgram(hasBias ? string(plummSplineTables)+cvSource+kernelSetSource+
                                               depositionLogicSource+opesLogicSource+directOPESSource+depositionSource+pairSource :
                                               hasExtended ? cvSource+extendedLogicSource+extendedSource+
                                               pairSource : cvSource+pairSource, defines);
    cvKernel = program->createKernel("computeCVs");
    cvKernel->addArg(cc.getPosq());
    if (cc.getUseMixedPrecision())
        cvKernel->addArg(cc.getPosqCorrection());
    for (ComputeArray* array : {&atoms, &cvInfo, &rawValues, &unitForces})
        cvKernel->addArg(*array);
    cvKernel->addArg(numCVs);
    for (int i = 0; i < 6; i++)
        cvKernel->addArg(0.0);
    rmsdKernel = program->createKernel("computeRMSD");
    rmsdKernel->addArg(cc.getPosq());
    if (cc.getUseMixedPrecision())
        rmsdKernel->addArg(cc.getPosqCorrection());
    for (ComputeArray* array : {&rmsdParticles, &rmsdStart, &rmsdCV, &rmsdReference, &rmsdReferenceSum,
                                &rawValues, &rmsdForces})
        rmsdKernel->addArg(*array);
    rmsdKernel->addArg(0);
    if (numGroupCVs > 0) {
        groupKernel = program->createKernel("computeGroupCVs");
        groupKernel->addArg(cc.getPosq());
        if (cc.getUseMixedPrecision())
            groupKernel->addArg(cc.getPosqCorrection());
        for (ComputeArray* array : {&groupParticles, &groupWeights, &groupInfo, &rawValues, &groupForces,
                                    &groupExtra, &groupScratch})
            groupKernel->addArg(*array);
        groupKernel->addArg(0);
        for (int i = 0; i < 6; i++)
            groupKernel->addArg(0.0);
    }
    for (int k = 0; k < (int) pairSumCVs.size(); k++) {
        ComputeKernel kernel = program->createKernel("computePairSum"+to_string(k));
        kernel->addArg(cc.getPosq());
        if (cc.getUseMixedPrecision())
            kernel->addArg(cc.getPosqCorrection());
        for (ComputeArray* array : {&pairParticles, &pairOriginal, &pairInOther, &pairExclusions, &pairPartials,
                                    &pairForces})
            kernel->addArg(*array);
        kernel->addArg(0);
        for (int i = 0; i < 6; i++)
            kernel->addArg(0.0);
        pairKernels.push_back(kernel);
    }
    if (!switchingCVs.empty()) {
        switchingKernel = program->createKernel("computeSwitchingSum");
        switchingKernel->addArg(cc.getPosq());
        if (cc.getUseMixedPrecision())
            switchingKernel->addArg(cc.getPosqCorrection());
        for (ComputeArray* array : {&pairParticles, &switchingPairs, &switchingPairSwitch, &switchingPairTerms,
                                    &switchingParameters, &switchingCenters, &pairPartials, &pairForces,
                                    &switchingCenterForces})
            switchingKernel->addArg(*array);
        for (int i = 0; i < 6; i++)
            switchingKernel->addArg(0);
        for (int i = 0; i < 9; i++)
            switchingKernel->addArg(0.0);
        if (numSwitchingCenters > 0) {
            switchingCentersKernel = program->createKernel("switchingCenters");
            switchingCentersKernel->addArg(cc.getPosq());
            if (cc.getUseMixedPrecision())
                switchingCentersKernel->addArg(cc.getPosqCorrection());
            for (ComputeArray* array : {&pairParticles, &switchingCenterInfo, &switchingMembers, &switchingMemberWeights,
                                        &switchingCenters})
                switchingCentersKernel->addArg(*array);
            switchingCentersKernel->addArg(numSwitchingCenters);
            for (int i = 0; i < 9; i++)
                switchingCentersKernel->addArg(0.0);
            switchingDistributeKernel = program->createKernel("distributeSwitchingCenters");
            for (ComputeArray* array : {&switchingMembers, &switchingMemberWeights, &switchingMemberCenter,
                                        &switchingCenterForces, &pairForces})
                switchingDistributeKernel->addArg(*array);
            switchingDistributeKernel->addArg(numSwitchingMembers);
        }
    }
    if (!frameCVs.empty()) {
        frameAlignKernel = program->createKernel("frameAlign");
        frameAlignKernel->addArg(cc.getPosq());
        if (cc.getUseMixedPrecision())
            frameAlignKernel->addArg(cc.getPosqCorrection());
        for (ComputeArray* array : {&groupParticles, &frameInfo, &groupExtra, &groupScratch, &frameConstants, &frameState,
                                    &rawValues, &groupForces})
            frameAlignKernel->addArg(*array);
        frameAlignKernel->addArg((int) frameCVs.size());
        frameAlignKernel->addArg(0);
        for (int i = 0; i < 9; i++)
            frameAlignKernel->addArg(0.0);
        frameAlignKernel->addArg(frameCache->state);
        frameAlignKernel->addArg(frameCacheSlots);
        frameAlignKernel->addArg(0);
        frameAlignKernel->addArg(0);
        if (numFrameCoordinations > 0) {
            framePairsKernel = program->createKernel("framePairs");
            framePairsKernel->addArg(cc.getPosq());
            if (cc.getUseMixedPrecision())
                framePairsKernel->addArg(cc.getPosqCorrection());
            for (ComputeArray* array : {&pairParticles, &frameState, &frameSwitch, &pairPartials, &pairForces, &frameG})
                framePairsKernel->addArg(*array);
            for (int i = 0; i < 8; i++)
                framePairsKernel->addArg(0);
            for (int i = 0; i < 9; i++)
                framePairsKernel->addArg(0.0);
            frameBackKernel = program->createKernel("frameBack");
            for (ComputeArray* array : {&frameInfo, &groupExtra, &frameConstants, &frameState, &frameG,
                                        &frameCoordinations, &groupForces})
                frameBackKernel->addArg(*array);
            frameBackKernel->addArg(numFrameCoordinations);
        }
    }
    if (numPairValues > 0) {
        finalizePairKernel = program->createKernel("finalizePairSums");
        for (ComputeArray* array : {&pairPartials, &pairCVIndex, &rawValues})
            finalizePairKernel->addArg(*array);
        finalizePairKernel->addArg(numPairValues);
        finalizePairKernel->addArg(pairStride);
    }
    statisticsKernel = program->createKernel("updateStatistics");
    for (ComputeArray* array : {&rawValues, &periodicInfo, &mean, &m2, &values})
        statisticsKernel->addArg(*array);
    statisticsKernel->addArg(numCVs);
    statisticsKernel->addArg(0.0);
    if (hasBias || hasExtended || hasExpression) {
        forceKernel = program->createKernel("applyForces");
        for (ComputeArray* array : {&atoms, &cvInfo, &unitForces, &rmsdParticles, &rmsdParticleCV, &rmsdForces,
                                    &biasDerivatives})
            forceKernel->addArg(*array);
        forceKernel->addArg(cc.getLongForceBuffer());
        forceKernel->addArg(numCVs);
        forceKernel->addArg((int) originalRMSDParticles.size());
        forceKernel->addArg(cc.getPaddedNumAtoms());
        for (ComputeArray* array : {&groupParticles, &groupParticleCV, &groupForces})
            forceKernel->addArg(*array);
        forceKernel->addArg((int) originalGroupParticles.size());
        for (ComputeArray* array : {&pairParticles, &pairParticleCV, &pairForces})
            forceKernel->addArg(*array);
        forceKernel->addArg((int) originalPairParticles.size());
    }
    if (hasExtended) {
        extendedKernel = program->createKernel("extendedSystem");
        for (ComputeArray* array : {&rawValues, &extendedParameters, &extendedState, &abfCounts, &abfSums,
                                    &czarCounts, &czarSums, &biasDerivatives})
            extendedKernel->addArg(*array);
        extendedKernel->addArg(cc.getEnergyBuffer());
        extendedKernel->addArg(numCVs);
        extendedKernel->addArg(0);
        extendedKernel->addArg(0);
        extendedKernel->addArg((unsigned long long) 0);
        extendedKernel->addArg((unsigned long long) 0);
    }
    if (hasExpression) {
        biasKernel = program->createKernel("computeBias");
        for (ComputeArray* array : {&rawValues, &rawValues, &rawValues, &biasDerivatives})
            biasKernel->addArg(*array);
        biasKernel->addArg(cc.getEnergyBuffer());
        biasKernel->addArg(0);
        biasKernel->addArg(biasValue);
    }
    if (hasBias) {
        biasKernel = program->createKernel("computeBias");
        for (ComputeArray* array : {&rawValues, &gridAxes, &gridData, &biasDerivatives})
            biasKernel->addArg(*array);
        biasKernel->addArg(cc.getEnergyBuffer());
        biasKernel->addArg(0);
        biasKernel->addArg(biasValue);
        kdeKernel = program->createKernel("accumulateKDE");
        kdeKernel->addArg(kdeAxes);
        kdeKernel->addArg(probability);
        kdeKernel->addArg(kernelRows);
        kdeKernel->addArg(kernelBoxes);
        for (int i = 0; i < 3; i++)
            kdeKernel->addArg(0);
        kdeKernel->addArg(0.0);
        kdeKernel->addArg(0.0);
        kdeKernel->addArg(probabilityLow);
        kdeKernel->addArg(maxPartials);
        densityBiasKernel = program->createKernel("biasFromProbability");
        densityBiasKernel->addArg(probability);
        densityBiasKernel->addArg(gridData);
        for (int i = 0; i < 3; i++)
            densityBiasKernel->addArg(0.0);
        // Device OPES kernel set (see kernelSetSource).
        const int row = 2*force.getBiasGridSizes().size()+1;
        kernelSetCapacity = 64;
        kernelSet.initialize<double>(cc, kernelSetCapacity*row, "plummKernelSet");
        kernelDeltas.initialize<double>(cc, (kernelSetCapacity+2)*row, "plummKernelDeltas");
        kernelSetCounts.initialize<int>(cc, 4, "plummKernelSetCounts");
        kernelSetCounts.upload(vector<int>(4, 0));
        normalizationPartials.initialize<double>(cc, cc.getNumThreadBlocks(), "plummNormalizationPartials");
        kernelSetResult.initialize<double>(cc, 4, "plummKernelSetResult");
        newKernelRow.initialize<double>(cc, row, "plummNewKernelRow");
        if (kernelBoxes.getSize() < 2*(row/2)*(kernelSetCapacity+2))
            kernelBoxes.resize(2*(row/2)*(kernelSetCapacity+2));
        // Device-resident deposition (see depositionSource).
        depositionParameters.initialize<double>(cc, PLUMM_P_SIZE, "plummDepositionParameters");
        depositionParameters.upload(vector<double>(PLUMM_P_SIZE, 0.0));
        depositionState.initialize<double>(cc, PLUMM_S_SIZE, "plummDepositionState");
        depositionState.upload(vector<double>(PLUMM_S_SIZE, 0.0));
        depositionExcluded.initialize<double>(cc, 1, "plummDepositionExcluded");
        depositionRecords.initialize<double>(cc, RECORD_CAPACITY*PLUMM_R_SIZE, "plummDepositionRecords");
        addKernelKernel = program->createKernel("addKernelToSet");
        for (ComputeArray* array : {&kdeAxes, &kernelSet, &kernelDeltas, &kernelSetCounts, &newKernelRow})
            addKernelKernel->addArg(*array);
        addKernelKernel->addArg(0.0);
        addKernelKernel->addArg(0);
        normalizationTermsKernel = program->createKernel("normalizationTerms");
        for (ComputeArray* array : {&kdeAxes, &kernelSet, &kernelDeltas, &kernelSetCounts, &normalizationPartials})
            normalizationTermsKernel->addArg(*array);
        normalizationTermsKernel->addArg(0.0);
        normalizationTermsKernel->addArg(0.0);
        normalizationTermsKernel->addArg(0);
        normalizationTermsKernel->addArg(0.0);
        finalizeNormalizationKernel = program->createKernel("finalizeNormalization");
        for (ComputeArray* array : {&kdeAxes, &kernelDeltas, &kernelSetCounts, &normalizationPartials, &kernelSetResult})
            finalizeNormalizationKernel->addArg(*array);
        finalizeNormalizationKernel->addArg(0.0);
        finalizeNormalizationKernel->addArg(0.0);
        finalizeNormalizationKernel->addArg(0);
        for (int i = 0; i < 3; i++)
            finalizeNormalizationKernel->addArg(0.0);
        prepareKernel = program->createKernel("prepareDeposition");
        for (ComputeArray* array : {&depositionParameters, &depositionState, &rawValues, &biasValue, &m2, &kdeAxes,
                                    &depositionExcluded, &depositionRecords, &newKernelRow})
            prepareKernel->addArg(*array);
        prepareKernel->addArg(0);
        prepareKernel->addArg(0.0);
        addDepositedKernel = program->createKernel("addKernelDeposited");
        for (ComputeArray* array : {&kdeAxes, &kernelSet, &kernelDeltas, &kernelSetCounts, &newKernelRow,
                                    &depositionParameters, &depositionState})
            addDepositedKernel->addArg(*array);
        termsDepositedKernel = program->createKernel("normalizationTermsDeposited");
        for (ComputeArray* array : {&kdeAxes, &kernelSet, &kernelDeltas, &kernelSetCounts, &normalizationPartials,
                                    &depositionParameters, &depositionState})
            termsDepositedKernel->addArg(*array);
        termsDepositedKernel->addArg(0);
        finalizeDepositedKernel = program->createKernel("finalizeDeposited");
        for (ComputeArray* array : {&kdeAxes, &kernelDeltas, &kernelSetCounts, &normalizationPartials,
                                    &depositionParameters, &depositionState, &depositionRecords})
            finalizeDepositedKernel->addArg(*array);
        finalizeDepositedKernel->addArg(0);
        finalizeDepositedKernel->addArg(0);
        boxesDepositedKernel = program->createKernel("kernelBoxesDeposited");
        for (ComputeArray* array : {&kdeAxes, &kernelSet, &kernelDeltas, &kernelSetCounts, &kernelBoxes,
                                    &depositionParameters, &depositionState})
            boxesDepositedKernel->addArg(*array);
        kdeDepositedKernel = program->createKernel("accumulateKDEDeposited");
        for (ComputeArray* array : {&kdeAxes, &probability, &kernelSet, &kernelDeltas, &kernelSetCounts, &kernelBoxes,
                                    &depositionParameters, &depositionState, &probabilityLow, &maxPartials})
            kdeDepositedKernel->addArg(*array);
        biasDepositedKernel = program->createKernel("biasFromProbabilityDeposited");
        for (ComputeArray* array : {&probability, &gridData, &depositionParameters, &depositionState})
            biasDepositedKernel->addArg(*array);
        hillDepositedKernel = program->createKernel("addHillDeposited");
        for (ComputeArray* array : {&kdeAxes, &gridData, &newKernelRow, &depositionParameters, &depositionState})
            hillDepositedKernel->addArg(*array);
        finishKernel = program->createKernel("finishDeposition");
        for (ComputeArray* array : {&depositionParameters, &depositionState, &probabilityMax})
            finishKernel->addArg(*array);
        boxesKernel = program->createKernel("kernelBoxesFromRows");
        boxesKernel->addArg(kdeAxes);
        boxesKernel->addArg(kernelSet);
        boxesKernel->addArg(kernelBoxes);
        boxesKernel->addArg(0);
        boxesKernel->addArg(0.0);
        hillKernel = program->createKernel("addHill");
        hillKernel->addArg(kdeAxes);
        hillKernel->addArg(gridData);
        for (int i = 0; i < 10; i++)
            hillKernel->addArg(0.0);
        maxKernel = program->createKernel("probabilityMaximum");
        maxKernel->addArg(maxPartials);
        maxKernel->addArg(probabilityMax);
        splineKernel = program->createKernel("splinePass");
        for (ComputeArray* array : {&splineRowStart, &splineColumns, &splineCoefficients, &gridData})
            splineKernel->addArg(*array);
        for (int i = 0; i < 4; i++)
            splineKernel->addArg(0);
        directOPESSettings.initialize<double>(cc, 5, "plummDirectOPESSettings");
        directOPESSettings.upload(vector<double>(5, 0.0));
        directBiasKernel = program->createKernel("computeDirectOPES");
        for (ComputeArray* array : {&rawValues, &gridAxes, &kernelSet, &biasDerivatives})
            directBiasKernel->addArg(*array);
        directBiasKernel->addArg(cc.getEnergyBuffer());
        directBiasKernel->addArg(0);
        for (ComputeArray* array : {&biasValue, &kernelSetCounts, &directOPESSettings, &depositionParameters, &depositionState})
            directBiasKernel->addArg(*array);
        uploadBiasGrid(force.getBiasGridValues());
    }
    cc.addForce(new ForceInfo(force));
    cc.addReorderListener(new ReorderListener(*this));
}

void CommonCalcCVBiasKernel::updateAtomOrder() {
    // Map original atom indices to the platform's current sorted order.
    const vector<int>& order = cc.getAtomIndex();
    map<int, int> position;
    set<int> wanted(originalAtoms.begin(), originalAtoms.end());
    wanted.insert(originalRMSDParticles.begin(), originalRMSDParticles.end());
    wanted.insert(originalGroupParticles.begin(), originalGroupParticles.end());
    wanted.insert(originalPairParticles.begin(), originalPairParticles.end());
    for (int i = 0; i < (int) order.size() && position.size() < wanted.size(); i++)
        if (wanted.count(order[i]))
            position[order[i]] = i;
    vector<int> sorted;
    for (int atom : originalAtoms)
        sorted.push_back(position.at(atom));
    atoms.upload(sorted);
    if (numRMSD > 0) {
        sorted.clear();
        for (int atom : originalRMSDParticles)
            sorted.push_back(position.at(atom));
        rmsdParticles.upload(sorted);
    }
    for (pair<vector<int>*, ComputeArray*> list : {make_pair(&originalGroupParticles, &groupParticles),
                                                   make_pair(&originalPairParticles, &pairParticles)})
        if (!list.first->empty()) {
            sorted.clear();
            for (int atom : *list.first)
                sorted.push_back(position.at(atom));
            list.second->upload(sorted);
        }
}

void CommonCalcCVBiasKernel::computeCVs(bool withForces) {
    if (numSimple > 0) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        // posq, optional posqCorrection, four arrays and numCVs, then the box.
        int first = (cc.getUseMixedPrecision() ? 2 : 1)+5;
        double box[6] = {a[0], b[0], b[1], c[0], c[1], c[2]};
        for (int i = 0; i < 6; i++)
            cvKernel->setArg(first+i, box[i]);
        cvKernel->execute(numCVs);
    }
    if (numRMSD > 0) {
        rmsdKernel->setArg((cc.getUseMixedPrecision() ? 2 : 1)+7, withForces ? 1 : 0);
        rmsdKernel->execute(numRMSD*RMSD_BLOCK_SIZE, RMSD_BLOCK_SIZE);
    }
    if (numGroupCVs == 0 && pairSumCVs.empty() && switchingCVs.empty() && frameCVs.empty())
        return;
    Vec3 a, b, c;
    cc.getPeriodicBoxVectors(a, b, c);
    const double box[6] = {a[0], b[0], b[1], c[0], c[1], c[2]};
    const int positions = (cc.getUseMixedPrecision() ? 2 : 1);
    if (numGroupCVs > 0) {
        groupKernel->setArg(positions+7, withForces ? 1 : 0);
        for (int i = 0; i < 6; i++)
            groupKernel->setArg(positions+8+i, box[i]);
        groupKernel->execute(numGroupCVs*RMSD_BLOCK_SIZE, RMSD_BLOCK_SIZE);
    }
    // The box, then the reciprocals of its diagonal (the minimum image multiplies by them).
    const double reduced[9] = {box[0], box[1], box[2], box[3], box[4], box[5], 1/a[0], 1/b[1], 1/c[2]};
    if (!frameCVs.empty()) {
        // posq, optional posqCorrection, eight arrays, numFrames, withForces, then the box.
        frameAlignKernel->setArg(positions+9, withForces ? 1 : 0);
        for (int i = 0; i < 9; i++)
            frameAlignKernel->setArg(positions+10+i, reduced[i]);
        // Alignments from forces evaluated earlier in this force evaluation are reused (the positions are the
        // same); the first frame of each template not yet aligned computes and caches it. Two frames of one
        // force sharing a template both compute: their work groups run concurrently.
        const int evaluation = cc.getComputeForceCount();
        int cachedMask = 0, writeMask = 0;
        for (int k = 0; k < min<int>(32, frameCVs.size()); k++)
            if (frameCache->computed[frameCacheSlotVec[k]] == evaluation)
                cachedMask |= 1<<k;
        for (int k = 0; k < min<int>(32, frameCVs.size()); k++) {
            const int slot = frameCacheSlotVec[k];
            if (!((cachedMask>>k)&1) && frameCache->computed[slot] != evaluation) {
                frameCache->computed[slot] = evaluation;
                writeMask |= 1<<k;
            }
        }
        frameAlignKernel->setArg(positions+21, cachedMask);
        frameAlignKernel->setArg(positions+22, writeMask);
        frameAlignKernel->execute(frameCVs.size()*RMSD_BLOCK_SIZE, RMSD_BLOCK_SIZE);
    }
    if (pairSumCVs.empty() && switchingCVs.empty() && numFrameCoordinations == 0)
        return;
    if (withForces)
        cc.clearBuffer(pairForces);
    for (int k = 0; k < (int) pairSumCVs.size(); k++) {
        const PairSumCV& pairCV = pairSumCVs[k];
        pairKernels[k]->setArg(positions+6, withForces ? 1 : 0);
        for (int i = 0; i < 6; i++)
            pairKernels[k]->setArg(positions+7+i, box[i]);
        // At most pairStride-1 groups, one partial sum each; the loop is grid-stride.
        long long items = (long long) pairCV.n1*pairCV.n2+pairCV.numExclusions;
        int threads = (int) min<long long>(max<long long>(items, 1), (long long) (pairStride-1)*RMSD_BLOCK_SIZE);
        pairKernels[k]->execute(threads, RMSD_BLOCK_SIZE);
    }
    if (!switchingCVs.empty()) {
        if (numSwitchingCenters > 0) {
            for (int i = 0; i < 9; i++)
                switchingCentersKernel->setArg(positions+6+i, reduced[i]);
            switchingCentersKernel->execute(numSwitchingCenters*RMSD_BLOCK_SIZE, RMSD_BLOCK_SIZE);
            if (withForces)
                cc.clearBuffer(switchingCenterForces);
        }
        // posq, optional posqCorrection, nine arrays, then pairStart, numPairs, partialStart, stride, flags,
        // withForces and the box.
        for (int i = 0; i < 9; i++)
            switchingKernel->setArg(positions+15+i, reduced[i]);
        for (int k = 0; k < (int) switchingCVs.size(); k++) {
            const SwitchingCV& switching = switchingCVs[k];
            switchingKernel->setArg(positions+9, switching.pairStart);
            switchingKernel->setArg(positions+10, switching.numPairs);
            switchingKernel->setArg(positions+11, (int) (pairSumCVs.size()+k)*pairStride);
            switchingKernel->setArg(positions+12, pairStride);
            switchingKernel->setArg(positions+13, switching.flags);
            switchingKernel->setArg(positions+14, withForces ? 1 : 0);
            int threads = min<int>(max<int>(switching.numPairs, 1), (pairStride-1)*RMSD_BLOCK_SIZE);
            switchingKernel->execute(threads, RMSD_BLOCK_SIZE);
        }
        if (withForces && numSwitchingMembers > 0)
            switchingDistributeKernel->execute(numSwitchingMembers);
    }
    if (numFrameCoordinations > 0) {
        if (withForces)
            cc.clearBuffer(frameG);
        // posq, optional posqCorrection, six arrays, then frame, coordination, pairStart, numPairs, partialStart,
        // stride, pbc, withForces and the box.
        for (int i = 0; i < 9; i++)
            framePairsKernel->setArg(positions+14+i, reduced[i]);
        int coordination = 0;
        for (int k = 0; k < (int) frameCVs.size(); k++) {
            const FrameCV& frame = frameCVs[k];
            if (frame.mode != 1)
                continue;
            framePairsKernel->setArg(positions+6, k);
            framePairsKernel->setArg(positions+7, coordination);
            framePairsKernel->setArg(positions+8, frame.pairStart);
            framePairsKernel->setArg(positions+9, frame.numPairs);
            framePairsKernel->setArg(positions+10, (int) (pairSumCVs.size()+switchingCVs.size()+coordination)*pairStride);
            framePairsKernel->setArg(positions+11, pairStride);
            framePairsKernel->setArg(positions+12, force->getCVUsesPeriodicBoundaryConditions(frame.cv) ? 1 : 0);
            framePairsKernel->setArg(positions+13, withForces ? 1 : 0);
            int threads = min<int>(max<int>(frame.numPairs, 1), (pairStride-1)*RMSD_BLOCK_SIZE);
            framePairsKernel->execute(threads, RMSD_BLOCK_SIZE);
            coordination++;
        }
        if (withForces)
            frameBackKernel->execute(numFrameCoordinations*RMSD_BLOCK_SIZE, RMSD_BLOCK_SIZE);
    }
    finalizePairKernel->execute(pairSumCVs.size()+switchingCVs.size()+numFrameCoordinations);
}

void CommonCalcCVBiasKernel::executeBias(ComputeKernel& evaluator) {
    // The direct OPES evaluation is one work group over the kernel set; the grid evaluation is one thread.
    if (evaluator == directBiasKernel)
        evaluator->execute(KERNEL_SET_BLOCK, KERNEL_SET_BLOCK);
    else
        evaluator->execute(1);
}

double CommonCalcCVBiasKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy,
                                       const PlummStepActions& actions) {
    ContextSelector selector(cc);
    OnSideQueue onSide(cc, includeForces && !includeEnergy ? sideQueue.get() : nullptr);
    computeCVs(includeForces);
    ComputeKernel evaluator = hasDirectOPES ? directBiasKernel : biasKernel;
    if (actions.sample) {
        statisticsKernel->setArg(6, actions.tau);
        statisticsKernel->execute(numCVs);
    }
    if (hasExtended) {
        extendedKernel->setArg(10, actions.extended ? 1 : 0);
        extendedKernel->setArg(11, includeEnergy ? 1 : 0);
        extendedKernel->setArg(12, extendedSeed);
        extendedKernel->setArg(13, (unsigned long long) actions.step);
        extendedKernel->execute(1);
        if (includeForces)
            forceKernel->execute(4*numCVs+originalRMSDParticles.size()+originalGroupParticles.size()+
                                 originalPairParticles.size());
        return 0.0;
    }
    if (!hasBias && !hasExpression)
        return 0.0;
    if (actions.deposit) {
        // From the bias before the deposition; this evaluation's energy and forces include it.
        evaluator->setArg(5, 0);
        executeBias(evaluator);
        prepareKernel->setArg(9, actions.record);
        prepareKernel->setArg(10, actions.count);
        prepareKernel->execute(1);
        pendingRecord = actions.record;
        commitDepositionKernels();
    }
    if (includeForces || includeEnergy) {
        evaluator->setArg(5, includeEnergy ? 1 : 0);
        executeBias(evaluator);
        if (includeForces)
            forceKernel->execute(4*numCVs+originalRMSDParticles.size()+originalGroupParticles.size()+
                                 originalPairParticles.size());
    }
    return 0.0;
}

double CommonCalcCVBiasKernel::getBiasEnergy(ContextImpl& context) {
    ContextSelector selector(cc);
    computeCVs(false);
    ComputeKernel evaluator = hasDirectOPES ? directBiasKernel : biasKernel;
    evaluator->setArg(5, 0);
    executeBias(evaluator);
    double energy;
    biasValue.download(&energy);
    return energy;
}

void CommonCalcCVBiasKernel::configureDeposition(ContextImpl& context, const vector<double>& parameters,
                                                 const vector<double>& excluded) {
    ContextSelector selector(cc);
    depositionParameters.upload(parameters);
    if (excluded.size() > depositionExcluded.getSize())
        depositionExcluded.resize(excluded.size());
    if (!excluded.empty())
        depositionExcluded.uploadSubArray(excluded.data(), 0, excluded.size());
    depositionType = (int) parameters[PLUMM_P_TYPE];
    if (depositionType == PLUMM_DEPOSIT_OPES || depositionType == PLUMM_DEPOSIT_OPES_EXPLORE) hasDirectOPES = true;
}

void CommonCalcCVBiasKernel::setDepositionState(ContextImpl& context, const vector<double>& state) {
    ContextSelector selector(cc);
    depositionState.upload(state);
}

void CommonCalcCVBiasKernel::getDepositionState(ContextImpl& context, vector<double>& state) {
    ContextSelector selector(cc);
    depositionState.download(state);
    refreshKernelCounts();
    state.push_back(numSetKernels);
    state.push_back(numSetDeltas);
    state.push_back(lastOldSize);
}

void CommonCalcCVBiasKernel::refreshKernelCounts() {
    vector<int> counts;
    kernelSetCounts.download(counts);
    numSetKernels = counts[0];
    numSetDeltas = counts[1];
    lastOldSize = counts[2];
    commitsSinceRefresh = 0;
}

void CommonCalcCVBiasKernel::commitDepositionKernels() {
    // Launch sizes cannot depend on device results, so capacity follows an upper bound
    // on the kernel count, tightened from the device every 256 depositions.
    if (depositionType != PLUMM_DEPOSIT_METAD) {
        if (commitsSinceRefresh >= 256)
            refreshKernelCounts();
        ensureKernelSetCapacity(numSetKernels+commitsSinceRefresh+1);
        commitsSinceRefresh++;
        const int points = force->getBiasGridValues().size(), dim = force->getBiasGridSizes().size();
        addDepositedKernel->execute(KERNEL_SET_BLOCK, KERNEL_SET_BLOCK);
        for (int stage = 0; stage < 2; stage++) {
            termsDepositedKernel->setArg(7, stage);
            termsDepositedKernel->execute(cc.getNumThreadBlocks()*KERNEL_SET_BLOCK, KERNEL_SET_BLOCK);
            finalizeDepositedKernel->setArg(7, pendingRecord);
            finalizeDepositedKernel->setArg(8, stage);
            finalizeDepositedKernel->execute(1);
        }
        boxesDepositedKernel->execute(dim*(kernelSetCapacity+2));
        kdeDepositedKernel->execute(min(points, cc.getNumThreadBlocks()*KDE_BLOCK), KDE_BLOCK);
        biasDepositedKernel->execute(points);
    }
    else
        hillDepositedKernel->execute(force->getBiasGridValues().size());
    buildSplineFields();
    if (depositionType != PLUMM_DEPOSIT_METAD)
        maxKernel->execute(1);
    finishKernel->execute(1);
}

void CommonCalcCVBiasKernel::getDepositionRecords(ContextImpl& context, int numRecords, vector<double>& records) {
    ContextSelector selector(cc);
    depositionRecords.download(records);
    records.resize(numRecords*PLUMM_R_SIZE);
}

void CommonCalcCVBiasKernel::getCVValues(ContextImpl& context, vector<double>& result) {
    ContextSelector selector(cc);
    computeCVs(false);
    rawValues.download(result);
}

void CommonCalcCVBiasKernel::updateBiasGrid(ContextImpl& context, const vector<double>& values) {
    ContextSelector selector(cc);
    hasDirectOPES = (depositionType == PLUMM_DEPOSIT_OPES || depositionType == PLUMM_DEPOSIT_OPES_EXPLORE);
    uploadBiasGrid(values);
}

void CommonCalcCVBiasKernel::uploadBiasGrid(const vector<double>& values) {
    // Upload only the node values; the spline derivative fields are built on the device.
    gridData.uploadSubArray(values.data(), 0, values.size());
    buildSplineFields();
}

double CommonCalcCVBiasKernel::updateBiasFromKernels(ContextImpl& context, const vector<double>& centers,
        const vector<double>& sigmas, const vector<double>& amplitudes, int numKernels, bool reset, bool clampNegative,
        double normalization, double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff) {
    ContextSelector selector(cc);
    const int dim = force->getBiasGridSizes().size(), row = 2*dim+1;
    vector<double> rows(max(1, numKernels)*row, 0.0);
    for (int k = 0; k < numKernels; k++) {
        for (int i = 0; i < dim; i++) {
            rows[k*row+i] = centers[k*dim+i];
            rows[k*row+dim+i] = sigmas[k*dim+i];
        }
        rows[k*row+2*dim] = amplitudes[k];
    }
    vector<int> boxes = plummKernelBoxes(*force, centers, sigmas, numKernels, cutoff2);
    boxes.resize(max<size_t>(boxes.size(), 2*dim), 0);
    if (rows.size() > kernelRows.getSize()) {
        kernelRows.resize(rows.size());
        kdeKernel->setArg(2, kernelRows);
    }
    if (boxes.size() > kernelBoxes.getSize()) {
        kernelBoxes.resize(boxes.size());
        kdeKernel->setArg(3, kernelBoxes);
    }
    kernelRows.uploadSubArray(rows.data(), 0, rows.size());
    kernelBoxes.uploadSubArray(boxes.data(), 0, boxes.size());
    return accumulateDensity(kernelRows, numKernels, reset, clampNegative, normalization, prefactorKT, epsilon, cutoff2,
                             valueAtCutoff);
}

double CommonCalcCVBiasKernel::accumulateDensity(ComputeArray& rows, int numKernels, bool reset, bool clampNegative,
        double normalization, double prefactorKT, double epsilon, double cutoff2, double valueAtCutoff) {
    kdeKernel->setArg(2, rows);
    kdeKernel->setArg(3, kernelBoxes);
    int intArgs[3] = {numKernels, reset ? 1 : 0, clampNegative ? 1 : 0};
    for (int i = 0; i < 3; i++)
        kdeKernel->setArg(4+i, intArgs[i]);
    kdeKernel->setArg(7, cutoff2);
    kdeKernel->setArg(8, valueAtCutoff);
    int points = force->getBiasGridValues().size();
    // At most MAX_PARTIALS groups (one per partial maximum); the loop is grid-stride.
    kdeKernel->execute(min(points, cc.getNumThreadBlocks()*KDE_BLOCK), KDE_BLOCK);
    double biasArgs[3] = {normalization, prefactorKT, epsilon};
    for (int i = 0; i < 3; i++)
        densityBiasKernel->setArg(2+i, biasArgs[i]);
    densityBiasKernel->execute(points);
    buildSplineFields();
    maxKernel->execute(1);
    double maximum;
    probabilityMax.download(&maximum);
    return maximum;
}

void CommonCalcCVBiasKernel::ensureKernelSetCapacity(int numKernels) {
    if (numKernels <= kernelSetCapacity)
        return;
    // ComputeArray::resize discards contents, so keep the rows (deltas are rewritten by each deposition).
    const int row = 2*force->getBiasGridSizes().size()+1;
    vector<double> rows;
    kernelSet.download(rows);
    while (kernelSetCapacity < numKernels)
        kernelSetCapacity *= 2;
    kernelSet.resize(kernelSetCapacity*row);
    kernelSet.uploadSubArray(rows.data(), 0, rows.size());
    kernelDeltas.resize((kernelSetCapacity+2)*row);
    if (kernelBoxes.getSize() < (row-1)*(kernelSetCapacity+2))
        kernelBoxes.resize((row-1)*(kernelSetCapacity+2));
    directBiasKernel->setArg(2, kernelSet);
    addKernelKernel->setArg(1, kernelSet);
    addKernelKernel->setArg(2, kernelDeltas);
    normalizationTermsKernel->setArg(1, kernelSet);
    normalizationTermsKernel->setArg(2, kernelDeltas);
    finalizeNormalizationKernel->setArg(1, kernelDeltas);
}

void CommonCalcCVBiasKernel::depositKernel(ContextImpl& context, const vector<double>& rows,
        const PlummKernelParameters& parameters, bool full, vector<double>& result) {
    ContextSelector selector(cc);
    if (!full) {
        const int row = 2*force->getBiasGridSizes().size()+1, numRows = rows.size()/row;
        ensureKernelSetCapacity(numSetKernels+numRows);
        // A batch has at most 3 deltas per row plus the kernels it removes (at most the old set).
        const int deltaRows = max(kernelSetCapacity+2, numSetKernels+3*numRows);
        if (kernelDeltas.getSize() < deltaRows*row)
            kernelDeltas.resize(deltaRows*row);
        addKernelKernel->setArg(5, parameters.threshold2);
        for (int k = 0; k < numRows; k++) {
            newKernelRow.uploadSubArray(&rows[k*row], 0, row);
            addKernelKernel->setArg(6, k > 0 ? 1 : 0);
            addKernelKernel->execute(KERNEL_SET_BLOCK, KERNEL_SET_BLOCK);
        }
    }
    normalizationTermsKernel->setArg(5, parameters.cutoff2);
    normalizationTermsKernel->setArg(6, parameters.valueAtCutoff);
    normalizationTermsKernel->setArg(7, full ? 1 : 0);
    normalizationTermsKernel->setArg(8, parameters.oldNormalization);
    normalizationTermsKernel->execute(cc.getNumThreadBlocks()*KERNEL_SET_BLOCK, KERNEL_SET_BLOCK);
    finalizeNormalizationKernel->setArg(5, parameters.cutoff2);
    finalizeNormalizationKernel->setArg(6, parameters.valueAtCutoff);
    finalizeNormalizationKernel->setArg(7, full ? 1 : 0);
    finalizeNormalizationKernel->setArg(8, parameters.oldNormalization);
    finalizeNormalizationKernel->setArg(9, parameters.normalization);
    finalizeNormalizationKernel->setArg(10, parameters.oldZed);
    finalizeNormalizationKernel->execute(1);
    kernelSetResult.download(result);
    numSetKernels = (int) result[1];
    numSetDeltas = (int) result[2];
}

double CommonCalcCVBiasKernel::updateBiasFromKernelSet(ContextImpl& context, bool deltas, bool reset,
        bool clampNegative, double normalization, double prefactorKT, double epsilon, double cutoff2,
        double valueAtCutoff) {
    ContextSelector selector(cc);
    hasDirectOPES = true;
    directOPESSettings.upload(vector<double>{normalization, prefactorKT, epsilon, cutoff2, valueAtCutoff});
    ComputeArray& rows = (deltas ? kernelDeltas : kernelSet);
    const int numKernels = (deltas ? numSetDeltas : numSetKernels);
    const int dim = force->getBiasGridSizes().size();
    if (2*dim*numKernels > kernelBoxes.getSize())
        kernelBoxes.resize(2*dim*max(numKernels, 2*kernelSetCapacity));
    boxesKernel->setArg(1, rows);
    boxesKernel->setArg(2, kernelBoxes);
    boxesKernel->setArg(3, numKernels);
    boxesKernel->setArg(4, cutoff2);
    if (numKernels > 0)
        boxesKernel->execute(numKernels*dim);
    return accumulateDensity(rows, numKernels, reset, clampNegative, normalization, prefactorKT, epsilon, cutoff2,
                             valueAtCutoff);
}

void CommonCalcCVBiasKernel::getKernelSet(ContextImpl& context, bool deltas, vector<double>& rows) {
    ContextSelector selector(cc);
    const int row = 2*force->getBiasGridSizes().size()+1;
    (deltas ? kernelDeltas : kernelSet).download(rows);
    rows.resize((deltas ? numSetDeltas : numSetKernels)*row);
}

void CommonCalcCVBiasKernel::setKernelSet(ContextImpl& context, const vector<double>& rows) {
    ContextSelector selector(cc);
    const int row = 2*force->getBiasGridSizes().size()+1, numKernels = rows.size()/row;
    ensureKernelSetCapacity(numKernels);
    if (numKernels > 0)
        kernelSet.uploadSubArray(rows.data(), 0, rows.size());
    kernelSetCounts.upload(vector<int>{numKernels, 0, numKernels, 0});
    numSetKernels = numKernels;
    numSetDeltas = 0;
    lastOldSize = numKernels;
    commitsSinceRefresh = 0;
}

void CommonCalcCVBiasKernel::addHill(ContextImpl& context, const vector<double>& center, const vector<double>& sigma,
                                     double height, double cutoff, double valueAtCutoff, double stretch) {
    ContextSelector selector(cc);
    for (int i = 0; i < 3; i++) {
        hillKernel->setArg(2+i, i < (int) center.size() ? center[i] : 0.0);
        hillKernel->setArg(5+i, i < (int) sigma.size() ? sigma[i] : 1.0);
    }
    hillKernel->setArg(8, height);
    hillKernel->setArg(9, cutoff);
    hillKernel->setArg(10, valueAtCutoff);
    hillKernel->setArg(11, stretch);
    const int points = force->getBiasGridValues().size();
    hillKernel->execute(points);
    buildSplineFields();
}

void CommonCalcCVBiasKernel::getBiasGrid(ContextImpl& context, vector<double>& values) {
    ContextSelector selector(cc);
    const int points = force->getBiasGridValues().size();
    // Node values, then the derivative fields; this is only read on host synchronization.
    gridData.download(values);
    values.resize(points);
}

void CommonCalcCVBiasKernel::getProbabilityGrid(ContextImpl& context, bool residual, vector<double>& values) {
    ContextSelector selector(cc);
    (residual ? probabilityLow : probability).download(values);
}

void CommonCalcCVBiasKernel::setProbabilityGrid(ContextImpl& context, const vector<double>& values, bool residual) {
    ContextSelector selector(cc);
    if (residual)
        probabilityLow.upload(values);
    else {
        probability.upload(values);
        probabilityLow.upload(vector<double>(values.size(), 0.0));
    }
}

void CommonCalcCVBiasKernel::buildSplineFields() {
    // Derivative fields in the order of SplineFitter::create2DSpline/create3DSpline.
    const vector<int>& sizes = force->getBiasGridSizes();
    const int points = force->getBiasGridValues().size();
    auto pass = [&] (int axis, int inField, int outField) {
        int args[4] = {axis, splineRowOffsets[axis], inField, outField};
        for (int i = 0; i < 4; i++)
            splineKernel->setArg(4+i, args[i]);
        splineKernel->execute(points);
    };
    if (sizes.size() == 1)
        pass(0, 0, 1);  // Second derivatives for evaluateSpline.
    else if (sizes.size() == 2) {
        pass(0, 0, 1);  // d1
        pass(1, 0, 2);  // d2
        pass(0, 2, 3);  // d12 = d/dx of d2
    }
    else {
        pass(0, 0, 1);  // d1
        pass(1, 0, 2);  // d2
        pass(2, 0, 3);  // d3
        pass(0, 2, 4);  // d12 = d/dx of d2
        pass(2, 1, 5);  // d13 = d/dz of d1
        pass(1, 3, 6);  // d23 = d/dy of d3
        pass(0, 6, 7);  // d123 = d/dx of d23
    }
}

void CommonCalcCVBiasKernel::configureExtendedSystem(ContextImpl& context, const vector<double>& parameters,
                                                     unsigned long long seed) {
    ContextSelector selector(cc);
    extendedParameters.upload(parameters);
    extendedSeed = seed;
}

void CommonCalcCVBiasKernel::getExtendedState(ContextImpl& context, vector<double>& state) {
    ContextSelector selector(cc);
    extendedState.download(state);
}

void CommonCalcCVBiasKernel::setExtendedState(ContextImpl& context, const vector<double>& state) {
    ContextSelector selector(cc);
    extendedState.upload(state);
}

void CommonCalcCVBiasKernel::getExtendedGrids(ContextImpl& context, vector<double>& grids) {
    ContextSelector selector(cc);
    grids.clear();
    for (ComputeArray* array : {&abfCounts, &abfSums, &czarCounts, &czarSums}) {
        vector<double> values;
        array->download(values);
        grids.insert(grids.end(), values.begin(), values.end());
    }
}

void CommonCalcCVBiasKernel::setExtendedGrids(ContextImpl& context, const vector<double>& grids) {
    ContextSelector selector(cc);
    size_t offset = 0;
    for (ComputeArray* array : {&abfCounts, &abfSums, &czarCounts, &czarSums}) {
        array->upload(vector<double>(grids.begin()+offset, grids.begin()+offset+array->getSize()));
        offset += array->getSize();
    }
}

void CommonCalcCVBiasKernel::getStatistics(ContextImpl& context, vector<double>& meanOut,
                                           vector<double>& m2Out, vector<double>& valuesOut) {
    ContextSelector selector(cc);
    mean.download(meanOut);
    m2.download(m2Out);
    values.download(valuesOut);
}

void CommonCalcCVBiasKernel::setStatistics(ContextImpl& context, const vector<double>& meanIn,
                                           const vector<double>& m2In) {
    ContextSelector selector(cc);
    mean.upload(meanIn);
    m2.upload(m2In);
}
