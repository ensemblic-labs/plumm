#ifndef PLUMM_KERNEL_SET_H_
#define PLUMM_KERNEL_SET_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace PlummPlugin {

/** Parameters of one OPES deposition on a device kernel set (see CVBiasForce::depositKernel). */
struct PlummKernelParameters {
    double threshold2, cutoff2, valueAtCutoff, oldNormalization, normalization, oldZed;
};

/**
 * Host OPES kernel set: PLUMED-style compression with recursive merging and
 * the incremental normalisation of plumm._opes_kernels.KernelEstimator, in
 * its order of operations. The Reference platform uses it directly; the device
 * kernels in CommonPlummCVBiasKernels.cpp follow it step by step.
 *
 * Rows are [center (dim), sigma (dim), amplitude]. Deltas hold the kernels
 * removed (negative amplitude) and added (positive) by the last add(), or by
 * the last batch of adds (append), as KernelEstimator._delta_kernels. Periodic differences use numpy.round
 * (std::rint) and merged centers are wrapped with Python's floor modulo.
 */
class PlummKernelSet {
public:
    PlummKernelSet() : dim(0), periodic(false) {
    }
    PlummKernelSet(int dim, bool periodic, const std::vector<double>& minima, const std::vector<double>& widths) :
            dim(dim), periodic(periodic), minima(minima), widths(widths) {
    }
    int rowSize() const {
        return 2*dim+1;
    }
    int size() const {
        return rows.size()/rowSize();
    }
    int numDeltas() const {
        return deltas.size()/rowSize();
    }
    void clear() {
        rows.clear();
        deltas.clear();
    }
    /**
     * Add a kernel row, merging it into the nearest kernel within threshold2 (0
     * disables compression). With append, the deltas of earlier adds are kept,
     * so a batch of adds (multiple walkers) is one incremental update.
     */
    void add(const double* row, double threshold2, bool append=false) {
        const int r = rowSize();
        if (!append)
            deltas.clear();
        if (threshold2 > 0 && size() > 0) {
            int taker = nearest(row, -1, threshold2);
            if (taker >= 0) {
                pushDelta(&rows[taker*r], -1);
                merge(&rows[taker*r], row);
                pushDelta(&rows[taker*r], 1);
                int giver = taker;
                while (true) {
                    int taker2 = nearest(&rows[giver*r], giver, threshold2);
                    if (taker2 < 0)
                        break;
                    deltas.resize(deltas.size()-r);  // The merged kernel is about to be merged again.
                    pushDelta(&rows[taker2*r], -1);
                    if (taker2 > giver)
                        std::swap(taker2, giver);
                    merge(&rows[taker2*r], &rows[giver*r]);
                    pushDelta(&rows[taker2*r], 1);
                    rows.erase(rows.begin()+giver*r, rows.begin()+(giver+1)*r);
                    giver = taker2;
                }
                return;
            }
        }
        rows.insert(rows.end(), row, row+r);
        pushDelta(row, 1);
    }
    /**
     * Zed after add(), as KernelEstimator._updateZn: incremental from the deltas
     * unless the set was empty or the full double sum is cheaper.
     */
    double normalization(const PlummKernelParameters& p, int oldSize) const {
        const int n = size(), numDelta = numDeltas(), r = rowSize();
        if (n == 0 || !(p.normalization > 0))
            return 1.0;
        bool fewKernels = ((double) n*n < 3.0*n*numDelta+2.0*numDelta*numDelta+100);
        if (oldSize == 0 || !(p.oldNormalization > 0) || numDelta == 0 || fewKernels)
            return fullNormalization(p);
        double deltaSum = 0;
        for (int d = 0; d < numDelta; d++) {
            const double* delta = &deltas[d*r];
            const double sign = (delta[2*dim] >= 0 ? 1.0 : -1.0);
            double partA = 0, partB = 0;
            for (int k = 0; k < n; k++) {
                const double* kernel = &rows[k*r];
                // Part A: the delta kernel at each center; part B: each kernel at the delta center.
                double q = distance2(kernel, delta);
                if (q < p.cutoff2)
                    partA += delta[2*dim]*(std::exp(-0.5*q)-p.valueAtCutoff);
                q = distance2(delta, kernel);
                if (q < p.cutoff2)
                    partB += sign*kernel[2*dim]*(std::exp(-0.5*q)-p.valueAtCutoff);
            }
            deltaSum += partA+partB;
        }
        // Part C: remove the delta-delta double counting.
        for (int d = 0; d < numDelta; d++) {
            const double sign = (deltas[d*r+2*dim] >= 0 ? 1.0 : -1.0);
            for (int e = 0; e < numDelta; e++) {
                double q = distance2(&deltas[d*r], &deltas[e*r]);
                if (q < p.cutoff2)
                    deltaSum -= sign*deltas[e*r+2*dim]*(std::exp(-0.5*q)-p.valueAtCutoff);
            }
        }
        return (p.oldZed*p.oldNormalization*oldSize+deltaSum)/p.normalization/n;
    }
    /** Zed from the full double sum over kernel pairs (KernelEstimator._updateZn_full). */
    double fullNormalization(const PlummKernelParameters& p) const {
        const int n = size(), r = rowSize();
        if (n == 0 || !(p.normalization > 0))
            return 1.0;
        double sum = 0;
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                double q = distance2(&rows[i*r], &rows[k*r]);
                if (q < p.cutoff2)
                    sum += rows[k*r+2*dim]*(std::exp(-0.5*q)-p.valueAtCutoff);
            }
        return sum/p.normalization/n;
    }
    std::vector<double> rows, deltas;
private:
    double difference(double a, double b, int i) const {
        double d = a-b;
        if (periodic)
            d -= widths[i]*std::rint(d/widths[i]);
        return d;
    }
    /** sum_i ((point_i-c_i)/sigma_i)^2 for a kernel row. */
    double distance2(const double* point, const double* kernel) const {
        double q = 0;
        for (int i = 0; i < dim; i++) {
            double t = difference(point[i], kernel[i], i)/kernel[dim+i];
            q += t*t;
        }
        return q;
    }
    /** First kernel with the smallest distance below threshold2 (numpy.argmin), or -1. */
    int nearest(const double* point, int exclude, double threshold2) const {
        int best = -1;
        double bestQ = std::numeric_limits<double>::infinity();
        for (int k = 0; k < size(); k++) {
            if (k == exclude)
                continue;
            double q = distance2(point, &rows[k*rowSize()]);
            if (q < bestQ) {
                bestQ = q;
                best = k;
            }
        }
        return (bestQ < threshold2 ? best : -1);
    }
    /** KernelEstimator._mergeKernels: amplitudes add; centers and widths keep the first two moments. */
    void merge(double* target, const double* source) const {
        const double h1 = target[2*dim], h2 = source[2*dim], total = h1+h2;
        for (int i = 0; i < dim; i++) {
            double c1 = target[i];
            const double c2 = source[i], s1 = target[dim+i], s2 = source[dim+i];
            if (periodic)
                c1 = c2+difference(c1, c2, i);
            double c = (h1*c1+h2*c2)/total;
            double ss = (h1/total)*s1*s1+(h2/total)*s2*s2+(h1/total)*(h2/total)*(c2-c1)*(c2-c1);
            if (periodic) {
                double m = std::fmod(c-minima[i], widths[i]);
                if (m != 0 && ((widths[i] < 0) != (m < 0)))
                    m += widths[i];
                c = minima[i]+m;
            }
            target[i] = c;
            target[dim+i] = std::sqrt(std::max(ss, 1e-16));
        }
        target[2*dim] = total;
    }
    void pushDelta(const double* row, int sign) {
        deltas.insert(deltas.end(), row, row+2*dim);
        deltas.push_back(sign > 0 ? row[2*dim] : -row[2*dim]);
    }
    int dim;
    bool periodic;
    std::vector<double> minima, widths;
};

} // namespace PlummPlugin

#endif
