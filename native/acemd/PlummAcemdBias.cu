#include "PlummAcemdInternal.cuh"
#include "PlummAcemdSpline.cuh"
#include "PlummKernelSet.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

/* Reuse PLUMM's exact eABF/DRR extended-system logic verbatim on GPU. */
#define PLUMM_SOURCE(...) __VA_ARGS__
#define DEVICE __host__ __device__ __forceinline__
#define GLOBAL
#define PLUMM_U64 unsigned long long
#include "PlummExtendedLogic.inc"
#undef PLUMM_U64
#undef GLOBAL
#undef DEVICE
#undef PLUMM_SOURCE

using namespace plumm_acemd;

namespace {

constexpr int kBiasBlockSize = 256;
constexpr int kBiasNumWarps = kBiasBlockSize / 32;

thread_local std::string gLastError;

/* =========================================================================
 * GPU Kernels for OPES & Adaptive-Sigma Tracking
 * ========================================================================= */

/* Device adaptive-sigma Welford tracker (runs on ACEMD5_BIAS_PHASE_MD inside CUDA graphs).
 * Deduplicated via *d_last_step so recompute/step0/barostat never double-sample.
 */
__global__ void track_adaptive_sigma_kernel(
    const double* __restrict__ raw_values,
    const double* __restrict__ minima,
    const double* __restrict__ widths,
    int dim, int periodic,
    const unsigned long long* __restrict__ step_ptr,
    long long step_offset,
    double timestep_fs,
    double update_from_ps,
    int has_update_until,
    double update_until_ps,
    long long stride,
    long long* __restrict__ d_last_step,
    long long* __restrict__ d_count,
    int* __restrict__ d_started,
    double* __restrict__ d_mean,
    double* __restrict__ d_m2) {
  if (threadIdx.x != 0) return;
  if (!step_ptr) return;
  const long long cur_step = (long long)(*step_ptr) - step_offset;
  if (cur_step <= *d_last_step) return;
  *d_last_step = cur_step;

  const double time_ps = (double)cur_step * timestep_fs * 1e-3;
  if (time_ps < update_from_ps) return;
  if (has_update_until && time_ps >= update_until_ps) return;

  if (*d_started == 0) {
    /* PLUMED skips the first update call in the active window. */
    *d_started = 1;
    return;
  }

  const long long next_count = *d_count + 1;
  *d_count = next_count;
  const double tau = (double)(next_count < stride ? next_count : stride);
  for (int i = 0; i < dim; ++i) {
    double v = raw_values[i];
    if (periodic) {
      double m = fmod(v - minima[i], widths[i]);
      if (m != 0.0 && ((widths[i] < 0.0) != (m < 0.0))) m += widths[i];
      v = minima[i] + m;
    }
    double d1 = v - d_mean[i];
    if (periodic) d1 -= widths[i] * floor(d1 / widths[i] + 0.5);
    const double new_mean = d_mean[i] + d1 / tau;
    double d2 = v - new_mean;
    if (periodic) d2 -= widths[i] * floor(d2 / widths[i] + 0.5);
    d_mean[i] = new_mean;
    d_m2[i] += d1 * d2;
  }
}

/* Direct OPES bias & CV derivatives (dE/d(cv) in kJ/mol/(CV unit)).
 * d_params: [norm * Zed, prefactor * kT, epsilon, cutoff2, val_at_cutoff].
 */
__global__ void eval_direct_opes_kernel(
    const double* __restrict__ raw_values,
    const double* __restrict__ widths,
    const double* __restrict__ kernels,
    const int* __restrict__ kernel_count_ptr,
    const double* __restrict__ params,
    int dim, int periodic,
    double* __restrict__ dEdcv,
    double* __restrict__ energy_out,
    int with_energy,
    double* __restrict__ last_energy_kJ) {
  __shared__ double warp_prob[kBiasNumWarps];
  __shared__ double warp_deriv[3 * kBiasNumWarps];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int count = *kernel_count_ptr;
  const int stride = 2 * dim + 1;

  double vals[3], w[3];
  for (int i = 0; i < dim; ++i) {
    vals[i] = raw_values[i];
    w[i] = widths[i];
  }
  const double cutoff2 = params[3];
  const double val_at_cutoff = params[4];

  double prob = 0.0;
  double deriv[3] = {0.0, 0.0, 0.0};
  for (int k = tid; k < count; k += kBiasBlockSize) {
    const double* row = kernels + k * stride;
    double delta[3], q = 0.0;
    for (int i = 0; i < dim; ++i) {
      delta[i] = vals[i] - row[i];
      if (periodic) delta[i] -= w[i] * floor(delta[i] / w[i] + 0.5);
      const double t = delta[i] / row[dim + i];
      q += t * t;
    }
    if (q >= cutoff2) continue;
    const double val = row[2 * dim] * (exp(-0.5 * q) - val_at_cutoff);
    prob += val;
    for (int i = 0; i < dim; ++i)
      deriv[i] -= (delta[i] / (row[dim + i] * row[dim + i])) * val;
  }

  prob = warp_reduce_sum(prob);
  if (lane == 0) warp_prob[warp] = prob;
  for (int i = 0; i < dim; ++i) {
    double d = warp_reduce_sum(deriv[i]);
    if (lane == 0) warp_deriv[i * kBiasNumWarps + warp] = d;
  }
  __syncthreads();

  if (tid == 0) {
    double probability = 0.0;
    double dsum[3] = {0.0, 0.0, 0.0};
    for (int ww = 0; ww < kBiasNumWarps; ++ww) {
      probability += warp_prob[ww];
      for (int i = 0; i < dim; ++i) dsum[i] += warp_deriv[i * kBiasNumWarps + ww];
    }
    const double norm_zed = params[0];
    const double prefactor_kT = params[1];
    const double epsilon = params[2];
    const double energy_kJ = prefactor_kT * log(probability / norm_zed + epsilon);
    *last_energy_kJ = energy_kJ;
    if (with_energy && energy_out) atomicAdd(energy_out, energy_kJ * kKjToKcal);

    const double denom = probability + norm_zed * epsilon;
    const double scale_deriv = prefactor_kT / denom;
    for (int i = 0; i < dim; ++i)
      dEdcv[i] = dsum[i] * scale_deriv;
  }
}

/* =========================================================================
 * GPU Kernel for Metadynamics (PLUMED 2.10 stretched-gaussian hills)
 * Each hill row has stride (dim + 1): [center0..d-1, applied_height].
 * ========================================================================= */
constexpr double kMetadCutoff = 6.25;
constexpr double kMetadExpCutoff = 0.0019304541362277093;  /* exp(-6.25) */
constexpr double kMetadStretch = 1.0 / (1.0 - kMetadExpCutoff);

__global__ void eval_direct_metad_kernel(
    const double* __restrict__ raw_values,
    const double* __restrict__ widths,
    const double* __restrict__ inv_sigma2,
    const double* __restrict__ hills,
    const int* __restrict__ hill_count_ptr,
    int dim, int periodic,
    double* __restrict__ dEdcv,
    double* __restrict__ energy_out,
    int with_energy,
    double* __restrict__ last_energy_kJ) {
  __shared__ double warp_energy[kBiasNumWarps];
  __shared__ double warp_deriv[3 * kBiasNumWarps];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int count = *hill_count_ptr;
  const int stride = dim + 1;

  double vals[3], w[3], is2[3];
  for (int i = 0; i < dim; ++i) {
    vals[i] = raw_values[i];
    w[i] = widths[i];
    is2[i] = inv_sigma2[i];
  }

  double energy = 0.0;
  double deriv[3] = {0.0, 0.0, 0.0};
  for (int k = tid; k < count; k += kBiasBlockSize) {
    const double* row = hills + k * stride;
    double delta[3], q = 0.0;
    for (int i = 0; i < dim; ++i) {
      delta[i] = vals[i] - row[i];
      if (periodic) delta[i] -= w[i] * floor(delta[i] / w[i] + 0.5);
      q += 0.5 * delta[i] * delta[i] * is2[i];
    }
    if (q >= kMetadCutoff) continue;
    const double h_stretch = row[dim] * kMetadStretch;
    const double eq = exp(-q);
    energy += h_stretch * (eq - kMetadExpCutoff);
    const double dscale = -h_stretch * eq;
    for (int i = 0; i < dim; ++i)
      deriv[i] += dscale * delta[i] * is2[i];
  }

  energy = warp_reduce_sum(energy);
  if (lane == 0) warp_energy[warp] = energy;
  for (int i = 0; i < dim; ++i) {
    double d = warp_reduce_sum(deriv[i]);
    if (lane == 0) warp_deriv[i * kBiasNumWarps + warp] = d;
  }
  __syncthreads();

  if (tid == 0) {
    double total_kJ = 0.0;
    double dsum[3] = {0.0, 0.0, 0.0};
    for (int ww = 0; ww < kBiasNumWarps; ++ww) {
      total_kJ += warp_energy[ww];
      for (int i = 0; i < dim; ++i) dsum[i] += warp_deriv[i * kBiasNumWarps + ww];
    }
    *last_energy_kJ = total_kJ;
    if (with_energy && energy_out) atomicAdd(energy_out, total_kJ * kKjToKcal);
    for (int i = 0; i < dim; ++i) dEdcv[i] = dsum[i];
  }
}

/* =========================================================================
 * GPU Kernel for OPES_EXPANDED (ECV_MULTITHERMAL)
 * Computes V(U) and dV/dU on device from ACEMD's physical energy buffer,
 * records [U_kJ, V_kJ, dV/dU], and scales ACEMD's phys_force_scale by (1 + dV/dU).
 * ========================================================================= */
__global__ void eval_expanded_kernel(
    const double* __restrict__ phys_energy_terms,
    int num_phys_energy_terms,
    double phys_energy_const,
    const double* __restrict__ slopes,
    const double* __restrict__ offsets,
    const int* __restrict__ count_ptr,
    double kT,
    double* __restrict__ last_u_v_dv,
    double* __restrict__ energy_out,
    int with_energy,
    float* __restrict__ phys_force_scale) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  double u_kcal = phys_energy_const;
  for (int i = 0; i < num_phys_energy_terms; ++i) u_kcal += phys_energy_terms[i];
  const double u_kJ = u_kcal * 4.184;

  const int count = *count_ptr;
  double bias_kJ = 0.0;
  double deriv = 0.0;
  if (count > 0) {
    double top = -1e308;
    for (int k = 0; k < count; ++k) {
      const double val = offsets[k] - slopes[k] * u_kJ;
      if (val > top) top = val;
    }
    double sum = 0.0, weighted = 0.0;
    for (int k = 0; k < count; ++k) {
      const double term = exp(offsets[k] - slopes[k] * u_kJ - top);
      sum += term;
      weighted += slopes[k] * term;
    }
    bias_kJ = -kT * (top + log(sum / (double)count));
    deriv = kT * weighted / sum;
  }

  last_u_v_dv[0] = u_kJ;
  last_u_v_dv[1] = bias_kJ;
  last_u_v_dv[2] = deriv;
  if (with_energy && energy_out) atomicAdd(energy_out, bias_kJ * kKjToKcal);
  if (phys_force_scale && deriv != 0.0) {
    *phys_force_scale = (*phys_force_scale) * (float)(1.0 + deriv);
  }
}

/* =========================================================================
 * GPU Kernel for Extended-System ABF (eABF + CZAR, PlummExtendedLogic.inc)
 * ========================================================================= */
__global__ void eval_eabf_kernel(
    const double* __restrict__ raw_values,
    double* __restrict__ params,
    const double* __restrict__ friction,
    double extended_kT,
    double* __restrict__ state,
    double* __restrict__ abf_counts,
    double* __restrict__ abf_sums,
    double* __restrict__ czar_counts,
    double* __restrict__ czar_sums,
    long long* __restrict__ d_last_step,
    const unsigned long long* __restrict__ step_ptr,
    long long step_offset,
    double timestep_fs,
    unsigned long long seed,
    int phase,
    double* __restrict__ dEdcv,
    double* __restrict__ energy_out,
    int with_energy,
    double* __restrict__ last_energy_kJ) {
  if (threadIdx.x != 0) return;
  const int dim = (int)params[PLUMM_X_NUM_CVS];

  /* Auto-configure Langevin coefficients from ACEMD timestep on first evaluation. */
  if (params[PLUMM_X_DT] <= 0.0 && timestep_fs > 0.0) {
    const double dt_ps = timestep_fs * 1e-3;
    params[PLUMM_X_DT] = dt_ps;
    for (int i = 0; i < dim; ++i) {
      double* p = params + i * PLUMM_X_STRIDE;
      const double c1 = exp(-0.5 * friction[i] * dt_ps);
      const double c2 = sqrt(extended_kT * (1.0 - c1 * c1) / p[PLUMM_X_MASS]);
      p[PLUMM_X_C1] = c1;
      p[PLUMM_X_C2] = c2;
    }
  }

  double values[3];
  plummExtendedValues(params, raw_values, values);

  const bool do_step_phase = (phase == ACEMD5_BIAS_PHASE_MD || phase == ACEMD5_BIAS_PHASE_STEP0);
  if (do_step_phase) {
    long long cur_step = 0;
    if (phase == ACEMD5_BIAS_PHASE_STEP0) {
      cur_step = 0;
    } else if (step_ptr) {
      cur_step = (long long)(*step_ptr) - step_offset;
      if (cur_step < 0) cur_step = 0;
    }
    if (cur_step > *d_last_step) {
      plummExtendedStep(params, state, abf_counts, abf_sums, czar_counts, czar_sums,
                        values, seed, (unsigned long long)cur_step);
      *d_last_step = cur_step;
    }
  }

  const double energy_kJ = plummExtendedSpring(params, state, values, dEdcv, dim);
  *last_energy_kJ = energy_kJ;
  if (with_energy && energy_out) atomicAdd(energy_out, energy_kJ * kKjToKcal);
}

/* =========================================================================
 * GPU Kernel for Restraints & Walls (Harmonic, UpperWall, LowerWall, Moving)
 * ========================================================================= */

struct RestraintTermGPU {
  int cv_idx;
  int kind;   /* 0 = harmonic, 1 = upper wall, 2 = lower wall, 3 = moving */
  int verse;  /* for moving: 0 = B, 1 = U, 2 = L */
  int moving_slot;
  double p0;  /* harmonic: center; wall: at */
  double p1;  /* harmonic: k;      wall: kappa */
  double p2;  /* wall: exp */
  double p3;  /* wall: eps */
  double p4;  /* wall: offset */
};

__global__ void eval_restraints_kernel(
    const double* __restrict__ raw_values,
    const double* __restrict__ widths,
    const int* __restrict__ periodic_per_cv,
    const RestraintTermGPU* __restrict__ terms,
    const double* __restrict__ moving_at,
    const double* __restrict__ moving_kappa,
    int num_cvs, int num_terms,
    double* __restrict__ dEdcv,
    double* __restrict__ energy_out,
    int with_energy,
    double* __restrict__ last_energy_kJ) {
  if (threadIdx.x != 0) return;
  for (int i = 0; i < num_cvs; ++i) dEdcv[i] = 0.0;

  double total_kJ = 0.0;
  for (int t = 0; t < num_terms; ++t) {
    const RestraintTermGPU tr = terms[t];
    const int cv = tr.cv_idx;
    const double s = raw_values[cv];
    const int per = periodic_per_cv[cv];
    const double w = widths[cv];

    if (tr.kind == 0) {
      /* Harmonic: 0.5 * k * d^2 */
      double d = s - tr.p0;
      if (per) d -= w * floor(d / w + 0.5);
      total_kJ += 0.5 * tr.p1 * d * d;
      dEdcv[cv] += tr.p1 * d;
    } else if (tr.kind == 1 || tr.kind == 2) {
      /* Upper / Lower Wall */
      double d = s - tr.p0;
      if (per) d -= w * floor(d / w + 0.5);
      const double sign = (tr.kind == 1 ? 1.0 : -1.0);
      const double scale = (tr.kind == 1 ? (d + tr.p4) / tr.p3 : -(d - tr.p4) / tr.p3);
      if (scale > 0.0) {
        total_kJ += tr.p1 * pow(scale, tr.p2);
        dEdcv[cv] += sign * tr.p1 * tr.p2 * pow(scale, tr.p2 - 1.0) / tr.p3;
      }
    } else if (tr.kind == 3) {
      /* MovingRestraint */
      const double at = moving_at[tr.moving_slot];
      const double kappa = moving_kappa[tr.moving_slot];
      double d = s - at;
      if (per) d -= w * floor(d / w + 0.5);
      if ((tr.verse == PLUMM_ACEMD_VERSE_UPPER && d < 0.0) ||
          (tr.verse == PLUMM_ACEMD_VERSE_LOWER && d > 0.0)) {
        continue;
      }
      total_kJ += 0.5 * kappa * d * d;
      dEdcv[cv] += kappa * d;
    }
  }
  *last_energy_kJ = total_kJ;
  if (with_energy && energy_out) atomicAdd(energy_out, total_kJ * kKjToKcal);
}

}  // namespace

/* =========================================================================
 * Struct Definitions
 * ========================================================================= */

struct plumm_acemd_cvset {
  CVSetSpec spec;
};

struct plumm_acemd_opes {
  int dim = 0;
  int periodic = 0;
  int explore = 0;
  double kT = 0.0;
  double bias_factor = 0.0;
  double prefactor = 0.0;
  double epsilon = 0.0;
  double cutoff2 = 0.0;
  double val_at_cutoff = 0.0;
  double threshold2 = 0.0;
  int adaptive_sigma = 1;
  int sigma_mode = 0;  /* 0 = specified, 1 = adaptive fluctuation tracker */
  int64_t adaptive_sigma_stride = 0;
  std::vector<double> minima, maxima, widths, sigma0, sigma_min;
  int64_t pace = 500;
  int64_t report_interval = 500;
  double update_from_ps = 0.0;
  int has_update_until = 0;
  double update_until_ps = 0.0;
  std::vector<double> excluded_boxes;  /* num_excluded * 2 * dim */
  int num_excluded = 0;

  /* Extra biases (device pointers to other biases' last_energy_kJ). */
  std::vector<const double*> extra_energy_ptrs;

  /* GPU CV evaluator */
  CVSetRuntime cvset;

  /* Estimator state */
  PlummPlugin::PlummKernelSet kernel_set;
  double sum_weights = 0.0;
  double sum_weights_sq = 0.0;
  double zed = 1.0;
  int64_t deposition_count = 0;
  int64_t revision = 0;
  bool update_started = false;
  int64_t last_deposited_step = -1;
  bool auto_deposit = true;
  bool hold = false;
  bool has_held = false;
  int64_t held_step = -1;
  double held_time_ps = 0.0;
  std::vector<double> held_cvs;
  double held_energy_kJ = 0.0;
  double held_extra_kJ = 0.0;
  bool held_report = false;

  /* Adaptive-sigma host shadow state */
  int64_t adaptive_count = 0;
  bool adaptive_initialized = false;
  std::vector<double> adaptive_mean;
  std::vector<double> adaptive_m2;

  /* Latest observed values */
  std::vector<double> last_cvs;
  double last_energy_kJ = 0.0;

  /* Buffered PLUMED logs */
  std::vector<double> colvar_log;
  std::vector<double> kernel_log;

  /* Device buffers */
  double* d_minima = nullptr;
  double* d_widths = nullptr;
  double* d_params = nullptr;
  int* d_kernel_count = nullptr;
  double* d_kernels = nullptr;
  int kernel_capacity = 0;
  double* d_last_energy_kJ = nullptr;

  /* Device adaptive tracker buffers */
  long long* d_track_last_step = nullptr;
  long long* d_track_count = nullptr;
  int* d_track_started = nullptr;
  double* d_track_mean = nullptr;
  double* d_track_m2 = nullptr;

  double normalization() const {
    return explore ? (1.0 + (double)revision) : sum_weights;
  }

  double neff() const {
    return (1.0 + sum_weights) * (1.0 + sum_weights) / (1.0 + sum_weights_sq);
  }

  double rct() const {
    return kT * std::log(sum_weights / (1.0 + (double)deposition_count));
  }

  int colvar_stride() const {
    return dim + (extra_energy_ptrs.empty() ? 6 : 9);
  }

  double normalize_cv(int i, double v) const {
    if (periodic) return minima[i] + floor_mod(v - minima[i], widths[i]);
    return v;
  }

  bool updates_enabled(double time_ps) const {
    if (time_ps < update_from_ps) return false;
    if (has_update_until && time_ps >= update_until_ps) return false;
    return true;
  }

  bool is_excluded(const double* values) const {
    for (int b = 0; b < num_excluded; ++b) {
      bool inside = true;
      for (int i = 0; i < dim; ++i) {
        const double lo = excluded_boxes[2 * (b * dim + i) + 0];
        const double hi = excluded_boxes[2 * (b * dim + i) + 1];
        if (!(lo <= values[i] && values[i] < hi)) { inside = false; break; }
      }
      if (inside) return true;
    }
    return false;
  }

  bool sync_to_device(cudaStream_t stream) {
    const int n = kernel_set.size();
    const int stride = 2 * dim + 1;
    bool reallocated = false;
    if (n > kernel_capacity) {
      int new_cap = std::max(1024, kernel_capacity * 2);
      while (new_cap < n) new_cap *= 2;
      if (d_kernels) cudaFree(d_kernels);
      cudaMalloc(&d_kernels, (size_t)new_cap * stride * sizeof(double));
      kernel_capacity = new_cap;
      reallocated = true;
    }
    if (n > 0) {
      cudaMemcpyAsync(d_kernels, kernel_set.rows.data(), (size_t)n * stride * sizeof(double),
                      cudaMemcpyHostToDevice, stream);
    }
    const double h_params[5] = {
        normalization() * zed,
        prefactor * kT,
        epsilon,
        cutoff2,
        val_at_cutoff,
    };
    cudaMemcpyAsync(d_params, h_params, sizeof(h_params), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_kernel_count, &n, sizeof(int), cudaMemcpyHostToDevice, stream);
    return reallocated;
  }

  void pull_tracker(cudaStream_t stream) {
    if (sigma_mode != 1) return;
    long long h_count = 0;
    int h_started = 0;
    cudaMemcpyAsync(&h_count, d_track_count, sizeof(long long), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&h_started, d_track_started, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(adaptive_mean.data(), d_track_mean, (size_t)dim * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(adaptive_m2.data(), d_track_m2, (size_t)dim * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    adaptive_count = (int64_t)h_count;
    update_started = (h_started != 0);
  }

  void push_tracker_m2(cudaStream_t stream) {
    if (sigma_mode != 1) return;
    cudaMemcpyAsync(d_track_m2, adaptive_m2.data(), (size_t)dim * sizeof(double), cudaMemcpyHostToDevice, stream);
  }

  bool deposit(const double* raw_values, double energy_kJ, double extra_kJ, double time_ps,
               cudaStream_t stream, bool& reallocated) {
    double values[3];
    for (int i = 0; i < dim; ++i) {
      values[i] = normalize_cv(i, raw_values[i]);
      if (!std::isfinite(values[i])) {
        gLastError = "Non-finite CV value during OPES deposition";
        return false;
      }
    }
    if (is_excluded(values)) return true;

    if (sigma_mode == 1 && adaptive_count < adaptive_sigma_stride && deposition_count == 0) {
      return true;  /* Warmup incomplete: skip deposition without error. */
    }

    const double logweight = (energy_kJ + extra_kJ) / kT;
    const double weight = std::exp(logweight);
    if (!std::isfinite(weight) || !(weight > 0.0)) {
      gLastError = "OPES reweighting overflow/underflow";
      return false;
    }

    const double neff_root = 1.0 + sum_weights + weight;
    const double next_neff = (neff_root * neff_root) / (1.0 + sum_weights_sq + weight * weight);
    const double size = explore ? ((double)deposition_count + 2.0) : next_neff;
    const double factor = adaptive_sigma ? std::pow(size * (dim + 2.0) / 4.0, -1.0 / (dim + 4.0)) : 1.0;

    double base[3], variance[3], initial[3], sigmas[3];
    for (int i = 0; i < dim; ++i) base[i] = sigma0[i];

    if (sigma_mode == 1) {
      if (adaptive_count < adaptive_sigma_stride) {
        gLastError = "Adaptive sigma warmup is incomplete";
        return false;
      }
      const double divisor = explore ? 1.0 : bias_factor;
      bool any_min = false, small = false, tiny = false;
      for (int i = 0; i < dim; ++i) {
        variance[i] = adaptive_m2[i];
        if (!adaptive_initialized) variance[i] *= bias_factor;
        base[i] = std::sqrt(std::max(variance[i], 0.0) / (double)adaptive_count / divisor);
        any_min = any_min || (sigma_min[i] != 0.0);
        small = small || (base[i] <= 1e-6);
        tiny = tiny || (base[i] < 1e-6);
      }
      if (!adaptive_initialized) {
        if (!any_min && small) {
          gLastError = "Adaptive sigma is too small; provide sigma_min or a longer warmup";
          return false;
        }
        for (int i = 0; i < dim; ++i) initial[i] = std::max(base[i], sigma_min[i]);
      } else if (!any_min && tiny) {
        for (int i = 0; i < dim; ++i) sigma_min[i] = 1e-6;
      }
      for (int i = 0; i < dim; ++i) base[i] = std::max(base[i], sigma_min[i]);
    }

    for (int i = 0; i < dim; ++i) sigmas[i] = std::max(base[i] * factor, sigma_min[i]);

    if (sigma_mode == 1 && !adaptive_initialized) {
      for (int i = 0; i < dim; ++i) {
        adaptive_m2[i] = variance[i];
        sigma0[i] = initial[i];
      }
      adaptive_initialized = true;
      push_tracker_m2(stream);
    }

    double ratio = 1.0;
    for (int i = 0; i < dim; ++i) ratio *= sigma0[i] / sigmas[i];
    const double amplitude = (explore ? 1.0 : weight) * ratio;

    double row[7];
    for (int i = 0; i < dim; ++i) {
      row[i] = values[i];
      row[dim + i] = sigmas[i];
    }
    row[2 * dim] = amplitude;

    const int old_size = kernel_set.size();
    const double old_norm = normalization();
    const double old_zed = zed;
    sum_weights += weight;
    sum_weights_sq += weight * weight;
    revision += 1;
    deposition_count += 1;
    const double new_norm = normalization();

    kernel_set.add(row, threshold2, false);
    PlummPlugin::PlummKernelParameters kp{threshold2, cutoff2, val_at_cutoff, old_norm, new_norm, old_zed};
    zed = kernel_set.normalization(kp, old_size);
    if (!std::isfinite(zed) || !(zed > 0.0)) {
      gLastError = "Non-finite or non-positive OPES Zed";
      return false;
    }

    kernel_log.push_back(time_ps);
    for (int i = 0; i < dim; ++i) kernel_log.push_back(values[i]);
    for (int i = 0; i < dim; ++i) kernel_log.push_back(sigmas[i]);
    kernel_log.push_back(amplitude);
    kernel_log.push_back(logweight);

    reallocated = sync_to_device(stream);
    return true;
  }

  bool prepare_walker_kernel(const double* raw_values, double weight, double logweight,
                             double size_for_shrink, double* row_out, cudaStream_t stream) {
    double values[3];
    for (int i = 0; i < dim; ++i) {
      values[i] = normalize_cv(i, raw_values[i]);
      if (!std::isfinite(values[i])) {
        gLastError = "Non-finite CV value during OPES walker kernel preparation";
        return false;
      }
    }
    const double factor = adaptive_sigma ? std::pow(size_for_shrink * (dim + 2.0) / 4.0, -1.0 / (dim + 4.0)) : 1.0;
    double base[3], variance[3], initial[3], sigmas[3];
    for (int i = 0; i < dim; ++i) base[i] = sigma0[i];
    if (sigma_mode == 1) {
      if (adaptive_count < adaptive_sigma_stride) {
        gLastError = "Adaptive sigma warmup is incomplete";
        return false;
      }
      const double divisor = explore ? 1.0 : bias_factor;
      bool any_min = false, small = false, tiny = false;
      for (int i = 0; i < dim; ++i) {
        variance[i] = adaptive_m2[i];
        if (!adaptive_initialized) variance[i] *= bias_factor;
        base[i] = std::sqrt(std::max(variance[i], 0.0) / (double)adaptive_count / divisor);
        any_min = any_min || (sigma_min[i] != 0.0);
        small = small || (base[i] <= 1e-6);
        tiny = tiny || (base[i] < 1e-6);
      }
      if (!adaptive_initialized) {
        if (!any_min && small) {
          gLastError = "Adaptive sigma is too small; provide sigma_min or a longer warmup";
          return false;
        }
        for (int i = 0; i < dim; ++i) initial[i] = std::max(base[i], sigma_min[i]);
      } else if (!any_min && tiny) {
        for (int i = 0; i < dim; ++i) sigma_min[i] = 1e-6;
      }
      for (int i = 0; i < dim; ++i) base[i] = std::max(base[i], sigma_min[i]);
    }
    for (int i = 0; i < dim; ++i) sigmas[i] = std::max(base[i] * factor, sigma_min[i]);
    if (sigma_mode == 1 && !adaptive_initialized) {
      for (int i = 0; i < dim; ++i) {
        adaptive_m2[i] = variance[i];
        sigma0[i] = initial[i];
      }
      adaptive_initialized = true;
      push_tracker_m2(stream);
    }
    double ratio = 1.0;
    for (int i = 0; i < dim; ++i) ratio *= sigma0[i] / sigmas[i];
    const double amplitude = (explore ? 1.0 : weight) * ratio;
    for (int i = 0; i < dim; ++i) {
      row_out[i] = values[i];
      row_out[dim + i] = sigmas[i];
    }
    row_out[2 * dim] = amplitude;
    (void)logweight;
    return true;
  }

  bool deposit_batch(int count, const double* kernels_rows, const double* weights,
                     const double* logweights, double time_ps, bool write_log,
                     cudaStream_t stream, bool& reallocated) {
    if (count <= 0) return true;
    const int stride = 2 * dim + 1;
    const int old_size = kernel_set.size();
    const double old_norm = normalization();
    const double old_zed = zed;
    for (int k = 0; k < count; ++k) {
      sum_weights += weights[k];
      sum_weights_sq += weights[k] * weights[k];
      revision += 1;
      deposition_count += 1;
    }
    const double new_norm = normalization();
    for (int k = 0; k < count; ++k) {
      kernel_set.add(kernels_rows + (size_t)k * stride, threshold2, k > 0);
    }
    PlummPlugin::PlummKernelParameters kp{threshold2, cutoff2, val_at_cutoff, old_norm, new_norm, old_zed};
    zed = kernel_set.normalization(kp, old_size);
    if (!std::isfinite(zed) || !(zed > 0.0)) {
      gLastError = "Non-finite or non-positive OPES Zed";
      return false;
    }
    if (write_log) {
      for (int k = 0; k < count; ++k) {
        const double* row = kernels_rows + (size_t)k * stride;
        kernel_log.push_back(time_ps);
        for (int i = 0; i < dim; ++i) kernel_log.push_back(row[i]);
        for (int i = 0; i < dim; ++i) kernel_log.push_back(row[dim + i]);
        kernel_log.push_back(row[2 * dim]);
        kernel_log.push_back(logweights[k]);
      }
    }
    reallocated = sync_to_device(stream);
    return true;
  }

  void record_colvar(double time_ps, const double* raw_values, double energy_kJ, double extra_kJ) {
    colvar_log.push_back(time_ps);
    for (int i = 0; i < dim; ++i) colvar_log.push_back(normalize_cv(i, raw_values[i]));
    colvar_log.push_back(energy_kJ);
    colvar_log.push_back(rct());
    colvar_log.push_back(zed);
    colvar_log.push_back(neff());
    colvar_log.push_back((double)kernel_set.size());
    if (!extra_energy_ptrs.empty()) {
      colvar_log.push_back(extra_kJ);
      colvar_log.push_back(energy_kJ + extra_kJ);
      colvar_log.push_back((energy_kJ + extra_kJ) / kT);
    }
  }

  ~plumm_acemd_opes() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_minima); freep(d_widths); freep(d_params); freep(d_kernel_count);
    freep(d_kernels); freep(d_last_energy_kJ);
    freep(d_track_last_step); freep(d_track_count); freep(d_track_started);
    freep(d_track_mean); freep(d_track_m2);
  }
};

/* =========================================================================
 * Metadynamics Runtime (standard and well-tempered)
 * ========================================================================= */

struct plumm_acemd_metad {
  int dim = 0;
  int periodic = 0;
  bool use_grid = false;
  int grid_sizes[3] = {1, 1, 1};
  int grid_points = 0;
  int num_fields = 0;
  int spline_row_offsets[3] = {0, 0, 0};

  double kT = 0.0;
  double height = 0.0;
  double bias_factor = 0.0;  /* <= 0 means standard MetaD */
  int64_t pace = 500;
  int64_t report_interval = 500;
  std::vector<double> minima, maxima, widths, sigmas, inv_sigma2;

  CVSetRuntime cvset;

  /* Hill table: stride = dim + 1 -> [center0..d-1, applied_height] */
  std::vector<double> hills;
  int hill_count = 0;
  int64_t last_deposited_step = -1;
  bool auto_deposit = true;
  bool hold = false;
  bool has_held = false;
  int64_t held_step = -1;
  double held_time_ps = 0.0;
  std::vector<double> held_cvs;
  double held_energy_kJ = 0.0;
  bool held_report = false;

  std::vector<double> last_cvs;
  double last_energy_kJ = 0.0;

  std::vector<double> colvar_log;  /* stride: dim + 2 */
  std::vector<double> hills_log;   /* stride: 2*dim + 3 */

  /* Direct hill buffers (used when !use_grid) */
  double* d_widths = nullptr;
  double* d_inv_sigma2 = nullptr;
  double* d_hills = nullptr;
  int* d_hill_count = nullptr;
  int hill_capacity = 0;
  double* d_last_energy_kJ = nullptr;

  /* GPU cubic spline grid buffers (used when use_grid) */
  double* d_grid_axes = nullptr;
  double* d_grid_data = nullptr;
  int* d_spline_row_start = nullptr;
  int* d_spline_cols = nullptr;
  double* d_spline_coeffs = nullptr;

  double normalize_cv(int i, double v) const {
    if (periodic) return minima[i] + floor_mod(v - minima[i], widths[i]);
    return v;
  }

  void rebuild_spline_fields(cudaStream_t stream) {
    if (!use_grid || grid_points <= 0) return;
    const int blocks = (grid_points + kBlockSize - 1) / kBlockSize;
    auto pass = [&](int axis, int in_field, int out_field) {
      spline_pass_kernel<<<blocks, kBlockSize, 0, stream>>>(
          d_spline_row_start, d_spline_cols, d_spline_coeffs, d_grid_data,
          grid_sizes[0], grid_sizes[1], grid_sizes[2],
          axis, spline_row_offsets[axis], in_field, out_field);
    };
    if (dim == 1) {
      pass(0, 0, 1);
    } else if (dim == 2) {
      pass(0, 0, 1);
      pass(1, 0, 2);
      pass(0, 2, 3);
    } else {
      pass(0, 0, 1);
      pass(1, 0, 2);
      pass(2, 0, 3);
      pass(0, 2, 4);
      pass(2, 1, 5);
      pass(1, 3, 6);
      pass(0, 6, 7);
    }
  }

  bool append_hills_batch(int count, const double* centers, const double* applied_heights,
                          double time_ps, bool write_log, cudaStream_t stream, bool& reallocated) {
    reallocated = false;
    if (count <= 0) return true;
    const int stride = dim + 1;
    const double scale = (bias_factor > 1.0) ? (bias_factor / (bias_factor - 1.0)) : 1.0;
    const double biasf_col = (bias_factor > 1.0) ? bias_factor : -1.0;

    for (int k = 0; k < count; ++k) {
      double vals[3] = {0.0, 0.0, 0.0};
      for (int i = 0; i < dim; ++i) {
        vals[i] = normalize_cv(i, centers[k * dim + i]);
        if (!std::isfinite(vals[i])) {
          gLastError = "Non-finite CV value during Metadynamics deposition";
          return false;
        }
        if (use_grid && !periodic && (vals[i] < minima[i] || vals[i] > maxima[i])) {
          gLastError = "CV left nonperiodic Metadynamics grid domain";
          return false;
        }
      }
      const double h = applied_heights[k];
      for (int i = 0; i < dim; ++i) hills.push_back(vals[i]);
      hills.push_back(h);
      const int idx = hill_count;
      hill_count += 1;

      if (use_grid) {
        const int blocks = (grid_points + kBlockSize - 1) / kBlockSize;
        add_hill_to_grid_kernel<<<blocks, kBlockSize, 0, stream>>>(
            d_grid_axes, d_grid_data, dim, periodic,
            grid_sizes[0], grid_sizes[1], grid_sizes[2],
            vals[0], (dim > 1 ? vals[1] : 0.0), (dim > 2 ? vals[2] : 0.0),
            sigmas[0], (dim > 1 ? sigmas[1] : 1.0), (dim > 2 ? sigmas[2] : 1.0),
            h, kMetadCutoff, kMetadExpCutoff, kMetadStretch);
      } else {
        if (hill_count > hill_capacity) {
          int new_cap = std::max(4096, hill_capacity * 2);
          while (new_cap < hill_count) new_cap *= 2;
          if (d_hills) cudaFree(d_hills);
          if (cudaMalloc(&d_hills, (size_t)new_cap * stride * sizeof(double)) != cudaSuccess) {
            gLastError = "CUDA allocation failed growing Metadynamics hill buffer";
            return false;
          }
          hill_capacity = new_cap;
          reallocated = true;
          cudaMemcpyAsync(d_hills, hills.data(), (size_t)hill_count * stride * sizeof(double),
                          cudaMemcpyHostToDevice, stream);
        } else {
          cudaMemcpyAsync(d_hills + (size_t)idx * stride, hills.data() + (size_t)idx * stride,
                          (size_t)stride * sizeof(double), cudaMemcpyHostToDevice, stream);
        }
      }

      if (write_log) {
        hills_log.push_back(time_ps);
        for (int i = 0; i < dim; ++i) hills_log.push_back(vals[i]);
        for (int i = 0; i < dim; ++i) hills_log.push_back(sigmas[i]);
        hills_log.push_back(h * scale);
        hills_log.push_back(biasf_col);
      }
    }
    if (use_grid) {
      rebuild_spline_fields(stream);
    } else {
      cudaMemcpyAsync(d_hill_count, &hill_count, sizeof(int), cudaMemcpyHostToDevice, stream);
    }
    return true;
  }

  bool append_hill(const double* center, double applied_height, double time_ps,
                   cudaStream_t stream, bool& reallocated) {
    return append_hills_batch(1, center, &applied_height, time_ps, true, stream, reallocated);
  }

  void record_colvar(double time_ps, const double* raw_values, double energy_kJ) {
    colvar_log.push_back(time_ps);
    for (int i = 0; i < dim; ++i) colvar_log.push_back(normalize_cv(i, raw_values[i]));
    colvar_log.push_back(energy_kJ);
  }

  ~plumm_acemd_metad() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_widths); freep(d_inv_sigma2); freep(d_hills); freep(d_hill_count); freep(d_last_energy_kJ);
    freep(d_grid_axes); freep(d_grid_data);
    freep(d_spline_row_start); freep(d_spline_cols); freep(d_spline_coeffs);
  }
};

/* =========================================================================
 * Extended-System ABF (eABF + CZAR) Runtime
 * ========================================================================= */

struct plumm_acemd_eabf {
  int dim = 0;
  int grid_size = 0;
  double extended_kT = 0.0;
  uint64_t seed = 0;
  int64_t report_interval = 500;
  std::vector<double> minima, maxima, widths, friction;
  std::vector<int> bins, periodic_per_cv;

  CVSetRuntime cvset;

  std::vector<double> last_cvs;
  double last_state[PLUMM_XS_SIZE] = {};
  int64_t last_step = -1;
  std::vector<double> colvar_log;  /* stride: 5*dim + 2 */

  /* Device buffers */
  double* d_params = nullptr;
  double* d_friction = nullptr;
  double* d_state = nullptr;
  double* d_abf_counts = nullptr;
  double* d_abf_sums = nullptr;
  double* d_czar_counts = nullptr;
  double* d_czar_sums = nullptr;
  long long* d_last_step = nullptr;
  double* d_last_energy_kJ = nullptr;

  double normalize_cv(int i, double v) const {
    if (periodic_per_cv[i]) return minima[i] + floor_mod(v - minima[i], widths[i]);
    return v;
  }

  int colvar_stride() const { return 5 * dim + 2; }

  void record_colvar(double time_ps, const double* raw_values, const double* st) {
    colvar_log.push_back(time_ps);
    for (int i = 0; i < dim; ++i) colvar_log.push_back(normalize_cv(i, raw_values[i]));
    colvar_log.push_back(st[PLUMM_XS_ENERGY]);
    for (int i = 0; i < dim; ++i) colvar_log.push_back(st[PLUMM_XS_LAMBDA_FORCE + i]);
    for (int i = 0; i < dim; ++i) colvar_log.push_back(st[PLUMM_XS_VELOCITY_REPORTED + i]);
    for (int i = 0; i < dim; ++i) colvar_log.push_back(st[PLUMM_XS_BIAS_FORCE + i]);
    for (int i = 0; i < dim; ++i) colvar_log.push_back(st[PLUMM_XS_SPRING_FORCE + i]);
  }

  ~plumm_acemd_eabf() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_params); freep(d_friction); freep(d_state);
    freep(d_abf_counts); freep(d_abf_sums); freep(d_czar_counts); freep(d_czar_sums);
    freep(d_last_step); freep(d_last_energy_kJ);
  }
};

/* =========================================================================
 * Restraint & Wall Runtime (Harmonic, UpperWall, LowerWall, MovingRestraint)
 * ========================================================================= */

struct MovingSchedule {
  int cv_idx = 0;
  int verse = 0;
  std::vector<int64_t> steps;
  std::vector<double> at;
  std::vector<double> kappa;
};

struct plumm_acemd_restraint {
  int dim = 0;
  std::vector<double> minima, maxima, widths;
  std::vector<int> periodic_per_cv;
  int64_t report_interval = 0;
  bool finalized = false;

  CVSetRuntime cvset;
  std::vector<RestraintTermGPU> terms;
  std::vector<MovingSchedule> moving;

  /* MovingRestraint host state (exact PLUMED trapezoidal work). */
  bool has_old = false;
  std::vector<double> old_at, old_kappa, old_f, old_dpotdk;
  std::vector<double> cur_at, cur_kappa, cur_f, cur_dpotdk, work;
  std::vector<double> last_cvs;
  double last_energy_kJ = 0.0;
  double last_force2 = 0.0;
  int64_t last_evaluated_step = -1;

  std::vector<double> colvar_log;

  /* Device buffers */
  double* d_widths = nullptr;
  int* d_periodic = nullptr;
  RestraintTermGPU* d_terms = nullptr;
  double* d_moving_at = nullptr;
  double* d_moving_kappa = nullptr;
  double* d_last_energy_kJ = nullptr;

  double diff_cv(int cv, double a, double b) const {
    double d = b - a;
    if (periodic_per_cv[cv]) d -= widths[cv] * std::floor(d / widths[cv] + 0.5);
    return d;
  }

  double normalize_cv(int cv, double v) const {
    if (periodic_per_cv[cv]) return minima[cv] + floor_mod(v - minima[cv], widths[cv]);
    return v;
  }

  void eval_schedule(int m_idx, int64_t now, double& at_out, double& kappa_out) const {
    const auto& ms = moving[m_idx];
    const auto& st = ms.steps;
    if (now <= st.front()) {
      at_out = ms.at.front();
      kappa_out = ms.kappa.front();
      return;
    }
    if (now >= st.back()) {
      at_out = ms.at.back();
      kappa_out = ms.kappa.back();
      return;
    }
    size_t i = 1;
    while (i + 1 < st.size() && now >= st[i]) ++i;
    const double c2 = (double)(now - st[i - 1]) / (double)(st[i] - st[i - 1]);
    const double c1 = 1.0 - c2;
    kappa_out = c1 * ms.kappa[i - 1] + c2 * ms.kappa[i];
    const double a1 = ms.at[i - 1], a2 = ms.at[i];
    at_out = c1 * a1 + c2 * (a1 + diff_cv(ms.cv_idx, a1, a2));
  }

  int colvar_stride() const {
    if (!moving.empty()) {
      /* time, cvs..., bias, force2, (cntr, work, kappa) per moving term, total_work */
      return 1 + dim + 2 + 3 * (int)moving.size() + 1;
    }
    /* Static restraint/wall: time, cvs..., bias */
    return 1 + dim + 1;
  }

  ~plumm_acemd_restraint() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_widths); freep(d_periodic); freep(d_terms);
    freep(d_moving_at); freep(d_moving_kappa); freep(d_last_energy_kJ);
  }
};

/* =========================================================================
 * OPES_EXPANDED (ECV_MULTITHERMAL) Runtime
 * ========================================================================= */
namespace {

inline double expanded_plus_log1p_exp(double x) {
  return (x > 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
}

inline std::vector<double> expanded_steps(double lmin, double lmax, int count, bool geometric, double shift) {
  std::vector<double> out(count, 0.0);
  if (count == 1) {
    out[0] = 0.5 * (lmin + lmax);
    return out;
  }
  if (geometric) {
    const double log_lo = std::log(lmin + shift);
    const double log_hi = std::log(lmax + shift);
    for (int k = 0; k < count; ++k) {
      out[k] = std::exp(log_lo + (double)k * (log_hi - log_lo) / (double)(count - 1)) - shift;
    }
  } else {
    for (int k = 0; k < count; ++k) {
      out[k] = lmin + (double)k * (lmax - lmin) / (double)(count - 1);
    }
  }
  return out;
}

inline int expanded_estimate_steps(double left, double right, const std::vector<double>& obs) {
  if (left == 0.0 && right == 0.0) return 1;
  const size_t n = obs.size();
  if (n == 0) return 2;
  double obs_min = obs[0], obs_max = obs[0];
  for (double v : obs) {
    if (v < obs_min) obs_min = v;
    if (v > obs_max) obs_max = v;
  }
  auto func = [&](double delta) -> double {
    const double shift = (delta < 0.0) ? obs_max : obs_min;
    double s1 = 0.0, s2 = 0.0;
    for (double v : obs) {
      const double w = std::exp(-delta * (v - shift));
      s1 += w;
      s2 += w * w;
    }
    return (s1 * s1) / s2 / (double)n - 0.5;
  };
  auto hwhm = [&](double side) -> double {
    double a = 0.0, fa = 0.5;
    double b = side, fb = func(side);
    if (fb >= 0.0) return 0.0;
    if (b < 0.0) {
      std::swap(a, b);
      std::swap(fa, fb);
    }
    double c = a, fc = fa;
    int iter = 0;
    while (std::fabs(fc) > 1e-4 && iter < 100000) {
      if (fa * fc > 0.0) { a = c; fa = fc; }
      else { b = c; fb = fc; }
      const double denom = fb - fa;
      if (denom == 0.0) break;
      c = (a * fb - b * fa) / denom;
      fc = func(c);
      ++iter;
    }
    return std::fabs(c);
  };
  double left_hwhm = (left != 0.0) ? hwhm(left) : 0.0;
  double right_hwhm = (right != 0.0) ? hwhm(right) : 0.0;
  if (left_hwhm == 0.0) right_hwhm *= 2.0;
  if (right_hwhm == 0.0) left_hwhm *= 2.0;
  const double spacing = left_hwhm + right_hwhm;
  const int steps = (spacing > 0.0) ? (int)std::ceil(std::fabs(right - left) / spacing) : 0;
  return (steps < 2 || spacing == 0.0) ? 2 : steps;
}

}  // namespace

struct plumm_acemd_expanded {
  double kT = 0.0;
  double temperature = 300.0;
  int max_slots = 100;
  bool automatic = false;
  bool geometric = true;
  int64_t pace = 500;
  int64_t observation_steps = 100;
  int64_t print_stride = 100;
  int64_t report_interval = 500;

  /* PLUMED state */
  std::vector<double> der;           /* endpoints (if automatic) or N slopes */
  std::vector<double> observations;
  std::vector<double> delta_f;       /* empty before init, length N after init */
  double rct = 0.0;
  int64_t counter = 0;
  bool first = true;
  int64_t last_step_handled = -1;
  double last_u_v_dv[3] = {0.0, 0.0, 0.0};

  /* HREX consistent bias_order hold */
  bool hold = false;
  bool has_held = false;
  int64_t held_step = 0;
  double held_time_ps = 0.0;
  double held_u_kJ = 0.0;
  double held_v_kJ = 0.0;
  bool held_report = false;

  /* Device buffers (fixed pointers -> zero CUDA graph invalidation!) */
  double* d_slopes = nullptr;
  double* d_offsets = nullptr;
  int* d_count = nullptr;
  double* d_last_u_v_dv = nullptr;   /* [U_kJ, V_kJ, dV/dU] */

  /* Output logs */
  std::vector<double> colvar_log;    /* 3 doubles per row: [time, U_kJ, bias_kJ] */
  std::vector<double> deltafs_log;   /* (2 + N) doubles per row: [time, rct, DeltaF_0..] */

  bool upload_params(cudaStream_t stream) {
    const int n = (int)delta_f.size();
    if (n > max_slots) {
      gLastError = "More temperatures than max_slots in AcemdOPESExpanded";
      return false;
    }
    if (n > 0) {
      std::vector<double> offsets(n);
      for (int i = 0; i < n; ++i) offsets[i] = delta_f[i] / kT;
      if (cudaMemcpyAsync(d_slopes, der.data(), (size_t)n * sizeof(double),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(d_offsets, offsets.data(), (size_t)n * sizeof(double),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        gLastError = "CUDA error uploading OPES_EXPANDED parameters";
        return false;
      }
    }
    if (cudaMemcpyAsync(d_count, &n, sizeof(int), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      gLastError = "CUDA error uploading OPES_EXPANDED count";
      return false;
    }
    return true;
  }

  bool initialize_from_obs(double time_ps, cudaStream_t stream) {
    if (automatic) {
      const int count = expanded_estimate_steps(der[0], der[1], observations);
      if (count > max_slots) {
        gLastError = "Estimated temperature count (" + std::to_string(count) +
                     ") exceeds max_temperatures (" + std::to_string(max_slots) + ")";
        return false;
      }
      der = expanded_steps(der[0], der[1], count, geometric, 1.0 / kT);
      automatic = false;
    }
    const size_t n = der.size();
    delta_f.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) delta_f[i] = 0.0 + kT * der[i] * observations[0];
    for (size_t t = 1; t < observations.size(); ++t) {
      const double log_t = std::log((double)t);
      const double log1p_term = std::log1p(-1.0 / (1.0 + (double)t));
      for (size_t i = 0; i < n; ++i) {
        const double diff = -der[i] * observations[t] + delta_f[i] / kT - log_t;
        delta_f[i] -= kT * (expanded_plus_log1p_exp(diff) + log1p_term);
      }
    }
    observations.clear();
    counter = 1;
    record_deltafs(time_ps);
    return upload_params(stream);
  }

  bool update_delta_f(double bias_kJ, double energy_kJ, double time_ps, cudaStream_t stream) {
    counter += 1;
    const double log_cm1 = std::log((double)(counter - 1));
    const double increment = kT * expanded_plus_log1p_exp((bias_kJ - rct) / kT - log_cm1);
    for (size_t i = 0; i < der.size(); ++i) {
      const double diff = -der[i] * energy_kJ + (bias_kJ - rct + delta_f[i]) / kT - log_cm1;
      delta_f[i] += increment - kT * expanded_plus_log1p_exp(diff);
    }
    rct += increment + kT * std::log1p(-1.0 / (double)counter);
    if ((counter - 1) % print_stride == 0) record_deltafs(time_ps);
    return upload_params(stream);
  }

  void record_colvar(double time_ps, double u_kJ, double v_kJ) {
    colvar_log.push_back(time_ps);
    colvar_log.push_back(u_kJ);
    colvar_log.push_back(v_kJ);
  }

  void record_deltafs(double time_ps) {
    deltafs_log.push_back(time_ps);
    deltafs_log.push_back(rct);
    for (double f : delta_f) deltafs_log.push_back(f);
  }

  int64_t step_period() const {
    if (pace > 0 && report_interval > 0) return gcd64(pace, report_interval);
    if (pace > 0) return pace;
    return report_interval;
  }

  ~plumm_acemd_expanded() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_slopes); freep(d_offsets); freep(d_count); freep(d_last_u_v_dv);
  }
};

/* =========================================================================
 * ACEMD Hook Callbacks
 * ========================================================================= */

namespace {

void expanded_compute_callback(const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_expanded_t*>(user_data);
  if (!b || !ctx) return;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
  eval_expanded_kernel<<<1, 1, 0, stream>>>(
      ctx->phys_energy_terms, ctx->num_phys_energy_terms, ctx->phys_energy_const,
      b->d_slopes, b->d_offsets, b->d_count, b->kT,
      b->d_last_u_v_dv, ctx->energy_out, ctx->with_energy, ctx->phys_force_scale);
}

int expanded_step_callback(int64_t step, const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_expanded_t*>(user_data);
  if (!b || !ctx) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  if (cudaMemcpyAsync(b->last_u_v_dv, b->d_last_u_v_dv, 3 * sizeof(double),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    gLastError = "CUDA error downloading OPES_EXPANDED energies";
    return -1;
  }
  if (step == b->last_step_handled) return ACEMD5_BIAS_STEP_OK;

  const double u_kJ = b->last_u_v_dv[0];
  const double v_kJ = b->last_u_v_dv[1];
  const double time_ps = (double)step * ctx->timestep_fs * 1e-3;
  const bool do_report = (b->report_interval > 0 && (step % b->report_interval == 0));
  const bool do_pace = (b->pace > 0 && (step % b->pace == 0));

  if (!do_report && !do_pace && !(b->first && b->observation_steps == 1)) {
    if (b->first) b->first = false;
    return ACEMD5_BIAS_STEP_OK;
  }

  if (b->hold && step > 0 && (do_report || do_pace)) {
    b->has_held = true;
    b->held_step = step;
    b->held_time_ps = time_ps;
    b->held_u_kJ = u_kJ;
    b->held_v_kJ = v_kJ;
    b->held_report = do_report;
    return ACEMD5_BIAS_STEP_OK;
  }

  b->last_step_handled = step;
  if (do_report) b->record_colvar(time_ps, u_kJ, v_kJ);

  if (b->first) {
    b->first = false;
    if (b->observation_steps != 1) return ACEMD5_BIAS_STEP_OK;
  }
  if (!do_pace) return ACEMD5_BIAS_STEP_OK;

  if (b->delta_f.empty()) {
    b->observations.push_back(u_kJ);
    if ((int64_t)b->observations.size() == b->observation_steps) {
      if (!b->initialize_from_obs(time_ps, stream)) return -1;
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        gLastError = "CUDA error syncing OPES_EXPANDED init upload";
        return -1;
      }
      return ACEMD5_BIAS_STEP_RECOMPUTE_FORCES;
    }
    return ACEMD5_BIAS_STEP_OK;
  }

  if (!b->update_delta_f(v_kJ, u_kJ, time_ps, stream)) return -1;
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    gLastError = "CUDA error syncing OPES_EXPANDED update upload";
    return -1;
  }
  return ACEMD5_BIAS_STEP_RECOMPUTE_FORCES;
}

void opes_compute_callback(const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_opes_t*>(user_data);
  if (!b || !ctx) return;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  b->cvset.evaluate(ctx, stream);

  if (b->sigma_mode == 1 && ctx->phase == ACEMD5_BIAS_PHASE_MD) {
    track_adaptive_sigma_kernel<<<1, 1, 0, stream>>>(
        b->cvset.d_raw_values, b->d_minima, b->d_widths, b->dim, b->periodic,
        ctx->step_ptr, ctx->step_offset, ctx->timestep_fs,
        b->update_from_ps, b->has_update_until, b->update_until_ps,
        (long long)b->adaptive_sigma_stride,
        b->d_track_last_step, b->d_track_count, b->d_track_started,
        b->d_track_mean, b->d_track_m2);
  }

  eval_direct_opes_kernel<<<1, kBiasBlockSize, 0, stream>>>(
      b->cvset.d_raw_values, b->d_widths, b->d_kernels, b->d_kernel_count, b->d_params,
      b->dim, b->periodic, b->cvset.d_derivs, ctx->energy_out, ctx->with_energy,
      b->d_last_energy_kJ);

  b->cvset.scatter_forces(ctx, stream);
}

int opes_step_callback(int64_t step, const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_opes_t*>(user_data);
  if (!b || !ctx) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  cudaMemcpyAsync(b->last_cvs.data(), b->cvset.d_raw_values, (size_t)b->dim * sizeof(double),
                  cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(&b->last_energy_kJ, b->d_last_energy_kJ, sizeof(double),
                  cudaMemcpyDeviceToHost, stream);

  double extra_kJ = 0.0;
  std::vector<double> extra_vals(b->extra_energy_ptrs.size(), 0.0);
  for (size_t i = 0; i < b->extra_energy_ptrs.size(); ++i) {
    cudaMemcpyAsync(&extra_vals[i], b->extra_energy_ptrs[i], sizeof(double),
                    cudaMemcpyDeviceToHost, stream);
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    gLastError = "CUDA error downloading OPES CV/energy state";
    return -1;
  }
  for (double v : extra_vals) extra_kJ += v;

  const double time_ps = (double)step * ctx->timestep_fs * 1e-3;
  int flags = ACEMD5_BIAS_STEP_OK;

  if (ctx->phase == ACEMD5_BIAS_PHASE_STEP0) {
    if (b->updates_enabled(time_ps)) {
      b->update_started = true;
      if (b->sigma_mode == 1) {
        int one = 1;
        long long zero_step = 0;
        cudaMemcpyAsync(b->d_track_started, &one, sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(b->d_track_last_step, &zero_step, sizeof(long long), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
      }
    }
    if (b->auto_deposit) {
      b->record_colvar(time_ps, b->last_cvs.data(), b->last_energy_kJ, extra_kJ);
    }
    return flags;
  }

  if (b->sigma_mode == 1) b->pull_tracker(stream);
  if (!b->auto_deposit) return flags;

  const bool do_deposit = (b->pace > 0 && step > 0 && (step % b->pace == 0));
  const bool do_report = (b->report_interval > 0 && (step % b->report_interval == 0));

  if (b->hold && (do_deposit || do_report)) {
    b->has_held = true;
    b->held_step = step;
    b->held_time_ps = time_ps;
    b->held_cvs = b->last_cvs;
    b->held_energy_kJ = b->last_energy_kJ;
    b->held_extra_kJ = extra_kJ;
    b->held_report = do_report;
    return flags;
  }

  if (b->updates_enabled(time_ps)) {
    if (!b->update_started) {
      b->update_started = true;
    } else if (do_deposit && step > b->last_deposited_step) {
      const int64_t prev_dep = b->deposition_count;
      bool reallocated = false;
      if (!b->deposit(b->last_cvs.data(), b->last_energy_kJ, extra_kJ, time_ps, stream, reallocated))
        return -1;
      if (b->deposition_count > prev_dep) {
        b->last_deposited_step = step;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
          gLastError = "CUDA error uploading updated OPES kernels";
          return -1;
        }
        flags |= ACEMD5_BIAS_STEP_RECOMPUTE_FORCES;
        if (reallocated) flags |= ACEMD5_BIAS_STEP_DROP_GRAPHS;
      }
    }
  }

  if (do_report) {
    b->record_colvar(time_ps, b->last_cvs.data(), b->last_energy_kJ, extra_kJ);
  }
  return flags;
}

void metad_compute_callback(const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_metad_t*>(user_data);
  if (!b || !ctx) return;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  b->cvset.evaluate(ctx, stream);

  if (b->use_grid) {
    eval_grid_metad_kernel<<<1, 1, 0, stream>>>(
        b->cvset.d_raw_values, b->d_grid_axes, b->d_grid_data,
        b->dim, b->periodic, b->grid_sizes[0], b->grid_sizes[1], b->grid_sizes[2],
        b->cvset.d_derivs, ctx->energy_out, ctx->with_energy, b->d_last_energy_kJ, kKjToKcal);
  } else {
    eval_direct_metad_kernel<<<1, kBiasBlockSize, 0, stream>>>(
        b->cvset.d_raw_values, b->d_widths, b->d_inv_sigma2, b->d_hills, b->d_hill_count,
        b->dim, b->periodic, b->cvset.d_derivs, ctx->energy_out, ctx->with_energy,
        b->d_last_energy_kJ);
  }

  b->cvset.scatter_forces(ctx, stream);
}

int metad_step_callback(int64_t step, const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_metad_t*>(user_data);
  if (!b || !ctx) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  cudaMemcpyAsync(b->last_cvs.data(), b->cvset.d_raw_values, (size_t)b->dim * sizeof(double),
                  cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(&b->last_energy_kJ, b->d_last_energy_kJ, sizeof(double),
                  cudaMemcpyDeviceToHost, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    gLastError = "CUDA error downloading Metadynamics CV/energy state";
    return -1;
  }

  const double time_ps = (double)step * ctx->timestep_fs * 1e-3;
  int flags = ACEMD5_BIAS_STEP_OK;

  if (ctx->phase == ACEMD5_BIAS_PHASE_STEP0) {
    if (b->auto_deposit) {
      b->record_colvar(time_ps, b->last_cvs.data(), b->last_energy_kJ);
    }
    return flags;
  }

  if (!b->auto_deposit) return flags;

  const bool do_report = (b->report_interval > 0 && (step % b->report_interval == 0));
  const bool do_deposit = (b->pace > 0 && step > 0 && (step % b->pace == 0));

  if (b->hold && (do_deposit || do_report)) {
    b->has_held = true;
    b->held_step = step;
    b->held_time_ps = time_ps;
    b->held_cvs = b->last_cvs;
    b->held_energy_kJ = b->last_energy_kJ;
    b->held_report = do_report;
    return flags;
  }

  if (do_report) {
    b->record_colvar(time_ps, b->last_cvs.data(), b->last_energy_kJ);
  }
  if (do_deposit && step > b->last_deposited_step) {
    double h = b->height;
    if (b->bias_factor > 1.0)
      h *= std::exp(-b->last_energy_kJ / (b->kT * (b->bias_factor - 1.0)));
    bool reallocated = false;
    if (!b->append_hill(b->last_cvs.data(), h, time_ps, stream, reallocated)) return -1;
    b->last_deposited_step = step;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      gLastError = "CUDA error uploading Metadynamics hill";
      return -1;
    }
    flags |= ACEMD5_BIAS_STEP_RECOMPUTE_FORCES;
    if (reallocated) flags |= ACEMD5_BIAS_STEP_DROP_GRAPHS;
  }
  return flags;
}

void eabf_compute_callback(const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_eabf_t*>(user_data);
  if (!b || !ctx) return;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  b->cvset.evaluate(ctx, stream);

  eval_eabf_kernel<<<1, 1, 0, stream>>>(
      b->cvset.d_raw_values, b->d_params, b->d_friction, b->extended_kT,
      b->d_state, b->d_abf_counts, b->d_abf_sums, b->d_czar_counts, b->d_czar_sums,
      b->d_last_step, ctx->step_ptr, ctx->step_offset, ctx->timestep_fs,
      (unsigned long long)b->seed, ctx->phase,
      b->cvset.d_derivs, ctx->energy_out, ctx->with_energy, b->d_last_energy_kJ);

  b->cvset.scatter_forces(ctx, stream);
}

int eabf_step_callback(int64_t step, const acemd5_bias_context* ctx, void* user_data) {
  auto* b = static_cast<plumm_acemd_eabf_t*>(user_data);
  if (!b || !ctx) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  cudaMemcpyAsync(b->last_cvs.data(), b->cvset.d_raw_values, (size_t)b->dim * sizeof(double),
                  cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(b->last_state, b->d_state, PLUMM_XS_SIZE * sizeof(double),
                  cudaMemcpyDeviceToHost, stream);
  long long h_last_step = -1;
  cudaMemcpyAsync(&h_last_step, b->d_last_step, sizeof(long long), cudaMemcpyDeviceToHost, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    gLastError = "CUDA error downloading eABF state";
    return -1;
  }
  b->last_step = (int64_t)h_last_step;

  const double time_ps = (double)step * ctx->timestep_fs * 1e-3;
  if (ctx->phase == ACEMD5_BIAS_PHASE_STEP0 ||
      (b->report_interval > 0 && (step % b->report_interval == 0))) {
    b->record_colvar(time_ps, b->last_cvs.data(), b->last_state);
  }
  return ACEMD5_BIAS_STEP_OK;
}

void restraint_compute_callback(const acemd5_bias_context* ctx, void* user_data) {
  auto* r = static_cast<plumm_acemd_restraint_t*>(user_data);
  if (!r || !ctx || !r->finalized) return;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  r->cvset.evaluate(ctx, stream);

  eval_restraints_kernel<<<1, 1, 0, stream>>>(
      r->cvset.d_raw_values, r->d_widths, r->d_periodic, r->d_terms,
      r->d_moving_at, r->d_moving_kappa, r->dim, (int)r->terms.size(),
      r->cvset.d_derivs, ctx->energy_out, ctx->with_energy, r->d_last_energy_kJ);

  r->cvset.scatter_forces(ctx, stream);
}

int restraint_step_callback(int64_t step, const acemd5_bias_context* ctx, void* user_data) {
  auto* r = static_cast<plumm_acemd_restraint_t*>(user_data);
  if (!r || !ctx) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

  cudaMemcpyAsync(r->last_cvs.data(), r->cvset.d_raw_values, (size_t)r->dim * sizeof(double),
                  cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(&r->last_energy_kJ, r->d_last_energy_kJ, sizeof(double),
                  cudaMemcpyDeviceToHost, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    gLastError = "CUDA error downloading restraint CV/energy state";
    return -1;
  }

  const double time_ps = (double)step * ctx->timestep_fs * 1e-3;
  int flags = ACEMD5_BIAS_STEP_OK;

  if (!r->moving.empty() && step != r->last_evaluated_step) {
    const size_t nm = r->moving.size();
    bool params_changed = false;
    double energy_moving = 0.0, force2 = 0.0;
    std::vector<double> new_at(nm), new_kappa(nm);
    for (size_t m = 0; m < nm; ++m) {
      r->eval_schedule((int)m, step, new_at[m], new_kappa[m]);
      if (new_at[m] != r->cur_at[m] || new_kappa[m] != r->cur_kappa[m]) params_changed = true;
    }

    /* PLUMED MovingRestraint::calculate */
    if (!r->moving.empty() && step <= r->moving[0].steps.front()) {
      if (!r->has_old) {
        r->old_f.assign(nm, 0.0);
        r->old_dpotdk.assign(nm, 0.0);
      }
      r->old_at = new_at;
      r->old_kappa = new_kappa;
      r->has_old = true;
    }

    for (size_t m = 0; m < nm; ++m) {
      const int cv = r->moving[m].cv_idx;
      const double cv_norm = r->normalize_cv(cv, r->last_cvs[cv]);
      const double d = r->diff_cv(cv, new_at[m], cv_norm);
      r->cur_f[m] = -new_kappa[m] * d;
      if ((r->moving[m].verse == PLUMM_ACEMD_VERSE_UPPER && d < 0.0) ||
          (r->moving[m].verse == PLUMM_ACEMD_VERSE_LOWER && d > 0.0)) {
        continue;
      }
      r->cur_dpotdk[m] = 0.5 * d * d;
      if (r->has_old) {
        r->work[m] += 0.5 * (r->old_f[m] + r->cur_f[m]) * (new_at[m] - r->old_at[m]) +
                      0.5 * (r->cur_dpotdk[m] + r->old_dpotdk[m]) * (new_kappa[m] - r->old_kappa[m]);
      }
      energy_moving += 0.5 * new_kappa[m] * d * d;
      force2 += r->cur_f[m] * r->cur_f[m];
    }
    r->old_at = new_at;
    r->old_kappa = new_kappa;
    r->old_f = r->cur_f;
    r->old_dpotdk = r->cur_dpotdk;
    r->has_old = true;
    r->cur_at = new_at;
    r->cur_kappa = new_kappa;
    r->last_force2 = force2;
    r->last_evaluated_step = step;

    if (params_changed) {
      cudaMemcpyAsync(r->d_moving_at, r->cur_at.data(), nm * sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(r->d_moving_kappa, r->cur_kappa.data(), nm * sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaStreamSynchronize(stream);
      flags |= ACEMD5_BIAS_STEP_RECOMPUTE_FORCES;
    }

    if (r->report_interval > 0 && (step % r->report_interval == 0)) {
      r->colvar_log.push_back(time_ps);
      for (int i = 0; i < r->dim; ++i) r->colvar_log.push_back(r->normalize_cv(i, r->last_cvs[i]));
      r->colvar_log.push_back(energy_moving);
      r->colvar_log.push_back(force2);
      double total_w = 0.0;
      for (size_t m = 0; m < nm; ++m) {
        r->colvar_log.push_back(r->cur_at[m]);
        r->colvar_log.push_back(r->work[m]);
        r->colvar_log.push_back(r->cur_kappa[m]);
        total_w += r->work[m];
      }
      r->colvar_log.push_back(total_w);
    }
  } else if (r->report_interval > 0 && (step % r->report_interval == 0)) {
    r->colvar_log.push_back(time_ps);
    for (int i = 0; i < r->dim; ++i) r->colvar_log.push_back(r->normalize_cv(i, r->last_cvs[i]));
    r->colvar_log.push_back(r->last_energy_kJ);
  }
  return flags;
}

}  // namespace

/* =========================================================================
 * C API Exports
 * ========================================================================= */

extern "C" {

const char* plumm_acemd_last_error(void) { return gLastError.c_str(); }

/* ---- CVSet Builder ---- */

plumm_acemd_cvset_t* plumm_acemd_cvset_create(void) { return new plumm_acemd_cvset(); }

void plumm_acemd_cvset_destroy(plumm_acemd_cvset_t* cvset) { delete cvset; }

int plumm_acemd_cvset_add_distance(plumm_acemd_cvset_t* cvset, int a, int b, int pbc) {
  if (!cvset) return -1;
  const int idx = cvset->spec.num_cvs++;
  cvset->spec.simple_info.insert(cvset->spec.simple_info.end(), {idx, PLUMM_ACEMD_CV_DISTANCE, pbc ? 1 : 0});
  cvset->spec.simple_atoms.insert(cvset->spec.simple_atoms.end(), {a, b, -1, -1});
  return idx;
}

int plumm_acemd_cvset_add_angle(plumm_acemd_cvset_t* cvset, int a, int b, int c, int pbc) {
  if (!cvset) return -1;
  const int idx = cvset->spec.num_cvs++;
  cvset->spec.simple_info.insert(cvset->spec.simple_info.end(), {idx, PLUMM_ACEMD_CV_ANGLE, pbc ? 1 : 0});
  cvset->spec.simple_atoms.insert(cvset->spec.simple_atoms.end(), {a, b, c, -1});
  return idx;
}

int plumm_acemd_cvset_add_torsion(plumm_acemd_cvset_t* cvset, int a, int b, int c, int d, int pbc) {
  if (!cvset) return -1;
  const int idx = cvset->spec.num_cvs++;
  cvset->spec.simple_info.insert(cvset->spec.simple_info.end(), {idx, PLUMM_ACEMD_CV_TORSION, pbc ? 1 : 0});
  cvset->spec.simple_atoms.insert(cvset->spec.simple_atoms.end(), {a, b, c, d});
  return idx;
}

int plumm_acemd_cvset_add_rg(plumm_acemd_cvset_t* cvset, const int* atoms, int n, int squared) {
  if (!cvset || !atoms || n <= 0) return -1;
  const int idx = cvset->spec.num_cvs++;
  const int begin = (int)cvset->spec.group_particles.size();
  for (int i = 0; i < n; ++i) {
    cvset->spec.group_particles.push_back(atoms[i]);
    cvset->spec.group_entry_cv.push_back(idx);
    cvset->spec.group_weights.push_back(1.0);
    cvset->spec.group_extra.insert(cvset->spec.group_extra.end(), {0.0, 0.0, 0.0, 0.0});
  }
  const int end = (int)cvset->spec.group_particles.size();
  cvset->spec.group_info.insert(cvset->spec.group_info.end(),
                                {begin, end, end, idx, PLUMM_ACEMD_CV_RADIUS_OF_GYRATION, squared ? 1 : 0});
  return idx;
}

int plumm_acemd_cvset_add_centroid_distance(
    plumm_acemd_cvset_t* cvset,
    const int* g1_atoms, const double* g1_weights, int n1,
    const int* g2_atoms, const double* g2_weights, int n2, int pbc) {
  if (!cvset || !g1_atoms || !g1_weights || !g2_atoms || !g2_weights || n1 <= 0 || n2 <= 0) return -1;
  const int idx = cvset->spec.num_cvs++;
  const int begin = (int)cvset->spec.group_particles.size();
  for (int i = 0; i < n1; ++i) {
    cvset->spec.group_particles.push_back(g1_atoms[i]);
    cvset->spec.group_entry_cv.push_back(idx);
    cvset->spec.group_weights.push_back(g1_weights[i]);
    cvset->spec.group_extra.insert(cvset->spec.group_extra.end(), {0.0, 0.0, 0.0, 0.0});
  }
  const int split = (int)cvset->spec.group_particles.size();
  for (int i = 0; i < n2; ++i) {
    cvset->spec.group_particles.push_back(g2_atoms[i]);
    cvset->spec.group_entry_cv.push_back(idx);
    cvset->spec.group_weights.push_back(g2_weights[i]);
    cvset->spec.group_extra.insert(cvset->spec.group_extra.end(), {0.0, 0.0, 0.0, 0.0});
  }
  const int end = (int)cvset->spec.group_particles.size();
  cvset->spec.group_info.insert(cvset->spec.group_info.end(),
                                {begin, split, end, idx, PLUMM_ACEMD_CV_CENTROID_DISTANCE, pbc ? 1 : 0});
  return idx;
}

int plumm_acemd_cvset_add_rmsd(plumm_acemd_cvset_t* cvset, const int* atoms, const double* ref_xyz_nm, int n) {
  if (!cvset || !atoms || !ref_xyz_nm || n <= 0) return -1;
  const int idx = cvset->spec.num_cvs++;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (int i = 0; i < n; ++i) {
    cx += ref_xyz_nm[3 * i + 0];
    cy += ref_xyz_nm[3 * i + 1];
    cz += ref_xyz_nm[3 * i + 2];
  }
  cx /= n; cy /= n; cz /= n;
  double sum_sq = 0.0;
  for (int i = 0; i < n; ++i) {
    const double rx = ref_xyz_nm[3 * i + 0] - cx;
    const double ry = ref_xyz_nm[3 * i + 1] - cy;
    const double rz = ref_xyz_nm[3 * i + 2] - cz;
    cvset->spec.rmsd_particles.push_back(atoms[i]);
    cvset->spec.rmsd_entry_cv.push_back(idx);
    cvset->spec.rmsd_ref.insert(cvset->spec.rmsd_ref.end(), {rx, ry, rz});
    sum_sq += rx * rx + ry * ry + rz * rz;
  }
  cvset->spec.rmsd_starts.push_back((int)cvset->spec.rmsd_particles.size());
  cvset->spec.rmsd_cv.push_back(idx);
  cvset->spec.rmsd_ref_sum.push_back(sum_sq);
  return idx;
}

int plumm_acemd_cvset_add_plumed_rmsd(
    plumm_acemd_cvset_t* cvset, const int* atoms, const double* ref_xyz_nm,
    const double* align_weights, const double* displace_weights, int n,
    int optimal, int squared, int pbc) {
  if (!cvset || !atoms || !ref_xyz_nm || !align_weights || !displace_weights || n <= 0) return -1;
  const int idx = cvset->spec.num_cvs++;
  double sum_a = 0.0, sum_d = 0.0;
  for (int i = 0; i < n; ++i) { sum_a += align_weights[i]; sum_d += displace_weights[i]; }
  std::vector<double> a(n, 1.0 / n), w(n, 1.0 / n);
  if (sum_a > std::numeric_limits<double>::epsilon())
    for (int i = 0; i < n; ++i) a[i] = align_weights[i] / sum_a;
  if (sum_d > std::numeric_limits<double>::epsilon())
    for (int i = 0; i < n; ++i) w[i] = displace_weights[i] / sum_d;
  const bool equal = (a == w);

  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (int i = 0; i < n; ++i) {
    cx += ref_xyz_nm[3 * i + 0] * a[i];
    cy += ref_xyz_nm[3 * i + 1] * a[i];
    cz += ref_xyz_nm[3 * i + 2] * a[i];
  }
  const int begin = (int)cvset->spec.group_particles.size();
  for (int i = 0; i < n; ++i) {
    cvset->spec.group_particles.push_back(atoms[i]);
    cvset->spec.group_entry_cv.push_back(idx);
    cvset->spec.group_weights.push_back(a[i]);
    cvset->spec.group_extra.insert(cvset->spec.group_extra.end(),
                                   {ref_xyz_nm[3 * i + 0] - cx, ref_xyz_nm[3 * i + 1] - cy,
                                    ref_xyz_nm[3 * i + 2] - cz, w[i]});
  }
  const int end = (int)cvset->spec.group_particles.size();
  const int flag = (optimal ? 1 : 0) | (squared ? 2 : 0) | (equal ? 4 : 0) | (pbc ? 8 : 0);
  cvset->spec.group_info.insert(cvset->spec.group_info.end(),
                                {begin, end, end, idx, PLUMM_ACEMD_CV_PLUMED_RMSD, flag});
  return idx;
}

int plumm_acemd_cvset_add_switching_sum(
    plumm_acemd_cvset_t* cvset,
    const int* particles, int n_particles,
    const int* center_starts, int n_centers,
    const int* center_members, const double* center_weights, int n_center_members,
    const double* switches_raw, int n_switches,
    const int* pairs, const int* pair_switches,
    const double* pair_weights, const double* pair_references, int n_pairs,
    int pbc, int squared_distance, int cmdist) {
  if (!cvset || !particles || n_particles <= 0 || !switches_raw || n_switches <= 0) return -1;
  const int idx = cvset->spec.num_cvs++;
  const int particle_base = (int)cvset->spec.sw_particles.size();
  const int center_base = (int)(cvset->spec.sw_center_info.size() / 3);
  const int member_base = (int)cvset->spec.sw_center_members.size();
  const int switch_base = (int)(cvset->spec.sw_switches.size() / kSwitchSize);
  const int pair_base = (int)(cvset->spec.sw_pairs.size() / 2);

  for (int i = 0; i < n_particles; ++i) {
    cvset->spec.sw_particles.push_back(particles[i]);
    cvset->spec.sw_entry_cv.push_back(idx);
  }
  for (int c = 0; c < n_centers; ++c) {
    const int b = center_starts[c], e = center_starts[c + 1];
    double wsum = 0.0;
    for (int j = b; j < e; ++j) wsum += center_weights[j];
    const double inv_wsum = (wsum > 0.0) ? (1.0 / wsum) : (1.0 / std::max(1, e - b));
    cvset->spec.sw_center_info.insert(cvset->spec.sw_center_info.end(),
                                      {member_base + b, member_base + e, pbc ? 1 : 0});
    for (int j = b; j < e; ++j) {
      cvset->spec.sw_center_members.push_back(particle_base + center_members[j]);
      cvset->spec.sw_center_weights.push_back(wsum > 0.0 ? center_weights[j] * inv_wsum : inv_wsum);
      cvset->spec.sw_member_center.push_back(center_base + c);
    }
  }
  for (int s = 0; s < n_switches; ++s) {
    const double r0 = switches_raw[5 * s + 0];
    const double d0 = switches_raw[5 * s + 1];
    const int nn = (int)std::llround(switches_raw[5 * s + 2]);
    const int mm = (int)std::llround(switches_raw[5 * s + 3]);
    const double dmax = switches_raw[5 * s + 4];
    auto sw = prepare_switch(r0, d0, nn, mm, dmax);
    cvset->spec.sw_switches.insert(cvset->spec.sw_switches.end(), sw.begin(), sw.end());
  }
  for (int k = 0; k < n_pairs; ++k) {
    const int a = pairs[2 * k + 0], b = pairs[2 * k + 1];
    const int ga = (a >= 0) ? (particle_base + a) : (-(center_base + (-a - 1)) - 1);
    const int gb = (b >= 0) ? (particle_base + b) : (-(center_base + (-b - 1)) - 1);
    cvset->spec.sw_pairs.push_back(ga);
    cvset->spec.sw_pairs.push_back(gb);
    cvset->spec.sw_pair_switch.push_back(switch_base + pair_switches[k]);
    cvset->spec.sw_pair_terms.push_back(pair_weights[k]);
    cvset->spec.sw_pair_terms.push_back(pair_references[k]);
  }
  SwitchingCVSpec sc;
  sc.cv_idx = idx;
  sc.particle_start = particle_base;
  sc.num_particles = n_particles;
  sc.pair_start = pair_base;
  sc.num_pairs = n_pairs;
  sc.flags = (pbc ? 1 : 0) | (squared_distance ? 2 : 0) | (cmdist ? 4 : 0);
  cvset->spec.sw_cvs.push_back(sc);
  return idx;
}

namespace {
int find_or_add_frame_template(
    CVSetSpec& spec, const int* tmpl_atoms, const double* tmpl_ref_nm,
    const double* tmpl_weights, int n_tmpl, int tmpl_pbc, double ref_center_out[3]) {
  double wsum = 0.0;
  for (int i = 0; i < n_tmpl; ++i) wsum += (tmpl_weights ? tmpl_weights[i] : 1.0);
  const double inv_wsum = 1.0 / wsum;
  double rcenter[3] = {0.0, 0.0, 0.0};
  std::vector<double> norm_w(n_tmpl);
  for (int i = 0; i < n_tmpl; ++i) {
    norm_w[i] = (tmpl_weights ? tmpl_weights[i] : 1.0) * inv_wsum;
    rcenter[0] += norm_w[i] * tmpl_ref_nm[3 * i + 0];
    rcenter[1] += norm_w[i] * tmpl_ref_nm[3 * i + 1];
    rcenter[2] += norm_w[i] * tmpl_ref_nm[3 * i + 2];
  }
  ref_center_out[0] = rcenter[0];
  ref_center_out[1] = rcenter[1];
  ref_center_out[2] = rcenter[2];

  const int pbc_flag = tmpl_pbc ? 1 : 0;
  for (size_t t = 0; t < spec.ft_meta.size(); ++t) {
    const auto& m = spec.ft_meta[t];
    if (m.n != n_tmpl || m.pbc != pbc_flag) continue;
    bool same = (m.ref_center[0] == rcenter[0] && m.ref_center[1] == rcenter[1] && m.ref_center[2] == rcenter[2]);
    for (int i = 0; same && i < n_tmpl; ++i) {
      const int s = m.start + i;
      if (spec.ft_atoms[s] != tmpl_atoms[i] ||
          spec.ft_ref_w[4 * s + 0] != tmpl_ref_nm[3 * i + 0] - rcenter[0] ||
          spec.ft_ref_w[4 * s + 1] != tmpl_ref_nm[3 * i + 1] - rcenter[1] ||
          spec.ft_ref_w[4 * s + 2] != tmpl_ref_nm[3 * i + 2] - rcenter[2] ||
          spec.ft_ref_w[4 * s + 3] != norm_w[i]) {
        same = false;
      }
    }
    if (same) return (int)t;
  }

  const int tidx = (int)spec.ft_meta.size();
  const int start = (int)spec.ft_atoms.size();
  CVSetSpec::FrameTemplateMeta meta;
  meta.start = start;
  meta.n = n_tmpl;
  meta.pbc = pbc_flag;
  meta.ref_center[0] = rcenter[0];
  meta.ref_center[1] = rcenter[1];
  meta.ref_center[2] = rcenter[2];
  spec.ft_meta.push_back(meta);
  spec.ft_info.insert(spec.ft_info.end(), {start, n_tmpl, pbc_flag});
  for (int i = 0; i < n_tmpl; ++i) {
    spec.ft_atoms.push_back(tmpl_atoms[i]);
    spec.ft_ref_w.push_back(tmpl_ref_nm[3 * i + 0] - rcenter[0]);
    spec.ft_ref_w.push_back(tmpl_ref_nm[3 * i + 1] - rcenter[1]);
    spec.ft_ref_w.push_back(tmpl_ref_nm[3 * i + 2] - rcenter[2]);
    spec.ft_ref_w.push_back(norm_w[i]);
  }
  return tidx;
}
}  // namespace

int plumm_acemd_cvset_add_frame_distance(
    plumm_acemd_cvset_t* cvset,
    const int* tmpl_atoms, const double* tmpl_ref_nm, const double* tmpl_weights, int n_tmpl, int tmpl_pbc,
    const double* origin_nm,
    const int* point_atoms, const double* point_weights, int n_point, int point_pbc, int pbc,
    const int* expr_ops, const int* expr_args, int n_ops,
    const double* expr_consts, int n_consts) {
  if (!cvset || !tmpl_atoms || !tmpl_ref_nm || n_tmpl <= 0 || !origin_nm ||
      !point_atoms || n_point <= 0 || !expr_ops || !expr_args || n_ops <= 0) {
    gLastError = "Invalid arguments to plumm_acemd_cvset_add_frame_distance";
    return -1;
  }
  double rcenter[3];
  const int tmpl_idx = find_or_add_frame_template(
      cvset->spec, tmpl_atoms, tmpl_ref_nm, tmpl_weights, n_tmpl, tmpl_pbc, rcenter);
  const int idx = cvset->spec.num_cvs++;

  const int pt_start = (int)cvset->spec.fd_point_atoms.size();
  double pwsum = 0.0;
  for (int i = 0; i < n_point; ++i) pwsum += (point_weights ? point_weights[i] : 1.0);
  const double inv_pw = 1.0 / pwsum;
  for (int i = 0; i < n_point; ++i) {
    cvset->spec.fd_point_atoms.push_back(point_atoms[i]);
    cvset->spec.fd_point_entry_cv.push_back(idx);
    cvset->spec.fd_point_weights.push_back((point_weights ? point_weights[i] : 1.0) * inv_pw);
  }

  const int tf_start = (int)cvset->spec.fd_tmpl_particles.size();
  for (int i = 0; i < n_tmpl; ++i) {
    cvset->spec.fd_tmpl_particles.push_back(tmpl_atoms[i]);
    cvset->spec.fd_tmpl_entry_cv.push_back(idx);
  }

  const int op_start = (int)cvset->spec.fd_expr_ops.size();
  const int c_start = (int)cvset->spec.fd_expr_consts.size();
  for (int i = 0; i < n_ops; ++i) {
    cvset->spec.fd_expr_ops.push_back(expr_ops[i]);
    cvset->spec.fd_expr_args.push_back(expr_args[i]);
  }
  for (int i = 0; i < n_consts; ++i) cvset->spec.fd_expr_consts.push_back(expr_consts[i]);

  const int flags = (pbc ? 1 : 0) | (point_pbc ? 2 : 0);
  cvset->spec.fd_info.insert(cvset->spec.fd_info.end(),
                             {idx, tmpl_idx, pt_start, n_point, flags, op_start, n_ops, c_start, tf_start});
  cvset->spec.fd_u.push_back(origin_nm[0] - rcenter[0]);
  cvset->spec.fd_u.push_back(origin_nm[1] - rcenter[1]);
  cvset->spec.fd_u.push_back(origin_nm[2] - rcenter[2]);
  return idx;
}

int plumm_acemd_cvset_add_frame_coordination(
    plumm_acemd_cvset_t* cvset,
    const int* tmpl_atoms, const double* tmpl_ref_nm, const double* tmpl_weights, int n_tmpl, int tmpl_pbc,
    const double* origin_nm,
    const int* partner_atoms, int n_partners,
    const double* switch_raw, int pbc) {
  if (!cvset || !tmpl_atoms || !tmpl_ref_nm || n_tmpl <= 0 || !origin_nm ||
      !partner_atoms || n_partners <= 0 || !switch_raw) {
    gLastError = "Invalid arguments to plumm_acemd_cvset_add_frame_coordination";
    return -1;
  }
  double rcenter[3];
  const int tmpl_idx = find_or_add_frame_template(
      cvset->spec, tmpl_atoms, tmpl_ref_nm, tmpl_weights, n_tmpl, tmpl_pbc, rcenter);
  const int idx = cvset->spec.num_cvs++;

  const int partner_start = (int)cvset->spec.fc_partners.size();
  for (int i = 0; i < n_partners; ++i) cvset->spec.fc_partners.push_back(partner_atoms[i]);

  const int tf_start = (int)cvset->spec.fc_tmpl_particles.size();
  for (int i = 0; i < n_tmpl; ++i) {
    cvset->spec.fc_tmpl_particles.push_back(tmpl_atoms[i]);
    cvset->spec.fc_tmpl_entry_cv.push_back(idx);
  }

  auto sw = prepare_switch(
      switch_raw[0], switch_raw[1],
      (int)std::llround(switch_raw[2]), (int)std::llround(switch_raw[3]), switch_raw[4]);
  cvset->spec.fc_switches.insert(cvset->spec.fc_switches.end(), sw.begin(), sw.end());

  CVSetSpec::FrameCoordMeta meta;
  meta.cv_idx = idx;
  meta.tmpl_idx = tmpl_idx;
  meta.partner_start = partner_start;
  meta.num_partners = n_partners;
  meta.pbc = pbc ? 1 : 0;
  meta.tf_start = tf_start;
  cvset->spec.fc_meta.push_back(meta);
  cvset->spec.fc_info.insert(cvset->spec.fc_info.end(),
                             {idx, tmpl_idx, partner_start, n_partners, meta.pbc, tf_start});
  cvset->spec.fc_u.push_back(origin_nm[0] - rcenter[0]);
  cvset->spec.fc_u.push_back(origin_nm[1] - rcenter[1]);
  cvset->spec.fc_u.push_back(origin_nm[2] - rcenter[2]);
  return idx;
}

/* ---- OPES ---- */

plumm_acemd_opes_t* plumm_acemd_opes_create_from_cvset(
    const plumm_acemd_cvset_t* cvset,
    const double* minima, const double* maxima, int periodic, int explore,
    double kT, double bias_factor, double prefactor, double epsilon,
    double cutoff2, double val_at_cutoff, double threshold2,
    int adaptive_sigma, int sigma_mode, int64_t adaptive_sigma_stride,
    const double* sigma0, const double* sigma_min, double initial_weight,
    int64_t pace, int64_t report_interval,
    double update_from_ps, int has_update_until, double update_until_ps,
    const double* excluded_boxes, int num_excluded) {
  if (!cvset) { gLastError = "null cvset"; return nullptr; }
  const int dim = cvset->spec.num_cvs;
  if (dim < 1 || dim > 3) { gLastError = "OPES requires 1 to 3 CVs"; return nullptr; }

  auto* b = new plumm_acemd_opes();
  b->dim = dim;
  b->periodic = periodic ? 1 : 0;
  b->explore = explore ? 1 : 0;
  b->kT = kT;
  b->bias_factor = bias_factor;
  b->prefactor = prefactor;
  b->epsilon = epsilon;
  b->cutoff2 = cutoff2;
  b->val_at_cutoff = val_at_cutoff;
  b->threshold2 = threshold2;
  b->adaptive_sigma = adaptive_sigma ? 1 : 0;
  b->sigma_mode = sigma_mode ? 1 : 0;
  b->adaptive_sigma_stride = adaptive_sigma_stride;
  b->pace = pace;
  b->report_interval = report_interval;
  b->update_from_ps = update_from_ps;
  b->has_update_until = has_update_until ? 1 : 0;
  b->update_until_ps = update_until_ps;
  b->num_excluded = num_excluded;
  if (num_excluded > 0 && excluded_boxes)
    b->excluded_boxes.assign(excluded_boxes, excluded_boxes + (size_t)(2 * dim * num_excluded));

  b->minima.assign(minima, minima + dim);
  b->maxima.assign(maxima, maxima + dim);
  b->widths.resize(dim);
  for (int i = 0; i < dim; ++i) b->widths[i] = maxima[i] - minima[i];
  b->sigma0.assign(sigma0, sigma0 + dim);
  b->sigma_min.assign(sigma_min, sigma_min + dim);

  if (!b->cvset.init(cvset->spec, gLastError)) { delete b; return nullptr; }

  b->kernel_set = PlummPlugin::PlummKernelSet(dim, b->periodic != 0, b->minima, b->widths);
  b->sum_weights = initial_weight;
  b->sum_weights_sq = initial_weight * initial_weight;
  b->zed = 1.0;
  b->deposition_count = 0;
  b->revision = 0;
  b->adaptive_mean.assign(dim, 0.0);
  b->adaptive_m2.assign(dim, 0.0);
  b->last_cvs.assign(dim, 0.0);
  b->last_energy_kJ = prefactor * kT * std::log(epsilon);

  const int stride = 2 * dim + 1;
  b->kernel_capacity = 1024;
  cudaError_t err = cudaSuccess;
  err = cudaMalloc(&b->d_minima, (size_t)dim * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_widths, (size_t)dim * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_params, 5 * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_kernel_count, sizeof(int));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_kernels, (size_t)b->kernel_capacity * stride * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_last_energy_kJ, sizeof(double));
  if (err == cudaSuccess && b->sigma_mode == 1) {
    err = cudaMalloc(&b->d_track_last_step, sizeof(long long));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_track_count, sizeof(long long));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_track_started, sizeof(int));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_track_mean, (size_t)dim * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_track_m2, (size_t)dim * sizeof(double));
  }
  if (err != cudaSuccess) {
    gLastError = std::string("CUDA allocation failed: ") + cudaGetErrorString(err);
    delete b;
    return nullptr;
  }

  cudaMemcpy(b->d_minima, b->minima.data(), (size_t)dim * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(b->d_widths, b->widths.data(), (size_t)dim * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(b->d_last_energy_kJ, &b->last_energy_kJ, sizeof(double), cudaMemcpyHostToDevice);
  if (b->sigma_mode == 1) {
    long long neg1 = -1, zero_ll = 0;
    int zero_i = 0;
    cudaMemcpy(b->d_track_last_step, &neg1, sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemcpy(b->d_track_count, &zero_ll, sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemcpy(b->d_track_started, &zero_i, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(b->d_track_mean, 0, (size_t)dim * sizeof(double));
    cudaMemset(b->d_track_m2, 0, (size_t)dim * sizeof(double));
  }
  b->sync_to_device(0);
  cudaDeviceSynchronize();
  return b;
}

plumm_acemd_opes_t* plumm_acemd_opes_create(
    int dim, const int* cv_types, const int* cv_pbc, const int* cv_atoms,
    const double* minima, const double* maxima, int periodic, int explore,
    double kT, double bias_factor, double prefactor, double epsilon,
    double cutoff2, double val_at_cutoff, double threshold2, int adaptive_sigma,
    const double* sigma0, const double* sigma_min, double initial_weight,
    int64_t pace, int64_t report_interval) {
  auto* cvset = plumm_acemd_cvset_create();
  for (int i = 0; i < dim; ++i) {
    if (cv_types[i] == PLUMM_ACEMD_CV_DISTANCE)
      plumm_acemd_cvset_add_distance(cvset, cv_atoms[4 * i], cv_atoms[4 * i + 1], cv_pbc[i]);
    else if (cv_types[i] == PLUMM_ACEMD_CV_ANGLE)
      plumm_acemd_cvset_add_angle(cvset, cv_atoms[4 * i], cv_atoms[4 * i + 1], cv_atoms[4 * i + 2], cv_pbc[i]);
    else
      plumm_acemd_cvset_add_torsion(cvset, cv_atoms[4 * i], cv_atoms[4 * i + 1], cv_atoms[4 * i + 2],
                                    cv_atoms[4 * i + 3], cv_pbc[i]);
  }
  auto* res = plumm_acemd_opes_create_from_cvset(
      cvset, minima, maxima, periodic, explore, kT, bias_factor, prefactor, epsilon,
      cutoff2, val_at_cutoff, threshold2, adaptive_sigma, 0, 0, sigma0, sigma_min,
      initial_weight, pace, report_interval, 0.0, 0, 0.0, nullptr, 0);
  plumm_acemd_cvset_destroy(cvset);
  return res;
}

void plumm_acemd_opes_destroy(plumm_acemd_opes_t* bias) { delete bias; }

int plumm_acemd_opes_add_extra_bias(plumm_acemd_opes_t* bias, const double* device_energy_kJ_ptr) {
  if (!bias || !device_energy_kJ_ptr) return -1;
  if (bias->explore) {
    gLastError = "extra_biases is supported only by OPES_METAD";
    return -1;
  }
  bias->extra_energy_ptrs.push_back(device_energy_kJ_ptr);
  return 0;
}

void* plumm_acemd_opes_compute_fn(void) { return reinterpret_cast<void*>(&opes_compute_callback); }
void* plumm_acemd_opes_step_fn(void) { return reinterpret_cast<void*>(&opes_step_callback); }

int64_t plumm_acemd_opes_step_period(const plumm_acemd_opes_t* bias) {
  if (!bias) return 0;
  if (bias->pace > 0 && bias->report_interval > 0) return gcd64(bias->pace, bias->report_interval);
  if (bias->pace > 0) return bias->pace;
  return bias->report_interval > 0 ? bias->report_interval : 0;
}

const double* plumm_acemd_opes_energy_ptr(const plumm_acemd_opes_t* bias) {
  return bias ? bias->d_last_energy_kJ : nullptr;
}

int plumm_acemd_opes_set_state(
    plumm_acemd_opes_t* bias, const double* rows, int count,
    double sum_weights, double sum_weights_sq, double zed,
    int64_t deposition_count, int64_t revision) {
  if (!bias || count < 0 || (count > 0 && !rows)) {
    gLastError = "set_state: bad arguments";
    return -1;
  }
  const int stride = 2 * bias->dim + 1;
  bias->kernel_set.clear();
  if (count > 0) bias->kernel_set.rows.assign(rows, rows + (size_t)count * stride);
  bias->sum_weights = sum_weights;
  bias->sum_weights_sq = sum_weights_sq;
  bias->zed = zed;
  bias->deposition_count = deposition_count;
  bias->revision = revision;
  bias->sync_to_device(0);
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_opes_deposit_host(plumm_acemd_opes_t* bias, const double* values, double energy_kJ, double time_ps) {
  if (!bias || !values) { gLastError = "deposit_host: bad arguments"; return -1; }
  bool reallocated = false;
  if (!bias->deposit(values, energy_kJ, 0.0, time_ps, 0, reallocated)) return -1;
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_opes_prepare_walker_kernel(
    plumm_acemd_opes_t* bias, const double* values, double weight, double logweight,
    double size_for_shrink, double* row_out) {
  if (!bias || !values || !row_out) { gLastError = "prepare_walker_kernel: bad arguments"; return -1; }
  if (!bias->prepare_walker_kernel(values, weight, logweight, size_for_shrink, row_out, 0)) return -1;
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_opes_deposit_batch(
    plumm_acemd_opes_t* bias, int count, const double* kernels_rows,
    const double* weights, const double* logweights, double time_ps, int write_log) {
  if (!bias || count < 0 || (count > 0 && (!kernels_rows || !weights || !logweights))) {
    gLastError = "opes_deposit_batch: bad arguments";
    return -1;
  }
  bool reallocated = false;
  if (!bias->deposit_batch(count, kernels_rows, weights, logweights, time_ps, write_log != 0, 0, reallocated))
    return -1;
  cudaDeviceSynchronize();
  return reallocated ? 1 : 0;
}

void plumm_acemd_opes_set_auto_deposit(plumm_acemd_opes_t* bias, int enabled) {
  if (bias) bias->auto_deposit = (enabled != 0);
}

void plumm_acemd_opes_set_hold(plumm_acemd_opes_t* bias, int hold) {
  if (bias) bias->hold = (hold != 0);
}

int plumm_acemd_opes_has_held(const plumm_acemd_opes_t* bias) {
  return (bias && bias->has_held) ? 1 : 0;
}

int plumm_acemd_opes_release_hold(plumm_acemd_opes_t* bias) {
  if (!bias) return -1;
  if (!bias->has_held) return 0;
  bias->has_held = false;
  bool reallocated = false;
  const int64_t step = bias->held_step;
  const double time_ps = bias->held_time_ps;
  if (bias->updates_enabled(time_ps)) {
    if (!bias->update_started) {
      bias->update_started = true;
    } else if (bias->pace > 0 && step > 0 && (step % bias->pace == 0) && step > bias->last_deposited_step) {
      if (!bias->deposit(bias->held_cvs.data(), bias->held_energy_kJ, bias->held_extra_kJ, time_ps, 0, reallocated))
        return -1;
      bias->last_deposited_step = step;
      cudaDeviceSynchronize();
    }
  }
  if (bias->held_report) {
    bias->record_colvar(time_ps, bias->held_cvs.data(), bias->held_energy_kJ, bias->held_extra_kJ);
  }
  return reallocated ? 1 : 0;
}

void plumm_acemd_opes_record_colvar_now(plumm_acemd_opes_t* bias, double time_ps, double extra_kJ) {
  if (!bias) return;
  bias->record_colvar(time_ps, bias->last_cvs.data(), bias->last_energy_kJ, extra_kJ);
}

int plumm_acemd_opes_get_state(
    const plumm_acemd_opes_t* bias, double* cvs_out, double* energy_kJ_out,
    double* rct_kJ_out, double* zed_out, double* neff_out,
    double* sum_weights_out, double* sum_weights_sq_out,
    int* nker_out, int64_t* deposition_count_out) {
  if (!bias) return -1;
  std::vector<double> cvs(bias->dim, 0.0);
  double energy = bias->last_energy_kJ;
  if (bias->cvset.d_raw_values && bias->d_last_energy_kJ) {
    cudaMemcpy(cvs.data(), bias->cvset.d_raw_values, (size_t)bias->dim * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&energy, bias->d_last_energy_kJ, sizeof(double), cudaMemcpyDeviceToHost);
  } else {
    cvs = bias->last_cvs;
  }
  if (cvs_out)
    for (int i = 0; i < bias->dim; ++i) cvs_out[i] = bias->normalize_cv(i, cvs[i]);
  if (energy_kJ_out) *energy_kJ_out = energy;
  if (rct_kJ_out) *rct_kJ_out = bias->rct();
  if (zed_out) *zed_out = bias->zed;
  if (neff_out) *neff_out = bias->neff();
  if (sum_weights_out) *sum_weights_out = bias->sum_weights;
  if (sum_weights_sq_out) *sum_weights_sq_out = bias->sum_weights_sq;
  if (nker_out) *nker_out = bias->kernel_set.size();
  if (deposition_count_out) *deposition_count_out = bias->deposition_count;
  return 0;
}

int plumm_acemd_opes_get_adaptive_state(
    const plumm_acemd_opes_t* bias, int64_t* count_out, int* initialized_out,
    double* mean_out, double* m2_out, double* sigma0_out) {
  if (!bias) return -1;
  if (count_out) *count_out = bias->adaptive_count;
  if (initialized_out) *initialized_out = bias->adaptive_initialized ? 1 : 0;
  if (mean_out) std::memcpy(mean_out, bias->adaptive_mean.data(), (size_t)bias->dim * sizeof(double));
  if (m2_out) std::memcpy(m2_out, bias->adaptive_m2.data(), (size_t)bias->dim * sizeof(double));
  if (sigma0_out) std::memcpy(sigma0_out, bias->sigma0.data(), (size_t)bias->dim * sizeof(double));
  return 0;
}

int plumm_acemd_opes_get_kernels(const plumm_acemd_opes_t* bias, double* rows_out, int max_rows) {
  if (!bias) return -1;
  const int n = bias->kernel_set.size();
  const int copy_n = std::min(n, max_rows);
  if (rows_out && copy_n > 0)
    std::memcpy(rows_out, bias->kernel_set.rows.data(), (size_t)copy_n * (2 * bias->dim + 1) * sizeof(double));
  return n;
}

int plumm_acemd_opes_colvar_stride(const plumm_acemd_opes_t* bias) {
  return bias ? bias->colvar_stride() : 0;
}

int plumm_acemd_opes_colvar_count(const plumm_acemd_opes_t* bias) {
  if (!bias) return 0;
  const int s = bias->colvar_stride();
  return s > 0 ? (int)(bias->colvar_log.size() / (size_t)s) : 0;
}

int plumm_acemd_opes_get_colvar(const plumm_acemd_opes_t* bias, double* out, int max_rows) {
  if (!bias) return -1;
  const int stride = bias->colvar_stride();
  const int n = (int)(bias->colvar_log.size() / (size_t)stride);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, bias->colvar_log.data(), (size_t)copy_n * stride * sizeof(double));
  return n;
}

int plumm_acemd_opes_kernel_log_count(const plumm_acemd_opes_t* bias) {
  if (!bias) return 0;
  return (int)(bias->kernel_log.size() / (size_t)(2 * bias->dim + 3));
}

int plumm_acemd_opes_get_kernel_log(const plumm_acemd_opes_t* bias, double* out, int max_rows) {
  if (!bias) return -1;
  const int stride = 2 * bias->dim + 3;
  const int n = (int)(bias->kernel_log.size() / (size_t)stride);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, bias->kernel_log.data(), (size_t)copy_n * stride * sizeof(double));
  return n;
}

void plumm_acemd_opes_clear_logs(plumm_acemd_opes_t* bias) {
  if (!bias) return;
  bias->colvar_log.clear();
  bias->kernel_log.clear();
}

/* ---- Metadynamics ---- */

plumm_acemd_metad_t* plumm_acemd_metad_create(
    const plumm_acemd_cvset_t* cvset,
    const double* minima, const double* maxima, const double* sigmas,
    const int* grid_points,
    int periodic, double kT, double height, double bias_factor,
    int64_t pace, int64_t report_interval) {
  if (!cvset) { gLastError = "null cvset"; return nullptr; }
  const int dim = cvset->spec.num_cvs;
  if (dim < 1 || dim > 3) { gLastError = "Metadynamics requires 1 to 3 CVs"; return nullptr; }

  auto* b = new plumm_acemd_metad();
  b->dim = dim;
  b->periodic = periodic ? 1 : 0;
  b->kT = kT;
  b->height = height;
  b->bias_factor = bias_factor;
  b->pace = pace;
  b->report_interval = report_interval;
  b->minima.assign(minima, minima + dim);
  b->maxima.assign(maxima, maxima + dim);
  b->sigmas.assign(sigmas, sigmas + dim);
  b->widths.resize(dim);
  b->inv_sigma2.resize(dim);
  for (int i = 0; i < dim; ++i) {
    b->widths[i] = maxima[i] - minima[i];
    b->inv_sigma2[i] = 1.0 / (sigmas[i] * sigmas[i]);
  }
  b->last_cvs.assign(dim, 0.0);
  b->last_energy_kJ = 0.0;

  if (grid_points && grid_points[0] > 0) {
    b->use_grid = true;
    b->grid_points = 1;
    for (int i = 0; i < 3; ++i) {
      b->grid_sizes[i] = (i < dim) ? grid_points[i] : 1;
      if (i < dim && b->grid_sizes[i] < 4) {
        gLastError = "Metadynamics grid requires at least 4 grid_points per axis";
        delete b;
        return nullptr;
      }
      b->grid_points *= b->grid_sizes[i];
    }
    b->num_fields = (dim == 1) ? 2 : (dim == 2 ? 4 : 8);
  }

  if (!b->cvset.init(cvset->spec, gLastError)) { delete b; return nullptr; }

  cudaError_t err = cudaSuccess;
  err = cudaMalloc(&b->d_last_energy_kJ, sizeof(double));
  if (b->use_grid) {
    std::vector<double> axes;
    std::vector<int> row_start, cols;
    std::vector<double> coeffs;
    const int mode = (dim == 1) ? 0 : 1;
    for (int i = 0; i < dim; ++i) {
      auto ax = spline_grid_axis(b->grid_sizes[i], b->minima[i], b->maxima[i]);
      axes.insert(axes.end(), ax.begin(), ax.end());
      b->spline_row_offsets[i] = (int)row_start.size();
      build_spline_operator(ax, b->periodic != 0, mode, row_start, cols, coeffs);
    }
    if (err == cudaSuccess) err = cudaMalloc(&b->d_grid_axes, axes.size() * sizeof(double));
    if (err == cudaSuccess)
      err = cudaMalloc(&b->d_grid_data, (size_t)b->num_fields * (size_t)b->grid_points * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_spline_row_start, row_start.size() * sizeof(int));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_spline_cols, std::max<size_t>(1, cols.size()) * sizeof(int));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_spline_coeffs, std::max<size_t>(1, coeffs.size()) * sizeof(double));
    if (err != cudaSuccess) {
      gLastError = std::string("CUDA allocation failed in metad_create (grid): ") + cudaGetErrorString(err);
      delete b;
      return nullptr;
    }
    cudaMemcpy(b->d_grid_axes, axes.data(), axes.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemset(b->d_grid_data, 0, (size_t)b->num_fields * (size_t)b->grid_points * sizeof(double));
    cudaMemcpy(b->d_spline_row_start, row_start.data(), row_start.size() * sizeof(int), cudaMemcpyHostToDevice);
    if (!cols.empty()) {
      cudaMemcpy(b->d_spline_cols, cols.data(), cols.size() * sizeof(int), cudaMemcpyHostToDevice);
      cudaMemcpy(b->d_spline_coeffs, coeffs.data(), coeffs.size() * sizeof(double), cudaMemcpyHostToDevice);
    }
  } else {
    const int stride = dim + 1;
    b->hill_capacity = 4096;
    if (err == cudaSuccess) err = cudaMalloc(&b->d_widths, (size_t)dim * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_inv_sigma2, (size_t)dim * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_hills, (size_t)b->hill_capacity * stride * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&b->d_hill_count, sizeof(int));
    if (err != cudaSuccess) {
      gLastError = std::string("CUDA allocation failed in metad_create: ") + cudaGetErrorString(err);
      delete b;
      return nullptr;
    }
    cudaMemcpy(b->d_widths, b->widths.data(), (size_t)dim * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(b->d_inv_sigma2, b->inv_sigma2.data(), (size_t)dim * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemset(b->d_hill_count, 0, sizeof(int));
  }
  cudaMemset(b->d_last_energy_kJ, 0, sizeof(double));
  cudaDeviceSynchronize();
  return b;
}

void plumm_acemd_metad_destroy(plumm_acemd_metad_t* bias) { delete bias; }
void* plumm_acemd_metad_compute_fn(void) { return reinterpret_cast<void*>(&metad_compute_callback); }
void* plumm_acemd_metad_step_fn(void) { return reinterpret_cast<void*>(&metad_step_callback); }

int64_t plumm_acemd_metad_step_period(const plumm_acemd_metad_t* bias) {
  if (!bias) return 0;
  if (bias->pace > 0 && bias->report_interval > 0) return gcd64(bias->pace, bias->report_interval);
  if (bias->pace > 0) return bias->pace;
  return bias->report_interval > 0 ? bias->report_interval : 0;
}

const double* plumm_acemd_metad_energy_ptr(const plumm_acemd_metad_t* bias) {
  return bias ? bias->d_last_energy_kJ : nullptr;
}

int plumm_acemd_metad_deposit_host(plumm_acemd_metad_t* bias, const double* center,
                                   double applied_height, double time_ps) {
  if (!bias || !center) { gLastError = "metad_deposit_host: bad arguments"; return -1; }
  bool reallocated = false;
  if (!bias->append_hill(center, applied_height, time_ps, 0, reallocated)) return -1;
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_metad_deposit_batch(plumm_acemd_metad_t* bias, int count, const double* centers,
                                    const double* applied_heights, double time_ps, int write_log) {
  if (!bias || count < 0 || (count > 0 && (!centers || !applied_heights))) {
    gLastError = "metad_deposit_batch: bad arguments";
    return -1;
  }
  bool reallocated = false;
  if (!bias->append_hills_batch(count, centers, applied_heights, time_ps, write_log != 0, 0, reallocated))
    return -1;
  cudaDeviceSynchronize();
  return reallocated ? 1 : 0;
}

void plumm_acemd_metad_set_auto_deposit(plumm_acemd_metad_t* bias, int enabled) {
  if (bias) bias->auto_deposit = (enabled != 0);
}

void plumm_acemd_metad_set_hold(plumm_acemd_metad_t* bias, int hold) {
  if (bias) bias->hold = (hold != 0);
}

int plumm_acemd_metad_has_held(const plumm_acemd_metad_t* bias) {
  return (bias && bias->has_held) ? 1 : 0;
}

int plumm_acemd_metad_release_hold(plumm_acemd_metad_t* bias) {
  if (!bias) return -1;
  if (!bias->has_held) return 0;
  bias->has_held = false;
  bool reallocated = false;
  const int64_t step = bias->held_step;
  const double time_ps = bias->held_time_ps;
  if (bias->held_report) {
    bias->record_colvar(time_ps, bias->held_cvs.data(), bias->held_energy_kJ);
  }
  if (bias->pace > 0 && step > 0 && (step % bias->pace == 0) && step > bias->last_deposited_step) {
    double h = bias->height;
    if (bias->bias_factor > 1.0)
      h *= std::exp(-bias->held_energy_kJ / (bias->kT * (bias->bias_factor - 1.0)));
    if (!bias->append_hill(bias->held_cvs.data(), h, time_ps, 0, reallocated)) return -1;
    bias->last_deposited_step = step;
    cudaDeviceSynchronize();
  }
  return reallocated ? 1 : 0;
}

void plumm_acemd_metad_record_colvar_now(plumm_acemd_metad_t* bias, double time_ps) {
  if (!bias) return;
  bias->record_colvar(time_ps, bias->last_cvs.data(), bias->last_energy_kJ);
}

int plumm_acemd_metad_get_grid(const plumm_acemd_metad_t* bias, double* out, int max_points) {
  if (!bias || !bias->use_grid) return 0;
  const int copy_n = std::min(bias->grid_points, max_points);
  if (out && copy_n > 0) {
    cudaMemcpy(out, bias->d_grid_data, (size_t)copy_n * sizeof(double), cudaMemcpyDeviceToHost);
  }
  return bias->grid_points;
}

int plumm_acemd_metad_set_grid(plumm_acemd_metad_t* bias, const double* values, int num_points) {
  if (!bias || !bias->use_grid || !values || num_points != bias->grid_points) {
    gLastError = "metad_set_grid: grid size mismatch or grid not enabled";
    return -1;
  }
  cudaMemcpy(bias->d_grid_data, values, (size_t)num_points * sizeof(double), cudaMemcpyHostToDevice);
  bias->rebuild_spline_fields(0);
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_metad_get_state(const plumm_acemd_metad_t* bias, double* cvs_out,
                                double* energy_kJ_out, int* hill_count_out) {
  if (!bias) return -1;
  std::vector<double> cvs(bias->dim, 0.0);
  double energy = bias->last_energy_kJ;
  if (bias->cvset.d_raw_values && bias->d_last_energy_kJ) {
    cudaMemcpy(cvs.data(), bias->cvset.d_raw_values, (size_t)bias->dim * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&energy, bias->d_last_energy_kJ, sizeof(double), cudaMemcpyDeviceToHost);
  } else {
    cvs = bias->last_cvs;
  }
  if (cvs_out)
    for (int i = 0; i < bias->dim; ++i) cvs_out[i] = bias->normalize_cv(i, cvs[i]);
  if (energy_kJ_out) *energy_kJ_out = energy;
  if (hill_count_out) *hill_count_out = bias->hill_count;
  return 0;
}

int plumm_acemd_metad_get_hills(const plumm_acemd_metad_t* bias, double* rows_out, int max_rows) {
  if (!bias) return -1;
  const int n = bias->hill_count;
  const int copy_n = std::min(n, max_rows);
  if (rows_out && copy_n > 0)
    std::memcpy(rows_out, bias->hills.data(), (size_t)copy_n * (bias->dim + 1) * sizeof(double));
  return n;
}

int plumm_acemd_metad_colvar_count(const plumm_acemd_metad_t* bias) {
  if (!bias) return 0;
  return (int)(bias->colvar_log.size() / (size_t)(bias->dim + 2));
}

int plumm_acemd_metad_get_colvar(const plumm_acemd_metad_t* bias, double* out, int max_rows) {
  if (!bias) return -1;
  const int stride = bias->dim + 2;
  const int n = (int)(bias->colvar_log.size() / (size_t)stride);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, bias->colvar_log.data(), (size_t)copy_n * stride * sizeof(double));
  return n;
}

int plumm_acemd_metad_hills_log_count(const plumm_acemd_metad_t* bias) {
  if (!bias) return 0;
  return (int)(bias->hills_log.size() / (size_t)(2 * bias->dim + 3));
}

int plumm_acemd_metad_get_hills_log(const plumm_acemd_metad_t* bias, double* out, int max_rows) {
  if (!bias) return -1;
  const int stride = 2 * bias->dim + 3;
  const int n = (int)(bias->hills_log.size() / (size_t)stride);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, bias->hills_log.data(), (size_t)copy_n * stride * sizeof(double));
  return n;
}

void plumm_acemd_metad_clear_logs(plumm_acemd_metad_t* bias) {
  if (!bias) return;
  bias->colvar_log.clear();
  bias->hills_log.clear();
}

/* ---- Restraints & Walls ---- */

plumm_acemd_restraint_t* plumm_acemd_restraint_create(
    const plumm_acemd_cvset_t* cvset,
    const double* minima, const double* maxima, const int* periodic_per_cv,
    int64_t report_interval) {
  if (!cvset || cvset->spec.num_cvs <= 0) {
    gLastError = "restraint requires a non-empty cvset";
    return nullptr;
  }
  auto* r = new plumm_acemd_restraint();
  r->dim = cvset->spec.num_cvs;
  r->minima.assign(minima, minima + r->dim);
  r->maxima.assign(maxima, maxima + r->dim);
  r->widths.resize(r->dim);
  for (int i = 0; i < r->dim; ++i) r->widths[i] = maxima[i] - minima[i];
  r->periodic_per_cv.assign(periodic_per_cv, periodic_per_cv + r->dim);
  r->report_interval = report_interval;
  r->last_cvs.assign(r->dim, 0.0);

  if (!r->cvset.init(cvset->spec, gLastError)) { delete r; return nullptr; }
  return r;
}

int plumm_acemd_restraint_add_harmonic(plumm_acemd_restraint_t* r, int cv_idx, double center, double k) {
  if (!r || r->finalized || cv_idx < 0 || cv_idx >= r->dim || k < 0.0) return -1;
  RestraintTermGPU t{};
  t.cv_idx = cv_idx; t.kind = 0; t.p0 = center; t.p1 = k;
  r->terms.push_back(t);
  return 0;
}

int plumm_acemd_restraint_add_wall(plumm_acemd_restraint_t* r, int cv_idx, int is_upper,
                                   double at, double kappa, double exp_val, double eps, double offset) {
  if (!r || r->finalized || cv_idx < 0 || cv_idx >= r->dim || kappa < 0.0 || eps <= 0.0 || exp_val < 1.0)
    return -1;
  RestraintTermGPU t{};
  t.cv_idx = cv_idx; t.kind = is_upper ? 1 : 2;
  t.p0 = at; t.p1 = kappa; t.p2 = exp_val; t.p3 = eps; t.p4 = offset;
  r->terms.push_back(t);
  return 0;
}

int plumm_acemd_restraint_add_moving(plumm_acemd_restraint_t* r, int cv_idx, int verse,
                                     int n_steps, const int64_t* steps,
                                     const double* at, const double* kappa) {
  if (!r || r->finalized || cv_idx < 0 || cv_idx >= r->dim || n_steps <= 0 || !steps || !at || !kappa)
    return -1;
  MovingSchedule ms;
  ms.cv_idx = cv_idx;
  ms.verse = verse;
  ms.steps.assign(steps, steps + n_steps);
  ms.at.assign(at, at + n_steps);
  ms.kappa.assign(kappa, kappa + n_steps);
  const int slot = (int)r->moving.size();
  r->moving.push_back(std::move(ms));

  RestraintTermGPU t{};
  t.cv_idx = cv_idx; t.kind = 3; t.verse = verse; t.moving_slot = slot;
  r->terms.push_back(t);
  return 0;
}

int plumm_acemd_restraint_finalize(plumm_acemd_restraint_t* r) {
  if (!r || r->finalized || r->terms.empty()) {
    gLastError = "restraint_finalize: bad state or no terms";
    return -1;
  }
  cudaError_t err = cudaSuccess;
  err = cudaMalloc(&r->d_widths, (size_t)r->dim * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&r->d_periodic, (size_t)r->dim * sizeof(int));
  if (err == cudaSuccess) err = cudaMalloc(&r->d_terms, r->terms.size() * sizeof(RestraintTermGPU));
  if (err == cudaSuccess) err = cudaMalloc(&r->d_last_energy_kJ, sizeof(double));
  if (err == cudaSuccess && !r->moving.empty()) {
    const size_t nm = r->moving.size();
    err = cudaMalloc(&r->d_moving_at, nm * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&r->d_moving_kappa, nm * sizeof(double));
    r->cur_at.resize(nm);
    r->cur_kappa.resize(nm);
    r->cur_f.assign(nm, 0.0);
    r->cur_dpotdk.assign(nm, 0.0);
    r->work.assign(nm, 0.0);
    for (size_t m = 0; m < nm; ++m) r->eval_schedule((int)m, 0, r->cur_at[m], r->cur_kappa[m]);
  }
  if (err != cudaSuccess) {
    gLastError = std::string("CUDA allocation failed in restraint_finalize: ") + cudaGetErrorString(err);
    return -1;
  }
  cudaMemcpy(r->d_widths, r->widths.data(), (size_t)r->dim * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(r->d_periodic, r->periodic_per_cv.data(), (size_t)r->dim * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(r->d_terms, r->terms.data(), r->terms.size() * sizeof(RestraintTermGPU), cudaMemcpyHostToDevice);
  cudaMemset(r->d_last_energy_kJ, 0, sizeof(double));
  if (!r->moving.empty()) {
    cudaMemcpy(r->d_moving_at, r->cur_at.data(), r->moving.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(r->d_moving_kappa, r->cur_kappa.data(), r->moving.size() * sizeof(double), cudaMemcpyHostToDevice);
  }
  cudaDeviceSynchronize();
  r->finalized = true;
  return 0;
}

void plumm_acemd_restraint_destroy(plumm_acemd_restraint_t* r) { delete r; }

void* plumm_acemd_restraint_compute_fn(void) { return reinterpret_cast<void*>(&restraint_compute_callback); }
void* plumm_acemd_restraint_step_fn(void) { return reinterpret_cast<void*>(&restraint_step_callback); }

int64_t plumm_acemd_restraint_step_period(const plumm_acemd_restraint_t* r) {
  if (!r) return 0;
  if (!r->moving.empty()) return 1;
  return r->report_interval > 0 ? r->report_interval : 0;
}

const double* plumm_acemd_restraint_energy_ptr(const plumm_acemd_restraint_t* r) {
  return r ? r->d_last_energy_kJ : nullptr;
}

int plumm_acemd_restraint_get_state(
    const plumm_acemd_restraint_t* r, double* cvs_out, double* energy_kJ_out,
    double* force2_out, double* work_per_term_out, double* total_work_out) {
  if (!r) return -1;
  /* Download latest device CV/energy in case step_period == 0 (static wall with no step_fn). */
  std::vector<double> cvs(r->dim, 0.0);
  double energy = r->last_energy_kJ;
  if (r->finalized && r->cvset.d_raw_values && r->d_last_energy_kJ) {
    cudaMemcpy(cvs.data(), r->cvset.d_raw_values, (size_t)r->dim * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&energy, r->d_last_energy_kJ, sizeof(double), cudaMemcpyDeviceToHost);
  } else {
    cvs = r->last_cvs;
  }
  if (cvs_out)
    for (int i = 0; i < r->dim; ++i) cvs_out[i] = r->normalize_cv(i, cvs[i]);
  if (energy_kJ_out) *energy_kJ_out = energy;
  if (force2_out) *force2_out = r->last_force2;
  double tw = 0.0;
  for (size_t m = 0; m < r->work.size(); ++m) {
    if (work_per_term_out) work_per_term_out[m] = r->work[m];
    tw += r->work[m];
  }
  if (total_work_out) *total_work_out = tw;
  return 0;
}

int plumm_acemd_restraint_colvar_stride(const plumm_acemd_restraint_t* r) {
  return r ? r->colvar_stride() : 0;
}

int plumm_acemd_restraint_colvar_count(const plumm_acemd_restraint_t* r) {
  if (!r) return 0;
  const int s = r->colvar_stride();
  return s > 0 ? (int)(r->colvar_log.size() / (size_t)s) : 0;
}

int plumm_acemd_restraint_get_colvar(const plumm_acemd_restraint_t* r, double* out, int max_rows) {
  if (!r) return -1;
  const int stride = r->colvar_stride();
  const int n = (int)(r->colvar_log.size() / (size_t)stride);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, r->colvar_log.data(), (size_t)copy_n * stride * sizeof(double));
  return n;
}

void plumm_acemd_restraint_clear_logs(plumm_acemd_restraint_t* r) {
  if (!r) return;
  r->colvar_log.clear();
}

/* ---- Extended-System ABF (eABF + CZAR) ---- */

plumm_acemd_eabf_t* plumm_acemd_eabf_create(
    const plumm_acemd_cvset_t* cvset,
    const double* minima, const double* maxima, const int* bins, const int* periodic_per_cv,
    const double* kappa, const double* mass, const double* friction,
    double extended_kT, double full_samples, const double* max_factor,
    const double* wall_lower, const double* wall_upper, const double* wall_kappa,
    uint64_t seed, int64_t report_interval) {
  if (!cvset || !minima || !maxima || !bins || !periodic_per_cv || !kappa || !mass || !friction || !max_factor) {
    gLastError = "eabf_create: null argument";
    return nullptr;
  }
  const int dim = cvset->spec.num_cvs;
  if (dim < 1 || dim > 3) {
    gLastError = "ExtendedABF requires 1 to 3 CVs";
    return nullptr;
  }

  auto* b = new plumm_acemd_eabf();
  b->dim = dim;
  b->extended_kT = extended_kT;
  b->seed = seed;
  b->report_interval = report_interval;
  b->minima.assign(minima, minima + dim);
  b->maxima.assign(maxima, maxima + dim);
  b->widths.resize(dim);
  b->bins.assign(bins, bins + dim);
  b->periodic_per_cv.assign(periodic_per_cv, periodic_per_cv + dim);
  b->friction.assign(friction, friction + dim);
  b->last_cvs.assign(dim, 0.0);

  int gsize = 1;
  for (int i = 0; i < dim; ++i) {
    b->widths[i] = maxima[i] - minima[i];
    if (bins[i] <= 0) {
      gLastError = "eABF bins must be positive";
      delete b;
      return nullptr;
    }
    gsize *= bins[i];
  }
  b->grid_size = gsize;

  if (!b->cvset.init(cvset->spec, gLastError)) { delete b; return nullptr; }

  double h_params[PLUMM_X_P_SIZE] = {};
  for (int i = 0; i < dim; ++i) {
    double* p = h_params + i * PLUMM_X_STRIDE;
    p[PLUMM_X_MINIMUM] = minima[i];
    p[PLUMM_X_MAXIMUM] = maxima[i];
    p[PLUMM_X_BINS] = (double)bins[i];
    p[PLUMM_X_PERIODIC] = periodic_per_cv[i] ? 1.0 : 0.0;
    p[PLUMM_X_KAPPA] = kappa[i];
    p[PLUMM_X_MASS] = mass[i];
    p[PLUMM_X_C1] = 1.0;
    p[PLUMM_X_C2] = 0.0;
    p[PLUMM_X_MAX_FACTOR] = max_factor[i];
    p[PLUMM_X_WALL_LOWER] = wall_lower ? wall_lower[i] : 0.0;
    p[PLUMM_X_WALL_UPPER] = wall_upper ? wall_upper[i] : 0.0;
    p[PLUMM_X_WALL_KAPPA] = wall_kappa ? wall_kappa[i] : 0.0;
  }
  h_params[PLUMM_X_FULL_SAMPLES] = full_samples;
  h_params[PLUMM_X_DT] = 0.0;  /* populated automatically on first eval from ctx->timestep_fs */
  h_params[PLUMM_X_NUM_CVS] = (double)dim;

  cudaError_t err = cudaSuccess;
  err = cudaMalloc(&b->d_params, PLUMM_X_P_SIZE * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_friction, (size_t)dim * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_state, PLUMM_XS_SIZE * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_abf_counts, (size_t)gsize * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_abf_sums, (size_t)gsize * (size_t)dim * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_czar_counts, (size_t)gsize * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_czar_sums, (size_t)gsize * (size_t)dim * sizeof(double));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_last_step, sizeof(long long));
  if (err == cudaSuccess) err = cudaMalloc(&b->d_last_energy_kJ, sizeof(double));
  if (err != cudaSuccess) {
    gLastError = std::string("CUDA allocation failed in eabf_create: ") + cudaGetErrorString(err);
    delete b;
    return nullptr;
  }

  const long long neg1 = -1;
  cudaMemcpy(b->d_params, h_params, PLUMM_X_P_SIZE * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(b->d_friction, b->friction.data(), (size_t)dim * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemset(b->d_state, 0, PLUMM_XS_SIZE * sizeof(double));
  cudaMemset(b->d_abf_counts, 0, (size_t)gsize * sizeof(double));
  cudaMemset(b->d_abf_sums, 0, (size_t)gsize * (size_t)dim * sizeof(double));
  cudaMemset(b->d_czar_counts, 0, (size_t)gsize * sizeof(double));
  cudaMemset(b->d_czar_sums, 0, (size_t)gsize * (size_t)dim * sizeof(double));
  cudaMemcpy(b->d_last_step, &neg1, sizeof(long long), cudaMemcpyHostToDevice);
  cudaMemset(b->d_last_energy_kJ, 0, sizeof(double));
  cudaDeviceSynchronize();
  return b;
}

void plumm_acemd_eabf_destroy(plumm_acemd_eabf_t* bias) { delete bias; }
void* plumm_acemd_eabf_compute_fn(void) { return reinterpret_cast<void*>(&eabf_compute_callback); }
void* plumm_acemd_eabf_step_fn(void) { return reinterpret_cast<void*>(&eabf_step_callback); }

int64_t plumm_acemd_eabf_step_period(const plumm_acemd_eabf_t* bias) {
  return (bias && bias->report_interval > 0) ? bias->report_interval : 0;
}

const double* plumm_acemd_eabf_energy_ptr(const plumm_acemd_eabf_t* bias) {
  return bias ? bias->d_last_energy_kJ : nullptr;
}

int plumm_acemd_eabf_get_state(const plumm_acemd_eabf_t* bias, double* cvs_out,
                               double* state_out, int64_t* last_step_out) {
  if (!bias) return -1;
  std::vector<double> cvs(bias->dim, 0.0);
  double st[PLUMM_XS_SIZE] = {};
  long long ls = -1;
  cudaMemcpy(cvs.data(), bias->cvset.d_raw_values, (size_t)bias->dim * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(st, bias->d_state, PLUMM_XS_SIZE * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&ls, bias->d_last_step, sizeof(long long), cudaMemcpyDeviceToHost);
  if (cvs_out)
    for (int i = 0; i < bias->dim; ++i) cvs_out[i] = bias->normalize_cv(i, cvs[i]);
  if (state_out) std::memcpy(state_out, st, PLUMM_XS_SIZE * sizeof(double));
  if (last_step_out) *last_step_out = (int64_t)ls;
  return 0;
}

int plumm_acemd_eabf_set_state(plumm_acemd_eabf_t* bias, const double* state, int64_t last_step) {
  if (!bias || !state) return -1;
  const long long ls = (long long)last_step;
  cudaMemcpy(bias->d_state, state, PLUMM_XS_SIZE * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(bias->d_last_step, &ls, sizeof(long long), cudaMemcpyHostToDevice);
  std::memcpy(bias->last_state, state, PLUMM_XS_SIZE * sizeof(double));
  bias->last_step = last_step;
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_eabf_grid_size(const plumm_acemd_eabf_t* bias) {
  return bias ? bias->grid_size : 0;
}

int plumm_acemd_eabf_get_grids(const plumm_acemd_eabf_t* bias,
                               double* abf_counts_out, double* abf_sums_out,
                               double* czar_counts_out, double* czar_sums_out) {
  if (!bias) return -1;
  const size_t n = (size_t)bias->grid_size;
  const size_t nd = n * (size_t)bias->dim;
  if (abf_counts_out) cudaMemcpy(abf_counts_out, bias->d_abf_counts, n * sizeof(double), cudaMemcpyDeviceToHost);
  if (abf_sums_out) cudaMemcpy(abf_sums_out, bias->d_abf_sums, nd * sizeof(double), cudaMemcpyDeviceToHost);
  if (czar_counts_out) cudaMemcpy(czar_counts_out, bias->d_czar_counts, n * sizeof(double), cudaMemcpyDeviceToHost);
  if (czar_sums_out) cudaMemcpy(czar_sums_out, bias->d_czar_sums, nd * sizeof(double), cudaMemcpyDeviceToHost);
  return 0;
}

int plumm_acemd_eabf_set_grids(plumm_acemd_eabf_t* bias,
                               const double* abf_counts, const double* abf_sums,
                               const double* czar_counts, const double* czar_sums) {
  if (!bias) return -1;
  const size_t n = (size_t)bias->grid_size;
  const size_t nd = n * (size_t)bias->dim;
  if (abf_counts) cudaMemcpy(bias->d_abf_counts, abf_counts, n * sizeof(double), cudaMemcpyHostToDevice);
  if (abf_sums) cudaMemcpy(bias->d_abf_sums, abf_sums, nd * sizeof(double), cudaMemcpyHostToDevice);
  if (czar_counts) cudaMemcpy(bias->d_czar_counts, czar_counts, n * sizeof(double), cudaMemcpyHostToDevice);
  if (czar_sums) cudaMemcpy(bias->d_czar_sums, czar_sums, nd * sizeof(double), cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_eabf_colvar_stride(const plumm_acemd_eabf_t* bias) {
  return bias ? bias->colvar_stride() : 0;
}

int plumm_acemd_eabf_colvar_count(const plumm_acemd_eabf_t* bias) {
  if (!bias) return 0;
  const int s = bias->colvar_stride();
  return s > 0 ? (int)(bias->colvar_log.size() / (size_t)s) : 0;
}

int plumm_acemd_eabf_get_colvar(const plumm_acemd_eabf_t* bias, double* out, int max_rows) {
  if (!bias) return -1;
  const int stride = bias->colvar_stride();
  const int n = (int)(bias->colvar_log.size() / (size_t)stride);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, bias->colvar_log.data(), (size_t)copy_n * stride * sizeof(double));
  return n;
}

void plumm_acemd_eabf_clear_logs(plumm_acemd_eabf_t* bias) {
  if (!bias) return;
  bias->colvar_log.clear();
}

/* ---- OPES_EXPANDED (ECV_MULTITHERMAL) ---- */

plumm_acemd_expanded_t* plumm_acemd_expanded_create(
    double kT, double temperature, const double* init_der, int n_init_der,
    int automatic, int geometric, int max_slots,
    int64_t pace, int64_t observation_steps, int64_t print_stride, int64_t report_interval) {
  if (kT <= 0.0 || temperature <= 0.0 || !init_der || n_init_der <= 0 || max_slots < n_init_der ||
      pace <= 0 || observation_steps <= 0 || print_stride <= 0 || report_interval <= 0) {
    gLastError = "Invalid arguments to plumm_acemd_expanded_create";
    return nullptr;
  }
  auto* b = new plumm_acemd_expanded();
  b->kT = kT;
  b->temperature = temperature;
  b->max_slots = max_slots;
  b->automatic = (automatic != 0);
  b->geometric = (geometric != 0);
  b->pace = pace;
  b->observation_steps = observation_steps;
  b->print_stride = print_stride;
  b->report_interval = report_interval;
  b->der.assign(init_der, init_der + n_init_der);

  bool ok = true;
  ok = ok && (cudaMalloc(&b->d_slopes, (size_t)max_slots * sizeof(double)) == cudaSuccess);
  ok = ok && (cudaMalloc(&b->d_offsets, (size_t)max_slots * sizeof(double)) == cudaSuccess);
  ok = ok && (cudaMalloc(&b->d_count, sizeof(int)) == cudaSuccess);
  ok = ok && (cudaMalloc(&b->d_last_u_v_dv, 3 * sizeof(double)) == cudaSuccess);
  if (ok) {
    cudaMemset(b->d_slopes, 0, (size_t)max_slots * sizeof(double));
    cudaMemset(b->d_offsets, 0, (size_t)max_slots * sizeof(double));
    cudaMemset(b->d_count, 0, sizeof(int));
    cudaMemset(b->d_last_u_v_dv, 0, 3 * sizeof(double));
  } else {
    gLastError = "CUDA allocation failed in plumm_acemd_expanded_create";
    delete b;
    return nullptr;
  }
  return b;
}

void plumm_acemd_expanded_destroy(plumm_acemd_expanded_t* bias) { delete bias; }

void* plumm_acemd_expanded_compute_fn(void) { return reinterpret_cast<void*>(&expanded_compute_callback); }
void* plumm_acemd_expanded_step_fn(void) { return reinterpret_cast<void*>(&expanded_step_callback); }

int64_t plumm_acemd_expanded_step_period(const plumm_acemd_expanded_t* bias) {
  return bias ? bias->step_period() : 0;
}

unsigned int plumm_acemd_expanded_hook_flags(void) {
  return ACEMD5_BIAS_FLAG_POST_FORCE | ACEMD5_BIAS_FLAG_NEEDS_ENERGY | ACEMD5_BIAS_FLAG_SCALES_FORCE;
}

const double* plumm_acemd_expanded_energy_ptr(const plumm_acemd_expanded_t* bias) {
  return bias ? (bias->d_last_u_v_dv + 1) : nullptr;
}

int plumm_acemd_expanded_set_parameters(
    plumm_acemd_expanded_t* bias, const double* slopes, const double* delta_f, int count) {
  if (!bias || count < 0 || count > bias->max_slots || (count > 0 && (!slopes || !delta_f))) return -1;
  if (count > 0) {
    bias->der.assign(slopes, slopes + count);
    bias->delta_f.assign(delta_f, delta_f + count);
    bias->automatic = false;
    if (bias->counter < 1) bias->counter = 1;
  } else {
    bias->delta_f.clear();
  }
  if (!bias->upload_params(0)) return -1;
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_expanded_get_state(
    const plumm_acemd_expanded_t* bias, int* count_out, double* slopes_out, double* delta_f_out,
    double* rct_out, int64_t* counter_out, int* first_out, int* automatic_out, double* last_u_v_dv_out) {
  if (!bias) return -1;
  const int n = (int)bias->delta_f.size();
  if (count_out) *count_out = n;
  if (slopes_out && n > 0) std::memcpy(slopes_out, bias->der.data(), (size_t)n * sizeof(double));
  if (delta_f_out && n > 0) std::memcpy(delta_f_out, bias->delta_f.data(), (size_t)n * sizeof(double));
  if (rct_out) *rct_out = bias->rct;
  if (counter_out) *counter_out = bias->counter;
  if (first_out) *first_out = bias->first ? 1 : 0;
  if (automatic_out) *automatic_out = bias->automatic ? 1 : 0;
  if (last_u_v_dv_out) {
    cudaMemcpy(last_u_v_dv_out, bias->d_last_u_v_dv, 3 * sizeof(double), cudaMemcpyDeviceToHost);
  }
  return 0;
}

int plumm_acemd_expanded_set_state(
    plumm_acemd_expanded_t* bias, const double* slopes, int count,
    const double* delta_f, int n_delta_f, const double* observations, int n_obs,
    double rct, int64_t counter, int first, int automatic, int64_t last_step) {
  if (!bias || count < 0 || count > bias->max_slots || n_delta_f < 0 || n_delta_f > bias->max_slots) return -1;
  bias->der.assign(slopes, slopes + count);
  bias->delta_f.assign(delta_f, delta_f + n_delta_f);
  bias->observations.assign(observations, observations + n_obs);
  bias->rct = rct;
  bias->counter = counter;
  bias->first = (first != 0);
  bias->automatic = (automatic != 0);
  bias->last_step_handled = last_step;
  if (!bias->upload_params(0)) return -1;
  cudaDeviceSynchronize();
  return 0;
}

int plumm_acemd_expanded_set_hold(plumm_acemd_expanded_t* bias, int hold) {
  if (!bias) return -1;
  bias->hold = (hold != 0);
  return 0;
}

int plumm_acemd_expanded_has_held(const plumm_acemd_expanded_t* bias) {
  return (bias && bias->has_held) ? 1 : 0;
}

int plumm_acemd_expanded_release_hold(plumm_acemd_expanded_t* bias) {
  if (!bias || !bias->has_held) return 0;
  bias->has_held = false;
  const int64_t step = bias->held_step;
  const double time_ps = bias->held_time_ps;
  const double u_kJ = bias->held_u_kJ;
  const double v_kJ = bias->held_v_kJ;
  const bool do_report = bias->held_report;
  const bool do_pace = (bias->pace > 0 && (step % bias->pace == 0));

  bias->last_step_handled = step;
  if (do_report) bias->record_colvar(time_ps, u_kJ, v_kJ);
  if (bias->first) {
    bias->first = false;
    if (bias->observation_steps != 1) return 0;
  }
  if (!do_pace) return 0;

  if (bias->delta_f.empty()) {
    bias->observations.push_back(u_kJ);
    if ((int64_t)bias->observations.size() == bias->observation_steps) {
      if (!bias->initialize_from_obs(time_ps, 0)) return -1;
      cudaDeviceSynchronize();
      return 1;
    }
    return 0;
  }
  if (!bias->update_delta_f(v_kJ, u_kJ, time_ps, 0)) return -1;
  cudaDeviceSynchronize();
  return 1;
}

int plumm_acemd_expanded_colvar_count(const plumm_acemd_expanded_t* bias) {
  return bias ? (int)(bias->colvar_log.size() / 3) : 0;
}

int plumm_acemd_expanded_get_colvar(const plumm_acemd_expanded_t* bias, double* out, int max_rows) {
  if (!bias) return -1;
  const int n = (int)(bias->colvar_log.size() / 3);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, bias->colvar_log.data(), (size_t)copy_n * 3 * sizeof(double));
  return n;
}

int plumm_acemd_expanded_deltafs_stride(const plumm_acemd_expanded_t* bias) {
  return (bias && !bias->delta_f.empty()) ? (2 + (int)bias->delta_f.size()) : 0;
}

int plumm_acemd_expanded_deltafs_count(const plumm_acemd_expanded_t* bias) {
  if (!bias || bias->delta_f.empty()) return 0;
  const int stride = 2 + (int)bias->delta_f.size();
  return (int)(bias->deltafs_log.size() / (size_t)stride);
}

int plumm_acemd_expanded_get_deltafs(const plumm_acemd_expanded_t* bias, double* out, int max_rows) {
  if (!bias) return -1;
  if (bias->delta_f.empty()) return 0;
  const int stride = 2 + (int)bias->delta_f.size();
  const int n = (int)(bias->deltafs_log.size() / (size_t)stride);
  const int copy_n = std::min(n, max_rows);
  if (out && copy_n > 0) std::memcpy(out, bias->deltafs_log.data(), (size_t)copy_n * stride * sizeof(double));
  return n;
}

void plumm_acemd_expanded_clear_logs(plumm_acemd_expanded_t* bias) {
  if (!bias) return;
  bias->colvar_log.clear();
  bias->deltafs_log.clear();
}

}  // extern "C"
