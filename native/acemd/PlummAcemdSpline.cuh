#ifndef PLUMM_ACEMD_SPLINE_CUH_
#define PLUMM_ACEMD_SPLINE_CUH_

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace plumm_acemd {

/* Bicubic (16x16) and sparse tricubic (64x64) weights matching OpenMM SplineFitter
 * and plumm/native/platforms/common/PlummSplineTables.h.
 */
__device__ __constant__ int kSplineWeight2[256] = {
    1,0,-3,2,0,0,0,0,-3,0,9,-6,2,0,-6,4,0,0,0,0,0,0,0,0,3,0,-9,6,-2,0,6,-4,0,0,0,0,0,0,0,0,0,0,9,-6,0,0,-6,4,0,0,
    3,-2,0,0,0,0,0,0,-9,6,0,0,6,-4,0,0,0,0,1,0,-3,2,-2,0,6,-4,1,0,-3,2,0,0,0,0,0,0,0,0,-1,0,3,-2,1,0,-3,2,0,0,0,0,
    0,0,0,0,0,0,-3,2,0,0,3,-2,0,0,0,0,0,0,3,-2,0,0,-6,4,0,0,3,-2,0,1,-2,1,0,0,0,0,0,-3,6,-3,0,2,-4,2,0,0,0,0,0,0,
    0,0,0,3,-6,3,0,-2,4,-2,0,0,0,0,0,0,0,0,0,0,-3,3,0,0,2,-2,0,0,-1,1,0,0,0,0,0,0,3,-3,0,0,-2,2,0,0,0,0,0,1,-2,1,
    0,-2,4,-2,0,1,-2,1,0,0,0,0,0,0,0,0,0,-1,2,-1,0,1,-2,1,0,0,0,0,0,0,0,0,0,0,1,-1,0,0,-1,1,0,0,0,0,0,0,-1,1,0,0,
    2,-2,0,0,-1,1
};

__device__ __constant__ int kSplineWeight3[2064] = {
    1,0,1,1,8,1,4,0,-3,1,3,8,-2,9,-1,4,0,2,1,-2,8,1,9,1,1,16,1,1,32,1,4,16,-3,17,3,32,-2,33,-1,4,16,2,17,-2,32,1,
    33,1,4,0,-3,2,3,16,-2,18,-1,4,8,-3,10,3,32,-2,34,-1,16,0,9,1,-9,2,-9,3,9,8,6,9,3,10,-6,11,-3,16,6,17,-6,18,3,
    19,-3,32,4,33,2,34,2,35,1,16,0,-6,1,6,2,6,3,-6,8,-3,9,-3,10,3,11,3,16,-4,17,4,18,-2,19,2,32,-2,33,-2,34,-1,35,
    -1,4,0,2,2,-2,16,1,18,1,4,8,2,10,-2,32,1,34,1,16,0,-6,1,6,2,6,3,-6,8,-4,9,-2,10,4,11,2,16,-3,17,3,18,-3,19,3,
    32,-2,33,-1,34,-2,35,-1,16,0,4,1,-4,2,-4,3,4,8,2,9,2,10,-2,11,-2,16,2,17,-2,18,2,19,-2,32,1,33,1,34,1,35,1,1,
    24,1,1,40,1,4,24,-3,25,3,40,-2,41,-1,4,24,2,25,-2,40,1,41,1,1,48,1,1,56,1,4,48,-3,49,3,56,-2,57,-1,4,48,2,49,
    -2,56,1,57,1,4,24,-3,26,3,48,-2,50,-1,4,40,-3,42,3,56,-2,58,-1,16,24,9,25,-9,26,-9,27,9,40,6,41,3,42,-6,43,-3,
    48,6,49,-6,50,3,51,-3,56,4,57,2,58,2,59,1,16,24,-6,25,6,26,6,27,-6,40,-3,41,-3,42,3,43,3,48,-4,49,4,50,-2,51,
    2,56,-2,57,-2,58,-1,59,-1,4,24,2,26,-2,48,1,50,1,4,40,2,42,-2,56,1,58,1,16,24,-6,25,6,26,6,27,-6,40,-4,41,-2,
    42,4,43,2,48,-3,49,3,50,-3,51,3,56,-2,57,-1,58,-2,59,-1,16,24,4,25,-4,26,-4,27,4,40,2,41,2,42,-2,43,-2,48,2,
    49,-2,50,2,51,-2,56,1,57,1,58,1,59,1,4,0,-3,4,3,24,-2,28,-1,4,8,-3,12,3,40,-2,44,-1,16,0,9,1,-9,4,-9,5,9,8,6,
    9,3,12,-6,13,-3,24,6,25,-6,28,3,29,-3,40,4,41,2,44,2,45,1,16,0,-6,1,6,4,6,5,-6,8,-3,9,-3,12,3,13,3,24,-4,25,4,
    28,-2,29,2,40,-2,41,-2,44,-1,45,-1,4,16,-3,20,3,48,-2,52,-1,4,32,-3,36,3,56,-2,60,-1,16,16,9,17,-9,20,-9,21,9,
    32,6,33,3,36,-6,37,-3,48,6,49,-6,52,3,53,-3,56,4,57,2,60,2,61,1,16,16,-6,17,6,20,6,21,-6,32,-3,33,-3,36,3,37,
    3,48,-4,49,4,52,-2,53,2,56,-2,57,-2,60,-1,61,-1,16,0,9,2,-9,4,-9,6,9,16,6,18,3,20,-6,22,-3,24,6,26,-6,28,3,30,
    -3,48,4,50,2,52,2,54,1,16,8,9,10,-9,12,-9,14,9,32,6,34,3,36,-6,38,-3,40,6,42,-6,44,3,46,-3,56,4,58,2,60,2,62,
    1,64,0,-27,1,27,2,27,3,-27,4,27,5,-27,6,-27,7,27,8,-18,9,-9,10,18,11,9,12,18,13,9,14,-18,15,-9,16,-18,17,18,
    18,-9,19,9,20,18,21,-18,22,9,23,-9,24,-18,25,18,26,18,27,-18,28,-9,29,9,30,9,31,-9,32,-12,33,-6,34,-6,35,-3,
    36,12,37,6,38,6,39,3,40,-12,41,-6,42,12,43,6,44,-6,45,-3,46,6,47,3,48,-12,49,12,50,-6,51,6,52,-6,53,6,54,-3,
    55,3,56,-8,57,-4,58,-4,59,-2,60,-4,61,-2,62,-2,63,-1,64,0,18,1,-18,2,-18,3,18,4,-18,5,18,6,18,7,-18,8,9,9,9,
    10,-9,11,-9,12,-9,13,-9,14,9,15,9,16,12,17,-12,18,6,19,-6,20,-12,21,12,22,-6,23,6,24,12,25,-12,26,-12,27,12,
    28,6,29,-6,30,-6,31,6,32,6,33,6,34,3,35,3,36,-6,37,-6,38,-3,39,-3,40,6,41,6,42,-6,43,-6,44,3,45,3,46,-3,47,-3,
    48,8,49,-8,50,4,51,-4,52,4,53,-4,54,2,55,-2,56,4,57,4,58,2,59,2,60,2,61,2,62,1,63,1,16,0,-6,2,6,4,6,6,-6,16,
    -3,18,-3,20,3,22,3,24,-4,26,4,28,-2,30,2,48,-2,50,-2,52,-1,54,-1,16,8,-6,10,6,12,6,14,-6,32,-3,34,-3,36,3,38,
    3,40,-4,42,4,44,-2,46,2,56,-2,58,-2,60,-1,62,-1,64,0,18,1,-18,2,-18,3,18,4,-18,5,18,6,18,7,-18,8,12,9,6,10,
    -12,11,-6,12,-12,13,-6,14,12,15,6,16,9,17,-9,18,9,19,-9,20,-9,21,9,22,-9,23,9,24,12,25,-12,26,-12,27,12,28,6,
    29,-6,30,-6,31,6,32,6,33,3,34,6,35,3,36,-6,37,-3,38,-6,39,-3,40,8,41,4,42,-8,43,-4,44,4,45,2,46,-4,47,-2,48,6,
    49,-6,50,6,51,-6,52,3,53,-3,54,3,55,-3,56,4,57,2,58,4,59,2,60,2,61,1,62,2,63,1,64,0,-12,1,12,2,12,3,-12,4,12,
    5,-12,6,-12,7,12,8,-6,9,-6,10,6,11,6,12,6,13,6,14,-6,15,-6,16,-6,17,6,18,-6,19,6,20,6,21,-6,22,6,23,-6,24,-8,
    25,8,26,8,27,-8,28,-4,29,4,30,4,31,-4,32,-3,33,-3,34,-3,35,-3,36,3,37,3,38,3,39,3,40,-4,41,-4,42,4,43,4,44,-2,
    45,-2,46,2,47,2,48,-4,49,4,50,-4,51,4,52,-2,53,2,54,-2,55,2,56,-2,57,-2,58,-2,59,-2,60,-1,61,-1,62,-1,63,-1,4,
    0,2,4,-2,24,1,28,1,4,8,2,12,-2,40,1,44,1,16,0,-6,1,6,4,6,5,-6,8,-4,9,-2,12,4,13,2,24,-3,25,3,28,-3,29,3,40,-2,
    41,-1,44,-2,45,-1,16,0,4,1,-4,4,-4,5,4,8,2,9,2,12,-2,13,-2,24,2,25,-2,28,2,29,-2,40,1,41,1,44,1,45,1,4,16,2,
    20,-2,48,1,52,1,4,32,2,36,-2,56,1,60,1,16,16,-6,17,6,20,6,21,-6,32,-4,33,-2,36,4,37,2,48,-3,49,3,52,-3,53,3,
    56,-2,57,-1,60,-2,61,-1,16,16,4,17,-4,20,-4,21,4,32,2,33,2,36,-2,37,-2,48,2,49,-2,52,2,53,-2,56,1,57,1,60,1,
    61,1,16,0,-6,2,6,4,6,6,-6,16,-4,18,-2,20,4,22,2,24,-3,26,3,28,-3,30,3,48,-2,50,-1,52,-2,54,-1,16,8,-6,10,6,12,
    6,14,-6,32,-4,34,-2,36,4,38,2,40,-3,42,3,44,-3,46,3,56,-2,58,-1,60,-2,62,-1,64,0,18,1,-18,2,-18,3,18,4,-18,5,
    18,6,18,7,-18,8,12,9,6,10,-12,11,-6,12,-12,13,-6,14,12,15,6,16,12,17,-12,18,6,19,-6,20,-12,21,12,22,-6,23,6,
    24,9,25,-9,26,-9,27,9,28,9,29,-9,30,-9,31,9,32,8,33,4,34,4,35,2,36,-8,37,-4,38,-4,39,-2,40,6,41,3,42,-6,43,-3,
    44,6,45,3,46,-6,47,-3,48,6,49,-6,50,3,51,-3,52,6,53,-6,54,3,55,-3,56,4,57,2,58,2,59,1,60,4,61,2,62,2,63,1,64,
    0,-12,1,12,2,12,3,-12,4,12,5,-12,6,-12,7,12,8,-6,9,-6,10,6,11,6,12,6,13,6,14,-6,15,-6,16,-8,17,8,18,-4,19,4,
    20,8,21,-8,22,4,23,-4,24,-6,25,6,26,6,27,-6,28,-6,29,6,30,6,31,-6,32,-4,33,-4,34,-2,35,-2,36,4,37,4,38,2,39,2,
    40,-3,41,-3,42,3,43,3,44,-3,45,-3,46,3,47,3,48,-4,49,4,50,-2,51,2,52,-4,53,4,54,-2,55,2,56,-2,57,-2,58,-1,59,
    -1,60,-2,61,-2,62,-1,63,-1,16,0,4,2,-4,4,-4,6,4,16,2,18,2,20,-2,22,-2,24,2,26,-2,28,2,30,-2,48,1,50,1,52,1,54,
    1,16,8,4,10,-4,12,-4,14,4,32,2,34,2,36,-2,38,-2,40,2,42,-2,44,2,46,-2,56,1,58,1,60,1,62,1,64,0,-12,1,12,2,12,
    3,-12,4,12,5,-12,6,-12,7,12,8,-8,9,-4,10,8,11,4,12,8,13,4,14,-8,15,-4,16,-6,17,6,18,-6,19,6,20,6,21,-6,22,6,
    23,-6,24,-6,25,6,26,6,27,-6,28,-6,29,6,30,6,31,-6,32,-4,33,-2,34,-4,35,-2,36,4,37,2,38,4,39,2,40,-4,41,-2,42,
    4,43,2,44,-4,45,-2,46,4,47,2,48,-3,49,3,50,-3,51,3,52,-3,53,3,54,-3,55,3,56,-2,57,-1,58,-2,59,-1,60,-2,61,-1,
    62,-2,63,-1,64,0,8,1,-8,2,-8,3,8,4,-8,5,8,6,8,7,-8,8,4,9,4,10,-4,11,-4,12,-4,13,-4,14,4,15,4,16,4,17,-4,18,4,
    19,-4,20,-4,21,4,22,-4,23,4,24,4,25,-4,26,-4,27,4,28,4,29,-4,30,-4,31,4,32,2,33,2,34,2,35,2,36,-2,37,-2,38,-2,
    39,-2,40,2,41,2,42,-2,43,-2,44,2,45,2,46,-2,47,-2,48,2,49,-2,50,2,51,-2,52,2,53,-2,54,2,55,-2,56,1,57,1,58,1,
    59,1,60,1,61,1,62,1,63,1
};

inline std::vector<double> spline_grid_axis(int n, double lo, double hi) {
  std::vector<double> x(n);
  for (int i = 0; i < n; ++i)
    x[i] = (n > 1) ? (lo + (hi - lo) * ((double)i / (double)(n - 1))) : lo;
  return x;
}

inline std::vector<double> spline_line(const std::vector<double>& x, const std::vector<double>& y,
                                       bool periodic, int mode) {
  const int n = (int)x.size();
  std::vector<double> sol(n), gamma(n), z(n), out(n);
  if (periodic) {
    const int m = n - 1;
    auto a = [&](int i) { return i == 0 ? x[n - 1] - x[n - 2] : x[i] - x[i - 1]; };
    auto b0 = [&](int i) { return i == 0 ? 2.0 * (x[1] - x[0] + x[n - 1] - x[n - 2]) : 2.0 * (x[i + 1] - x[i - 1]); };
    auto c = [&](int i) { return i == 0 ? x[1] - x[0] : x[i + 1] - x[i]; };
    auto r = [&](int i) {
      return i == 0 ? 6.0 * ((y[1] - y[0]) / (x[1] - x[0]) - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]))
                    : 6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]));
    };
    const double beta0 = a(0), alpha = c(m - 1), gam = -b0(0);
    auto b = [&](int i) { return i == 0 ? b0(0) - gam : (i == m - 1 ? b0(i) - alpha * beta0 / gam : b0(i)); };
    sol[0] = r(0) / b(0);
    double beta = b(0);
    for (int i = 1; i < m; ++i) {
      gamma[i] = c(i - 1) / beta;
      beta = b(i) - a(i) * gamma[i];
      sol[i] = (r(i) - a(i) * sol[i - 1]) / beta;
    }
    for (int i = m - 2; i >= 0; --i) sol[i] -= gamma[i + 1] * sol[i + 1];
    z[0] = gam / b(0);
    beta = b(0);
    for (int i = 1; i < m; ++i) {
      beta = b(i) - a(i) * gamma[i];
      z[i] = ((i == m - 1 ? alpha : 0.0) - a(i) * z[i - 1]) / beta;
    }
    for (int i = m - 2; i >= 0; --i) z[i] -= gamma[i + 1] * z[i + 1];
    const double scale = (sol[0] + beta0 * sol[m - 1] / gam) / (1.0 + z[0] + beta0 * z[m - 1] / gam);
    for (int i = 0; i < m; ++i) sol[i] -= scale * z[i];
    sol[m] = sol[0];
  } else {
    auto edge = [&](int i) { return i == 0 || i == n - 1; };
    auto a = [&](int i) { return edge(i) ? 0.0 : x[i] - x[i - 1]; };
    auto b = [&](int i) { return edge(i) ? 1.0 : 2.0 * (x[i + 1] - x[i - 1]); };
    auto c = [&](int i) { return edge(i) ? 0.0 : x[i + 1] - x[i]; };
    auto r = [&](int i) {
      return edge(i) ? 0.0 : 6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]));
    };
    sol[0] = r(0) / b(0);
    double beta = b(0);
    for (int i = 1; i < n; ++i) {
      gamma[i] = c(i - 1) / beta;
      beta = b(i) - a(i) * gamma[i];
      sol[i] = (r(i) - a(i) * sol[i - 1]) / beta;
    }
    for (int i = n - 2; i >= 0; --i) sol[i] -= gamma[i + 1] * sol[i + 1];
  }
  if (mode == 0) return sol;
  for (int j = 0; j < n; ++j) {
    const int lower = std::min(j, n - 2), upper = lower + 1;
    const double dx = x[upper] - x[lower];
    const double a = (x[upper] - x[j]) / dx;
    const double b = 1.0 - a;
    const double dadx = -1.0 / dx;
    out[j] = dadx * y[lower] - dadx * y[upper] +
             ((1.0 - 3.0 * a * a) * sol[lower] + (3.0 * b * b - 1.0) * sol[upper]) * dx / 6.0;
  }
  return out;
}

inline void build_spline_operator(const std::vector<double>& x, bool periodic, int mode,
                                  std::vector<int>& row_start, std::vector<int>& columns,
                                  std::vector<double>& coefficients) {
  const int n = (int)x.size();
  std::vector<std::vector<double>> matrix(n);
  std::vector<double> unit_v(n, 0.0);
  for (int k = 0; k < n; ++k) {
    unit_v[k] = 1.0;
    std::vector<double> col = spline_line(x, unit_v, periodic, mode);
    unit_v[k] = 0.0;
    for (int j = 0; j < n; ++j) matrix[j].push_back(col[j]);
  }
  for (int j = 0; j < n; ++j) {
    row_start.push_back((int)columns.size());
    double largest = 0.0;
    for (double v : matrix[j]) largest = std::max(largest, std::fabs(v));
    for (int k = 0; k < n; ++k) {
      if (matrix[j][k] != 0.0 && std::fabs(matrix[j][k]) >= 1e-19 * largest) {
        columns.push_back(k);
        coefficients.push_back(matrix[j][k]);
      }
    }
  }
  row_start.push_back((int)columns.size());
}

__device__ __forceinline__ double dev_floor_mod(double a, double b) {
  double m = fmod(a, b);
  if (m != 0.0 && ((b < 0.0) != (m < 0.0))) m += b;
  return m;
}

__device__ __forceinline__ int spline_interval(const double* __restrict__ x, int n, double t) {
  int lower = 0, upper = n - 1;
  while (upper - lower > 1) {
    int middle = (upper + lower) >> 1;
    if (x[middle] > t) upper = middle;
    else lower = middle;
  }
  return lower;
}

__global__ void add_hill_to_grid_kernel(
    const double* __restrict__ axes,
    double* __restrict__ data,
    int dim, int periodic,
    int gx, int gy, int gz,
    double c0, double c1, double c2,
    double s0, double s1, double s2,
    double height, double cutoff, double exp_cutoff, double stretch) {
  const int points = gx * gy * gz;
  const int sizes[3] = {gx, gy, gz};
  const int offsets[3] = {0, gx, gx + gy};
  const double centers[3] = {c0, c1, c2};
  const double sigmas[3] = {s0, s1, s2};
  for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < points; node += gridDim.x * blockDim.x) {
    int rem = node;
    double q = 0.0;
    for (int i = 0; i < dim; ++i) {
      int j = rem % sizes[i];
      rem /= sizes[i];
      double d;
      if (periodic) {
        if (j == sizes[i] - 1) j = 0;
        const double width = axes[offsets[i] + sizes[i] - 1] - axes[offsets[i]];
        d = dev_floor_mod(axes[offsets[i] + j] - centers[i] + 0.5 * width, width) - 0.5 * width;
      } else {
        d = axes[offsets[i] + j] - centers[i];
      }
      const double t = d / sigmas[i];
      q += 0.5 * t * t;
    }
    if (q < cutoff) {
      data[node] += height * (stretch * (exp(-q) - exp_cutoff));
    }
  }
}

__global__ void spline_pass_kernel(
    const int* __restrict__ row_start,
    const int* __restrict__ columns,
    const double* __restrict__ coefficients,
    double* __restrict__ data,
    int gx, int gy, int gz,
    int axis, int row_offset, int in_field, int out_field) {
  const int sizes[3] = {gx, gy, gz};
  const int strides[3] = {1, gx, gx * gy};
  const int points = gx * gy * gz;
  const int stride = strides[axis];
  const double* in = data + (size_t)in_field * points;
  double* out = data + (size_t)out_field * points;
  for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < points; node += gridDim.x * blockDim.x) {
    const int j = (node / stride) % sizes[axis];
    const int base = node - j * stride;
    double sum = 0.0;
    const int e0 = row_start[row_offset + j];
    const int e1 = row_start[row_offset + j + 1];
    for (int e = e0; e < e1; ++e) sum += coefficients[e] * in[base + columns[e] * stride];
    out[node] = sum;
  }
}

__global__ void eval_grid_metad_kernel(
    const double* __restrict__ raw_values,
    const double* __restrict__ axes,
    const double* __restrict__ data,
    int dim, int periodic,
    int gx, int gy, int gz,
    double* __restrict__ dEdcv,
    double* __restrict__ energy_out,
    int with_energy,
    double* __restrict__ last_energy_kJ,
    double kj_to_kcal) {
  if (threadIdx.x != 0) return;
  const int N = gx * gy * gz;
  const int sizes[3] = {gx, gy, gz};
  const int offsets[3] = {0, gx, gx + gy};
  const double* grid_values = data;
  const double* fields = data + N;

  double s[3] = {0.0, 0.0, 0.0};
  bool inside = true;
  for (int i = 0; i < dim; ++i) {
    const double* x = axes + offsets[i];
    const double lo = x[0], hi = x[sizes[i] - 1];
    s[i] = raw_values[i];
    if (periodic) {
      const double width = hi - lo;
      const double w = (s[i] - lo) / width;
      s[i] = lo + width * (w - floor(w));
    }
    if (s[i] < lo || s[i] > hi) inside = false;
  }

  double value = 0.0;
  double d[3] = {0.0, 0.0, 0.0};
  if (inside) {
    if (dim == 1) {
      const double* x = axes;
      const int lower = spline_interval(x, gx, s[0]);
      const int upper = lower + 1;
      const double dx = x[upper] - x[lower];
      const double a = (x[upper] - s[0]) / dx;
      const double b = 1.0 - a;
      value = a * grid_values[lower] + b * grid_values[upper] +
              ((a * a * a - a) * fields[lower] + (b * b * b - b) * fields[upper]) * dx * dx / 6.0;
      const double dadx = -1.0 / dx;
      d[0] = dadx * grid_values[lower] - dadx * grid_values[upper] +
             ((1.0 - 3.0 * a * a) * fields[lower] + (3.0 * b * b - 1.0) * fields[upper]) * dx / 6.0;
    } else if (dim == 2) {
      const double* x = axes;
      const double* y = axes + gx;
      const int lx = spline_interval(x, gx, s[0]);
      const int ly = spline_interval(y, gy, s[1]);
      const double deltax = x[lx + 1] - x[lx];
      const double deltay = y[ly + 1] - y[ly];
      const double da = (s[0] - x[lx]) / deltax;
      const double db = (s[1] - y[ly]) / deltay;
      const int corner[4] = {lx + ly * gx, lx + 1 + ly * gx, lx + 1 + (ly + 1) * gx, lx + (ly + 1) * gx};
      double rhs[16], coeff[16];
      for (int k = 0; k < 4; ++k) {
        rhs[k] = grid_values[corner[k]];
        rhs[k + 4] = fields[corner[k]] * deltax;
        rhs[k + 8] = fields[N + corner[k]] * deltay;
        rhs[k + 12] = fields[2 * N + corner[k]] * deltax * deltay;
      }
      for (int k = 0; k < 16; ++k) {
        double sum = 0.0;
        for (int m = 0; m < 16; ++m) sum += kSplineWeight2[k + 16 * m] * rhs[m];
        coeff[k] = sum;
      }
      for (int i = 3; i >= 0; --i) {
        value = da * value + ((coeff[i * 4 + 3] * db + coeff[i * 4 + 2]) * db + coeff[i * 4 + 1]) * db + coeff[i * 4 + 0];
        d[0] = db * d[0] + (3.0 * coeff[i + 12] * da + 2.0 * coeff[i + 8]) * da + coeff[i + 4];
        d[1] = da * d[1] + (3.0 * coeff[i * 4 + 3] * db + 2.0 * coeff[i * 4 + 2]) * db + coeff[i * 4 + 1];
      }
      d[0] /= deltax;
      d[1] /= deltay;
    } else {
      const double* x = axes;
      const double* y = axes + gx;
      const double* z = axes + gx + gy;
      const int lx = spline_interval(x, gx, s[0]);
      const int ly = spline_interval(y, gy, s[1]);
      const int lz = spline_interval(z, gz, s[2]);
      const double deltax = x[lx + 1] - x[lx];
      const double deltay = y[ly + 1] - y[ly];
      const double deltaz = z[lz + 1] - z[lz];
      const double da = (s[0] - x[lx]) / deltax;
      const double db = (s[1] - y[ly]) / deltay;
      const double dc = (s[2] - z[lz]) / deltaz;
      const int xy = gx * gy;
      const int corner[8] = {
          lx + ly * gx + lz * xy,           lx + 1 + ly * gx + lz * xy,
          lx + (ly + 1) * gx + lz * xy,     lx + 1 + (ly + 1) * gx + lz * xy,
          lx + ly * gx + (lz + 1) * xy,     lx + 1 + ly * gx + (lz + 1) * xy,
          lx + (ly + 1) * gx + (lz + 1) * xy, lx + 1 + (ly + 1) * gx + (lz + 1) * xy};
      double rhs[64], coeff[64];
      for (int m = 0; m < 8; ++m) {
        rhs[m] = grid_values[corner[m]];
        rhs[m + 8] = fields[corner[m]] * deltax;
        rhs[m + 16] = fields[N + corner[m]] * deltay;
        rhs[m + 24] = fields[2 * N + corner[m]] * deltaz;
        rhs[m + 32] = fields[3 * N + corner[m]] * deltax * deltay;
        rhs[m + 40] = fields[4 * N + corner[m]] * deltax * deltaz;
        rhs[m + 48] = fields[5 * N + corner[m]] * deltay * deltaz;
        rhs[m + 56] = fields[6 * N + corner[m]] * deltax * deltay * deltaz;
      }
      for (int m = 0, index = 0; m < 64; ++m) {
        double sum = 0.0;
        const int num_elems = kSplineWeight3[index++];
        for (int e = 0; e < num_elems; ++e) {
          const int col = kSplineWeight3[index++];
          sum += kSplineWeight3[index++] * rhs[col];
        }
        coeff[m] = sum;
      }
      double val[4] = {0.0, 0.0, 0.0, 0.0};
      double dxv[4] = {0.0, 0.0, 0.0, 0.0};
      double dyv[4] = {0.0, 0.0, 0.0, 0.0};
      for (int i = 3; i >= 0; --i) {
        for (int j = 0; j < 4; ++j) {
          int base = 4 * i + 16 * j;
          val[j] = db * val[j] + ((coeff[base + 3] * da + coeff[base + 2]) * da + coeff[base + 1]) * da + coeff[base];
          dxv[j] = db * dxv[j] + (3.0 * coeff[base + 3] * da + 2.0 * coeff[base + 2]) * da + coeff[base + 1];
          base = i + 16 * j;
          dyv[j] = da * dyv[j] + (3.0 * coeff[base + 12] * db + 2.0 * coeff[base + 8]) * db + coeff[base + 4];
        }
      }
      value = val[0] + dc * (val[1] + dc * (val[2] + dc * val[3]));
      d[0] = (dxv[0] + dc * (dxv[1] + dc * (dxv[2] + dc * dxv[3]))) / deltax;
      d[1] = (dyv[0] + dc * (dyv[1] + dc * (dyv[2] + dc * dyv[3]))) / deltay;
      d[2] = (val[1] + dc * (2.0 * val[2] + 3.0 * dc * val[3])) / deltaz;
    }
  }

  for (int i = 0; i < dim; ++i) dEdcv[i] = d[i];
  *last_energy_kJ = value;
  if (with_energy && energy_out) atomicAdd(energy_out, value * kj_to_kcal);
}

}  // namespace plumm_acemd

#endif  /* PLUMM_ACEMD_SPLINE_CUH_ */
