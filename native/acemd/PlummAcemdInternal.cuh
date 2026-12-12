#ifndef PLUMM_ACEMD_INTERNAL_CUH_
#define PLUMM_ACEMD_INTERNAL_CUH_

#include "PlummAcemd.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

/* Match ACEMD 5 bias hook C ABI (acemd5_bias_api_version() == 2). */
#define ACEMD5_BIAS_PHASE_MD        0
#define ACEMD5_BIAS_PHASE_STEP0     1
#define ACEMD5_BIAS_PHASE_MINIMIZE  2
#define ACEMD5_BIAS_PHASE_BAROSTAT  3
#define ACEMD5_BIAS_PHASE_RECOMPUTE 4

#define ACEMD5_BIAS_STEP_OK               0
#define ACEMD5_BIAS_STEP_DROP_GRAPHS      1
#define ACEMD5_BIAS_STEP_RECOMPUTE_FORCES 2

#define ACEMD5_BIAS_FLAG_POST_FORCE   1u
#define ACEMD5_BIAS_FLAG_NEEDS_ENERGY 2u
#define ACEMD5_BIAS_FLAG_SCALES_FORCE 4u

struct acemd5_bias_context {
  const void* pos;
  const void* pos_lo;
  const void* images;
  double box[3];
  double box_tilt[3];
  int natoms;
  int nonperiodic;
  float* force_ext;
  double* energy_out;
  int with_energy;
  int phase;
  const unsigned long long* step_ptr;
  long long step_offset;
  double timestep_fs;
  void* stream;
  const double* phys_energy_terms;
  int num_phys_energy_terms;
  double phys_energy_const;
  float* phys_force_scale;
};

/* Reuse PLUMM's exact PLUMED RMSD and Switching logic verbatim on both host and device. */
#define PLUMM_SOURCE(...) __VA_ARGS__
#define DEVICE __host__ __device__ __forceinline__
#define GLOBAL
#include "PlummPlumedRMSDLogic.inc"
#include "PlummSwitchingLogic.inc"
#undef GLOBAL
#undef DEVICE
#undef PLUMM_SOURCE

namespace plumm_acemd {

constexpr double kKjToKcal = 1.0 / 4.184;
constexpr double kAngstromToNm = 0.1;
constexpr double kForceKjNmToKcalA = 0.1 / 4.184;
constexpr int kBlockSize = 128;
constexpr int kWarpSize = 32;
constexpr int kNumWarps = kBlockSize / kWarpSize;
constexpr int kSwitchSize = 16;
constexpr int kFusedSwMaxParticles = 256;
constexpr int kFusedSwMaxCenters = 64;

inline double floor_mod(double a, double b) {
  double m = std::fmod(a, b);
  if (m != 0.0 && ((b < 0.0) != (m < 0.0))) m += b;
  return m;
}

inline int64_t gcd64(int64_t a, int64_t b) {
  a = a < 0 ? -a : a;
  b = b < 0 ? -b : b;
  while (b != 0) {
    int64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

inline std::vector<double> prepare_switch(double r0, double d0, int nn, int mm, double dmax) {
  if (mm == 0) mm = 2 * nn;
  const double big = std::numeric_limits<double>::max();
  std::vector<double> sw(kSwitchSize, 0.0);
  sw[0] = 1.0 / r0;
  sw[1] = sw[0] * sw[0];
  sw[2] = d0;
  sw[3] = (dmax > 0 ? dmax : big);
  sw[4] = (dmax > 0 && dmax < std::sqrt(big) ? dmax * dmax : big);
  sw[5] = 1.0;
  sw[6] = 0.0;
  sw[7] = nn;
  sw[8] = mm;
  sw[9] = (2 * nn == mm ? 1.0 : 0.0);
  sw[10] = (nn % 2 == 0 && mm % 2 == 0 && d0 == 0.0 ? 1.0 : 0.0);
  sw[11] = static_cast<double>(nn) / mm;
  sw[12] = 0.5 * nn * (nn - mm) / static_cast<double>(mm);
  sw[13] = (nn * (mm * mm - 3.0 * mm * (-1 + nn) + nn * (-3 + 2 * nn))) / (6.0 * mm);
  if (sw[10] != 0.0) {
    const int nnf = nn / 2, mmf = mm / 2;
    sw[14] = 0.5 * nnf * (nnf - mmf) / static_cast<double>(mmf);
    sw[15] = (nnf * (mmf * mmf - 3.0 * mmf * (-1 + nnf) + nnf * (-3 + 2 * nnf))) / (6.0 * mmf);
  }
  if (dmax > 0.0) {
    double dummy = 0.0;
    const double s0 = plummSwitch(sw.data(), 0.0, &dummy);
    const double sd = plummSwitch(sw.data(), dmax, &dummy);
    sw[5] = 1.0 / (s0 - sd);
    sw[6] = -sd * sw[5];
  }
  return sw;
}

__device__ __forceinline__ double dev_dot3(const double a[3], const double b[3]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ void dev_cross3(const double a[3], const double b[3], double out[3]) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ __forceinline__ void load_atom_nm(
    int idx, const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    float lx_f, float ly_f, float lz_f, float tx_f, float ty_f, float tz_f,
    double out[3]) {
  const float4 p = pos[idx];
  double x = (double)p.x;
  double y = (double)p.y;
  double z = (double)p.z;
  if (pos_lo) {
    const float4 l = pos_lo[idx];
    x += (double)l.x;
    y += (double)l.y;
    z += (double)l.z;
  }
  if (!nonperiodic && images) {
    const int4 m = images[idx];
    x += (double)m.x * (double)lx_f + (double)m.y * (double)tx_f + (double)m.z * (double)ty_f;
    y += (double)m.y * (double)ly_f + (double)m.z * (double)tz_f;
    z += (double)m.z * (double)lz_f;
  }
  out[0] = x * kAngstromToNm;
  out[1] = y * kAngstromToNm;
  out[2] = z * kAngstromToNm;
}

__device__ __forceinline__ void delta_vec(
    const double a[3], const double b[3], int use_pbc,
    double ax, double bx, double by, double cx, double cy, double cz, double out[3]) {
  out[0] = a[0] - b[0];
  out[1] = a[1] - b[1];
  out[2] = a[2] - b[2];
  if (use_pbc) {
    const double sz = floor(out[2] / cz + 0.5);
    out[0] -= sz * cx;
    out[1] -= sz * cy;
    out[2] -= sz * cz;
    const double sy = floor(out[1] / by + 0.5);
    out[0] -= sy * bx;
    out[1] -= sy * by;
    const double sx = floor(out[0] / ax + 0.5);
    out[0] -= sx * ax;
  }
}

__device__ __forceinline__ double warp_reduce_sum(double val) {
  for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffffu, val, offset);
  return val;
}

__device__ __forceinline__ double block_reduce_sum(double val, double* warp_buf) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) warp_buf[warp] = val;
  __syncthreads();
  if (warp == 0) {
    double sum = (lane < kNumWarps) ? warp_buf[lane] : 0.0;
    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_buf[0] = sum;
  }
  __syncthreads();
  return warp_buf[0];
}

__device__ __forceinline__ void block_reduce_many(double* vals, int count, double* warp_buf) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int c = 0; c < count; ++c) {
    double v = warp_reduce_sum(vals[c]);
    if (lane == 0) warp_buf[c * kNumWarps + warp] = v;
  }
  __syncthreads();
  if (tid < count) {
    double s = 0.0;
    for (int w = 0; w < kNumWarps; ++w) s += warp_buf[tid * kNumWarps + w];
    warp_buf[tid * kNumWarps] = s;
  }
  __syncthreads();
  for (int c = 0; c < count; ++c) vals[c] = warp_buf[c * kNumWarps];
}

/* Inclusive scan of a 3-vector across a kBlockSize=128 block using warp shuffles (2 syncs total). */
__device__ __forceinline__ void block_inclusive_scan3(double val[3], double warp_sums[3 * kNumWarps]) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int k = 0; k < 3; ++k) {
    double x = val[k];
    for (int offset = 1; offset < 32; offset <<= 1) {
      const double y = __shfl_up_sync(0xffffffffu, x, offset);
      if (lane >= offset) x += y;
    }
    val[k] = x;
    if (lane == 31) warp_sums[3 * warp + k] = x;
  }
  __syncthreads();
  if (tid == 0) {
    double acc[3] = {0.0, 0.0, 0.0};
    for (int w = 0; w < kNumWarps; ++w) {
      for (int k = 0; k < 3; ++k) {
        const double cur = warp_sums[3 * w + k];
        warp_sums[3 * w + k] = acc[k];
        acc[k] += cur;
      }
    }
  }
  __syncthreads();
  for (int k = 0; k < 3; ++k) val[k] += warp_sums[3 * warp + k];
}

__device__ __forceinline__ double top_eigen4(double a[4][4], double* q) {
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) a[i][j] = -a[i][j];
  return -plummLowestEigen4(a, q);
}

/* -------------------------------------------------------------------------
 * Kernel 1: Simple CVs (Distance, Angle, Torsion)
 * ------------------------------------------------------------------------- */
__global__ void eval_simple_cvs_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ simple_info,   /* 3 ints per simple CV: [cv_idx, type, pbc] */
    const int* __restrict__ simple_atoms,  /* 4 ints per simple CV */
    int num_simple,
    double* __restrict__ raw_values,
    double* __restrict__ simple_unit_forces) {
  const int s = threadIdx.x;
  if (s >= num_simple) return;

  const int cv = simple_info[3 * s + 0];
  const int type = simple_info[3 * s + 1];
  const int pbc = (simple_info[3 * s + 2] && !nonperiodic) ? 1 : 0;
  const int num_atoms = (type == PLUMM_ACEMD_CV_DISTANCE ? 2 : (type == PLUMM_ACEMD_CV_ANGLE ? 3 : 4));

  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
  const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
  const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;

  double p[4][3], f[4][3];
  for (int i = 0; i < num_atoms; ++i)
    load_atom_nm(simple_atoms[4 * s + i], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p[i]);
  for (int i = 0; i < 4; ++i)
    for (int k = 0; k < 3; ++k) f[i][k] = 0.0;

  double value = 0.0;
  if (type == PLUMM_ACEMD_CV_DISTANCE) {
    double d[3];
    delta_vec(p[1], p[0], pbc, ax, bx, by, cx, cy, cz, d);
    value = sqrt(dev_dot3(d, d));
    if (value > 0.0) {
      for (int k = 0; k < 3; ++k) {
        f[0][k] = d[k] / value;
        f[1][k] = -d[k] / value;
      }
    }
  } else if (type == PLUMM_ACEMD_CV_ANGLE) {
    double v0[3], v1[3], cp[3], c0[3], c2[3];
    delta_vec(p[0], p[1], pbc, ax, bx, by, cx, cy, cz, v0);
    delta_vec(p[2], p[1], pbc, ax, bx, by, cx, cy, cz, v1);
    dev_cross3(v0, v1, cp);
    const double r0 = dev_dot3(v0, v0), r1 = dev_dot3(v1, v1);
    const double cosine = dev_dot3(v0, v1) / sqrt(r0 * r1);
    if (cosine > 0.99 || cosine < -0.99) {
      value = asin(sqrt(dev_dot3(cp, cp) / (r0 * r1)));
      if (cosine < 0.0) value = 3.14159265358979323846 - value;
    } else {
      value = acos(cosine);
    }
    const double rp = fmax(sqrt(dev_dot3(cp, cp)), 1e-6);
    dev_cross3(v0, cp, c0);
    dev_cross3(v1, cp, c2);
    for (int k = 0; k < 3; ++k) {
      f[0][k] = -c0[k] / (r0 * rp);
      f[2][k] = c2[k] / (r1 * rp);
      f[1][k] = -f[0][k] - f[2][k];
    }
  } else {
    double v0[3], v1[3], v2[3], cp0[3], cp1[3];
    delta_vec(p[0], p[1], pbc, ax, bx, by, cx, cy, cz, v0);
    delta_vec(p[2], p[1], pbc, ax, bx, by, cx, cy, cz, v1);
    delta_vec(p[2], p[3], pbc, ax, bx, by, cx, cy, cz, v2);
    dev_cross3(v0, v1, cp0);
    dev_cross3(v1, v2, cp1);
    const double n0 = sqrt(dev_dot3(cp0, cp0)), n1 = sqrt(dev_dot3(cp1, cp1));
    const double cosangle = dev_dot3(cp0, cp1) / (n0 * n1);
    if (cosangle > 0.99 || cosangle < -0.99) {
      double c[3];
      dev_cross3(cp0, cp1, c);
      value = asin(sqrt(dev_dot3(c, c) / (dev_dot3(cp0, cp0) * dev_dot3(cp1, cp1))));
      if (cosangle < 0.0) value = 3.14159265358979323846 - value;
    } else {
      value = acos(cosangle);
    }
    value = (dev_dot3(v0, cp1) >= 0.0 ? value : -value);
    const double normSqrBC = dev_dot3(v1, v1), normBC = sqrt(normSqrBC);
    const double a0 = -normBC / dev_dot3(cp0, cp0), a3 = normBC / dev_dot3(cp1, cp1);
    const double y = dev_dot3(v0, v1) / normSqrBC, z = dev_dot3(v2, v1) / normSqrBC;
    for (int k = 0; k < 3; ++k) {
      const double force1 = a0 * cp0[k], force4 = a3 * cp1[k];
      const double sc = y * force1 - z * force4;
      f[0][k] = force1;
      f[1][k] = sc - force1;
      f[2][k] = -sc - force4;
      f[3][k] = force4;
    }
  }

  raw_values[cv] = value;
  for (int i = 0; i < 4; ++i)
    for (int k = 0; k < 3; ++k)
      simple_unit_forces[12 * s + 3 * i + k] = f[i][k];
}

/* -------------------------------------------------------------------------
 * Kernel 2: cvpack.RMSD (one block per RMSD CV)
 * ------------------------------------------------------------------------- */
__global__ void eval_rmsd_cvs_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ particles,
    const int* __restrict__ starts,
    const int* __restrict__ rmsd_cv,
    const double* __restrict__ reference,
    const double* __restrict__ reference_sum,
    double* __restrict__ raw_values,
    double* __restrict__ rmsd_forces) {
  __shared__ double temp[10 * kNumWarps];
  __shared__ double shared[13];

  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int begin = starts[r], end = starts[r + 1], n = end - begin;
  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;

  double center[3] = {0.0, 0.0, 0.0}, p[3];
  for (int i = begin + tid; i < end; i += kBlockSize) {
    load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
    for (int k = 0; k < 3; ++k) center[k] += p[k];
  }
  block_reduce_many(center, 3, temp);
  for (int k = 0; k < 3; ++k) center[k] /= n;

  double R[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = begin + tid; i < end; i += kBlockSize) {
    load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
    for (int k = 0; k < 3; ++k) p[k] -= center[k];
    for (int k = 0; k < 3; ++k)
      for (int l = 0; l < 3; ++l)
        R[3 * k + l] += p[k] * reference[3 * i + l];
    R[9] += dev_dot3(p, p);
  }
  block_reduce_many(R, 10, temp);
  const double sum = R[9];

  if (tid == 0) {
    double F[4][4] = {
        {R[0] + R[4] + R[8], R[5] - R[7], R[6] - R[2], R[1] - R[3]},
        {R[5] - R[7], R[0] - R[4] - R[8], R[1] + R[3], R[6] + R[2]},
        {R[6] - R[2], R[1] + R[3], -R[0] + R[4] - R[8], R[5] + R[7]},
        {R[1] - R[3], R[6] + R[2], R[5] + R[7], -R[0] - R[4] + R[8]}};
    double q[4];
    const double msd = (sum + reference_sum[r] - 2.0 * top_eigen4(F, q)) / n;
    const double rmsd = (msd < 1e-20 ? 0.0 : sqrt(msd));
    raw_values[rmsd_cv[r]] = rmsd;
    const double q00 = q[0] * q[0], q01 = q[0] * q[1], q02 = q[0] * q[2], q03 = q[0] * q[3];
    const double q11 = q[1] * q[1], q12 = q[1] * q[2], q13 = q[1] * q[3];
    const double q22 = q[2] * q[2], q23 = q[2] * q[3], q33 = q[3] * q[3];
    shared[0] = q00 + q11 - q22 - q33;
    shared[1] = 2.0 * (q12 - q03);
    shared[2] = 2.0 * (q13 + q02);
    shared[3] = 2.0 * (q12 + q03);
    shared[4] = q00 - q11 + q22 - q33;
    shared[5] = 2.0 * (q23 - q01);
    shared[6] = 2.0 * (q13 - q02);
    shared[7] = 2.0 * (q23 + q01);
    shared[8] = q00 - q11 - q22 + q33;
    shared[9] = (rmsd > 0.0 ? 1.0 / (rmsd * n) : 0.0);
  }
  __syncthreads();
  const double scale = shared[9];
  for (int i = begin + tid; i < end; i += kBlockSize) {
    load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
    const double rx = reference[3 * i], ry = reference[3 * i + 1], rz = reference[3 * i + 2];
    const double rotated[3] = {
        shared[0] * rx + shared[3] * ry + shared[6] * rz,
        shared[1] * rx + shared[4] * ry + shared[7] * rz,
        shared[2] * rx + shared[5] * ry + shared[8] * rz};
    for (int k = 0; k < 3; ++k)
      rmsd_forces[3 * i + k] = (rotated[k] - (p[k] - center[k])) * scale;
  }
}

/* -------------------------------------------------------------------------
 * Kernel 3: Group CVs — RG (type 4), Centroid Distance (type 5), PLUMED RMSD (type 7)
 * One block per group CV. info: 6 ints [begin, split, end, cv, type, flag].
 * ------------------------------------------------------------------------- */
__global__ void eval_group_cvs_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ particles,
    const double* __restrict__ weights,
    const int* __restrict__ info,
    const double* __restrict__ extra,
    double* __restrict__ scratch,
    double* __restrict__ raw_values,
    double* __restrict__ group_forces) {
  __shared__ double temp[kNumWarps];
  __shared__ double many[13 * kNumWarps];
  __shared__ double warp_scan[3 * kNumWarps];
  __shared__ double shared[18];

  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int begin = info[6 * g + 0], split = info[6 * g + 1], end = info[6 * g + 2];
  const int cv = info[6 * g + 3], type = info[6 * g + 4], flag = info[6 * g + 5];

  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
  const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
  const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;

  double p[3];
  if (type == PLUMM_ACEMD_CV_PLUMED_RMSD) {
    const int optimal = flag & 1, squared = flag & 2, equal = flag & 4;
    const int use_pbc = ((flag & 8) && !nonperiodic) ? 1 : 0;
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};

    const int n = end - begin;
    const int chunk = (n + kBlockSize - 1) / kBlockSize;
    const int first = begin + tid * chunk;
    const int last = (first + chunk < end) ? (first + chunk) : end;
    double shift[3] = {0, 0, 0};
    for (int i = first; i < last; ++i) {
      load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
      if (use_pbc && i > begin) {
        double prev[3], d[3];
        load_atom_nm(particles[i - 1], pos, pos_lo, images, nonperiodic,
                     lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, prev);
        for (int k = 0; k < 3; ++k) d[k] = p[k] - prev[k];
        double s = floor(d[2] / box[8] + 0.5);
        for (int k = 0; k < 3; ++k) { d[k] -= s * box[6 + k]; shift[k] -= s * box[6 + k]; }
        s = floor(d[1] / box[4] + 0.5);
        for (int k = 0; k < 2; ++k) { d[k] -= s * box[3 + k]; shift[k] -= s * box[3 + k]; }
        s = floor(d[0] / box[0] + 0.5);
        shift[0] -= s * box[0];
      }
      for (int k = 0; k < 3; ++k) scratch[3 * i + k] = p[k] + shift[k];
    }
    if (use_pbc && chunk > 0) {
      double scanned[3] = {shift[0], shift[1], shift[2]};
      block_inclusive_scan3(scanned, warp_scan);
      for (int i = first; i < last; ++i)
        for (int k = 0; k < 3; ++k)
          scratch[3 * i + k] += scanned[k] - shift[k];
    }
    __syncthreads();

    double sums[13];
    for (int k = 0; k < 3; ++k) sums[k] = 0.0;
    for (int i = begin + tid; i < end; i += kBlockSize)
      for (int k = 0; k < 3; ++k) sums[k] += weights[i] * scratch[3 * i + k];
    block_reduce_many(sums, 3, many);
    const double center[3] = {sums[0], sums[1], sums[2]};

    double dist = 0.0, shiftSimple[3] = {0, 0, 0}, h[3] = {0, 0, 0}, q[4], m[4][4], lambda = 0.0;
    if (!optimal) {
      for (int k = 0; k < 9; ++k) sums[k] = 0.0;
      for (int i = begin + tid; i < end; i += kBlockSize)
        for (int k = 0; k < 3; ++k) {
          sums[k] += weights[i] * extra[4 * i + k];
          sums[3 + k] += extra[4 * i + 3] * scratch[3 * i + k];
          sums[6 + k] += extra[4 * i + 3] * extra[4 * i + k];
        }
      block_reduce_many(sums, 9, many);
      for (int k = 0; k < 3; ++k) {
        h[k] = sums[k];
        shiftSimple[k] = (center[k] - sums[k]) - (sums[3 + k] - sums[6 + k]);
      }
      sums[0] = 0.0;
      for (int i = begin + tid; i < end; i += kBlockSize)
        for (int k = 0; k < 3; ++k) {
          const double disp = (scratch[3 * i + k] - center[k]) - (extra[4 * i + k] - h[k]);
          sums[0] += extra[4 * i + 3] * disp * disp;
        }
      block_reduce_many(sums, 1, many);
      dist = sums[0];
    } else {
      for (int k = 0; k < 9; ++k) sums[k] = 0.0;
      for (int i = begin + tid; i < end; i += kBlockSize)
        for (int j = 0; j < 3; ++j)
          for (int k = 0; k < 3; ++k)
            sums[3 * j + k] += weights[i] * (scratch[3 * i + j] - center[j]) * extra[4 * i + k];
      block_reduce_many(sums, 9, many);
      if (tid == 0) {
        double rotation[9];
        lambda = plummPlumedRotation(sums, rotation, q, m);
        for (int k = 0; k < 9; ++k) shared[k] = rotation[k];
      }
      __syncthreads();
      const int count = (equal ? 1 : 13);
      for (int k = 0; k < count; ++k) sums[k] = 0.0;
      for (int i = begin + tid; i < end; i += kBlockSize) {
        double d[3];
        const double w = (equal ? weights[i] : extra[4 * i + 3]);
        for (int j = 0; j < 3; ++j)
          d[j] = scratch[3 * i + j] - center[j] -
                 (shared[3 * j] * extra[4 * i] + shared[3 * j + 1] * extra[4 * i + 1] +
                  shared[3 * j + 2] * extra[4 * i + 2]);
        sums[0] += w * dev_dot3(d, d);
        if (!equal) {
          for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) sums[1 + 3 * j + k] -= 2.0 * w * d[j] * extra[4 * i + k];
            sums[10 + j] -= 2.0 * w * d[j];
          }
        }
      }
      block_reduce_many(sums, count, many);
      dist = sums[0];
      if (!equal) {
        for (int k = 0; k < 3; ++k) h[k] = sums[10 + k];
        if (tid == 0) {
          double drr01[9];
          plummPlumedRotationGradient(sums + 1, q, lambda, m, drr01);
          for (int k = 0; k < 9; ++k) shared[9 + k] = drr01[k];
        }
        __syncthreads();
      }
    }
    const double value = (squared ? dist : sqrt(dist));
    if (tid == 0) raw_values[cv] = value;
    const double scale = (squared ? 1.0 : (value > 0.0 ? 0.5 / value : 0.0));
    for (int i = begin + tid; i < end; i += kBlockSize) {
      const double a = weights[i], w = extra[4 * i + 3];
      double deriv[3];
      if (!optimal) {
        for (int k = 0; k < 3; ++k)
          deriv[k] = 2.0 * (w * ((scratch[3 * i + k] - center[k]) - (extra[4 * i + k] - h[k])) + a * shiftSimple[k]);
      } else {
        const double weight = (equal ? a : w);
        for (int j = 0; j < 3; ++j) {
          const double d = scratch[3 * i + j] - center[j] -
                           (shared[3 * j] * extra[4 * i] + shared[3 * j + 1] * extra[4 * i + 1] +
                            shared[3 * j + 2] * extra[4 * i + 2]);
          deriv[j] = 2.0 * weight * d;
          if (!equal)
            deriv[j] += a * (shared[9 + 3 * j] * extra[4 * i] + shared[9 + 3 * j + 1] * extra[4 * i + 1] +
                             shared[9 + 3 * j + 2] * extra[4 * i + 2] + h[j]);
        }
      }
      for (int k = 0; k < 3; ++k) group_forces[3 * i + k] = -deriv[k] * scale;
    }
  } else if (type == PLUMM_ACEMD_CV_RADIUS_OF_GYRATION) {
    const int n = end - begin;
    double center[3] = {0, 0, 0};
    for (int i = begin + tid; i < end; i += kBlockSize) {
      load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
      for (int k = 0; k < 3; ++k) center[k] += p[k];
    }
    for (int k = 0; k < 3; ++k) center[k] = block_reduce_sum(center[k], temp) / n;
    double sum = 0.0;
    for (int i = begin + tid; i < end; i += kBlockSize) {
      load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
      for (int k = 0; k < 3; ++k) p[k] -= center[k];
      sum += dev_dot3(p, p);
    }
    sum = block_reduce_sum(sum, temp);
    const double rg = sqrt(sum / n);
    if (tid == 0) raw_values[cv] = (flag ? rg * rg : rg);
    const double scale = (flag ? 2.0 / n : (rg > 0.0 ? 1.0 / (n * rg) : 0.0));
    for (int i = begin + tid; i < end; i += kBlockSize) {
      load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
      for (int k = 0; k < 3; ++k) group_forces[3 * i + k] = -(p[k] - center[k]) * scale;
    }
  } else {
    /* PLUMM_ACEMD_CV_CENTROID_DISTANCE */
    const int use_pbc = (flag && !nonperiodic) ? 1 : 0;
    double c1[3] = {0, 0, 0}, c2[3] = {0, 0, 0}, w1 = 0.0, w2 = 0.0;
    for (int i = begin + tid; i < end; i += kBlockSize) {
      load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
      const double w = weights[i];
      if (i < split) {
        for (int k = 0; k < 3; ++k) c1[k] += w * p[k];
        w1 += w;
      } else {
        for (int k = 0; k < 3; ++k) c2[k] += w * p[k];
        w2 += w;
      }
    }
    for (int k = 0; k < 3; ++k) {
      c1[k] = block_reduce_sum(c1[k], temp);
      c2[k] = block_reduce_sum(c2[k], temp);
    }
    w1 = block_reduce_sum(w1, temp);
    w2 = block_reduce_sum(w2, temp);
    for (int k = 0; k < 3; ++k) { c1[k] /= w1; c2[k] /= w2; }
    double d[3];
    delta_vec(c2, c1, use_pbc, ax, bx, by, cx, cy, cz, d);
    const double r = sqrt(dev_dot3(d, d));
    if (tid == 0) raw_values[cv] = r;
    for (int i = begin + tid; i < end; i += kBlockSize) {
      const double scale = (r > 0.0 ? (i < split ? weights[i] / w1 : -weights[i] / w2) / r : 0.0);
      for (int k = 0; k < 3; ++k) group_forces[3 * i + k] = d[k] * scale;
    }
  }
}

/* -------------------------------------------------------------------------
 * Kernel 4: Switching Sums (Coordination & ContactMap with Centers)
 * ------------------------------------------------------------------------- */
__global__ void eval_switching_centers_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ particles,
    const int* __restrict__ center_info,    /* 3 ints: [begin, end, use_pbc] */
    const int* __restrict__ members,
    const double* __restrict__ member_weights,
    double* __restrict__ centers,
    int num_centers) {
  __shared__ double warp_scan[3 * kNumWarps];
  __shared__ double last_carry[3];
  __shared__ double temp[kNumWarps];

  const int c = blockIdx.x;
  if (c >= num_centers) return;
  const int tid = threadIdx.x;
  const int begin = center_info[3 * c + 0], end = center_info[3 * c + 1];
  const int use_pbc = (center_info[3 * c + 2] && !nonperiodic) ? 1 : 0;

  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
  const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
  const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;
  const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
  const double recip[3] = {1.0 / ax, 1.0 / by, 1.0 / cz};

  double sum[3] = {0, 0, 0}, carry[3] = {0, 0, 0};
  for (int chunk = begin + 1; chunk < end; chunk += kBlockSize) {
    const int j = chunk + tid;
    double d[3] = {0, 0, 0};
    if (j < end) {
      double p[3], q[3];
      load_atom_nm(particles[members[j]], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
      load_atom_nm(particles[members[j - 1]], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, q);
      for (int k = 0; k < 3; ++k) d[k] = p[k] - q[k];
      if (use_pbc) plummMinimumImage(d, box, recip);
    }
    double scanned[3] = {d[0], d[1], d[2]};
    block_inclusive_scan3(scanned, warp_scan);
    if (j < end)
      for (int k = 0; k < 3; ++k) sum[k] += member_weights[j] * (carry[k] + scanned[k]);
    if (tid == kBlockSize - 1)
      for (int k = 0; k < 3; ++k) last_carry[k] = scanned[k];
    __syncthreads();
    for (int k = 0; k < 3; ++k) carry[k] += last_carry[k];
    __syncthreads();
  }
  double first[3];
  load_atom_nm(particles[members[begin]], pos, pos_lo, images, nonperiodic,
               lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, first);
  for (int k = 0; k < 3; ++k) {
    const double total = block_reduce_sum(sum[k], temp);
    if (tid == 0) centers[3 * c + k] = first[k] + total;
  }
}

__global__ void eval_switching_pairs_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ particles,
    const int* __restrict__ pairs,
    const int* __restrict__ pair_switch,
    const double* __restrict__ pair_terms,
    const double* __restrict__ switches,
    const double* __restrict__ centers,
    int pair_start, int num_pairs, int cv_idx, int flags,
    double* __restrict__ raw_values,
    double* __restrict__ atom_unit_forces,
    double* __restrict__ center_forces) {
  __shared__ double temp[kNumWarps];

  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int gsize = gridDim.x * blockDim.x;
  const int use_pbc = ((flags & 1) && !nonperiodic) ? 1 : 0;
  const int squared_dist = (flags & 2) ? 1 : 0;
  const int cmdist = (flags & 4) ? 1 : 0;

  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
  const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
  const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;
  const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
  const double recip[3] = {1.0 / ax, 1.0 / by, 1.0 / cz};

  double local_sum = 0.0;
  for (int item = gid; item < num_pairs; item += gsize) {
    const int k = pair_start + item;
    const int a = pairs[2 * k + 0], b = pairs[2 * k + 1];
    double pa[3], pb[3], d[3], sw[kSwitchSize];
    if (a >= 0) load_atom_nm(particles[a], pos, pos_lo, images, nonperiodic, lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, pa);
    else for (int j = 0; j < 3; ++j) pa[j] = centers[3 * (-a - 1) + j];
    if (b >= 0) load_atom_nm(particles[b], pos, pos_lo, images, nonperiodic, lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, pb);
    else for (int j = 0; j < 3; ++j) pb[j] = centers[3 * (-b - 1) + j];

    for (int j = 0; j < 3; ++j) d[j] = pb[j] - pa[j];
    if (use_pbc) plummMinimumImage(d, box, recip);
    const double r2 = dev_dot3(d, d);
    const int sw_idx = pair_switch[k];
    for (int j = 0; j < kSwitchSize; ++j) sw[j] = switches[kSwitchSize * sw_idx + j];
    double dfunc = 0.0;
    const double s = (squared_dist ? plummSwitchSqr(sw, r2, &dfunc) : plummSwitch(sw, sqrt(r2), &dfunc));
    const double w = pair_terms[2 * k + 0];
    const double coord = w * (s - pair_terms[2 * k + 1]);
    double factor = w * dfunc;
    if (cmdist) {
      local_sum += coord * coord;
      factor *= 2.0 * coord;
    } else {
      local_sum += coord;
    }
    if (factor != 0.0) {
      for (int j = 0; j < 3; ++j) {
        const double f_a = factor * d[j];  /* -d(coord)/d(pa) = +factor * d */
        if (a >= 0) atomicAdd(&atom_unit_forces[3 * a + j], f_a);
        else atomicAdd(&center_forces[3 * (-a - 1) + j], f_a);
        if (b >= 0) atomicAdd(&atom_unit_forces[3 * b + j], -f_a);
        else atomicAdd(&center_forces[3 * (-b - 1) + j], -f_a);
      }
    }
  }
  const double block_sum = block_reduce_sum(local_sum, temp);
  if (threadIdx.x == 0 && block_sum != 0.0) atomicAdd(&raw_values[cv_idx], block_sum);
}

/* Fused single-block Switching CV kernel (centers + pairs + distribute in 1 launch).
 * Used when sw_cvs.size() == 1 && num_sw_particles <= kFusedSwMaxParticles && num_sw_centers <= kFusedSwMaxCenters.
 */
__global__ void eval_switching_fused_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ particles, int num_particles,
    const int* __restrict__ center_info, int num_centers,
    const int* __restrict__ members,
    const double* __restrict__ member_weights,
    const int* __restrict__ member_center, int num_members,
    const int* __restrict__ pairs,
    const int* __restrict__ pair_switch,
    const double* __restrict__ pair_terms,
    const double* __restrict__ switches,
    int pair_start, int num_pairs, int cv_idx, int flags,
    double* __restrict__ raw_values,
    double* __restrict__ atom_unit_forces) {
  __shared__ double s_pos[3 * kFusedSwMaxParticles];
  __shared__ double s_atom_f[3 * kFusedSwMaxParticles];
  __shared__ double s_centers[3 * kFusedSwMaxCenters];
  __shared__ double s_center_f[3 * kFusedSwMaxCenters];
  __shared__ double warp_buf[kNumWarps];

  const int tid = threadIdx.x;
  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
  const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
  const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;
  const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
  const double recip[3] = {1.0 / ax, 1.0 / by, 1.0 / cz};

  /* 1. Cache all participating particle coordinates in shared memory and zero shared force accumulators. */
  for (int i = tid; i < num_particles; i += kBlockSize) {
    double p[3];
    load_atom_nm(particles[i], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
    s_pos[3 * i + 0] = p[0];
    s_pos[3 * i + 1] = p[1];
    s_pos[3 * i + 2] = p[2];
    s_atom_f[3 * i + 0] = 0.0;
    s_atom_f[3 * i + 1] = 0.0;
    s_atom_f[3 * i + 2] = 0.0;
  }
  for (int c = tid; c < num_centers; c += kBlockSize) {
    s_center_f[3 * c + 0] = 0.0;
    s_center_f[3 * c + 1] = 0.0;
    s_center_f[3 * c + 2] = 0.0;
  }
  __syncthreads();

  /* 2. Compute Centers (one thread per center; members are already in shared memory). */
  for (int c = tid; c < num_centers; c += kBlockSize) {
    const int begin = center_info[3 * c + 0];
    const int end = center_info[3 * c + 1];
    const int c_pbc = (center_info[3 * c + 2] && !nonperiodic) ? 1 : 0;
    const int m0 = members[begin];
    double ref[3] = {s_pos[3 * m0 + 0], s_pos[3 * m0 + 1], s_pos[3 * m0 + 2]};
    double cur[3] = {ref[0], ref[1], ref[2]};
    double sum[3] = {0.0, 0.0, 0.0};
    for (int j = begin + 1; j < end; ++j) {
      const int mj = members[j], mp = members[j - 1];
      double d[3] = {
          s_pos[3 * mj + 0] - s_pos[3 * mp + 0],
          s_pos[3 * mj + 1] - s_pos[3 * mp + 1],
          s_pos[3 * mj + 2] - s_pos[3 * mp + 2]};
      if (c_pbc) plummMinimumImage(d, box, recip);
      for (int k = 0; k < 3; ++k) {
        cur[k] += d[k];
        sum[k] += member_weights[j] * (cur[k] - ref[k]);
      }
    }
    for (int k = 0; k < 3; ++k) s_centers[3 * c + k] = ref[k] + sum[k];
  }
  __syncthreads();

  /* 3. Evaluate all pairs in parallel across all 128 threads, accumulating in shared memory. */
  const int use_pbc = ((flags & 1) && !nonperiodic) ? 1 : 0;
  const int squared_dist = (flags & 2) ? 1 : 0;
  const int cmdist = (flags & 4) ? 1 : 0;

  double local_sum = 0.0;
  for (int item = tid; item < num_pairs; item += kBlockSize) {
    const int k = pair_start + item;
    const int a = pairs[2 * k + 0], b = pairs[2 * k + 1];
    const double* pa = (a >= 0) ? (s_pos + 3 * a) : (s_centers + 3 * (-a - 1));
    const double* pb = (b >= 0) ? (s_pos + 3 * b) : (s_centers + 3 * (-b - 1));
    double d[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
    if (use_pbc) plummMinimumImage(d, box, recip);
    const double r2 = dev_dot3(d, d);
    const double* sw = switches + kSwitchSize * pair_switch[k];
    double dfunc = 0.0;
    const double s = (squared_dist ? plummSwitchSqr(sw, r2, &dfunc) : plummSwitch(sw, sqrt(r2), &dfunc));
    const double w = pair_terms[2 * k + 0];
    const double coord = w * (s - pair_terms[2 * k + 1]);
    double factor = w * dfunc;
    if (cmdist) {
      local_sum += coord * coord;
      factor *= 2.0 * coord;
    } else {
      local_sum += coord;
    }
    if (factor != 0.0) {
      for (int j = 0; j < 3; ++j) {
        const double f_a = factor * d[j];
        if (a >= 0) atomicAdd(&s_atom_f[3 * a + j], f_a);
        else atomicAdd(&s_center_f[3 * (-a - 1) + j], f_a);
        if (b >= 0) atomicAdd(&s_atom_f[3 * b + j], -f_a);
        else atomicAdd(&s_center_f[3 * (-b - 1) + j], -f_a);
      }
    }
  }
  const double total = block_reduce_sum(local_sum, warp_buf);
  if (tid == 0) raw_values[cv_idx] = total;
  __syncthreads();

  /* 4. Distribute center forces into shared atom forces and store to global memory. */
  for (int j = tid; j < num_members; j += kBlockSize) {
    const int c = member_center[j];
    const int slot = members[j];
    const double w = member_weights[j];
    for (int k = 0; k < 3; ++k) {
      const double f = s_center_f[3 * c + k] * w;
      if (f != 0.0) atomicAdd(&s_atom_f[3 * slot + k], f);
    }
  }
  __syncthreads();
  for (int i = tid; i < num_particles; i += kBlockSize) {
    atom_unit_forces[3 * i + 0] = s_atom_f[3 * i + 0];
    atom_unit_forces[3 * i + 1] = s_atom_f[3 * i + 1];
    atom_unit_forces[3 * i + 2] = s_atom_f[3 * i + 2];
  }
}

__global__ void distribute_switching_centers_kernel(
    const int* __restrict__ members,
    const double* __restrict__ member_weights,
    const int* __restrict__ member_center,
    const double* __restrict__ center_forces,
    double* __restrict__ atom_unit_forces,
    int num_members) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= num_members) return;
  const int c = member_center[j];
  const int slot = members[j];
  const double w = member_weights[j];
  for (int k = 0; k < 3; ++k) {
    const double f = center_forces[3 * c + k] * w;
    if (f != 0.0) atomicAdd(&atom_unit_forces[3 * slot + k], f);
  }
}

/* -------------------------------------------------------------------------
 * Kernel 4b: FittedFrame CVs (PLUMED FIT_TO_TEMPLATE TYPE=OPTIMAL)
 *   - FrameDistance (mode 0): general Lepton expression via FP64 dual-number bytecode
 *   - FrameCoordination (mode 1): exact RationalSwitch sum with sparse active-atom scatter
 * ------------------------------------------------------------------------- */
constexpr int kFrameStateSize = 33;  /* q(4), lambda(1), m(16), M(9), c(3) */
constexpr int kFcBlockSize = 256;
constexpr int kFcNumWarps = kFcBlockSize / 32;
constexpr double kTwoOverSqrtPi = 1.12837916709551257390;

struct Dual3 {
  double v, dx, dy, dz;
};

__device__ __forceinline__ double eval_frame_expr(
    const int* __restrict__ ops,
    const int* __restrict__ args,
    int n_ops,
    const double* __restrict__ consts,
    double x, double y, double z,
    double grad[3]) {
  Dual3 st[32];
  int sp = 0;
  for (int i = 0; i < n_ops; ++i) {
    const int op = ops[i];
    switch (op) {
      case PLUMM_ACEMD_EXPR_PUSH_X:
        st[sp++] = {x, 1.0, 0.0, 0.0};
        break;
      case PLUMM_ACEMD_EXPR_PUSH_Y:
        st[sp++] = {y, 0.0, 1.0, 0.0};
        break;
      case PLUMM_ACEMD_EXPR_PUSH_Z:
        st[sp++] = {z, 0.0, 0.0, 1.0};
        break;
      case PLUMM_ACEMD_EXPR_PUSH_CONST:
        st[sp++] = {consts[args[i]], 0.0, 0.0, 0.0};
        break;
      case PLUMM_ACEMD_EXPR_ADD: {
        const Dual3 b = st[--sp], a = st[--sp];
        st[sp++] = {a.v + b.v, a.dx + b.dx, a.dy + b.dy, a.dz + b.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_SUB: {
        const Dual3 b = st[--sp], a = st[--sp];
        st[sp++] = {a.v - b.v, a.dx - b.dx, a.dy - b.dy, a.dz - b.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_MUL: {
        const Dual3 b = st[--sp], a = st[--sp];
        st[sp++] = {a.v * b.v, a.v * b.dx + b.v * a.dx, a.v * b.dy + b.v * a.dy, a.v * b.dz + b.v * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_DIV: {
        const Dual3 b = st[--sp], a = st[--sp];
        const double inv = 1.0 / b.v;
        const double inv2 = inv * inv;
        st[sp++] = {a.v * inv, (b.v * a.dx - a.v * b.dx) * inv2, (b.v * a.dy - a.v * b.dy) * inv2,
                    (b.v * a.dz - a.v * b.dz) * inv2};
        break;
      }
      case PLUMM_ACEMD_EXPR_POW: {
        const Dual3 b = st[--sp], a = st[--sp];
        const double val = pow(a.v, b.v);
        if (b.dx == 0.0 && b.dy == 0.0 && b.dz == 0.0) {
          const double s = (b.v == 0.0) ? 0.0 : b.v * pow(a.v, b.v - 1.0);
          st[sp++] = {val, s * a.dx, s * a.dy, s * a.dz};
        } else {
          const double sa = (a.v != 0.0) ? val * b.v / a.v : 0.0;
          const double sb = (a.v > 0.0) ? val * log(a.v) : 0.0;
          st[sp++] = {val, sa * a.dx + sb * b.dx, sa * a.dy + sb * b.dy, sa * a.dz + sb * b.dz};
        }
        break;
      }
      case PLUMM_ACEMD_EXPR_NEG: {
        Dual3& a = st[sp - 1];
        a.v = -a.v; a.dx = -a.dx; a.dy = -a.dy; a.dz = -a.dz;
        break;
      }
      case PLUMM_ACEMD_EXPR_SQRT: {
        Dual3& a = st[sp - 1];
        const double val = sqrt(a.v);
        const double s = (val > 0.0) ? (0.5 / val) : 0.0;
        a = {val, s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_EXP: {
        Dual3& a = st[sp - 1];
        const double val = exp(a.v);
        a = {val, val * a.dx, val * a.dy, val * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_LOG: {
        Dual3& a = st[sp - 1];
        const double inv = 1.0 / a.v;
        a = {log(a.v), inv * a.dx, inv * a.dy, inv * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_SIN: {
        Dual3& a = st[sp - 1];
        const double c = cos(a.v);
        a = {sin(a.v), c * a.dx, c * a.dy, c * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_COS: {
        Dual3& a = st[sp - 1];
        const double s = -sin(a.v);
        a = {cos(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_TAN: {
        Dual3& a = st[sp - 1];
        const double c = cos(a.v);
        const double s = 1.0 / (c * c);
        a = {tan(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_ASIN: {
        Dual3& a = st[sp - 1];
        const double s = 1.0 / sqrt(1.0 - a.v * a.v);
        a = {asin(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_ACOS: {
        Dual3& a = st[sp - 1];
        const double s = -1.0 / sqrt(1.0 - a.v * a.v);
        a = {acos(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_ATAN: {
        Dual3& a = st[sp - 1];
        const double s = 1.0 / (1.0 + a.v * a.v);
        a = {atan(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_SINH: {
        Dual3& a = st[sp - 1];
        const double c = cosh(a.v);
        a = {sinh(a.v), c * a.dx, c * a.dy, c * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_COSH: {
        Dual3& a = st[sp - 1];
        const double s = sinh(a.v);
        a = {cosh(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_TANH: {
        Dual3& a = st[sp - 1];
        const double c = cosh(a.v);
        const double s = 1.0 / (c * c);
        a = {tanh(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_ABS: {
        Dual3& a = st[sp - 1];
        const double s = (a.v >= 0.0) ? 1.0 : -1.0;
        a = {fabs(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_STEP: {
        Dual3& a = st[sp - 1];
        a = {(a.v >= 0.0) ? 1.0 : 0.0, 0.0, 0.0, 0.0};
        break;
      }
      case PLUMM_ACEMD_EXPR_DELTA: {
        Dual3& a = st[sp - 1];
        a = {(a.v == 0.0) ? 1.0 : 0.0, 0.0, 0.0, 0.0};
        break;
      }
      case PLUMM_ACEMD_EXPR_MIN: {
        const Dual3 b = st[--sp], a = st[--sp];
        st[sp++] = (a.v < b.v) ? a : b;
        break;
      }
      case PLUMM_ACEMD_EXPR_MAX: {
        const Dual3 b = st[--sp], a = st[--sp];
        st[sp++] = (a.v > b.v) ? a : b;
        break;
      }
      case PLUMM_ACEMD_EXPR_ATAN2: {
        const Dual3 b = st[--sp], a = st[--sp];
        const double inv = 1.0 / (a.v * a.v + b.v * b.v);
        st[sp++] = {atan2(a.v, b.v), (b.v * a.dx - a.v * b.dx) * inv,
                    (b.v * a.dy - a.v * b.dy) * inv, (b.v * a.dz - a.v * b.dz) * inv};
        break;
      }
      case PLUMM_ACEMD_EXPR_SELECT: {
        const Dual3 b = st[--sp], a = st[--sp], cond = st[--sp];
        st[sp++] = (cond.v != 0.0) ? a : b;
        break;
      }
      case PLUMM_ACEMD_EXPR_ERF: {
        Dual3& a = st[sp - 1];
        const double s = kTwoOverSqrtPi * exp(-a.v * a.v);
        a = {erf(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_ERFC: {
        Dual3& a = st[sp - 1];
        const double s = -kTwoOverSqrtPi * exp(-a.v * a.v);
        a = {erfc(a.v), s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_SQUARE: {
        Dual3& a = st[sp - 1];
        const double s = 2.0 * a.v;
        a = {a.v * a.v, s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      case PLUMM_ACEMD_EXPR_CUBE: {
        Dual3& a = st[sp - 1];
        const double s = 3.0 * a.v * a.v;
        a = {a.v * a.v * a.v, s * a.dx, s * a.dy, s * a.dz};
        break;
      }
      default:
        break;
    }
  }
  const Dual3 res = (sp > 0) ? st[sp - 1] : Dual3{0.0, 0.0, 0.0, 0.0};
  grad[0] = res.dx;
  grad[1] = res.dy;
  grad[2] = res.dz;
  return res.v;
}

/* One block per unique FittedFrame template: makes template whole, computes c, rr01, and Kearsley M, q, lambda, m. */
__global__ void eval_frame_templates_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ tmpl_info,        /* 3 * num_templates: [start, n, pbc] */
    const int* __restrict__ tmpl_atoms,
    const double* __restrict__ tmpl_ref_w,    /* 4 * total_atoms: [rx, ry, rz, w] */
    double* __restrict__ tmpl_scratch,        /* 3 * total_atoms */
    double* __restrict__ tmpl_state) {        /* 33 * num_templates */
  __shared__ double warp_sums[3 * kNumWarps];
  __shared__ double warp_many[9 * kNumWarps];

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int start = tmpl_info[3 * t + 0];
  const int n = tmpl_info[3 * t + 1];
  const int use_pbc = (tmpl_info[3 * t + 2] && !nonperiodic) ? 1 : 0;

  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
  const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
  const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;
  const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
  const double recip[3] = {1.0 / ax, 1.0 / by, 1.0 / cz};

  double first[3];
  load_atom_nm(tmpl_atoms[start], pos, pos_lo, images, nonperiodic,
               lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, first);

  const int run = (n + kBlockSize - 1) / kBlockSize;
  const int lo = min(n, tid * run);
  const int hi = min(n, lo + run);
  double total[3] = {0.0, 0.0, 0.0};
  for (int i = max(lo, 1); i < hi; ++i) {
    double p[3], q[3], d[3];
    load_atom_nm(tmpl_atoms[start + i], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
    load_atom_nm(tmpl_atoms[start + i - 1], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, q);
    for (int k = 0; k < 3; ++k) d[k] = p[k] - q[k];
    if (use_pbc) plummMinimumImage(d, box, recip);
    for (int k = 0; k < 3; ++k) {
      tmpl_scratch[3 * (start + i) + k] = d[k];
      total[k] += d[k];
    }
  }
  double scanned[3] = {total[0], total[1], total[2]};
  block_inclusive_scan3(scanned, warp_sums);

  double whole[3];
  for (int k = 0; k < 3; ++k) whole[k] = first[k] + scanned[k] - total[k];
  double center[3] = {0.0, 0.0, 0.0};
  for (int i = lo; i < hi; ++i) {
    const double w = tmpl_ref_w[4 * (start + i) + 3];
    for (int k = 0; k < 3; ++k) {
      if (i > 0) whole[k] += tmpl_scratch[3 * (start + i) + k];
      tmpl_scratch[3 * (start + i) + k] = whole[k];
      center[k] += w * whole[k];
    }
  }
  block_reduce_many(center, 3, warp_many);

  double rr01[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = tid; i < n; i += kBlockSize) {
    const int j = start + i;
    const double w = tmpl_ref_w[4 * j + 3];
    const double dx = tmpl_scratch[3 * j + 0] - center[0];
    const double dy = tmpl_scratch[3 * j + 1] - center[1];
    const double dz = tmpl_scratch[3 * j + 2] - center[2];
    const double rx = tmpl_ref_w[4 * j + 0];
    const double ry = tmpl_ref_w[4 * j + 1];
    const double rz = tmpl_ref_w[4 * j + 2];
    rr01[0] += w * dx * rx; rr01[1] += w * dx * ry; rr01[2] += w * dx * rz;
    rr01[3] += w * dy * rx; rr01[4] += w * dy * ry; rr01[5] += w * dy * rz;
    rr01[6] += w * dz * rx; rr01[7] += w * dz * ry; rr01[8] += w * dz * rz;
  }
  block_reduce_many(rr01, 9, warp_many);

  if (tid == 0) {
    double M[9], q[4], m[4][4];
    const double lambda = plummPlumedRotation(rr01, M, q, m);
    double* st = tmpl_state + kFrameStateSize * t;
    for (int c = 0; c < 4; ++c) st[c] = q[c];
    st[4] = lambda;
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b)
        st[5 + 4 * a + b] = m[a][b];
    for (int c = 0; c < 9; ++c) st[21 + c] = M[c];
    for (int c = 0; c < 3; ++c) st[30 + c] = center[c];
  }
}

/* One block per FrameDistance CV: evaluates expression and writes unit forces (-d(cv)/dx) for point and template. */
__global__ void eval_frame_dist_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const int* __restrict__ tmpl_info,
    const double* __restrict__ tmpl_ref_w,
    const double* __restrict__ tmpl_state,
    const int* __restrict__ fd_info,          /* 9 * num_fd: [cv, tmpl, pt_start, n_pt, flags, op_start, n_ops, c_start, tf_start] */
    const double* __restrict__ fd_u,          /* 3 * num_fd */
    const int* __restrict__ fd_point_atoms,
    const double* __restrict__ fd_point_weights,
    const int* __restrict__ fd_expr_ops,
    const int* __restrict__ fd_expr_args,
    const double* __restrict__ fd_expr_consts,
    double* __restrict__ raw_values,
    double* __restrict__ fd_point_forces,
    double* __restrict__ fd_tmpl_forces) {
  __shared__ double shared[12];  /* d_drr01[9], gc[3] */

  const int f = blockIdx.x;
  const int tid = threadIdx.x;
  const int* in = fd_info + 9 * f;
  const int cv_idx = in[0];
  const int tmpl_idx = in[1];
  const int pt_start = in[2];
  const int n_pt = in[3];
  const int flags = in[4];
  const int op_start = in[5];
  const int n_ops = in[6];
  const int c_start = in[7];
  const int tf_start = in[8];

  const int t_start = tmpl_info[3 * tmpl_idx + 0];
  const int n_tmpl = tmpl_info[3 * tmpl_idx + 1];

  if (tid == 0) {
    const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
    const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
    const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
    const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;
    const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
    const double recip[3] = {1.0 / ax, 1.0 / by, 1.0 / cz};

    const double* st = tmpl_state + kFrameStateSize * tmpl_idx;
    double q[4], m[4][4], M[9], center[3];
    for (int c = 0; c < 4; ++c) q[c] = st[c];
    const double lambda = st[4];
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b)
        m[a][b] = st[5 + 4 * a + b];
    for (int c = 0; c < 9; ++c) M[c] = st[21 + c];
    for (int c = 0; c < 3; ++c) center[c] = st[30 + c];

    const double* u = fd_u + 3 * f;
    double origin_lab[3];
    for (int c = 0; c < 3; ++c)
      origin_lab[c] = center[c] + M[3 * c + 0] * u[0] + M[3 * c + 1] * u[1] + M[3 * c + 2] * u[2];

    const int use_pbc = ((flags & 1) && !nonperiodic) ? 1 : 0;
    const int pt_pbc = ((flags & 2) && !nonperiodic) ? 1 : 0;

    double prev[3], offset[3] = {0.0, 0.0, 0.0}, point[3];
    load_atom_nm(fd_point_atoms[pt_start], pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, prev);
    const double w0 = fd_point_weights[pt_start];
    for (int c = 0; c < 3; ++c) point[c] = w0 * prev[c];
    for (int j = 1; j < n_pt; ++j) {
      double p[3], prev_j[3], dp[3];
      load_atom_nm(fd_point_atoms[pt_start + j], pos, pos_lo, images, nonperiodic,
                   lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
      if (pt_pbc) {
        load_atom_nm(fd_point_atoms[pt_start + j - 1], pos, pos_lo, images, nonperiodic,
                     lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, prev_j);
        for (int c = 0; c < 3; ++c) dp[c] = p[c] - prev_j[c];
        plummMinimumImage(dp, box, recip);
        for (int c = 0; c < 3; ++c) {
          offset[c] += dp[c];
          p[c] = prev[c] + offset[c];
        }
      }
      const double wj = fd_point_weights[pt_start + j];
      for (int c = 0; c < 3; ++c) point[c] += wj * p[c];
    }

    double d[3], comp[3], gf[3], h[3];
    for (int c = 0; c < 3; ++c) d[c] = point[c] - origin_lab[c];
    if (use_pbc) plummMinimumImage(d, box, recip);
    for (int c = 0; c < 3; ++c) comp[c] = M[c] * d[0] + M[3 + c] * d[1] + M[6 + c] * d[2];

    raw_values[cv_idx] = eval_frame_expr(
        fd_expr_ops + op_start, fd_expr_args + op_start, n_ops, fd_expr_consts + c_start,
        comp[0], comp[1], comp[2], gf);

    for (int c = 0; c < 3; ++c)
      h[c] = M[3 * c + 0] * gf[0] + M[3 * c + 1] * gf[1] + M[3 * c + 2] * gf[2];

    double gM[9];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        gM[3 * a + b] = d[a] * gf[b] - h[a] * u[b];
    plummPlumedRotationGradient(gM, q, lambda, m, shared);
    for (int c = 0; c < 3; ++c) shared[9 + c] = -h[c];

    for (int j = 0; j < n_pt; ++j) {
      const double wj = fd_point_weights[pt_start + j];
      for (int c = 0; c < 3; ++c)
        fd_point_forces[3 * (pt_start + j) + c] = -wj * h[c];
    }
  }
  __syncthreads();

  double out[9], gc[3];
  for (int c = 0; c < 9; ++c) out[c] = shared[c];
  for (int c = 0; c < 3; ++c) gc[c] = shared[9 + c];
  for (int i = tid; i < n_tmpl; i += kBlockSize) {
    const int tj = t_start + i;
    const int fj = tf_start + i;
    const double w = tmpl_ref_w[4 * tj + 3];
    const double rx = tmpl_ref_w[4 * tj + 0];
    const double ry = tmpl_ref_w[4 * tj + 1];
    const double rz = tmpl_ref_w[4 * tj + 2];
    for (int a = 0; a < 3; ++a) {
      fd_tmpl_forces[3 * fj + a] = -w * (out[3 * a + 0] * rx + out[3 * a + 1] * ry + out[3 * a + 2] * rz + gc[a]);
    }
  }
}

__global__ void zero_frame_coord_kernel(
    const int* __restrict__ fc_info,
    int num_fc,
    double* __restrict__ raw_values,
    double* __restrict__ fc_origin_h,
    int* __restrict__ fc_active_count) {
  const int fc = threadIdx.x;
  if (fc >= num_fc) return;
  const int cv_idx = fc_info[6 * fc + 0];
  raw_values[cv_idx] = 0.0;
  fc_origin_h[3 * fc + 0] = 0.0;
  fc_origin_h[3 * fc + 1] = 0.0;
  fc_origin_h[3 * fc + 2] = 0.0;
  fc_active_count[fc] = 0;
}

__global__ void eval_frame_coord_pairs_kernel(
    const float4* __restrict__ pos, const float4* __restrict__ pos_lo,
    const int4* __restrict__ images, int nonperiodic,
    double box_x, double box_y, double box_z,
    double tilt_x, double tilt_y, double tilt_z,
    const double* __restrict__ tmpl_state,
    const double* __restrict__ fc_u,
    const double* __restrict__ fc_switches,
    const int* __restrict__ fc_partners,
    int fc_idx, int cv_idx, int tmpl_idx,
    int partner_start, int num_partners, int pbc,
    double* __restrict__ raw_values,
    double* __restrict__ fc_origin_h,
    int* __restrict__ fc_active_count,
    int* __restrict__ fc_active_atoms,
    double* __restrict__ fc_active_forces) {
  __shared__ double warp_sum[kFcNumWarps];
  __shared__ double warp_hx[kFcNumWarps];
  __shared__ double warp_hy[kFcNumWarps];
  __shared__ double warp_hz[kFcNumWarps];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const float lx_f = (float)box_x, ly_f = (float)box_y, lz_f = (float)box_z;
  const float tx_f = (float)tilt_x, ty_f = (float)tilt_y, tz_f = (float)tilt_z;
  const double ax = box_x * kAngstromToNm, by = box_y * kAngstromToNm, cz = box_z * kAngstromToNm;
  const double bx = tilt_x * kAngstromToNm, cx = tilt_y * kAngstromToNm, cy = tilt_z * kAngstromToNm;
  const double box[9] = {ax, 0, 0, bx, by, 0, cx, cy, cz};
  const double recip[3] = {1.0 / ax, 1.0 / by, 1.0 / cz};
  const int use_pbc = (pbc && !nonperiodic) ? 1 : 0;

  const double* st = tmpl_state + kFrameStateSize * tmpl_idx;
  const double* M = st + 21;
  const double* center = st + 30;
  const double* u = fc_u + 3 * fc_idx;
  double origin_lab[3];
  for (int c = 0; c < 3; ++c)
    origin_lab[c] = center[c] + M[3 * c + 0] * u[0] + M[3 * c + 1] * u[1] + M[3 * c + 2] * u[2];

  double sw[kSwitchSize];
  for (int j = 0; j < kSwitchSize; ++j) sw[j] = fc_switches[kSwitchSize * fc_idx + j];
  const double dmax2 = sw[4];

  double local_sum = 0.0;
  double hx = 0.0, hy = 0.0, hz = 0.0;
  const int stride = gridDim.x * blockDim.x;
  for (int item = blockIdx.x * blockDim.x + tid; item < num_partners; item += stride) {
    const int atom = fc_partners[partner_start + item];
    double p[3], d[3];
    load_atom_nm(atom, pos, pos_lo, images, nonperiodic,
                 lx_f, ly_f, lz_f, tx_f, ty_f, tz_f, p);
    d[0] = p[0] - origin_lab[0];
    d[1] = p[1] - origin_lab[1];
    d[2] = p[2] - origin_lab[2];
    if (use_pbc) plummMinimumImage(d, box, recip);
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (r2 >= dmax2) continue;
    double dfunc = 0.0;
    local_sum += plummSwitchSqr(sw, r2, &dfunc);
    if (dfunc != 0.0) {
      const double fx = -dfunc * d[0];
      const double fy = -dfunc * d[1];
      const double fz = -dfunc * d[2];
      const int slot = atomicAdd(fc_active_count + fc_idx, 1);
      const int dst = partner_start + slot;
      fc_active_atoms[dst] = atom;
      fc_active_forces[3 * dst + 0] = fx;
      fc_active_forces[3 * dst + 1] = fy;
      fc_active_forces[3 * dst + 2] = fz;
      hx += fx;
      hy += fy;
      hz += fz;
    }
  }

  local_sum = warp_reduce_sum(local_sum);
  hx = warp_reduce_sum(hx);
  hy = warp_reduce_sum(hy);
  hz = warp_reduce_sum(hz);
  if (lane == 0) {
    warp_sum[warp] = local_sum;
    warp_hx[warp] = hx;
    warp_hy[warp] = hy;
    warp_hz[warp] = hz;
  }
  __syncthreads();
  if (tid == 0) {
    double s_tot = 0.0, hx_tot = 0.0, hy_tot = 0.0, hz_tot = 0.0;
    for (int w = 0; w < kFcNumWarps; ++w) {
      s_tot += warp_sum[w];
      hx_tot += warp_hx[w];
      hy_tot += warp_hy[w];
      hz_tot += warp_hz[w];
    }
    if (s_tot != 0.0) atomicAdd(raw_values + cv_idx, s_tot);
    if (hx_tot != 0.0) atomicAdd(fc_origin_h + 3 * fc_idx + 0, hx_tot);
    if (hy_tot != 0.0) atomicAdd(fc_origin_h + 3 * fc_idx + 1, hy_tot);
    if (hz_tot != 0.0) atomicAdd(fc_origin_h + 3 * fc_idx + 2, hz_tot);
  }
}

__global__ void eval_frame_coord_back_kernel(
    const int* __restrict__ tmpl_info,
    const double* __restrict__ tmpl_ref_w,
    const double* __restrict__ tmpl_state,
    const int* __restrict__ fc_info,          /* 6 * num_fc: [cv, tmpl, pt_start, n_pt, pbc, tf_start] */
    const double* __restrict__ fc_u,
    const double* __restrict__ fc_origin_h,
    double* __restrict__ fc_tmpl_forces) {
  __shared__ double shared[12];  /* d_drr01[9], H[3] */
  const int fc = blockIdx.x;
  const int tid = threadIdx.x;
  const int* in = fc_info + 6 * fc;
  const int tmpl_idx = in[1];
  const int tf_start = in[5];
  const int t_start = tmpl_info[3 * tmpl_idx + 0];
  const int n_tmpl = tmpl_info[3 * tmpl_idx + 1];

  if (tid == 0) {
    const double* st = tmpl_state + kFrameStateSize * tmpl_idx;
    double q[4], m[4][4];
    for (int c = 0; c < 4; ++c) q[c] = st[c];
    const double lambda = st[4];
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b)
        m[a][b] = st[5 + 4 * a + b];
    const double* H = fc_origin_h + 3 * fc;
    const double* u = fc_u + 3 * fc;
    double gM[9];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        gM[3 * a + b] = H[a] * u[b];
    plummPlumedRotationGradient(gM, q, lambda, m, shared);
    for (int c = 0; c < 3; ++c) shared[9 + c] = H[c];
  }
  __syncthreads();

  double out[9], gc[3];
  for (int c = 0; c < 9; ++c) out[c] = shared[c];
  for (int c = 0; c < 3; ++c) gc[c] = shared[9 + c];
  for (int i = tid; i < n_tmpl; i += kBlockSize) {
    const int tj = t_start + i;
    const int fj = tf_start + i;
    const double w = tmpl_ref_w[4 * tj + 3];
    const double rx = tmpl_ref_w[4 * tj + 0];
    const double ry = tmpl_ref_w[4 * tj + 1];
    const double rz = tmpl_ref_w[4 * tj + 2];
    for (int a = 0; a < 3; ++a) {
      fc_tmpl_forces[3 * fj + a] = -w * (out[3 * a + 0] * rx + out[3 * a + 1] * ry + out[3 * a + 2] * rz + gc[a]);
    }
  }
}

__global__ void scatter_fc_active_forces_kernel(
    const int* __restrict__ fc_active_count,
    const int* __restrict__ fc_active_atoms,
    const double* __restrict__ fc_active_forces,
    const double* __restrict__ dEdcv,
    int fc_idx, int cv_idx, int partner_start, int natoms,
    float* __restrict__ force_ext) {
  const double g = dEdcv[cv_idx];
  if (g == 0.0) return;
  const int count = fc_active_count[fc_idx];
  const double coeff = g * kForceKjNmToKcalA;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
    const int slot = partner_start + i;
    const int atom = fc_active_atoms[slot];
    const float fx = (float)(coeff * fc_active_forces[3 * slot + 0]);
    const float fy = (float)(coeff * fc_active_forces[3 * slot + 1]);
    const float fz = (float)(coeff * fc_active_forces[3 * slot + 2]);
    if (fx != 0.0f) atomicAdd(force_ext + atom, fx);
    if (fy != 0.0f) atomicAdd(force_ext + natoms + atom, fy);
    if (fz != 0.0f) atomicAdd(force_ext + 2 * natoms + atom, fz);
  }
}

/* -------------------------------------------------------------------------
 * Kernel 5: Scatter dE/d(cv) * unit_forces into ACEMD's planar force_ext
 * ------------------------------------------------------------------------- */
__global__ void scatter_simple_forces_kernel(
    const int* __restrict__ simple_info,
    const int* __restrict__ simple_atoms,
    const double* __restrict__ simple_unit_forces,
    const double* __restrict__ dEdcv,
    int num_simple, int natoms,
    float* __restrict__ force_ext) {
  const int s = threadIdx.x;
  if (s >= num_simple) return;
  const int cv = simple_info[3 * s + 0];
  const double g = dEdcv[cv];
  if (g == 0.0) return;
  const int type = simple_info[3 * s + 1];
  const int num_atoms = (type == PLUMM_ACEMD_CV_DISTANCE ? 2 : (type == PLUMM_ACEMD_CV_ANGLE ? 3 : 4));
  const double coeff = g * kForceKjNmToKcalA;
  for (int a = 0; a < num_atoms; ++a) {
    const int atom = simple_atoms[4 * s + a];
    const float fx = (float)(coeff * simple_unit_forces[12 * s + 3 * a + 0]);
    const float fy = (float)(coeff * simple_unit_forces[12 * s + 3 * a + 1]);
    const float fz = (float)(coeff * simple_unit_forces[12 * s + 3 * a + 2]);
    if (fx != 0.0f) atomicAdd(force_ext + atom, fx);
    if (fy != 0.0f) atomicAdd(force_ext + natoms + atom, fy);
    if (fz != 0.0f) atomicAdd(force_ext + 2 * natoms + atom, fz);
  }
}

__global__ void scatter_atom_list_forces_kernel(
    const int* __restrict__ particles,
    const int* __restrict__ entry_cv,
    const double* __restrict__ unit_forces,
    const double* __restrict__ dEdcv,
    int num_entries, int natoms,
    float* __restrict__ force_ext) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_entries) return;
  const double g = dEdcv[entry_cv[i]];
  if (g == 0.0) return;
  const int atom = particles[i];
  const double coeff = g * kForceKjNmToKcalA;
  const float fx = (float)(coeff * unit_forces[3 * i + 0]);
  const float fy = (float)(coeff * unit_forces[3 * i + 1]);
  const float fz = (float)(coeff * unit_forces[3 * i + 2]);
  if (fx != 0.0f) atomicAdd(force_ext + atom, fx);
  if (fy != 0.0f) atomicAdd(force_ext + natoms + atom, fy);
  if (fz != 0.0f) atomicAdd(force_ext + 2 * natoms + atom, fz);
}

/* Host-side specification of a CVSet, cloned into a GPU-resident CVSetRuntime. */
struct SwitchingCVSpec {
  int cv_idx = 0;
  int particle_start = 0, num_particles = 0;
  int pair_start = 0, num_pairs = 0;
  int flags = 0;
};

struct CVSetSpec {
  int num_cvs = 0;

  /* Simple CVs (Distance, Angle, Torsion) */
  std::vector<int> simple_info;   /* 3 * num_simple: [cv, type, pbc] */
  std::vector<int> simple_atoms;  /* 4 * num_simple */

  /* cvpack.RMSD */
  std::vector<int> rmsd_particles;
  std::vector<int> rmsd_entry_cv;
  std::vector<int> rmsd_starts{0};
  std::vector<int> rmsd_cv;
  std::vector<double> rmsd_ref;
  std::vector<double> rmsd_ref_sum;

  /* Group CVs (RG, CentroidDistance, PlumedRMSD) */
  std::vector<int> group_particles;
  std::vector<int> group_entry_cv;
  std::vector<double> group_weights;
  std::vector<double> group_extra;   /* 4 doubles per entry */
  std::vector<int> group_info;       /* 6 * num_groups */

  /* Switching CVs (Coordination, ContactMap) */
  std::vector<SwitchingCVSpec> sw_cvs;
  std::vector<int> sw_particles;
  std::vector<int> sw_entry_cv;
  std::vector<int> sw_center_info;     /* 3 * num_centers: [begin, end, pbc] */
  std::vector<int> sw_center_members;  /* global slot into sw_particles */
  std::vector<double> sw_center_weights;
  std::vector<int> sw_member_center;
  std::vector<double> sw_switches;     /* 16 * num_switches */
  std::vector<int> sw_pairs;           /* 2 * num_pairs (global slot or -global_center-1) */
  std::vector<int> sw_pair_switch;
  std::vector<double> sw_pair_terms;   /* 2 * num_pairs: [weight, reference] */

  /* FittedFrame templates (deduplicated within CVSet) */
  struct FrameTemplateMeta {
    int start = 0, n = 0, pbc = 0;
    double ref_center[3] = {0.0, 0.0, 0.0};
  };
  std::vector<FrameTemplateMeta> ft_meta;
  std::vector<int> ft_info;            /* 3 * num_templates: [start, n, pbc] */
  std::vector<int> ft_atoms;
  std::vector<double> ft_ref_w;        /* 4 * total_tmpl_atoms: [rx, ry, rz, w] */

  /* FrameDistance CVs (mode 0) */
  std::vector<int> fd_info;            /* 9 * num_fd */
  std::vector<double> fd_u;            /* 3 * num_fd */
  std::vector<int> fd_point_atoms;
  std::vector<int> fd_point_entry_cv;
  std::vector<double> fd_point_weights;
  std::vector<int> fd_tmpl_particles;
  std::vector<int> fd_tmpl_entry_cv;
  std::vector<int> fd_expr_ops;
  std::vector<int> fd_expr_args;
  std::vector<double> fd_expr_consts;

  /* FrameCoordination CVs (mode 1) */
  struct FrameCoordMeta {
    int cv_idx = 0, tmpl_idx = 0, partner_start = 0, num_partners = 0, pbc = 0, tf_start = 0;
  };
  std::vector<FrameCoordMeta> fc_meta;
  std::vector<int> fc_info;            /* 6 * num_fc */
  std::vector<double> fc_u;            /* 3 * num_fc */
  std::vector<double> fc_switches;     /* 16 * num_fc */
  std::vector<int> fc_partners;
  std::vector<int> fc_tmpl_particles;
  std::vector<int> fc_tmpl_entry_cv;
};

/* GPU-resident CVSet evaluator owned by an OPES or Restraint object. */
struct CVSetRuntime {
  int num_cvs = 0;
  int num_simple = 0;
  int num_rmsd = 0, num_rmsd_entries = 0;
  int num_groups = 0, num_group_entries = 0;
  std::vector<SwitchingCVSpec> sw_cvs;
  int num_sw_particles = 0, num_sw_centers = 0, num_sw_center_members = 0;

  int num_ft = 0, num_ft_atoms = 0;
  int num_fd = 0, num_fd_point_entries = 0, num_fd_tmpl_entries = 0;
  std::vector<CVSetSpec::FrameCoordMeta> fc_meta;
  int num_fc = 0, num_fc_partners = 0, num_fc_tmpl_entries = 0;

  double* d_raw_values = nullptr;
  double* d_derivs = nullptr;  /* dE/d(cv) in kJ/mol/(CV unit) */

  int* d_simple_info = nullptr;
  int* d_simple_atoms = nullptr;
  double* d_simple_forces = nullptr;

  int* d_rmsd_particles = nullptr;
  int* d_rmsd_entry_cv = nullptr;
  int* d_rmsd_starts = nullptr;
  int* d_rmsd_cv = nullptr;
  double* d_rmsd_ref = nullptr;
  double* d_rmsd_ref_sum = nullptr;
  double* d_rmsd_forces = nullptr;

  int* d_group_particles = nullptr;
  int* d_group_entry_cv = nullptr;
  double* d_group_weights = nullptr;
  double* d_group_extra = nullptr;
  int* d_group_info = nullptr;
  double* d_group_scratch = nullptr;
  double* d_group_forces = nullptr;

  int* d_sw_particles = nullptr;
  int* d_sw_entry_cv = nullptr;
  int* d_sw_center_info = nullptr;
  int* d_sw_center_members = nullptr;
  double* d_sw_center_weights = nullptr;
  int* d_sw_member_center = nullptr;
  double* d_sw_switches = nullptr;
  int* d_sw_pairs = nullptr;
  int* d_sw_pair_switch = nullptr;
  double* d_sw_pair_terms = nullptr;
  double* d_sw_centers = nullptr;
  double* d_sw_center_forces = nullptr;
  double* d_sw_forces = nullptr;

  int* d_ft_info = nullptr;
  int* d_ft_atoms = nullptr;
  double* d_ft_ref_w = nullptr;
  double* d_ft_scratch = nullptr;
  double* d_ft_state = nullptr;

  int* d_fd_info = nullptr;
  double* d_fd_u = nullptr;
  int* d_fd_point_atoms = nullptr;
  int* d_fd_point_entry_cv = nullptr;
  double* d_fd_point_weights = nullptr;
  double* d_fd_point_forces = nullptr;
  int* d_fd_tmpl_particles = nullptr;
  int* d_fd_tmpl_entry_cv = nullptr;
  double* d_fd_tmpl_forces = nullptr;
  int* d_fd_expr_ops = nullptr;
  int* d_fd_expr_args = nullptr;
  double* d_fd_expr_consts = nullptr;

  int* d_fc_info = nullptr;
  double* d_fc_u = nullptr;
  double* d_fc_switches = nullptr;
  int* d_fc_partners = nullptr;
  double* d_fc_origin_h = nullptr;
  int* d_fc_active_count = nullptr;
  int* d_fc_active_atoms = nullptr;
  double* d_fc_active_forces = nullptr;
  int* d_fc_tmpl_particles = nullptr;
  int* d_fc_tmpl_entry_cv = nullptr;
  double* d_fc_tmpl_forces = nullptr;

  template <typename T>
  static bool upload_vec(const std::vector<T>& v, T*& dst) {
    if (v.empty()) { dst = nullptr; return true; }
    if (cudaMalloc(&dst, v.size() * sizeof(T)) != cudaSuccess) return false;
    if (cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return true;
  }

  template <typename T>
  static bool alloc_buf(size_t n, T*& dst) {
    if (n == 0) { dst = nullptr; return true; }
    if (cudaMalloc(&dst, n * sizeof(T)) != cudaSuccess) return false;
    if (cudaMemset(dst, 0, n * sizeof(T)) != cudaSuccess) return false;
    return true;
  }

  bool init(const CVSetSpec& s, std::string& err) {
    num_cvs = s.num_cvs;
    num_simple = (int)(s.simple_info.size() / 3);
    num_rmsd = (int)s.rmsd_cv.size();
    num_rmsd_entries = (int)s.rmsd_particles.size();
    num_groups = (int)(s.group_info.size() / 6);
    num_group_entries = (int)s.group_particles.size();
    sw_cvs = s.sw_cvs;
    num_sw_particles = (int)s.sw_particles.size();
    num_sw_centers = (int)(s.sw_center_info.size() / 3);
    num_sw_center_members = (int)s.sw_center_members.size();

    num_ft = (int)s.ft_meta.size();
    num_ft_atoms = (int)s.ft_atoms.size();
    num_fd = (int)(s.fd_info.size() / 9);
    num_fd_point_entries = (int)s.fd_point_atoms.size();
    num_fd_tmpl_entries = (int)s.fd_tmpl_particles.size();
    fc_meta = s.fc_meta;
    num_fc = (int)s.fc_meta.size();
    num_fc_partners = (int)s.fc_partners.size();
    num_fc_tmpl_entries = (int)s.fc_tmpl_particles.size();

    bool ok = true;
    ok = ok && alloc_buf((size_t)num_cvs, d_raw_values);
    ok = ok && alloc_buf((size_t)num_cvs, d_derivs);

    ok = ok && upload_vec(s.simple_info, d_simple_info);
    ok = ok && upload_vec(s.simple_atoms, d_simple_atoms);
    ok = ok && alloc_buf((size_t)(12 * num_simple), d_simple_forces);

    ok = ok && upload_vec(s.rmsd_particles, d_rmsd_particles);
    ok = ok && upload_vec(s.rmsd_entry_cv, d_rmsd_entry_cv);
    if (num_rmsd > 0) ok = ok && upload_vec(s.rmsd_starts, d_rmsd_starts);
    ok = ok && upload_vec(s.rmsd_cv, d_rmsd_cv);
    ok = ok && upload_vec(s.rmsd_ref, d_rmsd_ref);
    ok = ok && upload_vec(s.rmsd_ref_sum, d_rmsd_ref_sum);
    ok = ok && alloc_buf((size_t)(3 * num_rmsd_entries), d_rmsd_forces);

    ok = ok && upload_vec(s.group_particles, d_group_particles);
    ok = ok && upload_vec(s.group_entry_cv, d_group_entry_cv);
    ok = ok && upload_vec(s.group_weights, d_group_weights);
    ok = ok && upload_vec(s.group_extra, d_group_extra);
    ok = ok && upload_vec(s.group_info, d_group_info);
    ok = ok && alloc_buf((size_t)(3 * num_group_entries), d_group_scratch);
    ok = ok && alloc_buf((size_t)(3 * num_group_entries), d_group_forces);

    ok = ok && upload_vec(s.sw_particles, d_sw_particles);
    ok = ok && upload_vec(s.sw_entry_cv, d_sw_entry_cv);
    ok = ok && upload_vec(s.sw_center_info, d_sw_center_info);
    ok = ok && upload_vec(s.sw_center_members, d_sw_center_members);
    ok = ok && upload_vec(s.sw_center_weights, d_sw_center_weights);
    ok = ok && upload_vec(s.sw_member_center, d_sw_member_center);
    ok = ok && upload_vec(s.sw_switches, d_sw_switches);
    ok = ok && upload_vec(s.sw_pairs, d_sw_pairs);
    ok = ok && upload_vec(s.sw_pair_switch, d_sw_pair_switch);
    ok = ok && upload_vec(s.sw_pair_terms, d_sw_pair_terms);
    ok = ok && alloc_buf((size_t)(3 * num_sw_centers), d_sw_centers);
    ok = ok && alloc_buf((size_t)(3 * num_sw_centers), d_sw_center_forces);
    ok = ok && alloc_buf((size_t)(3 * num_sw_particles), d_sw_forces);

    ok = ok && upload_vec(s.ft_info, d_ft_info);
    ok = ok && upload_vec(s.ft_atoms, d_ft_atoms);
    ok = ok && upload_vec(s.ft_ref_w, d_ft_ref_w);
    ok = ok && alloc_buf((size_t)(3 * num_ft_atoms), d_ft_scratch);
    ok = ok && alloc_buf((size_t)(kFrameStateSize * num_ft), d_ft_state);

    ok = ok && upload_vec(s.fd_info, d_fd_info);
    ok = ok && upload_vec(s.fd_u, d_fd_u);
    ok = ok && upload_vec(s.fd_point_atoms, d_fd_point_atoms);
    ok = ok && upload_vec(s.fd_point_entry_cv, d_fd_point_entry_cv);
    ok = ok && upload_vec(s.fd_point_weights, d_fd_point_weights);
    ok = ok && alloc_buf((size_t)(3 * num_fd_point_entries), d_fd_point_forces);
    ok = ok && upload_vec(s.fd_tmpl_particles, d_fd_tmpl_particles);
    ok = ok && upload_vec(s.fd_tmpl_entry_cv, d_fd_tmpl_entry_cv);
    ok = ok && alloc_buf((size_t)(3 * num_fd_tmpl_entries), d_fd_tmpl_forces);
    ok = ok && upload_vec(s.fd_expr_ops, d_fd_expr_ops);
    ok = ok && upload_vec(s.fd_expr_args, d_fd_expr_args);
    ok = ok && upload_vec(s.fd_expr_consts, d_fd_expr_consts);

    ok = ok && upload_vec(s.fc_info, d_fc_info);
    ok = ok && upload_vec(s.fc_u, d_fc_u);
    ok = ok && upload_vec(s.fc_switches, d_fc_switches);
    ok = ok && upload_vec(s.fc_partners, d_fc_partners);
    ok = ok && alloc_buf((size_t)(3 * num_fc), d_fc_origin_h);
    ok = ok && alloc_buf((size_t)num_fc, d_fc_active_count);
    ok = ok && alloc_buf((size_t)num_fc_partners, d_fc_active_atoms);
    ok = ok && alloc_buf((size_t)(3 * num_fc_partners), d_fc_active_forces);
    ok = ok && upload_vec(s.fc_tmpl_particles, d_fc_tmpl_particles);
    ok = ok && upload_vec(s.fc_tmpl_entry_cv, d_fc_tmpl_entry_cv);
    ok = ok && alloc_buf((size_t)(3 * num_fc_tmpl_entries), d_fc_tmpl_forces);
    if (!ok) err = "CUDA allocation failed in CVSetRuntime::init";
    return ok;
  }

  void evaluate(const acemd5_bias_context* ctx, cudaStream_t stream) const {
    const auto* pos = static_cast<const float4*>(ctx->pos);
    const auto* pos_lo = static_cast<const float4*>(ctx->pos_lo);
    const auto* images = static_cast<const int4*>(ctx->images);

    if (num_simple > 0) {
      eval_simple_cvs_kernel<<<1, num_simple, 0, stream>>>(
          pos, pos_lo, images, ctx->nonperiodic,
          ctx->box[0], ctx->box[1], ctx->box[2],
          ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
          d_simple_info, d_simple_atoms, num_simple, d_raw_values, d_simple_forces);
    }
    if (num_rmsd > 0) {
      eval_rmsd_cvs_kernel<<<num_rmsd, kBlockSize, 0, stream>>>(
          pos, pos_lo, images, ctx->nonperiodic,
          ctx->box[0], ctx->box[1], ctx->box[2],
          ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
          d_rmsd_particles, d_rmsd_starts, d_rmsd_cv, d_rmsd_ref, d_rmsd_ref_sum,
          d_raw_values, d_rmsd_forces);
    }
    if (num_groups > 0) {
      eval_group_cvs_kernel<<<num_groups, kBlockSize, 0, stream>>>(
          pos, pos_lo, images, ctx->nonperiodic,
          ctx->box[0], ctx->box[1], ctx->box[2],
          ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
          d_group_particles, d_group_weights, d_group_info, d_group_extra, d_group_scratch,
          d_raw_values, d_group_forces);
    }
    if (!sw_cvs.empty()) {
      if (sw_cvs.size() == 1 && num_sw_particles <= kFusedSwMaxParticles && num_sw_centers <= kFusedSwMaxCenters) {
        const auto& sw = sw_cvs[0];
        eval_switching_fused_kernel<<<1, kBlockSize, 0, stream>>>(
            pos, pos_lo, images, ctx->nonperiodic,
            ctx->box[0], ctx->box[1], ctx->box[2],
            ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
            d_sw_particles, num_sw_particles,
            d_sw_center_info, num_sw_centers,
            d_sw_center_members, d_sw_center_weights, d_sw_member_center, num_sw_center_members,
            d_sw_pairs, d_sw_pair_switch, d_sw_pair_terms, d_sw_switches,
            sw.pair_start, sw.num_pairs, sw.cv_idx, sw.flags,
            d_raw_values, d_sw_forces);
      } else {
        cudaMemsetAsync(d_sw_forces, 0, (size_t)(3 * num_sw_particles) * sizeof(double), stream);
        if (num_sw_centers > 0) {
          cudaMemsetAsync(d_sw_center_forces, 0, (size_t)(3 * num_sw_centers) * sizeof(double), stream);
          eval_switching_centers_kernel<<<num_sw_centers, kBlockSize, 0, stream>>>(
              pos, pos_lo, images, ctx->nonperiodic,
              ctx->box[0], ctx->box[1], ctx->box[2],
              ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
              d_sw_particles, d_sw_center_info, d_sw_center_members, d_sw_center_weights,
              d_sw_centers, num_sw_centers);
        }
        for (const auto& sw : sw_cvs) {
          cudaMemsetAsync(d_raw_values + sw.cv_idx, 0, sizeof(double), stream);
          if (sw.num_pairs > 0) {
            const int blocks = std::min(64, (sw.num_pairs + kBlockSize - 1) / kBlockSize);
            eval_switching_pairs_kernel<<<blocks, kBlockSize, 0, stream>>>(
                pos, pos_lo, images, ctx->nonperiodic,
                ctx->box[0], ctx->box[1], ctx->box[2],
                ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
                d_sw_particles, d_sw_pairs, d_sw_pair_switch, d_sw_pair_terms, d_sw_switches,
                d_sw_centers, sw.pair_start, sw.num_pairs, sw.cv_idx, sw.flags,
                d_raw_values, d_sw_forces, d_sw_center_forces);
          }
        }
        if (num_sw_center_members > 0) {
          const int blocks = (num_sw_center_members + kBlockSize - 1) / kBlockSize;
          distribute_switching_centers_kernel<<<blocks, kBlockSize, 0, stream>>>(
              d_sw_center_members, d_sw_center_weights, d_sw_member_center,
              d_sw_center_forces, d_sw_forces, num_sw_center_members);
        }
      }
    }
    if (num_ft > 0) {
      eval_frame_templates_kernel<<<num_ft, kBlockSize, 0, stream>>>(
          pos, pos_lo, images, ctx->nonperiodic,
          ctx->box[0], ctx->box[1], ctx->box[2],
          ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
          d_ft_info, d_ft_atoms, d_ft_ref_w, d_ft_scratch, d_ft_state);
      if (num_fd > 0) {
        eval_frame_dist_kernel<<<num_fd, kBlockSize, 0, stream>>>(
            pos, pos_lo, images, ctx->nonperiodic,
            ctx->box[0], ctx->box[1], ctx->box[2],
            ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
            d_ft_info, d_ft_ref_w, d_ft_state,
            d_fd_info, d_fd_u, d_fd_point_atoms, d_fd_point_weights,
            d_fd_expr_ops, d_fd_expr_args, d_fd_expr_consts,
            d_raw_values, d_fd_point_forces, d_fd_tmpl_forces);
      }
      if (num_fc > 0) {
        zero_frame_coord_kernel<<<1, num_fc, 0, stream>>>(
            d_fc_info, num_fc, d_raw_values, d_fc_origin_h, d_fc_active_count);
        for (int fc_idx = 0; fc_idx < num_fc; ++fc_idx) {
          const auto& fc = fc_meta[fc_idx];
          if (fc.num_partners > 0) {
            const int blocks = std::min(64, (fc.num_partners + kFcBlockSize - 1) / kFcBlockSize);
            eval_frame_coord_pairs_kernel<<<blocks, kFcBlockSize, 0, stream>>>(
                pos, pos_lo, images, ctx->nonperiodic,
                ctx->box[0], ctx->box[1], ctx->box[2],
                ctx->box_tilt[0], ctx->box_tilt[1], ctx->box_tilt[2],
                d_ft_state, d_fc_u, d_fc_switches, d_fc_partners,
                fc_idx, fc.cv_idx, fc.tmpl_idx, fc.partner_start, fc.num_partners, fc.pbc,
                d_raw_values, d_fc_origin_h, d_fc_active_count, d_fc_active_atoms, d_fc_active_forces);
          }
        }
        eval_frame_coord_back_kernel<<<num_fc, kBlockSize, 0, stream>>>(
            d_ft_info, d_ft_ref_w, d_ft_state, d_fc_info, d_fc_u, d_fc_origin_h, d_fc_tmpl_forces);
      }
    }
  }

  void scatter_forces(const acemd5_bias_context* ctx, cudaStream_t stream) const {
    if (num_simple > 0) {
      scatter_simple_forces_kernel<<<1, num_simple, 0, stream>>>(
          d_simple_info, d_simple_atoms, d_simple_forces, d_derivs, num_simple, ctx->natoms, ctx->force_ext);
    }
    if (num_rmsd_entries > 0) {
      const int blocks = (num_rmsd_entries + kBlockSize - 1) / kBlockSize;
      scatter_atom_list_forces_kernel<<<blocks, kBlockSize, 0, stream>>>(
          d_rmsd_particles, d_rmsd_entry_cv, d_rmsd_forces, d_derivs, num_rmsd_entries, ctx->natoms, ctx->force_ext);
    }
    if (num_group_entries > 0) {
      const int blocks = (num_group_entries + kBlockSize - 1) / kBlockSize;
      scatter_atom_list_forces_kernel<<<blocks, kBlockSize, 0, stream>>>(
          d_group_particles, d_group_entry_cv, d_group_forces, d_derivs, num_group_entries, ctx->natoms, ctx->force_ext);
    }
    if (num_sw_particles > 0) {
      const int blocks = (num_sw_particles + kBlockSize - 1) / kBlockSize;
      scatter_atom_list_forces_kernel<<<blocks, kBlockSize, 0, stream>>>(
          d_sw_particles, d_sw_entry_cv, d_sw_forces, d_derivs, num_sw_particles, ctx->natoms, ctx->force_ext);
    }
    if (num_fd_point_entries > 0) {
      const int blocks = (num_fd_point_entries + kBlockSize - 1) / kBlockSize;
      scatter_atom_list_forces_kernel<<<blocks, kBlockSize, 0, stream>>>(
          d_fd_point_atoms, d_fd_point_entry_cv, d_fd_point_forces, d_derivs, num_fd_point_entries, ctx->natoms, ctx->force_ext);
    }
    if (num_fd_tmpl_entries > 0) {
      const int blocks = (num_fd_tmpl_entries + kBlockSize - 1) / kBlockSize;
      scatter_atom_list_forces_kernel<<<blocks, kBlockSize, 0, stream>>>(
          d_fd_tmpl_particles, d_fd_tmpl_entry_cv, d_fd_tmpl_forces, d_derivs, num_fd_tmpl_entries, ctx->natoms, ctx->force_ext);
    }
    if (num_fc_tmpl_entries > 0) {
      const int blocks = (num_fc_tmpl_entries + kBlockSize - 1) / kBlockSize;
      scatter_atom_list_forces_kernel<<<blocks, kBlockSize, 0, stream>>>(
          d_fc_tmpl_particles, d_fc_tmpl_entry_cv, d_fc_tmpl_forces, d_derivs, num_fc_tmpl_entries, ctx->natoms, ctx->force_ext);
    }
    for (int fc_idx = 0; fc_idx < num_fc; ++fc_idx) {
      const auto& fc = fc_meta[fc_idx];
      if (fc.num_partners > 0) {
        const int blocks = std::min(16, (fc.num_partners + kBlockSize - 1) / kBlockSize);
        scatter_fc_active_forces_kernel<<<blocks, kBlockSize, 0, stream>>>(
            d_fc_active_count, d_fc_active_atoms, d_fc_active_forces, d_derivs,
            fc_idx, fc.cv_idx, fc.partner_start, ctx->natoms, ctx->force_ext);
      }
    }
  }

  ~CVSetRuntime() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_raw_values); freep(d_derivs);
    freep(d_simple_info); freep(d_simple_atoms); freep(d_simple_forces);
    freep(d_rmsd_particles); freep(d_rmsd_entry_cv); freep(d_rmsd_starts);
    freep(d_rmsd_cv); freep(d_rmsd_ref); freep(d_rmsd_ref_sum); freep(d_rmsd_forces);
    freep(d_group_particles); freep(d_group_entry_cv); freep(d_group_weights);
    freep(d_group_extra); freep(d_group_info); freep(d_group_scratch); freep(d_group_forces);
    freep(d_sw_particles); freep(d_sw_entry_cv); freep(d_sw_center_info);
    freep(d_sw_center_members); freep(d_sw_center_weights); freep(d_sw_member_center);
    freep(d_sw_switches); freep(d_sw_pairs); freep(d_sw_pair_switch); freep(d_sw_pair_terms);
    freep(d_sw_centers); freep(d_sw_center_forces); freep(d_sw_forces);
    freep(d_ft_info); freep(d_ft_atoms); freep(d_ft_ref_w); freep(d_ft_scratch); freep(d_ft_state);
    freep(d_fd_info); freep(d_fd_u); freep(d_fd_point_atoms); freep(d_fd_point_entry_cv);
    freep(d_fd_point_weights); freep(d_fd_point_forces); freep(d_fd_tmpl_particles);
    freep(d_fd_tmpl_entry_cv); freep(d_fd_tmpl_forces); freep(d_fd_expr_ops);
    freep(d_fd_expr_args); freep(d_fd_expr_consts);
    freep(d_fc_info); freep(d_fc_u); freep(d_fc_switches); freep(d_fc_partners);
    freep(d_fc_origin_h); freep(d_fc_active_count); freep(d_fc_active_atoms);
    freep(d_fc_active_forces); freep(d_fc_tmpl_particles); freep(d_fc_tmpl_entry_cv);
    freep(d_fc_tmpl_forces);
  }
};

}  // namespace plumm_acemd

#endif  /* PLUMM_ACEMD_INTERNAL_CUH_ */
