#ifndef PLUMM_ACEMD_H_
#define PLUMM_ACEMD_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CV types (matching plumm.native enum values). */
#define PLUMM_ACEMD_CV_DISTANCE           0
#define PLUMM_ACEMD_CV_TORSION            1
#define PLUMM_ACEMD_CV_RMSD               2
#define PLUMM_ACEMD_CV_ANGLE              3
#define PLUMM_ACEMD_CV_RADIUS_OF_GYRATION 4
#define PLUMM_ACEMD_CV_CENTROID_DISTANCE  5
#define PLUMM_ACEMD_CV_PLUMED_RMSD        7
#define PLUMM_ACEMD_CV_SWITCHING_SUM      8
#define PLUMM_ACEMD_CV_FRAME_DISTANCE     9
#define PLUMM_ACEMD_CV_FRAME_COORDINATION 10

/* Bytecode opcodes for FrameDistance expressions in (x, y, z). */
#define PLUMM_ACEMD_EXPR_PUSH_X      0
#define PLUMM_ACEMD_EXPR_PUSH_Y      1
#define PLUMM_ACEMD_EXPR_PUSH_Z      2
#define PLUMM_ACEMD_EXPR_PUSH_CONST  3
#define PLUMM_ACEMD_EXPR_ADD         4
#define PLUMM_ACEMD_EXPR_SUB         5
#define PLUMM_ACEMD_EXPR_MUL         6
#define PLUMM_ACEMD_EXPR_DIV         7
#define PLUMM_ACEMD_EXPR_POW         8
#define PLUMM_ACEMD_EXPR_NEG         9
#define PLUMM_ACEMD_EXPR_SQRT       10
#define PLUMM_ACEMD_EXPR_EXP        11
#define PLUMM_ACEMD_EXPR_LOG        12
#define PLUMM_ACEMD_EXPR_SIN        13
#define PLUMM_ACEMD_EXPR_COS        14
#define PLUMM_ACEMD_EXPR_TAN        15
#define PLUMM_ACEMD_EXPR_ASIN       16
#define PLUMM_ACEMD_EXPR_ACOS       17
#define PLUMM_ACEMD_EXPR_ATAN       18
#define PLUMM_ACEMD_EXPR_SINH       19
#define PLUMM_ACEMD_EXPR_COSH       20
#define PLUMM_ACEMD_EXPR_TANH       21
#define PLUMM_ACEMD_EXPR_ABS        22
#define PLUMM_ACEMD_EXPR_STEP       23
#define PLUMM_ACEMD_EXPR_DELTA      24
#define PLUMM_ACEMD_EXPR_MIN        25
#define PLUMM_ACEMD_EXPR_MAX        26
#define PLUMM_ACEMD_EXPR_ATAN2      27
#define PLUMM_ACEMD_EXPR_SELECT     28
#define PLUMM_ACEMD_EXPR_ERF        29
#define PLUMM_ACEMD_EXPR_ERFC       30
#define PLUMM_ACEMD_EXPR_SQUARE     31
#define PLUMM_ACEMD_EXPR_CUBE       32

/* MovingRestraint verse codes. */
#define PLUMM_ACEMD_VERSE_BOTH  0
#define PLUMM_ACEMD_VERSE_UPPER 1
#define PLUMM_ACEMD_VERSE_LOWER 2

typedef struct plumm_acemd_cvset plumm_acemd_cvset_t;
typedef struct plumm_acemd_opes plumm_acemd_opes_t;
typedef struct plumm_acemd_metad plumm_acemd_metad_t;
typedef struct plumm_acemd_restraint plumm_acemd_restraint_t;
typedef struct plumm_acemd_eabf plumm_acemd_eabf_t;
typedef struct plumm_acemd_expanded plumm_acemd_expanded_t;

const char* plumm_acemd_last_error(void);

/* -------------------------------------------------------------------------
 * CVSet builder: shared GPU CV evaluator used by OPES and Restraints/Walls.
 * All CV coordinates/parameters are in OpenMM/PLUMED units (nm, radians).
 * ------------------------------------------------------------------------- */
plumm_acemd_cvset_t* plumm_acemd_cvset_create(void);
void plumm_acemd_cvset_destroy(plumm_acemd_cvset_t* cvset);

int plumm_acemd_cvset_add_distance(plumm_acemd_cvset_t* cvset, int a, int b, int pbc);
int plumm_acemd_cvset_add_angle(plumm_acemd_cvset_t* cvset, int a, int b, int c, int pbc);
int plumm_acemd_cvset_add_torsion(plumm_acemd_cvset_t* cvset, int a, int b, int c, int d, int pbc);

int plumm_acemd_cvset_add_rg(plumm_acemd_cvset_t* cvset, const int* atoms, int n, int squared);

int plumm_acemd_cvset_add_centroid_distance(
    plumm_acemd_cvset_t* cvset,
    const int* g1_atoms, const double* g1_weights, int n1,
    const int* g2_atoms, const double* g2_weights, int n2,
    int pbc);

int plumm_acemd_cvset_add_rmsd(
    plumm_acemd_cvset_t* cvset,
    const int* atoms, const double* ref_xyz_nm, int n);

int plumm_acemd_cvset_add_plumed_rmsd(
    plumm_acemd_cvset_t* cvset,
    const int* atoms, const double* ref_xyz_nm,
    const double* align_weights, const double* displace_weights, int n,
    int optimal, int squared, int pbc);

/* switches_raw: n_switches * 5 doubles: [r0, d0, nn, mm, dmax] per switch.
 * pairs: n_pairs * 2 ints; code >= 0 indexes particles[], code < 0 indexes center (-code - 1).
 * center_members: indexes into particles[] (same convention as plumm.switching._native_spec).
 */
int plumm_acemd_cvset_add_switching_sum(
    plumm_acemd_cvset_t* cvset,
    const int* particles, int n_particles,
    const int* center_starts, int n_centers,
    const int* center_members, const double* center_weights, int n_center_members,
    const double* switches_raw, int n_switches,
    const int* pairs, const int* pair_switches,
    const double* pair_weights, const double* pair_references, int n_pairs,
    int pbc, int squared_distance, int cmdist);

/* FrameDistance: expression of (x, y, z) = M^T * (point - origin_lab) in a FittedFrame.
 * origin_nm: length 3 (nm in fitted frame).
 * expr_ops, expr_args: length n_ops; expr_consts: length n_consts.
 */
int plumm_acemd_cvset_add_frame_distance(
    plumm_acemd_cvset_t* cvset,
    const int* tmpl_atoms, const double* tmpl_ref_nm, const double* tmpl_weights, int n_tmpl, int tmpl_pbc,
    const double* origin_nm,
    const int* point_atoms, const double* point_weights, int n_point, int point_pbc, int pbc,
    const int* expr_ops, const int* expr_args, int n_ops,
    const double* expr_consts, int n_consts);

/* FrameCoordination: sum_j s(|x_j - origin_lab|) in a FittedFrame with a RationalSwitch.
 * switch_raw: 5 doubles [r0, d0, nn, mm, dmax].
 */
int plumm_acemd_cvset_add_frame_coordination(
    plumm_acemd_cvset_t* cvset,
    const int* tmpl_atoms, const double* tmpl_ref_nm, const double* tmpl_weights, int n_tmpl, int tmpl_pbc,
    const double* origin_nm,
    const int* partner_atoms, int n_partners,
    const double* switch_raw, int pbc);

/* -------------------------------------------------------------------------
 * OPES (OPES_METAD and OPES_METAD_EXPLORE), with optional GPU adaptive-sigma
 * fluctuation tracking, update windows, excluded regions, and extra_biases.
 * ------------------------------------------------------------------------- */
plumm_acemd_opes_t* plumm_acemd_opes_create_from_cvset(
    const plumm_acemd_cvset_t* cvset,
    const double* minima,         /* length dim */
    const double* maxima,         /* length dim */
    int periodic,
    int explore,
    double kT,
    double bias_factor,
    double prefactor,
    double epsilon,
    double cutoff2,
    double val_at_cutoff,
    double threshold2,
    int adaptive_sigma,           /* Silverman shrinking (PLUMED inverse of FIXED_SIGMA) */
    int sigma_mode,               /* 0 = specified, 1 = adaptive fluctuation tracker */
    int64_t adaptive_sigma_stride,
    const double* sigma0,         /* length dim (already scaled by sqrt(bias_factor) if explore) */
    const double* sigma_min,      /* length dim */
    double initial_weight,
    int64_t pace,
    int64_t report_interval,
    double update_from_ps,
    int has_update_until,
    double update_until_ps,
    const double* excluded_boxes, /* num_excluded * 2 * dim: [lo0, hi0, lo1, hi1, ...] */
    int num_excluded);

/* Backward-compatible convenience constructor for simple CVs. */
plumm_acemd_opes_t* plumm_acemd_opes_create(
    int dim,
    const int* cv_types,
    const int* cv_pbc,
    const int* cv_atoms,
    const double* minima,
    const double* maxima,
    int periodic,
    int explore,
    double kT,
    double bias_factor,
    double prefactor,
    double epsilon,
    double cutoff2,
    double val_at_cutoff,
    double threshold2,
    int adaptive_sigma,
    const double* sigma0,
    const double* sigma_min,
    double initial_weight,
    int64_t pace,
    int64_t report_interval);

void plumm_acemd_opes_destroy(plumm_acemd_opes_t* bias);

/* Attach an external device energy scalar (kJ/mol, e.g. from plumm_acemd_restraint_energy_ptr)
 * to be included in OPES_METAD reweighting (EXTRA_BIAS). */
int plumm_acemd_opes_add_extra_bias(plumm_acemd_opes_t* bias, const double* device_energy_kJ_ptr);

void* plumm_acemd_opes_compute_fn(void);
void* plumm_acemd_opes_step_fn(void);
int64_t plumm_acemd_opes_step_period(const plumm_acemd_opes_t* bias);
const double* plumm_acemd_opes_energy_ptr(const plumm_acemd_opes_t* bias);

int plumm_acemd_opes_set_state(
    plumm_acemd_opes_t* bias,
    const double* rows,
    int count,
    double sum_weights,
    double sum_weights_sq,
    double zed,
    int64_t deposition_count,
    int64_t revision);

int plumm_acemd_opes_deposit_host(
    plumm_acemd_opes_t* bias,
    const double* values,
    double energy_kJ,
    double time_ps);

/* Multi-walker batch deposition (PLUMED OPES_METAD WALKERS_MPI semantics).
 * kernels_rows: count * (2*dim + 1) doubles [center0..d-1, sigma0..d-1, amplitude].
 * weights: count positive weights; logweights: count logweights (for KERNELS log).
 * write_log: 1 on walker 0, 0 on other walkers.
 */
int plumm_acemd_opes_deposit_batch(
    plumm_acemd_opes_t* bias,
    int count,
    const double* kernels_rows,
    const double* weights,
    const double* logweights,
    double time_ps,
    int write_log);

/* Control automatic deposition in step callback (used by MultipleWalkers / ReplicaExchange). */
void plumm_acemd_opes_set_auto_deposit(plumm_acemd_opes_t* bias, int enabled);
void plumm_acemd_opes_set_hold(plumm_acemd_opes_t* bias, int hold);
int plumm_acemd_opes_has_held(const plumm_acemd_opes_t* bias);
int plumm_acemd_opes_release_hold(plumm_acemd_opes_t* bias);
void plumm_acemd_opes_record_colvar_now(plumm_acemd_opes_t* bias, double time_ps, double extra_kJ);
int plumm_acemd_opes_prepare_walker_kernel(
    plumm_acemd_opes_t* bias,
    const double* values,
    double weight,
    double logweight,
    double size_for_shrink,
    double* row_out);

int plumm_acemd_opes_get_state(
    const plumm_acemd_opes_t* bias,
    double* cvs_out,
    double* energy_kJ_out,
    double* rct_kJ_out,
    double* zed_out,
    double* neff_out,
    double* sum_weights_out,
    double* sum_weights_sq_out,
    int* nker_out,
    int64_t* deposition_count_out);

int plumm_acemd_opes_get_adaptive_state(
    const plumm_acemd_opes_t* bias,
    int64_t* count_out,
    int* initialized_out,
    double* mean_out,
    double* m2_out,
    double* sigma0_out);

int plumm_acemd_opes_get_kernels(const plumm_acemd_opes_t* bias, double* rows_out, int max_rows);

/* COLVAR row layout:
 * - without extra_biases: dim + 6 doubles: [time, cv..., bias, rct, zed, neff, nker]
 * - with extra_biases:    dim + 9 doubles: [..., extra_bias, total_bias, logweight]
 * KERNELS row layout:     2*dim + 3 doubles: [time, center..., sigma..., height, logweight]
 */
int plumm_acemd_opes_colvar_stride(const plumm_acemd_opes_t* bias);
int plumm_acemd_opes_colvar_count(const plumm_acemd_opes_t* bias);
int plumm_acemd_opes_get_colvar(const plumm_acemd_opes_t* bias, double* out, int max_rows);
int plumm_acemd_opes_kernel_log_count(const plumm_acemd_opes_t* bias);
int plumm_acemd_opes_get_kernel_log(const plumm_acemd_opes_t* bias, double* out, int max_rows);
void plumm_acemd_opes_clear_logs(plumm_acemd_opes_t* bias);

/* -------------------------------------------------------------------------
 * Metadynamics (standard and well-tempered, PLUMED stretched-gaussian hills)
 * Supports O(1) 1D-3D GPU cubic spline grid (grid_points != NULL) or exact
 * direct hill summation (grid_points == NULL).
 * ------------------------------------------------------------------------- */
plumm_acemd_metad_t* plumm_acemd_metad_create(
    const plumm_acemd_cvset_t* cvset,
    const double* minima,         /* length dim */
    const double* maxima,         /* length dim */
    const double* sigmas,         /* length dim */
    const int* grid_points,       /* length dim, or NULL for direct hill summation */
    int periodic,
    double kT,
    double height,                /* initial hill height W0 in kJ/mol */
    double bias_factor,           /* > 1 for well-tempered, <= 0 for standard */
    int64_t pace,
    int64_t report_interval);

void plumm_acemd_metad_destroy(plumm_acemd_metad_t* bias);
void* plumm_acemd_metad_compute_fn(void);
void* plumm_acemd_metad_step_fn(void);
int64_t plumm_acemd_metad_step_period(const plumm_acemd_metad_t* bias);
const double* plumm_acemd_metad_energy_ptr(const plumm_acemd_metad_t* bias);

/* Deposit one or more hills directly with applied heights (kJ/mol). */
int plumm_acemd_metad_deposit_host(plumm_acemd_metad_t* bias, const double* center, double applied_height, double time_ps);
int plumm_acemd_metad_deposit_batch(
    plumm_acemd_metad_t* bias,
    int count,
    const double* centers,          /* count * dim */
    const double* applied_heights,  /* count */
    double time_ps,
    int write_log);

void plumm_acemd_metad_set_auto_deposit(plumm_acemd_metad_t* bias, int enabled);
void plumm_acemd_metad_set_hold(plumm_acemd_metad_t* bias, int hold);
int plumm_acemd_metad_has_held(const plumm_acemd_metad_t* bias);
int plumm_acemd_metad_release_hold(plumm_acemd_metad_t* bias);
void plumm_acemd_metad_record_colvar_now(plumm_acemd_metad_t* bias, double time_ps);

int plumm_acemd_metad_get_grid(const plumm_acemd_metad_t* bias, double* out, int max_points);
int plumm_acemd_metad_set_grid(plumm_acemd_metad_t* bias, const double* values, int num_points);

int plumm_acemd_metad_get_state(
    const plumm_acemd_metad_t* bias,
    double* cvs_out,              /* length dim, optional */
    double* energy_kJ_out,        /* optional */
    int* hill_count_out);         /* optional */

/* Return deposited hills as [center0..d-1, applied_height] (stride dim + 1). */
int plumm_acemd_metad_get_hills(const plumm_acemd_metad_t* bias, double* rows_out, int max_rows);

/* Buffered PLUMED-format COLVAR and HILLS logs:
 * COLVAR row (dim + 2 doubles):   [time_ps, cv0..d-1, bias_kJ]
 * HILLS row  (2*dim + 3 doubles): [time_ps, center0..d-1, sigma0..d-1, scaled_height, biasf]
 */
int plumm_acemd_metad_colvar_count(const plumm_acemd_metad_t* bias);
int plumm_acemd_metad_get_colvar(const plumm_acemd_metad_t* bias, double* out, int max_rows);
int plumm_acemd_metad_hills_log_count(const plumm_acemd_metad_t* bias);
int plumm_acemd_metad_get_hills_log(const plumm_acemd_metad_t* bias, double* out, int max_rows);
void plumm_acemd_metad_clear_logs(plumm_acemd_metad_t* bias);

/* -------------------------------------------------------------------------
 * Restraints & Walls (HarmonicRestraint, UpperWall, LowerWall, combine_walls,
 * and MovingRestraint) evaluated on GPU using the shared CVSet.
 * ------------------------------------------------------------------------- */
plumm_acemd_restraint_t* plumm_acemd_restraint_create(
    const plumm_acemd_cvset_t* cvset,
    const double* minima,         /* length dim */
    const double* maxima,         /* length dim */
    const int* periodic_per_cv,   /* length dim, 0 or 1 */
    int64_t report_interval);     /* 0 = no COLVAR logging */

int plumm_acemd_restraint_add_harmonic(plumm_acemd_restraint_t* r, int cv_idx, double center, double k);
int plumm_acemd_restraint_add_wall(plumm_acemd_restraint_t* r, int cv_idx, int is_upper,
                                   double at, double kappa, double exp_val, double eps, double offset);
int plumm_acemd_restraint_add_moving(plumm_acemd_restraint_t* r, int cv_idx, int verse,
                                     int n_steps, const int64_t* steps,
                                     const double* at, const double* kappa);
int plumm_acemd_restraint_finalize(plumm_acemd_restraint_t* r);
void plumm_acemd_restraint_destroy(plumm_acemd_restraint_t* r);

void* plumm_acemd_restraint_compute_fn(void);
void* plumm_acemd_restraint_step_fn(void);
int64_t plumm_acemd_restraint_step_period(const plumm_acemd_restraint_t* r);
const double* plumm_acemd_restraint_energy_ptr(const plumm_acemd_restraint_t* r);

int plumm_acemd_restraint_get_state(
    const plumm_acemd_restraint_t* r,
    double* cvs_out,              /* length dim, optional */
    double* energy_kJ_out,        /* optional */
    double* force2_out,           /* optional */
    double* work_per_term_out,    /* length n_moving_terms, optional */
    double* total_work_out);      /* optional */

int plumm_acemd_restraint_colvar_stride(const plumm_acemd_restraint_t* r);
int plumm_acemd_restraint_colvar_count(const plumm_acemd_restraint_t* r);
int plumm_acemd_restraint_get_colvar(const plumm_acemd_restraint_t* r, double* out, int max_rows);
void plumm_acemd_restraint_clear_logs(plumm_acemd_restraint_t* r);

/* -------------------------------------------------------------------------
 * Extended-system ABF (eABF + CZAR, PLUMED DRR semantics) on GPU.
 * Shares PlummExtendedLogic.inc verbatim with OpenMM-PLUMM.
 * ------------------------------------------------------------------------- */
plumm_acemd_eabf_t* plumm_acemd_eabf_create(
    const plumm_acemd_cvset_t* cvset,
    const double* minima,          /* length dim */
    const double* maxima,          /* length dim */
    const int* bins,               /* length dim */
    const int* periodic_per_cv,    /* length dim */
    const double* kappa,           /* length dim, kJ/mol/unit^2 */
    const double* mass,            /* length dim */
    const double* friction,        /* length dim, 1/ps */
    double extended_kT,            /* kJ/mol */
    double full_samples,
    const double* max_factor,      /* length dim */
    const double* wall_lower,      /* length dim */
    const double* wall_upper,      /* length dim */
    const double* wall_kappa,      /* length dim, 0 = disabled */
    uint64_t seed,
    int64_t report_interval);

void plumm_acemd_eabf_destroy(plumm_acemd_eabf_t* bias);
void* plumm_acemd_eabf_compute_fn(void);
void* plumm_acemd_eabf_step_fn(void);
int64_t plumm_acemd_eabf_step_period(const plumm_acemd_eabf_t* bias);
const double* plumm_acemd_eabf_energy_ptr(const plumm_acemd_eabf_t* bias);

int plumm_acemd_eabf_get_state(
    const plumm_acemd_eabf_t* bias,
    double* cvs_out,               /* length dim, optional */
    double* state_out,             /* length 23 (PLUMM_XS_SIZE), optional */
    int64_t* last_step_out);       /* optional */

int plumm_acemd_eabf_set_state(
    plumm_acemd_eabf_t* bias,
    const double* state,           /* length 23 (PLUMM_XS_SIZE) */
    int64_t last_step);

int plumm_acemd_eabf_grid_size(const plumm_acemd_eabf_t* bias);

int plumm_acemd_eabf_get_grids(
    const plumm_acemd_eabf_t* bias,
    double* abf_counts_out,        /* length grid_size */
    double* abf_sums_out,          /* length grid_size * dim */
    double* czar_counts_out,       /* length grid_size */
    double* czar_sums_out);        /* length grid_size * dim */

int plumm_acemd_eabf_set_grids(
    plumm_acemd_eabf_t* bias,
    const double* abf_counts,
    const double* abf_sums,
    const double* czar_counts,
    const double* czar_sums);

/* COLVAR row (5*dim + 2 doubles):
 * [time, cv..., bias, fict..., vfict..., biasforce..., springforce...]
 */
int plumm_acemd_eabf_colvar_stride(const plumm_acemd_eabf_t* bias);
int plumm_acemd_eabf_colvar_count(const plumm_acemd_eabf_t* bias);
int plumm_acemd_eabf_get_colvar(const plumm_acemd_eabf_t* bias, double* out, int max_rows);
void plumm_acemd_eabf_clear_logs(plumm_acemd_eabf_t* bias);

/* -------------------------------------------------------------------------
 * OPES_EXPANDED with ECV_MULTITHERMAL on GPU (post-force physical energy
 * evaluation and fused physical force scaling via ACEMD bias API v2).
 * ------------------------------------------------------------------------- */
plumm_acemd_expanded_t* plumm_acemd_expanded_create(
    double kT,
    double temperature,
    const double* init_der,        /* length n_init_der: either 2 endpoints (automatic) or N slopes */
    int n_init_der,
    int automatic,                 /* 1: estimate temp_steps after observation_steps, 0: fixed */
    int geometric,                 /* 1: geometric inverse-T spacing, 0: linear */
    int max_slots,                 /* device slot capacity (>= N) */
    int64_t pace,
    int64_t observation_steps,
    int64_t print_stride,
    int64_t report_interval);

void plumm_acemd_expanded_destroy(plumm_acemd_expanded_t* bias);
void* plumm_acemd_expanded_compute_fn(void);
void* plumm_acemd_expanded_step_fn(void);
int64_t plumm_acemd_expanded_step_period(const plumm_acemd_expanded_t* bias);
unsigned int plumm_acemd_expanded_hook_flags(void);
const double* plumm_acemd_expanded_energy_ptr(const plumm_acemd_expanded_t* bias);

int plumm_acemd_expanded_set_parameters(
    plumm_acemd_expanded_t* bias,
    const double* slopes,          /* beta_k - beta in 1/(kJ/mol), length count */
    const double* delta_f,         /* DeltaF_k in kJ/mol, length count */
    int count);

int plumm_acemd_expanded_get_state(
    const plumm_acemd_expanded_t* bias,
    int* count_out,                /* number of active temperatures (0 before init) */
    double* slopes_out,            /* capacity max_slots, optional */
    double* delta_f_out,           /* capacity max_slots, optional */
    double* rct_out,               /* optional */
    int64_t* counter_out,          /* optional */
    int* first_out,                /* optional */
    int* automatic_out,            /* optional */
    double* last_u_v_dv_out);      /* length 3 [U_kJ, V_kJ, dV/dU], optional */

int plumm_acemd_expanded_set_state(
    plumm_acemd_expanded_t* bias,
    const double* slopes, int count,
    const double* delta_f, int n_delta_f,
    const double* observations, int n_obs,
    double rct, int64_t counter, int first, int automatic, int64_t last_step);

int plumm_acemd_expanded_set_hold(plumm_acemd_expanded_t* bias, int hold);
int plumm_acemd_expanded_has_held(const plumm_acemd_expanded_t* bias);
int plumm_acemd_expanded_release_hold(plumm_acemd_expanded_t* bias);

/* COLVAR rows: 3 doubles [time, U_kJ, bias_kJ] */
int plumm_acemd_expanded_colvar_count(const plumm_acemd_expanded_t* bias);
int plumm_acemd_expanded_get_colvar(const plumm_acemd_expanded_t* bias, double* out, int max_rows);

/* DELTAFS rows: (2 + count) doubles [time, rct, DeltaF_0, ..., DeltaF_{count-1}] */
int plumm_acemd_expanded_deltafs_stride(const plumm_acemd_expanded_t* bias);
int plumm_acemd_expanded_deltafs_count(const plumm_acemd_expanded_t* bias);
int plumm_acemd_expanded_get_deltafs(const plumm_acemd_expanded_t* bias, double* out, int max_rows);
void plumm_acemd_expanded_clear_logs(plumm_acemd_expanded_t* bias);

#ifdef __cplusplus
}
#endif

#endif  /* PLUMM_ACEMD_H_ */
