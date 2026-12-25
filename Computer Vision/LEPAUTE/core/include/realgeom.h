#ifndef LEPAUTE_REALGEOM_H
#define LEPAUTE_REALGEOM_H

/*
 * L.E.P.A.U.T.E. real-geometry layer.
 *
 * The framework models perception at several levels of geometric structure:
 * global Lie-group transformations (SE(3) / Sim(3)), partial and local symmetry,
 * continuous-time one-parameter flows, graded Clifford-algebra representations,
 * manifold-native normalisation and constrained edge deployment.  This header
 * defines the shared C kernels for all of those structures:
 *
 *   1. Lie groupoids / algebroids   -> partial, local, layered symmetry
 *   2. Soft (tunable) equivariance  -> controllable symmetry strength
 *   3. Flow equivariance            -> one-parameter subgroups (time)
 *   4. Clifford algebra Cl(3,0)     -> graded multivector representations
 *   5. Sim(3) consistency           -> scale-aware geometric supervision
 *   6. LieBN + structured pruning   -> manifold-native training / edge deploy
 *
 * Everything here is plain C99, allocation-free (so it works with the MCU
 * `LEPAUTE_STATIC_MEM` build) and numerically batched where it matters.  The
 * C API is the single source of truth: the Python layer binds these exact
 * symbols through ctypes and only falls back to NumPy/Torch when the native
 * library is unavailable.
 *
 * Conventions
 * -----------
 * * Matrices are row-major, 4x4 homogeneous where noted, Z-up world.
 * * SE(3) tangent vectors are [rho(3), phi(3)] with rho the translation part.
 * * Sim(3) matrices are [[s * R, t], [0, 1]] with s > 0 and R in SO(3).
 * * Sim(3) tangents are [rho(3), phi(3), sigma] with s = exp(sigma).
 * * Clifford basis order: [1, e1, e2, e3, e12, e13, e23, e123].
 */

#ifdef __cplusplus
extern "C" {
#endif

#include "se3.h"
#include "optimization.h"
#include <stdint.h>
#include <stdbool.h>

/* =====================================================================
 * 5. Sim(3): the scale-extended Lie group (Flow6D / category-level 6D)
 * ===================================================================== */

typedef struct { double data[16]; } lepaute_sim3_t;
typedef struct { double data[7];  } lepaute_sim3_tangent_t;

void lepaute_sim3_identity(lepaute_sim3_t* S);

/* S_out = A * B with the row-major 4x4 layout. */
void lepaute_sim3_mul(const lepaute_sim3_t* A, const lepaute_sim3_t* B,
                      lepaute_sim3_t* S_out);

void lepaute_sim3_inv(const lepaute_sim3_t* S, lepaute_sim3_t* S_out);

/* TRUE Sim(3) matrix exponential of the 4x4 algebra element
 *   xi^ = [[sigma*I + [phi]_x, rho], [0, 0]]:
 *   exp(xi) = [[e^sigma * R(phi), W(phi, sigma) * rho], [0, 1]]
 * with W(phi, sigma) = integral_0^1 e^{sigma s} e^{[phi]_x s} ds
 *                    = a I + b [phi]_x + c [phi]_x^2
 *   a = (e^s - 1)/s
 *   b = (e^s (s sin t - t cos t) + t) / (t (s^2 + t^2))
 *   c = ((e^s - 1)/s - (e^s (s cos t + t sin t) - s)/(s^2 + t^2)) / t^2
 * (s = sigma, t = |phi|; the small-s / small-t branches use the Taylor
 * moments M_k = integral_0^1 e^{s u} u^k du).
 * Because this is a genuine one-parameter-subgroup exponential,
 *   exp(Ad_S xi) == S exp(xi) S^-1
 * holds exactly, which the Lie-group narration of the framework relies on. */
void lepaute_sim3_exp(const lepaute_sim3_tangent_t* xi, lepaute_sim3_t* S);

/* Inverse of lepaute_sim3_exp: s = det(A)^(1/3), R = A / s, phi = log R,
 * sigma = log s, rho = W(phi, sigma)^-1 t. */
void lepaute_sim3_log(const lepaute_sim3_t* S, lepaute_sim3_tangent_t* xi);

/* 7x7 adjoint acting on (rho, phi, sigma):
 *   rho'   = s R rho + [t]_x R phi - t sigma
 *   phi'   = R phi
 *   sigma' = sigma
 * (row-major, rows/cols ordered rho0..2, phi0..2, sigma). */
void lepaute_sim3_adjoint(const lepaute_sim3_t* S, double Ad[49]);

double lepaute_sim3_scale(const lepaute_sim3_t* S);

void lepaute_sim3_from_se3(const lepaute_se3_t* T, double scale,
                           lepaute_sim3_t* S);
void lepaute_sim3_to_se3(const lepaute_sim3_t* S, lepaute_se3_t* T,
                         double* scale);

/* Flow6D-style structural consistency residual of a predicted composition:
 *   out[0] = || A * B - AB ||_F / 4                  (composability)
 *   out[1] = || A * A^-1 - I ||_F / 4                (invertibility)
 *   out[2] = || A3 A3^T / s^2 - I ||_F / 3           (SO(3) structure)
 * with A3 the top-left 3x3 block of A and s = cbrt(det A3).
 * Returns max(out) and fills `out` when non-NULL. */
double lepaute_sim3_consistency_residual(const lepaute_sim3_t* A,
                                         const lepaute_sim3_t* B,
                                         const lepaute_sim3_t* AB,
                                         double out[3]);

/* log(s_A / s_B): relative log-scale between two Sim(3) poses. */
double lepaute_sim3_relative_scale(const lepaute_sim3_t* A,
                                   const lepaute_sim3_t* B);

/* =====================================================================
 * SO(3) matrix helpers (shared by LieBN and the Clifford layers)
 * ===================================================================== */

void   lepaute_so3_exp_matrix(const double phi[3], double R[9]);
void   lepaute_so3_log_matrix(const double R[9], double phi[3]);
/* Karcher (geodesic) mean of n row-major 3x3 rotations.  Returns 0 on
 * success, -1 for an empty/invalid batch. */
int    lepaute_so3_mean(const double* R_batch, int n, double R_mean[9]);
double lepaute_so3_geodesic_distance(const double R1[9], const double R2[9]);

/* =====================================================================
 * 6a. LieBN: batch normalisation on Lie-group / manifold-valued features
 * ===================================================================== */

typedef struct {
    double mean[9];      /* running rotation mean, row-major SO(3)          */
    double var[3];       /* running per-axis variance in the tangent space  */
    double momentum;     /* running-stat momentum (e.g. 0.1)                */
    int    count;        /* normalisation calls seen                        */
    int    initialized;
} lepaute_liebn_state_t;

void lepaute_liebn_init(lepaute_liebn_state_t* stats, double momentum);

/* Normalise a batch of n row-major rotations (in place):
 *   phi_i = log(mean^T R_i),  var = Var(phi_i),  R_i <- mean * exp((phi_i - mean_phi) / sqrt(var + eps))
 * Updates the running statistics when `stats` is non-NULL.
 * Returns 0, or -1 for an invalid argument. */
int lepaute_liebn_so3_normalize(double* R_batch, int n, double eps,
                                lepaute_liebn_state_t* stats);

/* Inference-time normalisation with frozen running statistics. */
int lepaute_liebn_so3_apply(const double* R_in, int n,
                            const lepaute_liebn_state_t* stats,
                            double* R_out);

/* Affine-invariant whitening of n row-major 3x3 SPD matrices (in place):
 * C_i <- M^(-1/2) C_i M^(-1/2), with M the affine-invariant Karcher mean. */
int lepaute_liebn_spd_normalize(double* C_batch, int n, double eps);

/* =====================================================================
 * 4. Clifford algebra Cl(3,0): graded multivector representations
 * ===================================================================== */

typedef struct { double data[8]; } lepaute_multivector_t;

void lepaute_multivector_zero(lepaute_multivector_t* mv);
void lepaute_multivector_scalar(double scalar, lepaute_multivector_t* mv);
void lepaute_multivector_vector(const double v[3], lepaute_multivector_t* mv);

/* Geometric product.  Basis: [1, e1, e2, e3, e12, e13, e23, e123]. */
void lepaute_clifford_product(const lepaute_multivector_t* a,
                              const lepaute_multivector_t* b,
                              lepaute_multivector_t* out);
void lepaute_clifford_reverse(const lepaute_multivector_t* a,
                              lepaute_multivector_t* out);
void lepaute_clifford_grade(const lepaute_multivector_t* a, int grade,
                            lepaute_multivector_t* out);
double lepaute_clifford_grade_norm(const lepaute_multivector_t* a, int grade);
double lepaute_clifford_pseudoscalar(const lepaute_multivector_t* a);

/* R a R^-1 (rotor conjugation); R must be a proper rotation (det = +1). */
void lepaute_clifford_rotate(const double R[9],
                             const lepaute_multivector_t* a,
                             lepaute_multivector_t* out);

/* Grade-aware equivariant pooling: the pooled multivector keeps the mean of
 * every graded component, so scalar, vector, bivector and pseudoscalar
 * information survives the reduction (a plain mean-field pool on the vector
 * part silently destroys orientation and chirality). */
void lepaute_clifford_pool(const lepaute_multivector_t* batch, int n,
                           lepaute_multivector_t* pooled);

/* Signed mean pseudoscalar over the batch: +1/-1 marks handedness, ~0 is
 * achiral.  This is the invariant that mean-field pooling loses. */
double lepaute_clifford_chirality(const lepaute_multivector_t* batch, int n);

/* =====================================================================
 * 1. Lie groupoid / Lie algebroid: partial and local symmetry
 * ===================================================================== */

#define LEPAUTE_MAX_GROUPOID_OBJECTS 32

typedef struct {
    lepaute_se3_t anchor;   /* object->world pose (the base-space frame) */
    double        weight;   /* anchor confidence, e.g. gravity constraint */
} lepaute_groupoid_object_t;

typedef struct {
    int           src;           /* source object index                   */
    int           dst;           /* target object index                   */
    lepaute_se3_t g;             /* morphism g : src -> dst (SE(3))       */
    double        admissibility; /* partial-symmetry weight in [0, 1]     */
} lepaute_groupoid_arrow_t;

typedef struct {
    int n_objects;
    lepaute_groupoid_object_t objects[LEPAUTE_MAX_GROUPOID_OBJECTS];
    int n_arrows;
    lepaute_groupoid_arrow_t  arrows[LEPAUTE_MAX_GROUPOID_OBJECTS];
} lepaute_groupoid_t;

void lepaute_groupoid_init(lepaute_groupoid_t* G);
/* Returns the new object index or -1 when full. */
int  lepaute_groupoid_add_object(lepaute_groupoid_t* G,
                                 const lepaute_se3_t* anchor, double weight);
/* Returns the new arrow index or -1 when full / invalid / duplicate. */
int  lepaute_groupoid_add_arrow(lepaute_groupoid_t* G, int src, int dst,
                                const lepaute_se3_t* g, double admissibility);

/* Groupoid axioms: identity arrows id_x : x -> x, inverse pairs, and partial
 * composition (only legal when arrow_a.dst == arrow_b.src). */
int lepaute_groupoid_identity(const lepaute_groupoid_t* G, int obj,
                              lepaute_se3_t* id_out);
int lepaute_groupoid_inverse(const lepaute_groupoid_t* G, int arrow,
                             lepaute_se3_t* inv_out, int* inv_src,
                             int* inv_dst);
int lepaute_groupoid_compose(const lepaute_groupoid_t* G, int arrow_a,
                             int arrow_b, lepaute_se3_t* g_out,
                             double* admissibility_out);

/* Apply the local morphism's rotation to a 3-vector feature living at the
 * source object.  Returns 0 on success, -1 when no admissible arrow exists. */
int lepaute_groupoid_act_feature(const lepaute_groupoid_t* G, int src, int dst,
                                 const double feat[3], double out[3],
                                 double* weight_out);

/* Lie-algebroid anchor map a : E -> TM.  The anchor transports a world point
 * through the relative object frame, so symmetry is a function of location
 * instead of a global constant.  Returns 0 on success. */
int lepaute_algebroid_anchor(const lepaute_groupoid_t* G, int src, int dst,
                             const double p[3], double out[3]);

/* Fraction of admissible arrows (1 = full group, 0 = no symmetry). */
double lepaute_groupoid_partial_gain(const lepaute_groupoid_t* G);
/* Inhomogeneity of the admissible-symmetry field: 1 - partial_gain. */
double lepaute_groupoid_global_leak(const lepaute_groupoid_t* G);

/* =====================================================================
 * 3. Flow equivariance: one-parameter Lie subgroups in continuous time
 * ===================================================================== */

/* T_out = T0 * exp(twist * dt) -- the flow of a left-invariant vector field. */
void lepaute_flow_propagate(const lepaute_se3_t* T0, const double twist[6],
                            double dt, lepaute_se3_t* T_out);

/* out = Ad_g twist (the transported generator, 6x6 SE(3) adjoint). */
void lepaute_flow_adjoint_twist(const lepaute_se3_t* g, const double twist[6],
                                double out[6]);

/* || flow(g * T0, xi, dt) - g * flow(T0, xi, dt) ||_F.  A body-frame
 * (left-invariant) flow commutes with a global group action, so this residual
 * is zero by construction (<= 1e-15); it is the numerical certificate that the
 * temporal model really is flow equivariant and not just "an RNN". */
double lepaute_flow_equivariance_residual(const lepaute_se3_t* T0,
                                          const lepaute_se3_t* g,
                                          const double twist[6], double dt);

/* Gated manifold fusion: T_out = T_pred * exp(alpha * log(T_pred^-1 T_obs)),
 * alpha = 0 -> pure flow prediction, alpha = 1 -> pure observation. */
void lepaute_flow_equivariant_update(const lepaute_se3_t* T0,
                                     const double twist[6], double dt,
                                     const lepaute_se3_t* T_obs,
                                     double alpha, lepaute_se3_t* T_out);

/* =====================================================================
 * 2. Soft (tunable) equivariance
 * ===================================================================== */

/* out = (1 - alpha) * raw + alpha * equivariant, alpha in [0, 1]:
 * alpha = 1 is strict equivariance, alpha = 0 switches it off. */
void lepaute_soft_equivariance_blend(const double* raw,
                                     const double* equivariant, int dim,
                                     double alpha, double* out);

/* Provable upper bound of the equivariance error of the relaxed operator:
 * err(alpha, b) <= |alpha| * b * L, with b the truncation threshold of the
 * weight projection and L the Lipschitz constant of the representation. */
double lepaute_soft_equivariance_bound(double alpha, double b,
                                       double lipschitz);

/* Project the n x n linear map W (row-major, in place) onto the approximate
 * commutant of the Lie-algebra generator `generator` (n x n row-major).
 * Directions of the isotropy system with singular value below `b` are
 * truncated (b = 0 keeps the exact commutant).  Returns the relative residual
 * ||W - W_proj|| / (||W|| + eps), i.e. the removed non-equivariant energy. */
double lepaute_soft_equivariance_project(double* W, int n,
                                         const double* generator, double b);

/* =====================================================================
 * 6b. Equivariance-aware structured pruning (edge deployment)
 * ===================================================================== */

/* Choose whole representation blocks to keep.  Channels are pruned in groups
 * of `group_size` so the Lie action stays block structured (equivariance is
 * preserved exactly).  mask_out[g] = 1 keeps group g.  Returns the number of
 * pruned groups. */
int lepaute_equivariant_prune_mask(const double* importance, int n_groups,
                                   int group_size, double target_ratio,
                                   int* mask_out);

/* =====================================================================
 * 5b. Sim(3)-aware photometric refinement (same pyramid LM as SE(3))
 * ===================================================================== */

/* Refine a [[sR, t], [0, 1]] pose with a 7-DoF Levenberg-Marquardt solve.
 * Shares the pyramid, Huber loss and affine-lighting machinery of
 * lepaute_lm_refine_pose_pyramid; the scale is a free variable, which makes
 * category-level / monocular-scale estimation well posed. */
double lepaute_lm_refine_sim3_pyramid(const uint8_t* ref_img,
                                      const uint8_t* cur_img,
                                      int width, int height,
                                      const lepaute_intrinsics_t* intrinsics,
                                      const lepaute_gn_config_t* config,
                                      lepaute_sim3_t* S_inout);

#ifdef __cplusplus
}
#endif

#endif /* LEPAUTE_REALGEOM_H */
