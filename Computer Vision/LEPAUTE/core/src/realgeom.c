/*
 * L.E.P.A.U.T.E. real-geometry layer -- C99 kernels.
 *
 * Implements the contract of core/include/realgeom.h:
 *   1. Lie groupoids / algebroids (partial, local symmetry)
 *   2. soft (tunable) equivariance with a truncation bound
 *   3. flow equivariance (one-parameter subgroups)
 *   4. Clifford algebra Cl(3,0)
 *   5. Sim(3) algebra + Flow6D structural consistency
 *   6a. LieBN on SO(3)/SPD manifolds
 *   6b. equivariance-aware structured pruning
 *
 * Constraints:
 *   * Pure C99, NO heap allocation, NO VLAs (MCU `LEPAUTE_STATIC_MEM` builds
 *     compile this file).
 *   * The only file-scope state is the Jacobi workspace of
 *     lepaute_soft_equivariance_project (64x64).  Every other entry point
 *     uses stack arrays only and is therefore re-entrant.
 *
 * Conventions (see realgeom.h): row-major matrices; SE(3)/Sim(3) tangents
 * [rho(3), phi(3)] / [rho(3), phi(3), sigma]; Clifford basis
 * [1, e1, e2, e3, e12, e13, e23, e123].
 */

#include "realgeom.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Default tangent epsilon used by the frozen-statistics LieBN apply (the
 * header deliberately stores only {mean, var, momentum, count, initialized}). */
#define LEPAUTE_LIEBN_APPLY_EPS 1e-6

/* =====================================================================
 * Small dense helpers (row-major)
 * ===================================================================== */

static double clampd(double x, double lo, double hi)
{
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static void mat3_mul(const double A[9], const double B[9], double C[9])
{
    double r[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 3; ++k) sum += A[i * 3 + k] * B[k * 3 + j];
            r[i * 3 + j] = sum;
        }
    }
    memcpy(C, r, sizeof r);
}

static void mat3_transpose(const double A[9], double At[9])
{
    double r[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i * 3 + j] = A[j * 3 + i];
    memcpy(At, r, sizeof r);
}

static void mat3_vec(const double A[9], const double v[3], double out[3])
{
    double r[3];
    for (int i = 0; i < 3; ++i)
        r[i] = A[i * 3] * v[0] + A[i * 3 + 1] * v[1] + A[i * 3 + 2] * v[2];
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
}

static double det3(const double A[9])
{
    return A[0] * (A[4] * A[8] - A[5] * A[7])
         - A[1] * (A[3] * A[8] - A[5] * A[6])
         + A[2] * (A[3] * A[7] - A[4] * A[6]);
}

static double frob3(const double A[9])
{
    double s = 0.0;
    for (int k = 0; k < 9; ++k) s += A[k] * A[k];
    return sqrt(s);
}

static void mat4_mul(const double A[16], const double B[16], double C[16])
{
    double r[16];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) sum += A[i * 4 + k] * B[k * 4 + j];
            r[i * 4 + j] = sum;
        }
    }
    memcpy(C, r, sizeof r);
}

/* ||A - B||_F for 4x4 matrices. */
static double frob4_diff(const double A[16], const double B[16])
{
    double s = 0.0;
    for (int k = 0; k < 16; ++k) {
        double d = A[k] - B[k];
        s += d * d;
    }
    return sqrt(s);
}

/* Symmetric 3x3 Jacobi eigendecomposition: A = V diag(lam) V^T.
 * Eigenvectors are the *columns* of V; eigenvalues in lam (unsorted). */
static void sym3_eigen(const double A[9], double V[9], double lam[3])
{
    double a[9];
    memcpy(a, A, sizeof a);
    double v[9] = { 1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0 };

    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
        if (off < 1e-30) break;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                double apq = a[p * 3 + q];
                if (fabs(apq) < 1e-300) continue;
                double app = a[p * 3 + p];
                double aqq = a[q * 3 + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0)
                         / (fabs(tau) + sqrt(tau * tau + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0);
                double s = t * c;

                a[p * 3 + p] = app - t * apq;
                a[q * 3 + q] = aqq + t * apq;
                a[p * 3 + q] = 0.0;
                a[q * 3 + p] = 0.0;
                for (int k = 0; k < 3; ++k) {
                    if (k == p || k == q) continue;
                    double akp = a[k * 3 + p];
                    double akq = a[k * 3 + q];
                    a[k * 3 + p] = c * akp - s * akq;
                    a[p * 3 + k] = a[k * 3 + p];
                    a[k * 3 + q] = s * akp + c * akq;
                    a[q * 3 + k] = a[k * 3 + q];
                }
                for (int k = 0; k < 3; ++k) {
                    double vkp = v[k * 3 + p];
                    double vkq = v[k * 3 + q];
                    v[k * 3 + p] = c * vkp - s * vkq;
                    v[k * 3 + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    lam[0] = a[0];
    lam[1] = a[4];
    lam[2] = a[8];
    memcpy(V, v, sizeof v);
}

/* Symmetric matrix function:
 *   0 = exp, 1 = log, 2 = sqrt, 3 = inverse sqrt, 4 = identity map. */
static void sym3_map(const double A[9], int mode, double out[9])
{
    double V[9];
    double lam[3];
    sym3_eigen(A, V, lam);

    double f[3];
    for (int k = 0; k < 3; ++k) {
        switch (mode) {
        case 0: f[k] = exp(lam[k]); break;
        case 1: f[k] = log(fmax(lam[k], 1e-300)); break;
        case 2: f[k] = sqrt(fmax(lam[k], 0.0)); break;
        case 3: f[k] = 1.0 / sqrt(fmax(lam[k], 1e-300)); break;
        default: f[k] = lam[k]; break;
        }
    }

    double r[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 3; ++k) sum += V[i * 3 + k] * f[k] * V[j * 3 + k];
            r[i * 3 + j] = sum;
        }
    }
    memcpy(out, r, sizeof r);
}

/* A * C * A for symmetric A (used by the SPD Karcher mean). */
static void mat3_sandwich(const double A[9], const double C[9], double out[9])
{
    double tmp[9];
    mat3_mul(A, C, tmp);
    mat3_mul(tmp, A, out);
}

/* =====================================================================
 * SO(3) helpers (shared by Sim(3), LieBN and Clifford)
 * ===================================================================== */

/* exp(phi) coefficients: exp(phi) = I + A K + B K^2,
 * left Jacobian J_l(phi) = I + B K + C K^2 (K = [phi]_x). */
static void so3_exp_coeffs(double theta_sq, double theta,
                           double* A, double* B, double* C)
{
    if (theta < 1e-4) {
        double t2 = theta_sq;
        *A = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0;
        *B = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0;
        *C = 1.0 / 6.0 - t2 / 120.0 + (t2 * t2) / 5040.0;
    } else {
        *A = sin(theta) / theta;
        *B = (1.0 - cos(theta)) / theta_sq;
        *C = (1.0 - *A) / theta_sq;
    }
}

static void so3_exp_full(const double phi[3], double R[9], double V[9])
{
    double theta_sq = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    double theta = sqrt(theta_sq);

    double K[9];
    lepaute_skew_symmetric(phi, K);
    double K2[9];
    mat3_mul(K, K, K2);

    double A, B, C;
    so3_exp_coeffs(theta_sq, theta, &A, &B, &C);

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double I_ij = (i == j) ? 1.0 : 0.0;
            R[i * 3 + j] = I_ij + A * K[i * 3 + j] + B * K2[i * 3 + j];
            if (V) {
                V[i * 3 + j] = I_ij + B * K[i * 3 + j] + C * K2[i * 3 + j];
            }
        }
    }
}

void lepaute_so3_exp_matrix(const double phi[3], double R[9])
{
    if (!phi || !R) return;
    so3_exp_full(phi, R, NULL);
}

void lepaute_so3_log_matrix(const double R[9], double phi[3])
{
    if (!R || !phi) return;

    double trace = R[0] + R[4] + R[8];
    double cos_theta = clampd(0.5 * (trace - 1.0), -1.0, 1.0);

    /* v = vee((R - R^T)/2) = sin(theta) * axis, with theta in [0, pi]. */
    double v[3];
    v[0] = 0.5 * (R[7] - R[5]);
    v[1] = 0.5 * (R[2] - R[6]);
    v[2] = 0.5 * (R[3] - R[1]);
    double sin_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    double sin_theta = sqrt(sin_sq);

    /* atan2(sin, cos) is accurate over the full [0, pi] range; both
     * arguments are non-negative/well conditioned. */
    double theta = atan2(sin_theta, cos_theta);

    if (theta < 1e-4) {
        /* phi = theta * axis = v * (1 + sin^2/6 + ...) */
        double scale = 1.0 + sin_sq / 6.0;
        phi[0] = v[0] * scale;
        phi[1] = v[1] * scale;
        phi[2] = v[2] * scale;
        return;
    }

    double u[3];
    if (sin_theta > 1e-5) {
        /* Away from pi the antisymmetric part carries the axis with full
         * relative accuracy. */
        u[0] = v[0] / sin_theta;
        u[1] = v[1] / sin_theta;
        u[2] = v[2] / sin_theta;
    } else {
        /* Near pi the antisymmetric part vanishes: recover axis^2 from the
         * symmetric part R sym = cos(theta) I + (1 - cos) u u^T (which is
         * numerically exact), then take the sign from v.  This keeps the
         * round-trip accurate (~1e-12) even at |phi| = pi - 1e-4, where the
         * plain (R + I) column heuristic of se3.c loses ~sqrt(pi - theta). */
        double S[9];
        S[0] = R[0];
        S[1] = 0.5 * (R[1] + R[3]);
        S[2] = 0.5 * (R[2] + R[6]);
        S[3] = S[1];
        S[4] = R[4];
        S[5] = 0.5 * (R[5] + R[7]);
        S[6] = S[2];
        S[7] = S[5];
        S[8] = R[8];

        double one_minus_cos = 1.0 - cos_theta;
        if (one_minus_cos < 1e-12) one_minus_cos = 1e-12;

        double uu[9];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double I_ij = (i == j) ? cos_theta : 0.0;
                uu[i * 3 + j] = (S[i * 3 + j] - I_ij) / one_minus_cos;
            }
        }
        int i0 = 0;
        if (uu[4] > uu[0]) i0 = 1;
        if (uu[8] > uu[i0 * 3 + i0]) i0 = 2;
        double ui = sqrt(fmax(uu[i0 * 3 + i0], 0.0));
        if (ui > 1e-8) {
            for (int j = 0; j < 3; ++j) {
                u[j] = (j == i0) ? ui : uu[i0 * 3 + j] / ui;
            }
            double norm = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            if (norm > 1e-12) {
                u[0] /= norm;
                u[1] /= norm;
                u[2] /= norm;
            } else {
                u[0] = 1.0; u[1] = 0.0; u[2] = 0.0;
            }
        } else {
            u[0] = 1.0; u[1] = 0.0; u[2] = 0.0;
        }
        double dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        if (dot < 0.0) {
            u[0] = -u[0];
            u[1] = -u[1];
            u[2] = -u[2];
        }
    }

    phi[0] = theta * u[0];
    phi[1] = theta * u[1];
    phi[2] = theta * u[2];
}

int lepaute_so3_mean(const double* R_batch, int n, double R_mean[9])
{
    if (!R_batch || !R_mean || n <= 0) return -1;

    double Rbar[9];
    memcpy(Rbar, R_batch, sizeof Rbar);

    for (int iter = 0; iter < 20; ++iter) {
        double d[3] = { 0.0, 0.0, 0.0 };
        for (int i = 0; i < n; ++i) {
            double Rt[9], M[9], phi[3];
            mat3_transpose(Rbar, Rt);
            mat3_mul(Rt, &R_batch[i * 9], M);
            lepaute_so3_log_matrix(M, phi);
            d[0] += phi[0];
            d[1] += phi[1];
            d[2] += phi[2];
        }
        double inv_n = 1.0 / (double)n;
        d[0] *= inv_n;
        d[1] *= inv_n;
        d[2] *= inv_n;

        double step = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (step < 1e-15) break;

        double E[9], Rnew[9];
        lepaute_so3_exp_matrix(d, E);
        mat3_mul(Rbar, E, Rnew);
        memcpy(Rbar, Rnew, sizeof Rbar);
        if (step < 1e-14) break;
    }

    memcpy(R_mean, Rbar, sizeof Rbar);
    return 0;
}

double lepaute_so3_geodesic_distance(const double R1[9], const double R2[9])
{
    if (!R1 || !R2) return 0.0;

    double R1t[9], M[9];
    mat3_transpose(R1, R1t);
    mat3_mul(R1t, R2, M);

    /* d = atan2(|sin d|, cos d): accurate for small and near-pi angles. */
    double sx = 0.5 * (M[7] - M[5]);
    double sy = 0.5 * (M[2] - M[6]);
    double sz = 0.5 * (M[3] - M[1]);
    double sin_d = sqrt(sx * sx + sy * sy + sz * sz);
    double cos_d = clampd(0.5 * (M[0] + M[4] + M[8] - 1.0), -1.0, 1.0);
    return atan2(sin_d, cos_d);
}

/* =====================================================================
 * 5. Sim(3)
 * ===================================================================== */

void lepaute_sim3_identity(lepaute_sim3_t* S)
{
    if (!S) return;
    memset(S->data, 0, sizeof(double) * 16);
    S->data[0] = 1.0;
    S->data[5] = 1.0;
    S->data[10] = 1.0;
    S->data[15] = 1.0;
}

void lepaute_sim3_mul(const lepaute_sim3_t* A, const lepaute_sim3_t* B,
                      lepaute_sim3_t* S_out)
{
    if (!A || !B || !S_out) return;
    mat4_mul(A->data, B->data, S_out->data);
}

double lepaute_sim3_scale(const lepaute_sim3_t* S)
{
    if (!S) return 1.0;
    double A3[9] = { S->data[0], S->data[1], S->data[2],
                     S->data[4], S->data[5], S->data[6],
                     S->data[8], S->data[9], S->data[10] };
    double det = det3(A3);
    /* cbrt handles the (invalid) negative-determinant case gracefully. */
    return cbrt(det);
}

void lepaute_sim3_inv(const lepaute_sim3_t* S, lepaute_sim3_t* S_out)
{
    if (!S || !S_out) return;

    double s = lepaute_sim3_scale(S);
    if (!(s > 1e-300)) s = 1e-300;

    double R[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R[i * 3 + j] = S->data[i * 4 + j] / s;

    double Rt[9];
    mat3_transpose(R, Rt);
    double t[3] = { S->data[3], S->data[7], S->data[11] };
    double Rit[3];
    mat3_vec(Rt, t, Rit);

    lepaute_sim3_identity(S_out);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            S_out->data[i * 4 + j] = Rt[i * 3 + j] / s;
    S_out->data[3]  = -Rit[0] / s;
    S_out->data[7]  = -Rit[1] / s;
    S_out->data[11] = -Rit[2] / s;
}

/* Tangent moments M_k = integral_0^1 e^{sigma u} u^k du, k = 0..6.
 * |sigma| < 1e-3: Taylor sum s^j/(j! (j+k+1)); otherwise the stable
 * integration-by-parts recurrence M_k = (e^sigma - k M_{k-1}) / sigma. */
static void sim3_moments(double sigma, double M[7])
{
    if (fabs(sigma) < 1e-3) {
        for (int k = 0; k <= 6; ++k) {
            double sum = 0.0;
            double term = 1.0; /* sigma^j / j! */
            for (int j = 0; j <= 8; ++j) {
                sum += term / (double)(j + k + 1);
                term *= sigma / (double)(j + 1);
            }
            M[k] = sum;
        }
    } else {
        double es = exp(sigma);
        M[0] = expm1(sigma) / sigma;
        for (int k = 1; k <= 6; ++k) {
            M[k] = (es - (double)k * M[k - 1]) / sigma;
        }
    }
}

/* W(phi, sigma) = integral_0^1 e^{sigma u} e^{[phi]_x u} du
 *               = a I + b [phi]_x + c [phi]_x^2,
 * the translation block of the TRUE 4x4 Sim(3) matrix exponential
 * exp([[sigma I + [phi]_x, rho], [0, 0]]).
 *
 * Branches (all numerically stable, no cancellation):
 *   t = |phi| < 1e-2  -> Taylor moments (any sigma)
 *   |sigma| < 1e-6    -> a, b, c Taylor in sigma around the se(3) limit
 *   otherwise         -> closed form, rewritten with expm1 so that the
 *                        s -> 0 cancellation in (e^s ... + t) never bites. */
static void sim3_left_jacobian(const double phi[3], double sigma, double W[9])
{
    double t_sq = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    double t = sqrt(t_sq);

    double a, b, c;
    if (t < 1e-2) {
        double M[7];
        sim3_moments(sigma, M);
        a = M[0];
        b = M[1] - t_sq * M[3] / 6.0 + (t_sq * t_sq) * M[5] / 120.0;
        c = M[2] / 2.0 - t_sq * M[4] / 24.0 + (t_sq * t_sq) * M[6] / 720.0;
    } else if (fabs(sigma) < 1e-6) {
        double st = sin(t), ct = cos(t);
        a = 1.0 + sigma * (0.5 + sigma * (1.0 / 6.0
                   + sigma * (1.0 / 24.0 + sigma / 120.0)));
        double b0 = (1.0 - ct) / t_sq;
        double b1 = (st - t * ct) / (t_sq * t);
        double c0 = (t - st) / (t_sq * t);
        double c1 = (0.5 - (ct + t * st - 1.0) / t_sq) / t_sq;
        b = b0 + sigma * b1;
        c = c0 + sigma * c1;
    } else {
        double em = expm1(sigma);
        double st = sin(t), ct = cos(t);
        double den = sigma * sigma + t_sq;
        a = em / sigma;
        double bnum = em * (sigma * st - t * ct) + sigma * st + t * (1.0 - ct);
        b = bnum / (t * den);
        double cnum = em * (sigma * ct + t * st) + sigma * (ct - 1.0) + t * st;
        double E = cnum / den;
        c = (a - E) / t_sq;
    }

    double K[9], K2[9];
    lepaute_skew_symmetric(phi, K);
    mat3_mul(K, K, K2);
    for (int i = 0; i < 9; ++i) {
        double I_ij = ((i / 3) == (i % 3)) ? 1.0 : 0.0;
        W[i] = a * I_ij + b * K[i] + c * K2[i];
    }
}

/* Solve A x = b for a row-major 3x3 A (Cramer's rule). */
static void solve3(const double A[9], const double b[3], double x[3])
{
    double det = det3(A);
    if (fabs(det) < 1e-300) {
        x[0] = 0.0;
        x[1] = 0.0;
        x[2] = 0.0;
        return;
    }
    double C[9];

    C[0] = b[0]; C[1] = A[1]; C[2] = A[2];
    C[3] = b[1]; C[4] = A[4]; C[5] = A[5];
    C[6] = b[2]; C[7] = A[7]; C[8] = A[8];
    x[0] = det3(C) / det;

    C[0] = A[0]; C[3] = A[3]; C[6] = A[6];
    C[1] = b[0]; C[4] = b[1]; C[7] = b[2];
    x[1] = det3(C) / det;

    C[1] = A[1]; C[4] = A[4]; C[7] = A[7];
    C[2] = b[0]; C[5] = b[1]; C[8] = b[2];
    x[2] = det3(C) / det;
}

void lepaute_sim3_exp(const lepaute_sim3_tangent_t* xi, lepaute_sim3_t* S)
{
    if (!xi || !S) return;

    double rho[3] = { xi->data[0], xi->data[1], xi->data[2] };
    double phi[3] = { xi->data[3], xi->data[4], xi->data[5] };
    double sigma = xi->data[6];

    /* TRUE 4x4 matrix exponential:
     * exp(xi^) = [[e^sigma R(phi), W(phi, sigma) rho], [0, 1]]. */
    double W[9];
    sim3_left_jacobian(phi, sigma, W);

    double R[9];
    lepaute_so3_exp_matrix(phi, R);
    double e = exp(sigma);
    double Wrho[3];
    mat3_vec(W, rho, Wrho);

    lepaute_sim3_identity(S);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            S->data[i * 4 + j] = e * R[i * 3 + j];
    S->data[3]  = Wrho[0];
    S->data[7]  = Wrho[1];
    S->data[11] = Wrho[2];
}
void lepaute_sim3_log(const lepaute_sim3_t* S, lepaute_sim3_tangent_t* xi)
{
    if (!S || !xi) return;

    double A3[9] = { S->data[0], S->data[1], S->data[2],
                     S->data[4], S->data[5], S->data[6],
                     S->data[8], S->data[9], S->data[10] };
    double det = det3(A3);
    double sc = cbrt(det);
    if (!(sc > 1e-300)) sc = 1e-300;

    double R[9];
    for (int k = 0; k < 9; ++k) R[k] = A3[k] / sc;

    double phi[3];
    lepaute_so3_log_matrix(R, phi);
    double sigma = log(sc);

    /* rho = W(phi, sigma)^-1 t (true exponential inverse). */
    double W[9];
    sim3_left_jacobian(phi, sigma, W);
    double t[3] = { S->data[3], S->data[7], S->data[11] };
    double rho[3];
    solve3(W, t, rho);

    xi->data[0] = rho[0];
    xi->data[1] = rho[1];
    xi->data[2] = rho[2];
    xi->data[3] = phi[0];
    xi->data[4] = phi[1];
    xi->data[5] = phi[2];
    xi->data[6] = sigma;
}

void lepaute_sim3_adjoint(const lepaute_sim3_t* S, double Ad[49])
{
    if (!S || !Ad) return;

    double s = lepaute_sim3_scale(S);
    if (!(s > 1e-300)) s = 1e-300;

    double R[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R[i * 3 + j] = S->data[i * 4 + j] / s;

    double t[3] = { S->data[3], S->data[7], S->data[11] };
    double Kt[9];
    lepaute_skew_symmetric(t, Kt);
    double KtR[9];
    mat3_mul(Kt, R, KtR);

    memset(Ad, 0, sizeof(double) * 49);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Ad[i * 7 + j]         = s * R[i * 3 + j];
            Ad[i * 7 + (j + 3)]   = KtR[i * 3 + j];
            Ad[(i + 3) * 7 + (j + 3)] = R[i * 3 + j];
        }
        Ad[i * 7 + 6] = -t[i];
    }
    Ad[6 * 7 + 6] = 1.0;
}

void lepaute_sim3_from_se3(const lepaute_se3_t* T, double scale,
                           lepaute_sim3_t* S)
{
    if (!T || !S) return;
    lepaute_sim3_identity(S);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) S->data[i * 4 + j] = scale * T->data[i * 4 + j];
        S->data[i * 4 + 3] = T->data[i * 4 + 3];
    }
}

void lepaute_sim3_to_se3(const lepaute_sim3_t* S, lepaute_se3_t* T,
                         double* scale)
{
    if (!S || !T || !scale) return;
    double s = lepaute_sim3_scale(S);
    if (!(s > 1e-300)) s = 1e-300;

    lepaute_se3_identity(T);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T->data[i * 4 + j] = S->data[i * 4 + j] / s;
        T->data[i * 4 + 3] = S->data[i * 4 + 3];
    }
    *scale = s;
}

double lepaute_sim3_consistency_residual(const lepaute_sim3_t* A,
                                         const lepaute_sim3_t* B,
                                         const lepaute_sim3_t* AB,
                                         double out[3])
{
    double res[3] = { 0.0, 0.0, 0.0 };

    if (!A || !B || !AB) {
        if (out) { out[0] = 0.0; out[1] = 0.0; out[2] = 0.0; }
        return 0.0;
    }

    /* composability: || A B - AB ||_F / 4 */
    double prod[16];
    mat4_mul(A->data, B->data, prod);
    res[0] = frob4_diff(prod, AB->data) / 4.0;

    /* invertibility: || A A^-1 - I ||_F / 4 */
    lepaute_sim3_t Ainv;
    lepaute_sim3_inv(A, &Ainv);
    mat4_mul(A->data, Ainv.data, prod);
    double I4[16] = { 1.0, 0.0, 0.0, 0.0,
                      0.0, 1.0, 0.0, 0.0,
                      0.0, 0.0, 1.0, 0.0,
                      0.0, 0.0, 0.0, 1.0 };
    res[1] = frob4_diff(prod, I4) / 4.0;

    /* SO(3) group structure: || A3 A3^T / sc^2 - I ||_F / 3 with
     * sc = cbrt(det A3); this detects a corrupted (non-rigid) rotation block. */
    double A3[9] = { A->data[0], A->data[1], A->data[2],
                     A->data[4], A->data[5], A->data[6],
                     A->data[8], A->data[9], A->data[10] };
    double det = det3(A3);
    double sc = cbrt(det);
    double sc2 = sc * sc;
    if (sc2 > 1e-300) {
        double A3t[9], M3[9];
        mat3_transpose(A3, A3t);
        mat3_mul(A3, A3t, M3);
        double acc = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double v = M3[i * 3 + j] / sc2 - ((i == j) ? 1.0 : 0.0);
                acc += v * v;
            }
        }
        res[2] = sqrt(acc) / 3.0;
    } else {
        res[2] = 0.0;
    }

    if (out) memcpy(out, res, sizeof res);

    double m = res[0];
    if (res[1] > m) m = res[1];
    if (res[2] > m) m = res[2];
    return m;
}

double lepaute_sim3_relative_scale(const lepaute_sim3_t* A,
                                   const lepaute_sim3_t* B)
{
    if (!A || !B) return 0.0;
    double sA = lepaute_sim3_scale(A);
    double sB = lepaute_sim3_scale(B);
    if (!(sA > 0.0)) sA = 1e-300;
    if (!(sB > 0.0)) sB = 1e-300;
    return log(sA) - log(sB);
}

/* =====================================================================
 * 6a. LieBN
 * ===================================================================== */

void lepaute_liebn_init(lepaute_liebn_state_t* stats, double momentum)
{
    if (!stats) return;
    memset(stats, 0, sizeof *stats);
    stats->momentum = momentum;
    stats->count = 0;
    stats->initialized = 0;
}

int lepaute_liebn_so3_normalize(double* R_batch, int n, double eps,
                                lepaute_liebn_state_t* stats)
{
    if (!R_batch || n <= 0 || eps < 0.0) return -1;

    double Rbar[9];
    if (lepaute_so3_mean(R_batch, n, Rbar) != 0) return -1;

    /* Pass 1: tangent residual mean / per-axis variance about the Karcher
     * mean.  (Recomputed instead of buffered, so no heap / VLA is needed.) */
    double sum[3] = { 0.0, 0.0, 0.0 };
    double sumsq[3] = { 0.0, 0.0, 0.0 };
    double Rbar_t[9];
    mat3_transpose(Rbar, Rbar_t);

    for (int i = 0; i < n; ++i) {
        double M[9], phi[3];
        mat3_mul(Rbar_t, &R_batch[i * 9], M);
        lepaute_so3_log_matrix(M, phi);
        for (int a = 0; a < 3; ++a) {
            sum[a] += phi[a];
            sumsq[a] += phi[a] * phi[a];
        }
    }
    double inv_n = 1.0 / (double)n;
    double mean_phi[3], var[3];
    for (int a = 0; a < 3; ++a) {
        mean_phi[a] = sum[a] * inv_n;
        var[a] = sumsq[a] * inv_n - mean_phi[a] * mean_phi[a];
        if (var[a] < 0.0) var[a] = 0.0;
    }

    /* Pass 2: R_i <- Rbar exp((phi_i - mean_phi) / sqrt(var + eps)). */
    for (int i = 0; i < n; ++i) {
        double M[9], phi[3], delta[3];
        mat3_mul(Rbar_t, &R_batch[i * 9], M);
        lepaute_so3_log_matrix(M, phi);
        for (int a = 0; a < 3; ++a) {
            double sd = sqrt(var[a] + eps);
            delta[a] = (sd > 0.0) ? (phi[a] - mean_phi[a]) / sd : 0.0;
        }
        double E[9], out[9];
        lepaute_so3_exp_matrix(delta, E);
        mat3_mul(Rbar, E, out);
        memcpy(&R_batch[i * 9], out, sizeof out);
    }

    if (stats) {
        if (!stats->initialized) {
            memcpy(stats->mean, Rbar, sizeof Rbar);
            memcpy(stats->var, var, sizeof var);
            stats->initialized = 1;
        } else {
            /* Geodesic interpolation of the running mean. */
            double Rt[9], M[9], d[3], E[9], out[9];
            mat3_transpose(stats->mean, Rt);
            mat3_mul(Rt, Rbar, M);
            lepaute_so3_log_matrix(M, d);
            for (int a = 0; a < 3; ++a) d[a] *= stats->momentum;
            lepaute_so3_exp_matrix(d, E);
            mat3_mul(stats->mean, E, out);
            memcpy(stats->mean, out, sizeof out);
            for (int a = 0; a < 3; ++a) {
                stats->var[a] = (1.0 - stats->momentum) * stats->var[a]
                              + stats->momentum * var[a];
            }
        }
        stats->count += 1;
    }

    return 0;
}

int lepaute_liebn_so3_apply(const double* R_in, int n,
                            const lepaute_liebn_state_t* stats,
                            double* R_out)
{
    if (!R_in || !stats || !R_out || n <= 0) return -1;
    if (!stats->initialized) return -1;

    double Mt[9];
    mat3_transpose(stats->mean, Mt);

    for (int i = 0; i < n; ++i) {
        double M[9], phi[3], delta[3], E[9], out[9];
        mat3_mul(Mt, &R_in[i * 9], M);
        lepaute_so3_log_matrix(M, phi);
        for (int a = 0; a < 3; ++a) {
            double sd = sqrt(stats->var[a] + LEPAUTE_LIEBN_APPLY_EPS);
            delta[a] = (sd > 0.0) ? phi[a] / sd : 0.0;
        }
        lepaute_so3_exp_matrix(delta, E);
        mat3_mul(stats->mean, E, out);
        memcpy(&R_out[i * 9], out, sizeof out);
    }
    return 0;
}

int lepaute_liebn_spd_normalize(double* C_batch, int n, double eps)
{
    if (!C_batch || n <= 0 || eps < 0.0) return -1;
    (void)eps; /* accepted for API symmetry; whitening is point-wise exact */

    /* Initial mean: affine-invariant mean iteration seeded with C_0. */
    double M[9];
    memcpy(M, C_batch, sizeof M);
    {
        double sym[9];
        sym[0] = M[0];
        sym[1] = 0.5 * (M[1] + M[3]);
        sym[2] = 0.5 * (M[2] + M[6]);
        sym[3] = sym[1];
        sym[4] = M[4];
        sym[5] = 0.5 * (M[5] + M[7]);
        sym[6] = sym[2];
        sym[7] = sym[5];
        sym[8] = M[8];
        memcpy(M, sym, sizeof M);
    }

    for (int iter = 0; iter < 50; ++iter) {
        double W[9];
        sym3_map(M, 3, W); /* M^{-1/2} */

        double dsum[9] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        for (int i = 0; i < n; ++i) {
            double A[9], L[9];
            mat3_sandwich(W, &C_batch[i * 9], A);
            sym3_map(A, 1, L); /* matrix log */
            for (int k = 0; k < 9; ++k) dsum[k] += L[k];
        }
        for (int k = 0; k < 9; ++k) dsum[k] /= (double)n;

        if (frob3(dsum) < 1e-14) break;

        double half[9], E[9];
        sym3_map(M, 2, half);  /* M^{1/2} */
        sym3_map(dsum, 0, E);  /* exp(dsum) */
        double tmp[9];
        mat3_mul(half, E, tmp);
        mat3_mul(tmp, half, M);
    }

    double W[9];
    sym3_map(M, 3, W);
    for (int i = 0; i < n; ++i) {
        double A[9];
        mat3_sandwich(W, &C_batch[i * 9], A);
        /* keep the result exactly symmetric */
        A[1] = A[3] = 0.5 * (A[1] + A[3]);
        A[2] = A[6] = 0.5 * (A[2] + A[6]);
        A[5] = A[7] = 0.5 * (A[5] + A[7]);
        memcpy(&C_batch[i * 9], A, sizeof A);
    }
    return 0;
}

/* =====================================================================
 * 4. Clifford algebra Cl(3,0)
 * ===================================================================== */

/* Basis index -> bitmask over {e1,e2,e3}. */
static const int kBladeMask[8] = { 0, 1, 2, 4, 3, 5, 6, 7 };
/* Bitmask -> basis index. */
static const int kMaskBlade[8] = { 0, 1, 2, 4, 3, 5, 6, 7 };
/* Grade of each basis index. */
static const int kBladeGrade[8] = { 0, 1, 1, 1, 2, 2, 2, 3 };

/* Geometric product of two basis blades; returns the sign, mask via out. */
static int blade_mul(int m1, int m2, int* out_mask)
{
    int sign = 1;
    int mask = m1;
    for (int j = 0; j < 3; ++j) {
        int bit = 1 << j;
        if (!(m2 & bit)) continue;
        int higher = mask >> (j + 1);
        int count = 0;
        while (higher) {
            count += higher & 1;
            higher >>= 1;
        }
        if (count & 1) sign = -sign;
        if (mask & bit) mask &= ~bit;
        else mask |= bit;
    }
    *out_mask = mask;
    return sign;
}

void lepaute_multivector_zero(lepaute_multivector_t* mv)
{
    if (!mv) return;
    memset(mv->data, 0, sizeof mv->data);
}

void lepaute_multivector_scalar(double scalar, lepaute_multivector_t* mv)
{
    if (!mv) return;
    memset(mv->data, 0, sizeof mv->data);
    mv->data[0] = scalar;
}

void lepaute_multivector_vector(const double v[3], lepaute_multivector_t* mv)
{
    if (!mv) return;
    memset(mv->data, 0, sizeof mv->data);
    if (!v) return;
    mv->data[1] = v[0];
    mv->data[2] = v[1];
    mv->data[3] = v[2];
}

void lepaute_clifford_product(const lepaute_multivector_t* a,
                              const lepaute_multivector_t* b,
                              lepaute_multivector_t* out)
{
    if (!a || !b || !out) return;
    double r[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    for (int i = 0; i < 8; ++i) {
        if (a->data[i] == 0.0) continue;
        for (int j = 0; j < 8; ++j) {
            if (b->data[j] == 0.0) continue;
            int mask = 0;
            int sign = blade_mul(kBladeMask[i], kBladeMask[j], &mask);
            r[kMaskBlade[mask]] += (double)sign * a->data[i] * b->data[j];
        }
    }
    memcpy(out->data, r, sizeof r);
}

void lepaute_clifford_reverse(const lepaute_multivector_t* a,
                              lepaute_multivector_t* out)
{
    if (!a || !out) return;
    double r[8];
    for (int k = 0; k < 8; ++k) {
        int grade = kBladeGrade[k];
        double s = 1.0;
        if (grade == 2 || grade == 3) s = -1.0;
        r[k] = s * a->data[k];
    }
    memcpy(out->data, r, sizeof r);
}

void lepaute_clifford_grade(const lepaute_multivector_t* a, int grade,
                            lepaute_multivector_t* out)
{
    if (!a || !out) return;
    double r[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < 8; ++k) {
        if (kBladeGrade[k] == grade) r[k] = a->data[k];
    }
    memcpy(out->data, r, sizeof r);
}

double lepaute_clifford_grade_norm(const lepaute_multivector_t* a, int grade)
{
    if (!a || grade < 0 || grade > 3) return 0.0;
    double s = 0.0;
    for (int k = 0; k < 8; ++k) {
        if (kBladeGrade[k] == grade) s += a->data[k] * a->data[k];
    }
    return sqrt(s);
}

double lepaute_clifford_pseudoscalar(const lepaute_multivector_t* a)
{
    if (!a) return 0.0;
    return a->data[7];
}

void lepaute_clifford_rotate(const double R[9],
                             const lepaute_multivector_t* a,
                             lepaute_multivector_t* out)
{
    if (!R || !a || !out) return;

    double r[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

    /* grade 0: scalar is invariant */
    r[0] = a->data[0];

    /* grade 1: v -> R v */
    double v[3] = { a->data[1], a->data[2], a->data[3] };
    double rv[3];
    mat3_vec(R, v, rv);
    r[1] = rv[0];
    r[2] = rv[1];
    r[3] = rv[2];

    /* grade 2: bivector = Hodge dual of a pseudo-vector, so R B R^T acts as
     * R on the dual vector (b23, -b13, b12) — mathematically identical to the
     * 3x3 conjugation loop R B R^T. */
    double bd[3] = { a->data[6], -a->data[5], a->data[4] };
    double rbd[3];
    mat3_vec(R, bd, rbd);
    r[4] = rbd[2];
    r[5] = -rbd[1];
    r[6] = rbd[0];

    /* grade 3: pseudoscalar -> det(R) * pseudoscalar */
    r[7] = det3(R) * a->data[7];

    memcpy(out->data, r, sizeof r);
}

void lepaute_clifford_pool(const lepaute_multivector_t* batch, int n,
                           lepaute_multivector_t* pooled)
{
    if (!pooled) return;
    memset(pooled->data, 0, sizeof pooled->data);
    if (!batch || n <= 0) return;

    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 8; ++k) pooled->data[k] += batch[i].data[k];
    }
    double inv_n = 1.0 / (double)n;
    for (int k = 0; k < 8; ++k) pooled->data[k] *= inv_n;
}

double lepaute_clifford_chirality(const lepaute_multivector_t* batch, int n)
{
    if (!batch || n <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += batch[i].data[7];
    return s / (double)n;
}

/* =====================================================================
 * 1. Lie groupoid / algebroid
 * ===================================================================== */

void lepaute_groupoid_init(lepaute_groupoid_t* G)
{
    if (!G) return;
    memset(G, 0, sizeof *G);
}

int lepaute_groupoid_add_object(lepaute_groupoid_t* G,
                                const lepaute_se3_t* anchor, double weight)
{
    if (!G || !anchor) return -1;
    if (G->n_objects < 0 || G->n_objects >= LEPAUTE_MAX_GROUPOID_OBJECTS) return -1;
    int idx = G->n_objects;
    G->objects[idx].anchor = *anchor;
    G->objects[idx].weight = weight;
    G->n_objects = idx + 1;
    return idx;
}

static int groupoid_has_arrow(const lepaute_groupoid_t* G, int src, int dst)
{
    for (int i = 0; i < G->n_arrows; ++i) {
        if (G->arrows[i].src == src && G->arrows[i].dst == dst) return i;
    }
    return -1;
}

int lepaute_groupoid_add_arrow(lepaute_groupoid_t* G, int src, int dst,
                               const lepaute_se3_t* g, double admissibility)
{
    if (!G || !g) return -1;
    if (src < 0 || dst < 0 || src >= G->n_objects || dst >= G->n_objects) return -1;
    if (admissibility < 0.0 || admissibility > 1.0) return -1;
    if (G->n_arrows < 0 || G->n_arrows >= LEPAUTE_MAX_GROUPOID_OBJECTS) return -1;
    if (groupoid_has_arrow(G, src, dst) >= 0) return -1;

    int idx = G->n_arrows;
    G->arrows[idx].src = src;
    G->arrows[idx].dst = dst;
    G->arrows[idx].g = *g;
    G->arrows[idx].admissibility = admissibility;
    G->n_arrows = idx + 1;
    return idx;
}

int lepaute_groupoid_identity(const lepaute_groupoid_t* G, int obj,
                              lepaute_se3_t* id_out)
{
    if (!G || !id_out) return -1;
    if (obj < 0 || obj >= G->n_objects) return -1;
    lepaute_se3_identity(id_out);
    return 0;
}

int lepaute_groupoid_inverse(const lepaute_groupoid_t* G, int arrow,
                             lepaute_se3_t* inv_out, int* inv_src,
                             int* inv_dst)
{
    if (!G || !inv_out || !inv_src || !inv_dst) return -1;
    if (arrow < 0 || arrow >= G->n_arrows) return -1;
    lepaute_se3_inv(&G->arrows[arrow].g, inv_out);
    *inv_src = G->arrows[arrow].dst;
    *inv_dst = G->arrows[arrow].src;
    return 0;
}

int lepaute_groupoid_compose(const lepaute_groupoid_t* G, int arrow_a,
                             int arrow_b, lepaute_se3_t* g_out,
                             double* admissibility_out)
{
    if (!G || !g_out) return -1;
    if (arrow_a < 0 || arrow_a >= G->n_arrows) return -1;
    if (arrow_b < 0 || arrow_b >= G->n_arrows) return -1;
    if (G->arrows[arrow_a].dst != G->arrows[arrow_b].src) return -1;

    lepaute_se3_mul(&G->arrows[arrow_a].g, &G->arrows[arrow_b].g, g_out);
    if (admissibility_out) {
        *admissibility_out = G->arrows[arrow_a].admissibility
                           * G->arrows[arrow_b].admissibility;
    }
    return 0;
}

int lepaute_groupoid_act_feature(const lepaute_groupoid_t* G, int src, int dst,
                                 const double feat[3], double out[3],
                                 double* weight_out)
{
    if (!G || !feat || !out) return -1;
    if (src < 0 || dst < 0 || src >= G->n_objects || dst >= G->n_objects) return -1;

    for (int i = 0; i < G->n_arrows; ++i) {
        if (G->arrows[i].src != src || G->arrows[i].dst != dst) continue;
        if (G->arrows[i].admissibility <= 0.0) continue;

        double R[9];
        const double* g = G->arrows[i].g.data;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) R[r * 3 + c] = g[r * 4 + c];
        mat3_vec(R, feat, out);

        if (weight_out) {
            *weight_out = G->arrows[i].admissibility
                        * G->objects[src].weight
                        * G->objects[dst].weight;
        }
        return 0;
    }
    return -1;
}

int lepaute_algebroid_anchor(const lepaute_groupoid_t* G, int src, int dst,
                             const double p[3], double out[3])
{
    if (!G || !p || !out) return -1;
    if (src < 0 || dst < 0 || src >= G->n_objects || dst >= G->n_objects) return -1;

    /* Relative object frame anchor_src^-1 * anchor_dst. */
    lepaute_se3_t asrc_inv, rel;
    lepaute_se3_inv(&G->objects[src].anchor, &asrc_inv);
    lepaute_se3_mul(&asrc_inv, &G->objects[dst].anchor, &rel);

    const double* r = rel.data;
    out[0] = r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3];
    out[1] = r[4] * p[0] + r[5] * p[1] + r[6] * p[2] + r[7];
    out[2] = r[8] * p[0] + r[9] * p[1] + r[10] * p[2] + r[11];
    return 0;
}

double lepaute_groupoid_partial_gain(const lepaute_groupoid_t* G)
{
    if (!G || G->n_arrows <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < G->n_arrows; ++i) s += G->arrows[i].admissibility;
    double gain = s / (double)G->n_arrows;
    return clampd(gain, 0.0, 1.0);
}

double lepaute_groupoid_global_leak(const lepaute_groupoid_t* G)
{
    return clampd(1.0 - lepaute_groupoid_partial_gain(G), 0.0, 1.0);
}

/* =====================================================================
 * 3. Flow equivariance
 * ===================================================================== */

void lepaute_flow_propagate(const lepaute_se3_t* T0, const double twist[6],
                            double dt, lepaute_se3_t* T_out)
{
    if (!T0 || !twist || !T_out) return;

    lepaute_tangent_t xi;
    for (int i = 0; i < 6; ++i) xi.data[i] = twist[i] * dt;

    lepaute_se3_t E;
    lepaute_se3_exp(&xi, &E);
    lepaute_se3_mul(T0, &E, T_out);
}

void lepaute_flow_adjoint_twist(const lepaute_se3_t* g, const double twist[6],
                                double out[6])
{
    if (!g || !twist || !out) return;
    double Ad[36];
    lepaute_se3_adjoint(g, Ad);
    double r[6];
    for (int i = 0; i < 6; ++i) {
        double s = 0.0;
        for (int j = 0; j < 6; ++j) s += Ad[i * 6 + j] * twist[j];
        r[i] = s;
    }
    memcpy(out, r, sizeof r);
}

double lepaute_flow_equivariance_residual(const lepaute_se3_t* T0,
                                          const lepaute_se3_t* g,
                                          const double twist[6], double dt)
{
    if (!T0 || !g || !twist) return 0.0;

    /* lepaute_flow_propagate is the flow of a LEFT-invariant vector field
     * (body-frame twist): phi_t(T) = T exp(twist dt).  A left group action
     * therefore commutes with it exactly -- and with the SAME generator,
     * because the twist already lives in the local frame:
     *
     *     g * phi_t(T0) = phi_t(g * T0).
     *
     * The Ad_g transport belongs to the SPATIAL-frame picture of the same
     * one-parameter subgroup and is exposed separately by
     * lepaute_flow_adjoint_twist (tested through Ad_{AB} = Ad_A Ad_B and
     * exp(Ad_g xi) = g exp(xi) g^-1).  Measuring the residual with a
     * space-frame generator would compare two different flows, so this
     * function is the numerical consistency check of the body-frame flow:
     * it must be ~1e-15. */
    lepaute_tangent_t xi;
    for (int i = 0; i < 6; ++i) xi.data[i] = twist[i] * dt;

    lepaute_se3_t E, flow_T0, lhs, gT0, rhs;
    lepaute_se3_exp(&xi, &E);

    lepaute_se3_mul(T0, &E, &flow_T0);
    lepaute_se3_mul(g, &flow_T0, &lhs);
    lepaute_se3_mul(g, T0, &gT0);
    lepaute_se3_mul(&gT0, &E, &rhs);

    return frob4_diff(lhs.data, rhs.data);
}

void lepaute_flow_equivariant_update(const lepaute_se3_t* T0,
                                     const double twist[6], double dt,
                                     const lepaute_se3_t* T_obs,
                                     double alpha, lepaute_se3_t* T_out)
{
    if (!T0 || !twist || !T_obs || !T_out) return;

    lepaute_se3_t T_pred, T_pred_inv, delta;
    lepaute_flow_propagate(T0, twist, dt, &T_pred);
    lepaute_se3_inv(&T_pred, &T_pred_inv);
    lepaute_se3_mul(&T_pred_inv, T_obs, &delta);

    lepaute_tangent_t xi;
    lepaute_se3_log(&delta, &xi);
    for (int i = 0; i < 6; ++i) xi.data[i] *= alpha;

    lepaute_se3_t E;
    lepaute_se3_exp(&xi, &E);
    lepaute_se3_mul(&T_pred, &E, T_out);
}

/* =====================================================================
 * 2. Soft (tunable) equivariance
 * ===================================================================== */

void lepaute_soft_equivariance_blend(const double* raw,
                                     const double* equivariant, int dim,
                                     double alpha, double* out)
{
    if (!raw || !equivariant || !out || dim <= 0) return;
    for (int i = 0; i < dim; ++i) {
        out[i] = (1.0 - alpha) * raw[i] + alpha * equivariant[i];
    }
}

double lepaute_soft_equivariance_bound(double alpha, double b,
                                       double lipschitz)
{
    return fabs(alpha) * b * lipschitz;
}

/* ---- Jacobi workspace for the commutant projection -------------------
 * The projection needs the eigendecomposition of the n^2 x n^2 matrix
 * S = M^T M with M = I (x) G - G^T (x) I.  n is capped at 8 (64x64).
 * This is the only mutable file-scope state in this translation unit: it is
 * single-writer scratch, so lepaute_soft_equivariance_project is not
 * re-entrant, but all other kernels are. */
#define LEPAUTE_JACOBI_MAX_DIM 64

static double s_jac_m[LEPAUTE_JACOBI_MAX_DIM][LEPAUTE_JACOBI_MAX_DIM];
static double s_jac_s[LEPAUTE_JACOBI_MAX_DIM][LEPAUTE_JACOBI_MAX_DIM];
static double s_jac_eig[LEPAUTE_JACOBI_MAX_DIM];
static double s_jac_w[LEPAUTE_JACOBI_MAX_DIM];
static double s_jac_proj[LEPAUTE_JACOBI_MAX_DIM];

/* Cyclic Jacobi eigendecomposition of the symmetric matrix A (m x m,
 * row-major, modified in place -> diagonal holds eigenvalues).  The
 * eigenvectors are accumulated in V (initialised to I). */
static void jacobi_sym(double A[LEPAUTE_JACOBI_MAX_DIM][LEPAUTE_JACOBI_MAX_DIM],
                       double V[LEPAUTE_JACOBI_MAX_DIM][LEPAUTE_JACOBI_MAX_DIM],
                       int m)
{
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) V[i][j] = (i == j) ? 1.0 : 0.0;
    }

    for (int sweep = 0; sweep < 30; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (int p = 0; p < m; ++p) {
            diag += A[p][p] * A[p][p];
            for (int q = p + 1; q < m; ++q) off += A[p][q] * A[p][q];
        }
        if (sqrt(off) < 1e-16 * (sqrt(diag) + 1e-300)) break;

        for (int p = 0; p < m - 1; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = A[p][q];
                if (fabs(apq) < 1e-300) continue;

                double app = A[p][p];
                double aqq = A[q][q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0)
                         / (fabs(tau) + sqrt(tau * tau + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0);
                double s = t * c;

                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = 0.0;
                A[q][p] = 0.0;

                for (int k = 0; k < m; ++k) {
                    if (k == p || k == q) continue;
                    double akp = A[k][p];
                    double akq = A[k][q];
                    A[k][p] = A[p][k] = c * akp - s * akq;
                    A[k][q] = A[q][k] = s * akp + c * akq;
                }
                for (int k = 0; k < m; ++k) {
                    double vkp = V[k][p];
                    double vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
}

double lepaute_soft_equivariance_project(double* W, int n,
                                         const double* generator, double b)
{
    if (!W || !generator || n <= 0 || n > 8) return 0.0;

    int m = n * n;

    /* M = I (x) G - G^T (x) I, row-major with index (i,j) -> i*n + j.
     * For skew-symmetric generators (the rotation generators) this is
     * exactly the commutator operator: M vec(W) = vec(GW - WG). */
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int p = i * n + j;
            for (int k = 0; k < n; ++k) {
                for (int l = 0; l < n; ++l) {
                    int q = k * n + l;
                    double a = (i == k) ? generator[j * n + l] : 0.0;
                    double c = (j == l) ? generator[k * n + i] : 0.0;
                    s_jac_m[p][q] = a - c;
                }
            }
        }
    }

    /* S = M^T M (n^2 x n^2 symmetric, PSD). */
    for (int p = 0; p < m; ++p) {
        for (int q = 0; q < m; ++q) {
            double sum = 0.0;
            for (int k = 0; k < m; ++k) sum += s_jac_m[k][p] * s_jac_m[k][q];
            s_jac_s[p][q] = sum;
        }
    }

    jacobi_sym(s_jac_s, s_jac_m, m);

    double max_eig = 0.0;
    for (int k = 0; k < m; ++k) {
        s_jac_eig[k] = s_jac_s[k][k];
        double ae = fabs(s_jac_eig[k]);
        if (ae > max_eig) max_eig = ae;
    }

    /* Keep eigen-directions with eigenvalue < b^2 (b = truncation
     * threshold); b = 0 keeps only the exact commutant (numerically zero
     * eigenvalues). */
    double thresh = b * b + 1e-12 * (max_eig + 1.0);

    for (int k = 0; k < m; ++k) s_jac_w[k] = W[k];
    double wnorm_sq = 0.0;
    for (int k = 0; k < m; ++k) wnorm_sq += s_jac_w[k] * s_jac_w[k];

    for (int k = 0; k < m; ++k) s_jac_proj[k] = 0.0;
    for (int k = 0; k < m; ++k) {
        if (s_jac_eig[k] > thresh) continue;
        double dot = 0.0;
        for (int i = 0; i < m; ++i) dot += s_jac_m[i][k] * s_jac_w[i];
        for (int i = 0; i < m; ++i) s_jac_proj[i] += dot * s_jac_m[i][k];
    }

    double diff_sq = 0.0;
    for (int k = 0; k < m; ++k) {
        double d = s_jac_w[k] - s_jac_proj[k];
        diff_sq += d * d;
    }

    for (int k = 0; k < m; ++k) W[k] = s_jac_proj[k];

    double wnorm = sqrt(wnorm_sq);
    return sqrt(diff_sq) / (wnorm + 1e-12);
}

/* =====================================================================
 * 6b. Equivariance-aware structured pruning
 * ===================================================================== */

int lepaute_equivariant_prune_mask(const double* importance, int n_groups,
                                   int group_size, double target_ratio,
                                   int* mask_out)
{
    if (!importance || !mask_out || n_groups <= 0 || group_size <= 0) return -1;

    target_ratio = clampd(target_ratio, 0.0, 1.0);

    /* ceil((1 - ratio) * n), robust against 0.7 * 10 = 7.0000000000000001. */
    double keep_f = (1.0 - target_ratio) * (double)n_groups;
    int keep = (int)ceil(keep_f - 1e-9);
    if (keep < 0) keep = 0;
    if (keep > n_groups) keep = n_groups;

    for (int i = 0; i < n_groups; ++i) mask_out[i] = 0;

    /* Deterministic top-k selection: strictly-greater comparison keeps the
     * lowest group index on ties. */
    for (int r = 0; r < keep; ++r) {
        int best = -1;
        for (int i = 0; i < n_groups; ++i) {
            if (mask_out[i]) continue;
            if (best < 0 || importance[i] > importance[best]) best = i;
        }
        if (best < 0) break;
        mask_out[best] = 1;
    }

    return n_groups - keep;
}
