/*
 * L.E.P.A.U.T.E. real-geometry acceptance tests (GoogleTest).
 *
 * Covers the real-geometry C API in core/include/realgeom.h:
 *   1.1 Sim(3) algebra / adjoint / Flow6D consistency / relative scale
 *   1.2 SO(3) helpers + LieBN (batch normalisation, frozen apply, SPD whitening)
 *   1.3 Clifford Cl(3,0) identities, reverse, grade, rotate, pool, chirality
 *   1.4 Lie groupoid / algebroid axioms, partial composition, anchor, gains
 *   1.5 flow propagation / adjoint transport / equivariance / gated update
 *   1.6 soft equivariance blend, bound, truncated commutant projection
 *   1.7 equivariance-aware structured pruning
 *
 * Numerical gates are the ones stated in the contract (1e-9 / 1e-12).
 */

#include <gtest/gtest.h>

#include "realgeom.h"

#include <cmath>
#include <cstring>

namespace {

constexpr double kPi = 3.14159265358979323846;

/* ---------------------------------------------------------------- */
/* small test-side linear algebra                                    */
/* ---------------------------------------------------------------- */

void mat3_mul(const double* A, const double* B, double* C)
{
    double r[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += A[i * 3 + k] * B[k * 3 + j];
            r[i * 3 + j] = s;
        }
    }
    memcpy(C, r, sizeof r);
}

void mat3_vec(const double* A, const double* v, double* out)
{
    double r[3];
    for (int i = 0; i < 3; ++i)
        r[i] = A[i * 3] * v[0] + A[i * 3 + 1] * v[1] + A[i * 3 + 2] * v[2];
    memcpy(out, r, sizeof r);
}

void mat3_transpose(const double* A, double* At)
{
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) At[i * 3 + j] = A[j * 3 + i];
}

void mat7_mul(const double* A, const double* B, double* C)
{
    double r[49];
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            double s = 0.0;
            for (int k = 0; k < 7; ++k) s += A[i * 7 + k] * B[k * 7 + j];
            r[i * 7 + j] = s;
        }
    }
    memcpy(C, r, sizeof r);
}

void mat2_mul(const double* A, const double* B, double* C)
{
    double r[4];
    r[0] = A[0] * B[0] + A[1] * B[2];
    r[1] = A[0] * B[1] + A[1] * B[3];
    r[2] = A[2] * B[0] + A[3] * B[2];
    r[3] = A[2] * B[1] + A[3] * B[3];
    memcpy(C, r, sizeof r);
}

void normalize3(double v[3])
{
    double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > 0.0) {
        v[0] /= n;
        v[1] /= n;
        v[2] /= n;
    }
}

/* Axis-angle -> rotation matrix using the public SO(3) kernel. */
void rot_axis_angle(const double axis[3], double angle, double R[9])
{
    double a[3] = { axis[0], axis[1], axis[2] };
    normalize3(a);
    double phi[3] = { a[0] * angle, a[1] * angle, a[2] * angle };
    lepaute_so3_exp_matrix(phi, R);
}

lepaute_se3_t make_se3(const double R[9], const double t[3])
{
    lepaute_se3_t T;
    lepaute_se3_identity(&T);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T.data[i * 4 + j] = R[i * 3 + j];
        T.data[i * 4 + 3] = t[i];
    }
    return T;
}

lepaute_se3_t make_se3_exp(const double xi[6])
{
    lepaute_tangent_t tangent;
    for (int i = 0; i < 6; ++i) tangent.data[i] = xi[i];
    lepaute_se3_t T;
    lepaute_se3_exp(&tangent, &T);
    return T;
}

lepaute_sim3_t make_sim3(double s, const double R[9], const double t[3])
{
    lepaute_sim3_t S;
    lepaute_sim3_identity(&S);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) S.data[i * 4 + j] = s * R[i * 3 + j];
        S.data[i * 4 + 3] = t[i];
    }
    return S;
}

lepaute_sim3_t make_sim3_exp(const double xi[7])
{
    lepaute_sim3_tangent_t tangent;
    for (int i = 0; i < 7; ++i) tangent.data[i] = xi[i];
    lepaute_sim3_t S;
    lepaute_sim3_exp(&tangent, &S);
    return S;
}

void sim3_exp_tangent(const double rho[3], const double phi[3], double sigma,
                      lepaute_sim3_t* S)
{
    double xi[7] = { rho[0], rho[1], rho[2], phi[0], phi[1], phi[2], sigma };
    *S = make_sim3_exp(xi);
}

double frob_diff(const double* a, const double* b, int n)
{
    double s = 0.0;
    for (int k = 0; k < n; ++k) {
        double d = a[k] - b[k];
        s += d * d;
    }
    return std::sqrt(s);
}

/* Symmetric 3x3 matrix exponential by Taylor series (test-side reference). */
void sym3_exp_series(const double S[9], double E[9])
{
    double term[9] = { 1.0, 0.0, 0.0,
                       0.0, 1.0, 0.0,
                       0.0, 0.0, 1.0 };
    double sum[9];
    memcpy(sum, term, sizeof sum);
    for (int order = 1; order <= 25; ++order) {
        double next[9];
        mat3_mul(term, S, next);
        for (int k = 0; k < 9; ++k) {
            term[k] = next[k] / (double)order;
            sum[k] += term[k];
        }
    }
    memcpy(E, sum, sizeof sum);
}

/* Matrix product A * exp(S) * A for the SPD whitening checks. */
void sandwich_exp(const double A[9], const double S[9], double out[9])
{
    double E[9], tmp[9];
    sym3_exp_series(S, E);
    mat3_mul(A, E, tmp);
    mat3_mul(tmp, A, out);
}

}  // namespace

#define EXPECT_ARR_NEAR(A, B, N, TOL)                                      \
    do {                                                                   \
        for (int _k = 0; _k < (N); ++_k) {                                 \
            EXPECT_NEAR((A)[_k], (B)[_k], (TOL)) << "index " << _k;        \
        }                                                                  \
    } while (0)

#define EXPECT_MAT_NEAR(A, B, N, TOL) EXPECT_ARR_NEAR(A, B, N, TOL)

/* =====================================================================
 * 1.1 Sim(3)
 * ===================================================================== */

TEST(Sim3Test, IdentityCheck)
{
    lepaute_sim3_t S;
    lepaute_sim3_identity(&S);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            EXPECT_DOUBLE_EQ(S.data[i * 4 + j], (i == j) ? 1.0 : 0.0);
        }
    }
}

TEST(Sim3Test, MulMatchesAffineFormula)
{
    double Ra[9], Rb[9];
    double axis_a[3] = { 0.3, -0.5, 0.8 };
    double axis_b[3] = { -0.2, 0.7, 0.4 };
    rot_axis_angle(axis_a, 0.7, Ra);
    rot_axis_angle(axis_b, -0.4, Rb);

    double t_a[3] = { 0.3, -0.2, 0.5 };
    double t_b[3] = { -0.1, 0.4, 0.2 };

    lepaute_sim3_t A = make_sim3(1.7, Ra, t_a);
    lepaute_sim3_t B = make_sim3(0.6, Rb, t_b);
    lepaute_sim3_t C;
    lepaute_sim3_mul(&A, &B, &C);

    double Rab[9], Ra_tb[3];
    mat3_mul(Ra, Rb, Rab);
    mat3_vec(Ra, t_b, Ra_tb);

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(C.data[i * 4 + j], 1.7 * 0.6 * Rab[i * 3 + j], 1e-12);
        }
        EXPECT_NEAR(C.data[i * 4 + 3], t_a[i] + 1.7 * Ra_tb[i], 1e-12);
    }
    /* bottom row stays [0,0,0,1] */
    EXPECT_DOUBLE_EQ(C.data[12], 0.0);
    EXPECT_DOUBLE_EQ(C.data[13], 0.0);
    EXPECT_DOUBLE_EQ(C.data[14], 0.0);
    EXPECT_DOUBLE_EQ(C.data[15], 1.0);
}

TEST(Sim3Test, InverseRoundTrip)
{
    double R[9];
    double axis[3] = { 1.0, 1.0, -1.0 };
    rot_axis_angle(axis, 0.9, R);
    double t[3] = { 0.5, -0.7, 1.2 };
    lepaute_sim3_t S = make_sim3(1.3, R, t);

    lepaute_sim3_t Sinv, prod;
    lepaute_sim3_inv(&S, &Sinv);
    lepaute_sim3_mul(&S, &Sinv, &prod);

    double I4[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
    EXPECT_LT(frob_diff(prod.data, I4, 16), 1e-12);

    lepaute_sim3_mul(&Sinv, &S, &prod);
    EXPECT_LT(frob_diff(prod.data, I4, 16), 1e-12);
}

namespace {

void expect_sim3_roundtrip(const double rho[3], const double phi[3],
                           double sigma, double tol)
{
    double xi_in[7] = { rho[0], rho[1], rho[2],
                        phi[0], phi[1], phi[2], sigma };
    lepaute_sim3_t S = make_sim3_exp(xi_in);

    lepaute_sim3_tangent_t xi_out;
    lepaute_sim3_log(&S, &xi_out);
    EXPECT_ARR_NEAR(xi_in, xi_out.data, 7, tol);
}

}  // namespace

TEST(Sim3Test, ExpLogRoundTripSmall)
{
    double rho[3] = { 0.01, -0.02, 0.03 };
    double phi[3] = { 1e-5, -2e-5, 3e-5 };
    expect_sim3_roundtrip(rho, phi, 0.01, 1e-9);

    /* tiny phi + tiny |sigma| < 1e-3: exercises the Taylor-moment branch of
     * W(phi, sigma). */
    double rho_tiny[3] = { 0.3, -0.2, 0.1 };
    double phi_tiny[3] = { 1e-6, 2e-6, -1e-6 };
    expect_sim3_roundtrip(rho_tiny, phi_tiny, 1e-5, 1e-9);

    /* sigma exactly 0 (|sigma| < 1e-6 branch of W): exercises the se(3)
     * small-scale limit with a generic rotation. */
    double rho_zero[3] = { 0.2, 0.1, -0.3 };
    double phi_mid[3] = { 0.4, -0.3, 0.5 };
    expect_sim3_roundtrip(rho_zero, phi_mid, 0.0, 1e-9);
}

TEST(Sim3Test, ExpLogRoundTripMedium)
{
    double rho[3] = { 0.3, -0.2, 0.5 };
    double phi[3] = { 0.4, -0.3, 0.6 };
    expect_sim3_roundtrip(rho, phi, -0.5, 1e-9);
}

TEST(Sim3Test, ExpLogRoundTripNearPi)
{
    double axis[3] = { 1.0, 2.0, 3.0 };
    normalize3(axis);

    for (int k = 0; k < 2; ++k) {
        double angle = (k == 0) ? (kPi - 1e-2) : (kPi - 1e-4);
        double phi[3] = { axis[0] * angle, axis[1] * angle, axis[2] * angle };
        double rho[3] = { 0.1, 0.2, -0.1 };
        expect_sim3_roundtrip(rho, phi, 0.3, 1e-9);
    }
}

TEST(Sim3Test, OneParameterSubgroup)
{
    /* exp((t1+t2) xi) == exp(t1 xi) * exp(t2 xi): the exponential of the true
     * 4x4 matrix algebra element is a genuine one-parameter subgroup. */
    const double xis[4][7] = {
        { 0.40, -0.30, 0.50, 0.30, -0.60, 0.20, 0.50 },
        { -0.20, 0.10, 0.05, 1.10, 0.40, -0.70, -0.80 },
        { 0.70, 0.60, -0.40, 0.05, -0.02, 0.03, 1.20 },
        { 0.20, -0.40, 0.30, 0.90, -0.50, 0.60, 0.00 },
    };
    const double t1s[4] = { 0.70, -0.35, 1.00, 0.90 };
    const double t2s[4] = { -0.40, 0.85, -0.60, -0.900001 };

    for (int c = 0; c < 4; ++c) {
        double a[7], b[7], sum[7];
        for (int i = 0; i < 7; ++i) {
            a[i]   = t1s[c] * xis[c][i];
            b[i]   = t2s[c] * xis[c][i];
            sum[i] = (t1s[c] + t2s[c]) * xis[c][i];
        }
        lepaute_sim3_t S_sum = make_sim3_exp(sum);
        lepaute_sim3_t S1 = make_sim3_exp(a);
        lepaute_sim3_t S2 = make_sim3_exp(b);
        lepaute_sim3_t S_prod;
        lepaute_sim3_mul(&S1, &S2, &S_prod);
        EXPECT_LT(frob_diff(S_sum.data, S_prod.data, 16), 1e-10)
            << "one-parameter subgroup case " << c;
    }
}

TEST(Sim3Test, ConjugationMatchesExponential)
{
    /* exp(Ad_S xi) == S exp(xi) S^-1 -- exact because lepaute_sim3_exp is the
     * true matrix exponential of xi^ = [[sigma I + [phi]_x, rho], [0, 0]]. */
    const double S_tangents[3][7] = {
        { 0.30, -0.20, 0.40, 0.50, -0.30, 0.20, 0.40 },
        { -0.50, 0.30, 0.10, 1.20, 0.60, -0.90, -1.30 },
        { 0.10, 0.20, -0.30, 0.05, -0.10, 0.15, 0.00 },
    };
    const double xi_list[3][7] = {
        { 0.40, -0.10, 0.20, 0.30, 0.50, -0.20, 0.60 },
        { -0.20, 0.30, 0.10, 0.80, -0.40, 0.30, -0.70 },
        { 0.60, 0.50, -0.40, 0.02, 0.01, -0.03, 1.40 },
    };

    for (int c = 0; c < 3; ++c) {
        lepaute_sim3_t S = make_sim3_exp(S_tangents[c]);
        double Ad[49];
        lepaute_sim3_adjoint(&S, Ad);

        double Ad_xi[7];
        for (int i = 0; i < 7; ++i) {
            double acc = 0.0;
            for (int j = 0; j < 7; ++j) acc += Ad[i * 7 + j] * xi_list[c][j];
            Ad_xi[i] = acc;
        }

        lepaute_sim3_t lhs = make_sim3_exp(Ad_xi);
        lepaute_sim3_t X = make_sim3_exp(xi_list[c]);
        lepaute_sim3_t Sinv, tmp, rhs;
        lepaute_sim3_inv(&S, &Sinv);
        lepaute_sim3_mul(&S, &X, &tmp);
        lepaute_sim3_mul(&tmp, &Sinv, &rhs);

        EXPECT_LT(frob_diff(lhs.data, rhs.data, 16), 1e-10)
            << "conjugation case " << c;
    }
}

TEST(Sim3Test, ExpLogRoundTripLargeSigma)
{
    /* |sigma| in [0.5, 2] with mixed phi (including a near-pi rotation). */
    double axis[3] = { 1.0, -2.0, 2.0 };
    normalize3(axis);

    double rho0[3] = { 0.4, -0.3, 0.8 };
    double phi0[3] = { 0.9, -0.7, 1.2 };
    expect_sim3_roundtrip(rho0, phi0, 1.7, 1e-9);

    double rho1[3] = { -0.5, 0.2, 0.1 };
    double phi1[3] = { axis[0] * (kPi - 1e-3), axis[1] * (kPi - 1e-3),
                       axis[2] * (kPi - 1e-3) };
    expect_sim3_roundtrip(rho1, phi1, -1.4, 1e-9);

    double rho2[3] = { 0.2, 0.3, -0.6 };
    double phi2[3] = { -0.8, 1.1, 0.4 };
    expect_sim3_roundtrip(rho2, phi2, 0.55, 1e-9);

    double rho3[3] = { 0.7, -0.4, 0.2 };
    double phi3[3] = { 2.5, 0.5, -0.5 };
    expect_sim3_roundtrip(rho3, phi3, -1.9, 1e-9);
}

TEST(Sim3Test, AdjointIsHomomorphism)
{
    double Ra[9], Rb[9];
    double axis_a[3] = { 0.2, 0.9, -0.4 };
    double axis_b[3] = { -0.6, 0.1, 0.8 };
    rot_axis_angle(axis_a, 0.6, Ra);
    rot_axis_angle(axis_b, -0.5, Rb);
    double t_a[3] = { 0.4, -0.3, 0.2 };
    double t_b[3] = { -0.2, 0.5, 0.1 };

    lepaute_sim3_t A = make_sim3(1.4, Ra, t_a);
    lepaute_sim3_t B = make_sim3(0.7, Rb, t_b);
    lepaute_sim3_t AB;
    lepaute_sim3_mul(&A, &B, &AB);

    double Ad_A[49], Ad_B[49], Ad_AB[49], lhs[49];
    lepaute_sim3_adjoint(&A, Ad_A);
    lepaute_sim3_adjoint(&B, Ad_B);
    lepaute_sim3_adjoint(&AB, Ad_AB);
    mat7_mul(Ad_A, Ad_B, lhs);

    EXPECT_LT(frob_diff(Ad_AB, lhs, 49), 1e-12);
}

TEST(Sim3Test, AdjointClosedFormAndDerivative)
{
    /* The 7x7 adjoint is the Lie-algebra adjoint
     * ( rho' = s R rho + [t]_x R phi - t sigma, phi' = R phi, sigma' = sigma ).
     * It equals the derivative of conjugation at the identity,
     * log(S exp(eps xi) S^-1)/eps -> Ad_S xi (checked below); with the TRUE
     * 4x4 matrix exponential the finite identity
     * exp(Ad_S xi) = S exp(xi) S^-1 also holds exactly and is covered by
     * Sim3Test.ConjugationMatchesExponential. */
    double R[9];
    double axis[3] = { 0.5, -0.3, 0.2 };
    rot_axis_angle(axis, 0.8, R);
    double t[3] = { 0.3, 0.4, -0.5 };
    double s_scale = 1.6;
    lepaute_sim3_t S = make_sim3(s_scale, R, t);

    double xi[7] = { 0.10, -0.20, 0.30, 0.20, -0.10, 0.15, 0.05 };
    double Ad[49];
    lepaute_sim3_adjoint(&S, Ad);

    /* explicit closed form, row by row */
    double Rphi[3], t_cross_Rphi[3];
    mat3_vec(R, &xi[3], Rphi);
    double t_hat[9];
    lepaute_skew_symmetric(t, t_hat);
    mat3_vec(t_hat, Rphi, t_cross_Rphi);
    double Rrho[3];
    mat3_vec(R, xi, Rrho);
    double expected[7];
    for (int a = 0; a < 3; ++a) {
        expected[a] = s_scale * Rrho[a] + t_cross_Rphi[a] - t[a] * xi[6];
        expected[3 + a] = Rphi[a];
    }
    expected[6] = xi[6];

    double Ad_xi[7];
    for (int i = 0; i < 7; ++i) {
        double acc = 0.0;
        for (int j = 0; j < 7; ++j) acc += Ad[i * 7 + j] * xi[j];
        Ad_xi[i] = acc;
    }
    EXPECT_ARR_NEAR(Ad_xi, expected, 7, 1e-12);

    /* derivative check: central difference of conjugation at the identity */
    const double eps = 1e-6;
    double d_plus[7], d_minus[7];
    lepaute_sim3_t Sinv;
    lepaute_sim3_inv(&S, &Sinv);
    for (int side = 0; side < 2; ++side) {
        double sign = (side == 0) ? 1.0 : -1.0;
        double scaled[7];
        for (int i = 0; i < 7; ++i) scaled[i] = sign * eps * xi[i];
        lepaute_sim3_t Xi = make_sim3_exp(scaled);
        lepaute_sim3_t tmp, conj;
        lepaute_sim3_mul(&S, &Xi, &tmp);
        lepaute_sim3_mul(&tmp, &Sinv, &conj);
        lepaute_sim3_tangent_t log_conj;
        lepaute_sim3_log(&conj, &log_conj);
        for (int i = 0; i < 7; ++i) {
            double d = log_conj.data[i] / (sign * eps);
            if (side == 0) d_plus[i] = d;
            else d_minus[i] = d;
        }
    }
    double num[7];
    for (int i = 0; i < 7; ++i) num[i] = 0.5 * (d_plus[i] + d_minus[i]);
    EXPECT_ARR_NEAR(num, Ad_xi, 7, 1e-7);
}

TEST(Sim3Test, ConsistencyResidualTrueAndCorrupted)
{
    double rho_a[3] = { 0.2, -0.1, 0.4 };
    double phi_a[3] = { 0.1, 0.3, -0.2 };
    double rho_b[3] = { -0.3, 0.2, 0.1 };
    double phi_b[3] = { -0.2, 0.1, 0.25 };

    lepaute_sim3_t A, B, AB;
    sim3_exp_tangent(rho_a, phi_a, 0.2, &A);
    sim3_exp_tangent(rho_b, phi_b, -0.3, &B);
    lepaute_sim3_mul(&A, &B, &AB);

    double out[3];
    double res = lepaute_sim3_consistency_residual(&A, &B, &AB, out);
    EXPECT_LT(out[0], 1e-12);
    EXPECT_LT(out[1], 1e-12);
    EXPECT_LT(out[2], 1e-12);
    EXPECT_LT(res, 1e-12);

    double expected_max = out[0];
    if (out[1] > expected_max) expected_max = out[1];
    if (out[2] > expected_max) expected_max = out[2];
    EXPECT_DOUBLE_EQ(res, expected_max);

    /* corrupt the composition: the composability residual must fire. */
    lepaute_sim3_t AB_bad = AB;
    AB_bad.data[3] += 0.4;
    double out_bad[3];
    double res_bad = lepaute_sim3_consistency_residual(&A, &B, &AB_bad, out_bad);
    EXPECT_NEAR(out_bad[0], 0.1, 1e-12);
    EXPECT_GT(res_bad, 1e-3);

    /* out[2] now measures the SO(3) structure ||A3 A3^T / sc^2 - I||_F / 3, so
     * a non-rigid (anisotropically corrupted) rotation block must be caught. */
    lepaute_sim3_t A_bad = A;
    A_bad.data[0] *= 1.2;
    double out_rot[3];
    (void)lepaute_sim3_consistency_residual(&A_bad, &B, &AB, out_rot);
    EXPECT_GT(out_rot[2], 1e-2);

    /* NULL out[] is allowed. */
    EXPECT_LT(lepaute_sim3_consistency_residual(&A, &B, &AB, nullptr), 1e-12);
}

TEST(Sim3Test, ScaleFromToSe3AndRelativeScale)
{
    double R[9];
    double axis[3] = { 0.0, 0.0, 1.0 };
    rot_axis_angle(axis, 0.5, R);
    double t[3] = { 1.0, 2.0, 3.0 };
    double scale = 2.5;

    lepaute_se3_t T = make_se3(R, t);
    lepaute_sim3_t S;
    lepaute_sim3_from_se3(&T, scale, &S);
    EXPECT_NEAR(lepaute_sim3_scale(&S), scale, 1e-12);

    lepaute_se3_t T_back;
    double scale_back = 0.0;
    lepaute_sim3_to_se3(&S, &T_back, &scale_back);
    EXPECT_NEAR(scale_back, scale, 1e-12);
    EXPECT_LT(frob_diff(T.data, T_back.data, 16), 1e-12);

    /* relative log-scale */
    double rho_zero[3] = { 0.0, 0.0, 0.0 };
    double phi_zero[3] = { 0.0, 0.0, 0.0 };
    lepaute_sim3_t A, B;
    sim3_exp_tangent(rho_zero, phi_zero, 0.2, &A);
    sim3_exp_tangent(rho_zero, phi_zero, -0.3, &B);
    EXPECT_NEAR(lepaute_sim3_relative_scale(&A, &B), 0.5, 1e-12);
    EXPECT_LT(std::fabs(lepaute_sim3_relative_scale(&A, &A)), 1e-12);
}

/* =====================================================================
 * 1.2 SO(3) helpers
 * ===================================================================== */

TEST(So3Test, ExpLogRoundTrip)
{
    const double phis[5][3] = {
        { 1e-8, -1e-8, 2e-8 },
        { 0.01, -0.02, 0.03 },
        { 0.4, -0.3, 0.6 },
        { 2.0, -1.0, 0.5 },
        { 0.0, 0.0, 0.0 },
    };
    for (int n = 0; n < 5; ++n) {
        double R[9], phi_out[3];
        lepaute_so3_exp_matrix(phis[n], R);
        lepaute_so3_log_matrix(R, phi_out);
        EXPECT_ARR_NEAR(phis[n], phi_out, 3, 1e-9);
    }

    /* near-pi and exactly pi (matrix round-trip: the axis sign at exactly pi
     * is not observable, but exp(log(R)) must reproduce R). */
    double axis[3] = { 1.0, -2.0, 3.0 };
    normalize3(axis);
    for (int k = 0; k < 2; ++k) {
        double angle = (k == 0) ? (kPi - 1e-4) : kPi;
        double phi[3] = { axis[0] * angle, axis[1] * angle, axis[2] * angle };
        double R[9], R2[9], phi_out[3];
        lepaute_so3_exp_matrix(phi, R);
        lepaute_so3_log_matrix(R, phi_out);
        lepaute_so3_exp_matrix(phi_out, R2);
        EXPECT_LT(frob_diff(R, R2, 9), 1e-9);
    }
}

TEST(So3Test, KarcherMean)
{
    double phi0[3] = { 0.3, -0.2, 0.1 };
    double R0[9];
    lepaute_so3_exp_matrix(phi0, R0);

    double d[3] = { 0.05, 0.02, -0.03 };
    double Rd[9], Rd_inv[9], R1[9], R2[9];
    lepaute_so3_exp_matrix(d, Rd);
    for (int k = 0; k < 3; ++k) d[k] = -d[k];
    lepaute_so3_exp_matrix(d, Rd_inv);
    mat3_mul(R0, Rd, R1);
    mat3_mul(R0, Rd_inv, R2);

    double batch[27];
    memcpy(&batch[0], R1, sizeof R1);  /* start from a non-mean element */
    memcpy(&batch[9], R2, sizeof R2);
    memcpy(&batch[18], R0, sizeof R0);

    double mean[9];
    ASSERT_EQ(lepaute_so3_mean(batch, 3, mean), 0);
    EXPECT_LT(frob_diff(mean, R0, 9), 1e-10);

    /* the mean is orthonormal */
    double mt[9], mtm[9];
    mat3_transpose(mean, mt);
    mat3_mul(mt, mean, mtm);
    double I3[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    EXPECT_LT(frob_diff(mtm, I3, 9), 1e-12);

    EXPECT_EQ(lepaute_so3_mean(nullptr, 3, mean), -1);
    EXPECT_EQ(lepaute_so3_mean(batch, 0, mean), -1);
}

TEST(So3Test, GeodesicDistance)
{
    double R0[9];
    double phi0[3] = { 0.2, -0.4, 0.3 };
    lepaute_so3_exp_matrix(phi0, R0);

    const double phis[4][3] = {
        { 0.0, 0.0, 0.0 },
        { 0.1, -0.2, 0.3 },
        { 1.5, 0.5, -0.5 },
        { 2.0, -1.0, 1.5 },
    };
    for (int n = 0; n < 4; ++n) {
        double E[9], R1[9];
        lepaute_so3_exp_matrix(phis[n], E);
        mat3_mul(R0, E, R1);
        double expected = std::sqrt(phis[n][0] * phis[n][0]
                                  + phis[n][1] * phis[n][1]
                                  + phis[n][2] * phis[n][2]);
        EXPECT_NEAR(lepaute_so3_geodesic_distance(R0, R1), expected, 1e-9);
        EXPECT_NEAR(lepaute_so3_geodesic_distance(R1, R0), expected, 1e-9);
    }
    EXPECT_NEAR(lepaute_so3_geodesic_distance(R0, R0), 0.0, 1e-12);

    /* near pi: the atan2 form must still resolve it. */
    double axis[3] = { 1.0, 2.0, 3.0 };
    normalize3(axis);
    double phi_near[3] = { axis[0] * (kPi - 1e-4), axis[1] * (kPi - 1e-4),
                           axis[2] * (kPi - 1e-4) };
    double E[9], R1[9];
    lepaute_so3_exp_matrix(phi_near, E);
    mat3_mul(R0, E, R1);
    EXPECT_NEAR(lepaute_so3_geodesic_distance(R0, R1), kPi - 1e-4, 1e-9);
}

/* =====================================================================
 * 1.2 LieBN
 * ===================================================================== */

namespace {

/* Tangent perturbations with sum_i delta_i = 0, so that
 * {Rbar exp(delta_i)} has Rbar as its Karcher mean. */
const double kDeltas[5][3] = {
    { 0.15, 0.05, -0.10 },
    { -0.10, 0.20, 0.05 },
    { 0.05, -0.15, 0.10 },
    { -0.20, 0.10, 0.15 },
    { 0.10, -0.20, -0.20 },
};

void make_liebn_batch(const double Rbar[9], const double deltas[5][3],
                      double* batch)
{
    for (int i = 0; i < 5; ++i) {
        double E[9], R[9];
        lepaute_so3_exp_matrix(deltas[i], E);
        mat3_mul(Rbar, E, R);
        memcpy(&batch[i * 9], R, sizeof R);
    }
}

}  // namespace

TEST(LieBNTest, NormalizeBatchMeanAndUnitVariance)
{
    double phi0[3] = { 0.2, -0.1, 0.3 };
    double Rbar[9];
    lepaute_so3_exp_matrix(phi0, Rbar);

    double original[45], batch[45];
    make_liebn_batch(Rbar, kDeltas, original);
    memcpy(batch, original, sizeof batch);

    /* sanity: the constructed base rotation is the batch Karcher mean, hence
     * the frame the normalisation uses. */
    double input_mean[9];
    ASSERT_EQ(lepaute_so3_mean(original, 5, input_mean), 0);
    EXPECT_LT(frob_diff(input_mean, Rbar, 9), 1e-12);

    ASSERT_EQ(lepaute_liebn_so3_normalize(batch, 5, 1e-9, nullptr), 0);

    /* Normalised tangent residuals about the normalisation frame must have
     * zero mean (batch mean == identity in the tangent space) and unit
     * per-axis variance.  (The Karcher mean of the normalised batch itself
     * is not required to be the frame: unit variance makes the batch wide,
     * where the Karcher mean need not be unique.) */
    double Rbar_t[9];
    mat3_transpose(Rbar, Rbar_t);

    double sum[3] = { 0, 0, 0 }, sumsq[3] = { 0, 0, 0 };
    for (int i = 0; i < 5; ++i) {
        double M[9], phi[3];
        mat3_mul(Rbar_t, &batch[i * 9], M);
        lepaute_so3_log_matrix(M, phi);
        for (int a = 0; a < 3; ++a) {
            sum[a] += phi[a];
            sumsq[a] += phi[a] * phi[a];
        }
    }
    for (int a = 0; a < 3; ++a) {
        double mu = sum[a] / 5.0;
        double var = sumsq[a] / 5.0 - mu * mu;
        EXPECT_NEAR(mu, 0.0, 1e-9);
        EXPECT_NEAR(var, 1.0, 1e-6);
    }

    /* the mean residual rotation is the identity */
    double mean_phi[3] = { sum[0] / 5.0, sum[1] / 5.0, sum[2] / 5.0 };
    double mean_rotation[9];
    lepaute_so3_exp_matrix(mean_phi, mean_rotation);
    double I3[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    EXPECT_LT(frob_diff(mean_rotation, I3, 9), 1e-9);

    EXPECT_EQ(lepaute_liebn_so3_normalize(batch, 0, 1e-9, nullptr), -1);
}

TEST(LieBNTest, FrozenApplyConsistency)
{
    double phi0[3] = { 0.2, -0.1, 0.3 };
    double Rbar[9];
    lepaute_so3_exp_matrix(phi0, Rbar);

    double original[45], batch[45];
    make_liebn_batch(Rbar, kDeltas, original);
    memcpy(batch, original, sizeof batch);

    lepaute_liebn_state_t stats;
    lepaute_liebn_init(&stats, 0.1);
    ASSERT_EQ(lepaute_liebn_so3_normalize(batch, 5, 1e-6, &stats), 0);
    EXPECT_EQ(stats.initialized, 1);
    EXPECT_EQ(stats.count, 1);

    /* first observation seeds the running mean/var with the batch values */
    double Rbar_batch[9];
    ASSERT_EQ(lepaute_so3_mean(original, 5, Rbar_batch), 0);
    EXPECT_LT(frob_diff(stats.mean, Rbar_batch, 9), 1e-12);

    /* frozen-statistics inference reproduces the training normalisation */
    double applied[45];
    ASSERT_EQ(lepaute_liebn_so3_apply(original, 5, &stats, applied), 0);
    for (int i = 0; i < 45; ++i) {
        EXPECT_NEAR(applied[i], batch[i], 1e-9) << "entry " << i;
    }

    /* uninitialised stats are rejected */
    lepaute_liebn_state_t empty;
    lepaute_liebn_init(&empty, 0.1);
    EXPECT_EQ(lepaute_liebn_so3_apply(original, 5, &empty, applied), -1);

    /* second batch: running mean follows the geodesic interpolation and the
     * running variance the usual (1-momentum)/momentum blend. */
    double shift[3] = { 0.07, -0.03, 0.05 };
    double shift_R[9], Rbar2[9];
    lepaute_so3_exp_matrix(shift, shift_R);
    mat3_mul(Rbar, shift_R, Rbar2);

    double batch2[45];
    make_liebn_batch(Rbar2, kDeltas, batch2);
    double old_mean[9];
    memcpy(old_mean, stats.mean, sizeof old_mean);
    double var1[3] = { stats.var[0], stats.var[1], stats.var[2] };

    ASSERT_EQ(lepaute_liebn_so3_normalize(batch2, 5, 1e-6, &stats), 0);
    EXPECT_EQ(stats.count, 2);

    double old_mean_t[9], M[9], d[3], E[9], expected_mean[9];
    mat3_transpose(old_mean, old_mean_t);
    mat3_mul(old_mean_t, Rbar2, M);
    lepaute_so3_log_matrix(M, d);
    for (int a = 0; a < 3; ++a) d[a] *= stats.momentum;
    lepaute_so3_exp_matrix(d, E);
    mat3_mul(old_mean, E, expected_mean);
    EXPECT_LT(frob_diff(stats.mean, expected_mean, 9), 1e-12);
    for (int a = 0; a < 3; ++a) {
        EXPECT_NEAR(stats.var[a],
                    0.9 * var1[a] + 0.1 * var1[a], 1e-12);
    }
}

TEST(LieBNTest, SpdAffineInvariantWhitening)
{
    /* C_i = M0^{1/2} exp(S_i) M0^{1/2} with sum(S_i) = 0: the affine-invariant
     * mean is exactly M0 and the whitened matrices are exactly exp(S_i). */
    double M0h[9] = { std::sqrt(2.0), 0.0, 0.0,
                      0.0, 1.0, 0.0,
                      0.0, 0.0, std::sqrt(0.5) };

    double A[9] = { 0.05, 0.01, 0.02,
                    0.01, -0.03, 0.005,
                    0.02, 0.005, 0.02 };
    double B[9] = { -0.04, 0.02, -0.01,
                    0.02, 0.03, 0.015,
                    -0.01, 0.015, -0.01 };
    double S[4][9];
    for (int k = 0; k < 9; ++k) {
        S[0][k] = A[k];
        S[1][k] = -A[k];
        S[2][k] = B[k];
        S[3][k] = -B[k];
    }

    double batch[36];
    for (int i = 0; i < 4; ++i) {
        sandwich_exp(M0h, S[i], &batch[i * 9]);
    }

    ASSERT_EQ(lepaute_liebn_spd_normalize(batch, 4, 1e-6), 0);

    for (int i = 0; i < 4; ++i) {
        double expected[9];
        sym3_exp_series(S[i], expected);
        EXPECT_MAT_NEAR(&batch[i * 9], expected, 9, 1e-9);
        /* symmetric output */
        EXPECT_NEAR(batch[i * 9 + 1], batch[i * 9 + 3], 1e-12);
        EXPECT_NEAR(batch[i * 9 + 2], batch[i * 9 + 6], 1e-12);
        EXPECT_NEAR(batch[i * 9 + 5], batch[i * 9 + 7], 1e-12);
    }

    EXPECT_EQ(lepaute_liebn_spd_normalize(batch, 0, 1e-6), -1);
}

/* =====================================================================
 * 1.3 Clifford Cl(3,0)
 * ===================================================================== */

namespace {

lepaute_multivector_t blade(int idx, double value = 1.0)
{
    lepaute_multivector_t mv;
    lepaute_multivector_zero(&mv);
    mv.data[idx] = value;
    return mv;
}

lepaute_multivector_t random_mv(double seed)
{
    lepaute_multivector_t mv;
    for (int k = 0; k < 8; ++k) {
        mv.data[k] = std::sin(seed + 0.7 * (double)k) * 1.3;
    }
    return mv;
}

}  // namespace

TEST(CliffordTest, BasisIdentities)
{
    lepaute_multivector_t e1 = blade(1), e2 = blade(2), e3 = blade(3);
    lepaute_multivector_t e12 = blade(4), e13 = blade(5), e23 = blade(6);
    lepaute_multivector_t e123 = blade(7);
    lepaute_multivector_t one = blade(0);
    lepaute_multivector_t out;

    lepaute_clifford_product(&e1, &e1, &out);      /* e1 e1 = 1 */
    EXPECT_MAT_NEAR(out.data, one.data, 8, 1e-15);
    lepaute_clifford_product(&e2, &e2, &out);
    EXPECT_MAT_NEAR(out.data, one.data, 8, 1e-15);

    lepaute_clifford_product(&e1, &e2, &out);      /* e1 e2 = e12 */
    EXPECT_MAT_NEAR(out.data, e12.data, 8, 1e-15);
    lepaute_clifford_product(&e2, &e1, &out);      /* e2 e1 = -e12 */
    lepaute_multivector_t neg_e12 = e12;
    neg_e12.data[4] = -1.0;
    EXPECT_MAT_NEAR(out.data, neg_e12.data, 8, 1e-15);

    lepaute_clifford_product(&e12, &e23, &out);    /* e12 e23 = e13 */
    EXPECT_MAT_NEAR(out.data, e13.data, 8, 1e-15);

    lepaute_clifford_product(&e12, &e12, &out);    /* e12^2 = -1 */
    lepaute_multivector_t minus_one = blade(0, -1.0);
    EXPECT_MAT_NEAR(out.data, minus_one.data, 8, 1e-15);

    lepaute_clifford_product(&e123, &e123, &out);  /* e123^2 = -1 */
    EXPECT_MAT_NEAR(out.data, minus_one.data, 8, 1e-15);

    /* e1 e2 e3 = e123 */
    lepaute_multivector_t tmp;
    lepaute_clifford_product(&e1, &e2, &tmp);
    lepaute_clifford_product(&tmp, &e3, &out);
    EXPECT_MAT_NEAR(out.data, e123.data, 8, 1e-15);
}

TEST(CliffordTest, Associativity)
{
    lepaute_multivector_t a = random_mv(0.3);
    lepaute_multivector_t b = random_mv(1.7);
    lepaute_multivector_t c = random_mv(2.9);

    lepaute_multivector_t ab, bc, lhs, rhs;
    lepaute_clifford_product(&a, &b, &ab);
    lepaute_clifford_product(&ab, &c, &lhs);
    lepaute_clifford_product(&b, &c, &bc);
    lepaute_clifford_product(&a, &bc, &rhs);

    EXPECT_LT(frob_diff(lhs.data, rhs.data, 8), 1e-13);
}

TEST(CliffordTest, ReverseGradeNormsPseudoscalar)
{
    lepaute_multivector_t a = random_mv(0.9);
    lepaute_multivector_t rev, g;

    lepaute_clifford_reverse(&a, &rev);
    EXPECT_DOUBLE_EQ(rev.data[0], a.data[0]);
    for (int k = 1; k <= 3; ++k) EXPECT_DOUBLE_EQ(rev.data[k], a.data[k]);
    for (int k = 4; k <= 7; ++k) EXPECT_DOUBLE_EQ(rev.data[k], -a.data[k]);

    /* reverse(e12) = -e12, reverse(e123) = -e123 */
    lepaute_multivector_t e12 = blade(4), e123 = blade(7), e1 = blade(1);
    lepaute_clifford_reverse(&e12, &rev);
    EXPECT_DOUBLE_EQ(rev.data[4], -1.0);
    lepaute_clifford_reverse(&e123, &rev);
    EXPECT_DOUBLE_EQ(rev.data[7], -1.0);
    lepaute_clifford_reverse(&e1, &rev);
    EXPECT_DOUBLE_EQ(rev.data[1], 1.0);

    /* grade extraction and grade norms */
    lepaute_clifford_grade(&a, 1, &g);
    double expected1 = std::sqrt(a.data[1] * a.data[1]
                               + a.data[2] * a.data[2]
                               + a.data[3] * a.data[3]);
    EXPECT_NEAR(lepaute_clifford_grade_norm(&a, 1), expected1, 1e-12);
    EXPECT_DOUBLE_EQ(g.data[1], a.data[1]);
    EXPECT_DOUBLE_EQ(g.data[4], 0.0);

    double sum_sq = 0.0;
    for (int grade = 0; grade <= 3; ++grade) {
        double n = lepaute_clifford_grade_norm(&a, grade);
        sum_sq += n * n;
    }
    double total = 0.0;
    for (int k = 0; k < 8; ++k) total += a.data[k] * a.data[k];
    EXPECT_NEAR(sum_sq, total, 1e-12);

    /* pseudoscalar component */
    EXPECT_DOUBLE_EQ(lepaute_clifford_pseudoscalar(&a), a.data[7]);
}

TEST(CliffordTest, RotateIsAlgebraHomomorphism)
{
    double phi[3] = { 0.4, -0.3, 0.5 };
    double R[9];
    lepaute_so3_exp_matrix(phi, R);

    lepaute_multivector_t a = random_mv(0.2);
    lepaute_multivector_t b = random_mv(1.1);

    lepaute_multivector_t ab, ra, rb, rar_b, rab;
    lepaute_clifford_product(&a, &b, &ab);
    lepaute_clifford_rotate(R, &a, &ra);
    lepaute_clifford_rotate(R, &b, &rb);
    lepaute_clifford_product(&ra, &rb, &rar_b);
    lepaute_clifford_rotate(R, &ab, &rab);
    EXPECT_LT(frob_diff(rar_b.data, rab.data, 8), 1e-12);

    /* grade-1 action is exactly R v */
    double v[3] = { 1.0, -0.5, 0.25 };
    lepaute_multivector_t mv_v;
    lepaute_multivector_vector(v, &mv_v);
    lepaute_multivector_t rotated;
    lepaute_clifford_rotate(R, &mv_v, &rotated);
    double expected_v[3];
    mat3_vec(R, v, expected_v);
    EXPECT_ARR_NEAR(&rotated.data[1], expected_v, 3, 1e-12);
    EXPECT_DOUBLE_EQ(rotated.data[0], 0.0);

    /* proper rotation: pseudoscalar invariant, scalar invariant */
    lepaute_multivector_t e123 = blade(7), one = blade(0, 2.0);
    lepaute_clifford_rotate(R, &e123, &rotated);
    EXPECT_NEAR(rotated.data[7], 1.0, 1e-12);
    lepaute_clifford_rotate(R, &one, &rotated);
    EXPECT_NEAR(rotated.data[0], 2.0, 1e-12);
}

TEST(CliffordTest, PoolAndChirality)
{
    lepaute_multivector_t batch[3];
    lepaute_multivector_zero(&batch[0]);
    batch[0].data[7] = 1.0;                       /* +e123 */
    lepaute_multivector_zero(&batch[1]);
    batch[1].data[0] = 2.0;                       /* 2 */
    batch[1].data[1] = 1.0;                       /* + e1 */
    batch[1].data[2] = 2.0;                       /* + 2 e2 */
    batch[1].data[3] = 3.0;                       /* + 3 e3 */
    lepaute_multivector_zero(&batch[2]);
    batch[2].data[7] = -1.0;                      /* -e123 */

    lepaute_multivector_t pooled;
    lepaute_clifford_pool(batch, 3, &pooled);
    EXPECT_NEAR(pooled.data[0], 2.0 / 3.0, 1e-12);
    EXPECT_NEAR(pooled.data[1], 1.0 / 3.0, 1e-12);
    EXPECT_NEAR(pooled.data[2], 2.0 / 3.0, 1e-12);
    EXPECT_NEAR(pooled.data[3], 1.0, 1e-12);
    EXPECT_NEAR(pooled.data[7], 0.0, 1e-12);      /* achiral batch */
    EXPECT_NEAR(lepaute_clifford_chirality(batch, 3), 0.0, 1e-12);

    /* handed batch */
    lepaute_multivector_t handed[2];
    handed[0] = blade(7);
    handed[1] = blade(7);
    EXPECT_NEAR(lepaute_clifford_chirality(handed, 2), 1.0, 1e-12);

    /* pool keeps every grade */
    lepaute_multivector_t biv[2];
    biv[0] = blade(4);                            /* e12 */
    biv[1] = blade(5);                            /* e13 */
    lepaute_clifford_pool(biv, 2, &pooled);
    EXPECT_NEAR(pooled.data[4], 0.5, 1e-12);
    EXPECT_NEAR(pooled.data[5], 0.5, 1e-12);
    EXPECT_NEAR(lepaute_clifford_grade_norm(&pooled, 2), 0.5 * std::sqrt(2.0),
                1e-12);
}

/* =====================================================================
 * 1.4 Lie groupoid / algebroid
 * ===================================================================== */

namespace {

lepaute_groupoid_t make_two_object_groupoid(double R_arrow[9], double t_arrow[3],
                                            double admissibility)
{
    lepaute_groupoid_t G;
    lepaute_groupoid_init(&G);

    lepaute_se3_t anchor0, anchor1;
    lepaute_se3_identity(&anchor0);
    double R1[9];
    double axis[3] = { 0.0, 0.0, 1.0 };
    rot_axis_angle(axis, 0.5, R1);
    double t1[3] = { 1.0, -2.0, 0.5 };
    anchor1 = make_se3(R1, t1);

    lepaute_groupoid_add_object(&G, &anchor0, 1.0);
    lepaute_groupoid_add_object(&G, &anchor1, 1.0);

    double axis_a[3] = { 0.3, -0.2, 0.9 };
    rot_axis_angle(axis_a, 0.7, R_arrow);
    t_arrow[0] = 0.3;
    t_arrow[1] = -0.4;
    t_arrow[2] = 0.2;
    lepaute_se3_t g = make_se3(R_arrow, t_arrow);
    lepaute_groupoid_add_arrow(&G, 0, 1, &g, admissibility);
    return G;
}

}  // namespace

TEST(GroupoidTest, IdentityAndInverseAxioms)
{
    double R_arrow[9], t_arrow[3];
    lepaute_groupoid_t G = make_two_object_groupoid(R_arrow, t_arrow, 0.8);
    ASSERT_EQ(G.n_objects, 2);
    ASSERT_EQ(G.n_arrows, 1);

    lepaute_se3_t id;
    ASSERT_EQ(lepaute_groupoid_identity(&G, 1, &id), 0);
    double I4[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
    EXPECT_LT(frob_diff(id.data, I4, 16), 1e-15);

    lepaute_se3_t inv;
    int inv_src = -1, inv_dst = -1;
    ASSERT_EQ(lepaute_groupoid_inverse(&G, 0, &inv, &inv_src, &inv_dst), 0);
    EXPECT_EQ(inv_src, 1);   /* endpoints swapped */
    EXPECT_EQ(inv_dst, 0);

    lepaute_se3_t g;
    memcpy(g.data, I4, sizeof I4);
    lepaute_se3_mul(&G.arrows[0].g, &inv, &g);
    EXPECT_LT(frob_diff(g.data, I4, 16), 1e-12);

    EXPECT_EQ(lepaute_groupoid_identity(&G, 2, &id), -1);
    EXPECT_EQ(lepaute_groupoid_identity(&G, -1, &id), -1);
    EXPECT_EQ(lepaute_groupoid_inverse(&G, 1, &inv, &inv_src, &inv_dst), -1);

    /* identity composition: id_x * g = g and g * id_y = g at the SE(3) level */
    lepaute_se3_t id0, composed;
    ASSERT_EQ(lepaute_groupoid_identity(&G, 0, &id0), 0);
    lepaute_se3_mul(&id0, &G.arrows[0].g, &composed);
    EXPECT_LT(frob_diff(composed.data, G.arrows[0].g.data, 16), 1e-15);
    lepaute_se3_t id1;
    ASSERT_EQ(lepaute_groupoid_identity(&G, 1, &id1), 0);
    lepaute_se3_mul(&G.arrows[0].g, &id1, &composed);
    EXPECT_LT(frob_diff(composed.data, G.arrows[0].g.data, 16), 1e-15);
}

TEST(GroupoidTest, PartialCompositionAndAssociativity)
{
    lepaute_groupoid_t G;
    lepaute_groupoid_init(&G);

    lepaute_se3_t anchor;
    lepaute_se3_identity(&anchor);
    for (int i = 0; i < 4; ++i) lepaute_groupoid_add_object(&G, &anchor, 1.0);

    const double admiss[3] = { 0.9, 0.5, 0.25 };
    double Rg[3][9], tg[3][3];
    for (int e = 0; e < 3; ++e) {
        double axis[3] = { 0.2 + 0.1 * e, -0.4, 0.3 };
        rot_axis_angle(axis, 0.3 + 0.2 * e, Rg[e]);
        tg[e][0] = 0.1 * (e + 1);
        tg[e][1] = -0.2 * (e + 1);
        tg[e][2] = 0.05 * (e + 1);
        lepaute_se3_t g = make_se3(Rg[e], tg[e]);
        ASSERT_EQ(lepaute_groupoid_add_arrow(&G, e, e + 1, &g, admiss[e]), e);
    }

    /* duplicate / invalid arrows are rejected */
    lepaute_se3_t dup = make_se3(Rg[0], tg[0]);
    EXPECT_EQ(lepaute_groupoid_add_arrow(&G, 0, 1, &dup, 1.0), -1);
    EXPECT_EQ(lepaute_groupoid_add_arrow(&G, 0, 4, &dup, 1.0), -1);
    EXPECT_EQ(lepaute_groupoid_add_arrow(&G, 0, 2, &dup, 1.5), -1);
    EXPECT_EQ(lepaute_groupoid_add_arrow(&G, 0, 2, &dup, -0.1), -1);

    /* legal composition */
    lepaute_se3_t gab;
    double adm_ab = 0.0;
    ASSERT_EQ(lepaute_groupoid_compose(&G, 0, 1, &gab, &adm_ab), 0);
    EXPECT_NEAR(adm_ab, admiss[0] * admiss[1], 1e-15);
    lepaute_se3_t expected;
    lepaute_se3_mul(&G.arrows[0].g, &G.arrows[1].g, &expected);
    EXPECT_LT(frob_diff(gab.data, expected.data, 16), 1e-12);

    /* illegal composition (dst != src) */
    lepaute_se3_t bad;
    EXPECT_EQ(lepaute_groupoid_compose(&G, 1, 0, &bad, nullptr), -1);
    EXPECT_EQ(lepaute_groupoid_compose(&G, 0, 5, &bad, nullptr), -1);

    /* associativity of a legal triple: (a b) c == a (b c) at the groupoid
     * level, using composed arrows added back into the groupoid. */
    lepaute_se3_t gbc;
    double adm_bc = 0.0;
    ASSERT_EQ(lepaute_groupoid_compose(&G, 1, 2, &gbc, &adm_bc), 0);
    EXPECT_NEAR(adm_bc, admiss[1] * admiss[2], 1e-15);

    ASSERT_EQ(lepaute_groupoid_add_arrow(&G, 0, 2, &gab, adm_ab), 3);
    ASSERT_EQ(lepaute_groupoid_add_arrow(&G, 1, 3, &gbc, adm_bc), 4);

    lepaute_se3_t left_assoc, right_assoc;
    double adm_l = 0.0, adm_r = 0.0;
    ASSERT_EQ(lepaute_groupoid_compose(&G, 3, 2, &left_assoc, &adm_l), 0);
    ASSERT_EQ(lepaute_groupoid_compose(&G, 0, 4, &right_assoc, &adm_r), 0);
    EXPECT_LT(frob_diff(left_assoc.data, right_assoc.data, 16), 1e-12);
    EXPECT_NEAR(adm_l, admiss[0] * admiss[1] * admiss[2], 1e-15);
    EXPECT_NEAR(adm_r, adm_l, 1e-15);
}

TEST(GroupoidTest, ActFeatureAndAlgebroidAnchor)
{
    double R_arrow[9], t_arrow[3];
    lepaute_groupoid_t G = make_two_object_groupoid(R_arrow, t_arrow, 0.8);
    G.objects[0].weight = 1.0;
    G.objects[1].weight = 0.5;

    double feat[3] = { 1.0, 0.0, 0.0 };
    double out[3], weight = 0.0;
    ASSERT_EQ(lepaute_groupoid_act_feature(&G, 0, 1, feat, out, &weight), 0);
    double expected[3];
    mat3_vec(R_arrow, feat, expected);
    EXPECT_ARR_NEAR(out, expected, 3, 1e-12);
    EXPECT_NEAR(weight, 0.8 * 1.0 * 0.5, 1e-12);

    /* no arrow 1 -> 0 */
    EXPECT_EQ(lepaute_groupoid_act_feature(&G, 1, 0, feat, out, &weight), -1);

    /* a non-admissible arrow does not define an action */
    G.arrows[0].admissibility = 0.0;
    EXPECT_EQ(lepaute_groupoid_act_feature(&G, 0, 1, feat, out, &weight), -1);
    G.arrows[0].admissibility = 0.8;

    /* algebroid anchor: M = anchor_src^-1 anchor_dst applied to p */
    double p[3] = { 0.2, -0.3, 1.4 };
    double anchored[3];
    ASSERT_EQ(lepaute_algebroid_anchor(&G, 0, 1, p, anchored), 0);

    lepaute_se3_t inv0, rel;
    lepaute_se3_inv(&G.objects[0].anchor, &inv0);
    lepaute_se3_mul(&inv0, &G.objects[1].anchor, &rel);
    double expected_p[3];
    for (int i = 0; i < 3; ++i) {
        expected_p[i] = rel.data[i * 4 + 0] * p[0]
                      + rel.data[i * 4 + 1] * p[1]
                      + rel.data[i * 4 + 2] * p[2]
                      + rel.data[i * 4 + 3];
    }
    EXPECT_ARR_NEAR(anchored, expected_p, 3, 1e-12);

    EXPECT_EQ(lepaute_algebroid_anchor(&G, 0, 3, p, anchored), -1);
}

TEST(GroupoidTest, PartialGainAndGlobalLeak)
{
    lepaute_groupoid_t G;
    lepaute_groupoid_init(&G);
    EXPECT_DOUBLE_EQ(lepaute_groupoid_partial_gain(&G), 0.0);
    EXPECT_DOUBLE_EQ(lepaute_groupoid_global_leak(&G), 1.0);

    lepaute_se3_t anchor, g;
    lepaute_se3_identity(&anchor);
    lepaute_se3_identity(&g);
    for (int i = 0; i < 3; ++i) lepaute_groupoid_add_object(&G, &anchor, 1.0);
    lepaute_groupoid_add_arrow(&G, 0, 1, &g, 0.5);
    lepaute_groupoid_add_arrow(&G, 1, 2, &g, 1.0);

    EXPECT_NEAR(lepaute_groupoid_partial_gain(&G), 0.75, 1e-15);
    EXPECT_NEAR(lepaute_groupoid_global_leak(&G), 0.25, 1e-15);
    EXPECT_NEAR(lepaute_groupoid_partial_gain(&G)
                + lepaute_groupoid_global_leak(&G), 1.0, 1e-15);
}

/* =====================================================================
 * 1.5 Flow equivariance
 * ===================================================================== */

TEST(FlowTest, PropagateAndAdjointTwist)
{
    double xi0[6] = { 0.3, -0.1, 0.2, 0.1, -0.2, 0.15 };
    lepaute_se3_t T0 = make_se3_exp(xi0);

    double twist[6] = { 0.5, 0.1, -0.2, 0.2, 0.3, -0.1 };
    double dt = 0.05;

    lepaute_se3_t propagated;
    lepaute_flow_propagate(&T0, twist, dt, &propagated);

    double scaled[6];
    for (int i = 0; i < 6; ++i) scaled[i] = twist[i] * dt;
    lepaute_se3_t E = make_se3_exp(scaled);
    lepaute_se3_t expected;
    lepaute_se3_mul(&T0, &E, &expected);
    EXPECT_LT(frob_diff(propagated.data, expected.data, 16), 1e-14);

    /* adjoint transport: out = Ad_g twist */
    double g_xi[6] = { -0.2, 0.4, 0.1, 0.3, 0.1, -0.25 };
    lepaute_se3_t g = make_se3_exp(g_xi);
    double transported[6];
    lepaute_flow_adjoint_twist(&g, twist, transported);

    double Ad[36];
    lepaute_se3_adjoint(&g, Ad);
    double expected_twist[6];
    for (int i = 0; i < 6; ++i) {
        double s = 0.0;
        for (int j = 0; j < 6; ++j) s += Ad[i * 6 + j] * twist[j];
        expected_twist[i] = s;
    }
    EXPECT_ARR_NEAR(transported, expected_twist, 6, 1e-12);
}

TEST(FlowTest, AdjointHomomorphismAndExponential)
{
    double a[6] = { 0.2, -0.1, 0.3, 0.15, -0.25, 0.1 };
    double b[6] = { -0.3, 0.2, 0.1, 0.05, 0.2, -0.15 };
    lepaute_se3_t g1 = make_se3_exp(a);
    lepaute_se3_t g2 = make_se3_exp(b);
    lepaute_se3_t g12;
    lepaute_se3_mul(&g1, &g2, &g12);

    double twist[6] = { 0.4, -0.2, 0.3, 0.1, 0.25, -0.05 };

    double Ad1[36], Ad2[36], Ad12[36];
    lepaute_se3_adjoint(&g1, Ad1);
    lepaute_se3_adjoint(&g2, Ad2);
    lepaute_se3_adjoint(&g12, Ad12);

    double t1[6], t2[6], lhs[6];
    lepaute_flow_adjoint_twist(&g2, twist, t2);
    lepaute_flow_adjoint_twist(&g1, t2, t1);
    lepaute_flow_adjoint_twist(&g12, twist, lhs);
    EXPECT_ARR_NEAR(lhs, t1, 6, 1e-12);

    /* exp(Ad_g xi) = g exp(xi) g^-1 */
    double xi_exp[6] = { 0.1, -0.2, 0.15, 0.2, -0.1, 0.05 };
    lepaute_se3_t ex = make_se3_exp(xi_exp);
    double adj_xi[6];
    lepaute_flow_adjoint_twist(&g1, xi_exp, adj_xi);
    lepaute_se3_t adj_ex = make_se3_exp(adj_xi);

    lepaute_se3_t g1_inv, tmp, conj;
    lepaute_se3_inv(&g1, &g1_inv);
    lepaute_se3_mul(&g1, &ex, &tmp);
    lepaute_se3_mul(&tmp, &g1_inv, &conj);
    EXPECT_LT(frob_diff(adj_ex.data, conj.data, 16), 1e-12);
}

TEST(FlowTest, EquivarianceResidualIsZero)
{
    double xi0[6] = { 0.25, -0.35, 0.1, 0.2, -0.15, 0.05 };
    lepaute_se3_t T0 = make_se3_exp(xi0);

    const double g_xis[3][6] = {
        { -0.4, 0.2, 0.3, 0.1, 0.2, -0.1 },
        { 0.7, -0.1, 0.2, -0.2, 0.05, 0.3 },
        { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    };
    double twist[6] = { 0.5, 0.1, -0.2, 0.2, 0.3, -0.1 };

    for (int k = 0; k < 3; ++k) {
        lepaute_se3_t g = make_se3_exp(g_xis[k]);
        double residual = lepaute_flow_equivariance_residual(&T0, &g, twist, 0.05);
        EXPECT_LT(residual, 1e-12) << "g case " << k;
    }
}

TEST(FlowTest, EquivariantUpdateEndpoints)
{
    double xi0[6] = { 0.2, -0.1, 0.3, 0.05, 0.1, -0.2 };
    lepaute_se3_t T0 = make_se3_exp(xi0);
    double twist[6] = { 0.4, 0.2, -0.1, 0.15, -0.2, 0.05 };
    double dt = 0.1;

    double obs_xi[6] = { -0.3, 0.25, 0.1, -0.1, 0.2, 0.3 };
    lepaute_se3_t T_obs = make_se3_exp(obs_xi);

    lepaute_se3_t T_pred;
    lepaute_flow_propagate(&T0, twist, dt, &T_pred);

    lepaute_se3_t out0, out1, out_half;
    lepaute_flow_equivariant_update(&T0, twist, dt, &T_obs, 0.0, &out0);
    lepaute_flow_equivariant_update(&T0, twist, dt, &T_obs, 1.0, &out1);
    lepaute_flow_equivariant_update(&T0, twist, dt, &T_obs, 0.5, &out_half);

    EXPECT_LT(frob_diff(out0.data, T_pred.data, 16), 1e-12);
    EXPECT_LT(frob_diff(out1.data, T_obs.data, 16), 1e-12);

    /* half way along the geodesic from prediction to observation */
    lepaute_se3_t pred_inv, delta, half_expected;
    lepaute_se3_inv(&T_pred, &pred_inv);
    lepaute_se3_mul(&pred_inv, &T_obs, &delta);
    lepaute_tangent_t half;
    lepaute_se3_log(&delta, &half);
    for (int i = 0; i < 6; ++i) half.data[i] *= 0.5;
    lepaute_se3_t E;
    lepaute_se3_exp(&half, &E);
    lepaute_se3_mul(&T_pred, &E, &half_expected);
    EXPECT_LT(frob_diff(out_half.data, half_expected.data, 16), 1e-12);
}

/* =====================================================================
 * 1.6 Soft (tunable) equivariance
 * ===================================================================== */

TEST(SoftEquivarianceTest, BlendAndBound)
{
    double raw[5] = { 1.0, 2.0, 3.0, -4.0, 5.0 };
    double equiv[5] = { 5.0, 4.0, 3.0, 2.0, 1.0 };
    double out[5];

    lepaute_soft_equivariance_blend(raw, equiv, 5, 0.0, out);
    EXPECT_ARR_NEAR(out, raw, 5, 1e-15);
    lepaute_soft_equivariance_blend(raw, equiv, 5, 1.0, out);
    EXPECT_ARR_NEAR(out, equiv, 5, 1e-15);

    lepaute_soft_equivariance_blend(raw, equiv, 5, 0.25, out);
    for (int i = 0; i < 5; ++i) {
        EXPECT_NEAR(out[i], 0.75 * raw[i] + 0.25 * equiv[i], 1e-15);
    }

    EXPECT_NEAR(lepaute_soft_equivariance_bound(0.5, 0.2, 3.0), 0.3, 1e-15);
    EXPECT_NEAR(lepaute_soft_equivariance_bound(-0.5, 0.2, 3.0), 0.3, 1e-15);
    EXPECT_NEAR(lepaute_soft_equivariance_bound(1.0, 0.0, 7.0), 0.0, 1e-15);
}

TEST(SoftEquivarianceTest, CommutantProjection2D)
{
    /* G = 90-degree rotation generator */
    double G[4] = { 0.0, -1.0, 1.0, 0.0 };
    /* symmetric W: its projection must be (tr W / 2) I */
    double W[4] = { 2.0, 1.0, 1.0, -0.5 };
    double W_orig[4];
    memcpy(W_orig, W, sizeof W);

    double residual = lepaute_soft_equivariance_project(W, 2, G, 0.0);

    double tr = W_orig[0] + W_orig[3];
    double expected[4] = { 0.5 * tr, 0.0, 0.0, 0.5 * tr };
    EXPECT_MAT_NEAR(W, expected, 4, 1e-9);

    /* commutation residual || W_proj G - G W_proj ||_F */
    double WG[4], GW[4];
    mat2_mul(W, G, WG);
    mat2_mul(G, W, GW);
    EXPECT_LT(frob_diff(WG, GW, 4), 1e-9);

    /* returned value is the removed relative energy */
    double w_norm = std::sqrt(W_orig[0] * W_orig[0] + W_orig[1] * W_orig[1]
                            + W_orig[2] * W_orig[2] + W_orig[3] * W_orig[3]);
    double expected_res = frob_diff(W, W_orig, 4) / (w_norm + 1e-12);
    EXPECT_NEAR(residual, expected_res, 1e-9);
}

TEST(SoftEquivarianceTest, CommutantProjection3D)
{
    /* skew-symmetric rotation generator */
    double g[3] = { 0.3, -0.5, 0.8 };
    double G[9];
    lepaute_skew_symmetric(g, G);

    double W[9] = { 1.2, -0.3, 0.7,
                    0.4, 0.9, -1.1,
                    -0.6, 0.2, 0.5 };
    lepaute_soft_equivariance_project(W, 3, G, 0.0);

    double WG[9], GW[9];
    mat3_mul(W, G, WG);
    mat3_mul(G, W, GW);
    EXPECT_LT(frob_diff(WG, GW, 9), 1e-9);

    /* a matrix that already commutes is unchanged (b = 0) */
    double Wc[9] = { 2.0, 0.0, 0.0,
                     0.0, 2.0, 0.0,
                     0.0, 0.0, 2.0 };
    for (int k = 0; k < 9; ++k) Wc[k] += 0.5 * G[k];
    double Wc_orig[9];
    memcpy(Wc_orig, Wc, sizeof Wc);
    double residual_c = lepaute_soft_equivariance_project(Wc, 3, G, 0.0);
    EXPECT_LT(residual_c, 1e-9);
    EXPECT_MAT_NEAR(Wc, Wc_orig, 9, 1e-9);

    /* b above the spectrum -> nothing is truncated */
    double Wb[9] = { 1.2, -0.3, 0.7,
                     0.4, 0.9, -1.1,
                     -0.6, 0.2, 0.5 };
    double Wb_orig[9];
    memcpy(Wb_orig, Wb, sizeof Wb);
    double residual_open = lepaute_soft_equivariance_project(Wb, 3, G, 10.0);
    EXPECT_LT(residual_open, 1e-9);
    EXPECT_MAT_NEAR(Wb, Wb_orig, 9, 1e-9);
}

/* =====================================================================
 * 1.7 Structured pruning
 * ===================================================================== */

TEST(PruneTest, KeepsCeilOfRemainingGroups)
{
    double importance[10] = { 0.1, 0.9, 0.5, 0.7, 0.3,
                              0.8, 0.2, 0.6, 0.4, 0.05 };
    int mask[10];
    int pruned = lepaute_equivariant_prune_mask(importance, 10, 4, 0.3, mask);

    /* ceil(0.7 * 10) = 7 kept, 3 pruned */
    EXPECT_EQ(pruned, 3);
    int kept = 0;
    for (int i = 0; i < 10; ++i) kept += mask[i];
    EXPECT_EQ(kept, 7);

    /* the kept groups are exactly the 7 largest importances */
    const int expected_kept[7] = { 1, 2, 3, 4, 5, 7, 8 };
    for (int k = 0; k < 7; ++k) {
        EXPECT_EQ(mask[expected_kept[k]], 1) << "group " << expected_kept[k];
    }
    EXPECT_EQ(mask[0], 0);   /* 0.1 */
    EXPECT_EQ(mask[6], 0);   /* 0.2 */
    EXPECT_EQ(mask[9], 0);   /* 0.05 */

    /* pruned groups are the smallest ones */
    EXPECT_LT(importance[0], importance[8]);  /* 0.1 < 0.4 */
}

TEST(PruneTest, RatioEndsAndTieBreaking)
{
    double importance[10];
    for (int i = 0; i < 10; ++i) importance[i] = 0.5 + 0.01 * i;

    int mask[10];
    EXPECT_EQ(lepaute_equivariant_prune_mask(importance, 10, 4, 0.0, mask), 0);
    for (int i = 0; i < 10; ++i) EXPECT_EQ(mask[i], 1);

    EXPECT_EQ(lepaute_equivariant_prune_mask(importance, 10, 4, 1.0, mask), 10);
    for (int i = 0; i < 10; ++i) EXPECT_EQ(mask[i], 0);

    /* ties are deterministic: lowest group index wins */
    double equal[5] = { 0.5, 0.5, 0.5, 0.5, 0.5 };
    int mask5[5];
    int pruned = lepaute_equivariant_prune_mask(equal, 5, 2, 0.4, mask5);
    /* ceil(0.6 * 5) = 3 kept: indices 0, 1, 2 */
    EXPECT_EQ(pruned, 2);
    EXPECT_EQ(mask5[0], 1);
    EXPECT_EQ(mask5[1], 1);
    EXPECT_EQ(mask5[2], 1);
    EXPECT_EQ(mask5[3], 0);
    EXPECT_EQ(mask5[4], 0);

    /* out-of-range ratio is clamped */
    lepaute_equivariant_prune_mask(importance, 10, 4, -1.0, mask);
    for (int i = 0; i < 10; ++i) EXPECT_EQ(mask[i], 1);
    lepaute_equivariant_prune_mask(importance, 10, 4, 2.0, mask);
    for (int i = 0; i < 10; ++i) EXPECT_EQ(mask[i], 0);
}
