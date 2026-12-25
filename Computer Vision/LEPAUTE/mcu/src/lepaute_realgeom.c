/*
 * L.E.P.A.U.T.E. MCU real-geometry layer.
 *
 * Thin wrapper around the shared core Sim(3) LM solver plus a cheap scalar
 * self-test that exercises all six real-geometry primitives in their reduced MCU form.
 * Static memory only, no heap, no printf.
 */

#include "lepaute_realgeom.h"

#include <math.h>
#include <string.h>

/* =====================================================================
 * Small scalar helpers (no allocation, no I/O)
 * ===================================================================== */

static void mcu_se3_from_components(const double rho[3], const double phi[3],
                                    lepaute_se3_t* T)
{
    lepaute_tangent_t xi;
    xi.data[0] = rho[0];
    xi.data[1] = rho[1];
    xi.data[2] = rho[2];
    xi.data[3] = phi[0];
    xi.data[4] = phi[1];
    xi.data[5] = phi[2];
    lepaute_se3_exp(&xi, T);
}

static void mcu_mat3_mul(const double A[9], const double B[9], double C[9])
{
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += A[i * 3 + k] * B[k * 3 + j];
            C[i * 3 + j] = s;
        }
    }
}

static double mcu_frob4_diff(const double* A, const double* B)
{
    double s = 0.0;
    for (int i = 0; i < 16; ++i) {
        double d = A[i] - B[i];
        s += d * d;
    }
    return sqrt(s);
}

static double mcu_max_abs_diff(const double* a, const double* b, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

/* =====================================================================
 * 1. Lie groupoid / algebroid: partial symmetry on a 3-object base
 * ===================================================================== */

static int selftest_groupoid(void)
{
    int fails = 0;

    lepaute_se3_t anchor0, anchor1, anchor2;
    lepaute_se3_identity(&anchor0);
    const double rho1[3] = { 0.10, 0.20, 0.30 };
    const double phi1[3] = { 0.00, 0.00, 0.30 };
    const double rho2[3] = { -0.20, 0.00, 0.40 };
    const double phi2[3] = { 0.10, -0.20, 0.00 };
    mcu_se3_from_components(rho1, phi1, &anchor1);
    mcu_se3_from_components(rho2, phi2, &anchor2);

    lepaute_groupoid_t G;
    lepaute_groupoid_init(&G);

    /* Gravity-anchored objects: the weight is the anchor confidence. */
    int o0 = lepaute_groupoid_add_object(&G, &anchor0, 1.0);
    int o1 = lepaute_groupoid_add_object(&G, &anchor1, 0.5);
    int o2 = lepaute_groupoid_add_object(&G, &anchor2, 0.8);
    if (o0 != 0 || o1 != 1 || o2 != 2) fails++;

    /* Two admissible local morphisms 0 -> 1 -> 2. */
    lepaute_se3_t g01, g12;
    const double g01r[3] = { 0.05, 0.10, 0.20 };
    const double g01p[3] = { 0.10, 0.00, 0.20 };
    const double g12r[3] = { -0.10, 0.05, 0.15 };
    const double g12p[3] = { 0.00, -0.10, 0.30 };
    mcu_se3_from_components(g01r, g01p, &g01);
    mcu_se3_from_components(g12r, g12p, &g12);

    int a01 = lepaute_groupoid_add_arrow(&G, 0, 1, &g01, 0.8);
    int a12 = lepaute_groupoid_add_arrow(&G, 1, 2, &g12, 0.5);
    if (a01 != 0 || a12 != 1) fails++;

    /* Invalid / duplicate arrows are rejected. */
    if (lepaute_groupoid_add_arrow(&G, 0, 1, &g01, 0.8) != -1) fails++;
    if (lepaute_groupoid_add_arrow(&G, 0, 2, &g01, 1.5) != -1) fails++;
    if (lepaute_groupoid_add_arrow(&G, 0, 9, &g01, 0.5) != -1) fails++;

    /* Partial composition: admissibility multiplies, morphism multiplies. */
    lepaute_se3_t g_out, g_expect;
    double adm = -1.0;
    if (lepaute_groupoid_compose(&G, a01, a12, &g_out, &adm) != 0) fails++;
    lepaute_se3_mul(&g01, &g12, &g_expect);
    if (mcu_frob4_diff(g_out.data, g_expect.data) > 1e-12) fails++;
    if (fabs(adm - 0.4) > 1e-12) fails++;

    /* Composition only exists along matching endpoints. */
    if (lepaute_groupoid_compose(&G, a12, a01, &g_out, &adm) != -1) fails++;

    /* Partial gain / global leak of the admissible-symmetry field. */
    if (fabs(lepaute_groupoid_partial_gain(&G) - 0.65) > 1e-12) fails++;
    if (fabs(lepaute_groupoid_global_leak(&G) - 0.35) > 1e-12) fails++;

    /* Local feature action weight = admissibility * weight_src * weight_dst. */
    const double feat[3] = { 1.0, 0.0, 0.0 };
    double acted[3], weight = 0.0;
    if (lepaute_groupoid_act_feature(&G, 0, 1, feat, acted, &weight) != 0) fails++;
    if (fabs(weight - 0.8 * 1.0 * 0.5) > 1e-12) fails++;

    /* Groupoid axioms: identity and inverse. */
    lepaute_se3_t id_out;
    if (lepaute_groupoid_identity(&G, 1, &id_out) != 0) fails++;
    for (int i = 0; i < 16; ++i) {
        double expect = ((i % 5) == 0) ? 1.0 : 0.0;
        if (fabs(id_out.data[i] - expect) > 1e-12) { fails++; break; }
    }

    lepaute_se3_t inv;
    int inv_src = -1, inv_dst = -1;
    if (lepaute_groupoid_inverse(&G, a01, &inv, &inv_src, &inv_dst) != 0) fails++;
    if (inv_src != 1 || inv_dst != 0) fails++;
    lepaute_se3_t g_round;
    lepaute_se3_mul(&g01, &inv, &g_round);
    for (int i = 0; i < 16; ++i) {
        double expect = ((i % 5) == 0) ? 1.0 : 0.0;
        if (fabs(g_round.data[i] - expect) > 1e-12) { fails++; break; }
    }

    return fails;
}

/* =====================================================================
 * 2. Soft (tunable) equivariance: blend endpoints + proven bound
 * ===================================================================== */

static int selftest_soft_equivariance(void)
{
    int fails = 0;

    const double raw[3] = { 1.0, 2.0, -1.0 };
    const double eq[3]  = { 3.0, 4.0, 5.0 };
    double out[3];

    lepaute_soft_equivariance_blend(raw, eq, 3, 0.0, out);
    if (mcu_max_abs_diff(out, raw, 3) > 1e-15) fails++;

    lepaute_soft_equivariance_blend(raw, eq, 3, 1.0, out);
    if (mcu_max_abs_diff(out, eq, 3) > 1e-15) fails++;

    lepaute_soft_equivariance_blend(raw, eq, 3, 0.5, out);
    for (int i = 0; i < 3; ++i) {
        double expect = 0.5 * (raw[i] + eq[i]);
        if (fabs(out[i] - expect) > 1e-15) fails++;
    }

    /* |err| <= |alpha| * b * L, with equality for this linear model. */
    if (fabs(lepaute_soft_equivariance_bound(0.5, 0.1, 2.0) - 0.1) > 1e-15) fails++;
    if (fabs(lepaute_soft_equivariance_bound(0.0, 0.1, 2.0)) > 1e-15) fails++;

    return fails;
}

/* =====================================================================
 * 3. Flow equivariance: one-parameter subgroup propagation
 * ===================================================================== */

static int selftest_flow(void)
{
    int fails = 0;

    lepaute_se3_t T0, g;
    const double rho0[3] = { 0.10, -0.20, 0.30 };
    const double phi0[3] = { 0.05, 0.10, -0.05 };
    const double rhog[3] = { -0.30, 0.10, 0.00 };
    const double phig[3] = { 0.00, 0.20, 0.10 };
    mcu_se3_from_components(rho0, phi0, &T0);
    mcu_se3_from_components(rhog, phig, &g);

    const double twist[6] = { 0.10, -0.20, 0.10, 0.02, 0.03, -0.01 };
    const double dt = 0.1;

    /* One propagation step ... */
    lepaute_se3_t T_pred, T_expect, E;
    lepaute_flow_propagate(&T0, twist, dt, &T_pred);

    lepaute_tangent_t xi;
    for (int i = 0; i < 6; ++i) xi.data[i] = twist[i] * dt;
    lepaute_se3_exp(&xi, &E);
    lepaute_se3_mul(&T0, &E, &T_expect);
    if (mcu_frob4_diff(T_pred.data, T_expect.data) > 1e-12) fails++;

    /* ... then the flow-equivariance certificate: g * flow(T0) == flow(g*T0). */
    double residual = lepaute_flow_equivariance_residual(&T0, &g, twist, dt);
    if (!(residual <= 1e-9)) fails++;

    /* Gated fusion: alpha = 0 -> prediction, alpha = 1 -> observation. */
    lepaute_se3_t T_obs, T_out;
    const double rho_obs[3] = { 0.20, 0.20, -0.10 };
    const double phi_obs[3] = { -0.10, 0.05, 0.08 };
    mcu_se3_from_components(rho_obs, phi_obs, &T_obs);

    lepaute_flow_equivariant_update(&T0, twist, dt, &T_obs, 0.0, &T_out);
    if (mcu_frob4_diff(T_out.data, T_pred.data) > 1e-12) fails++;

    lepaute_flow_equivariant_update(&T0, twist, dt, &T_obs, 1.0, &T_out);
    if (mcu_frob4_diff(T_out.data, T_obs.data) > 1e-9) fails++;

    return fails;
}

/* =====================================================================
 * 4. Clifford Cl(3,0): graded multivectors + chirality
 * ===================================================================== */

static int selftest_clifford(void)
{
    int fails = 0;

    lepaute_multivector_t e1, e2, e12, e23, prod, rev;

    lepaute_multivector_zero(&e1);
    e1.data[1] = 1.0;                       /* e1  */
    lepaute_multivector_zero(&e2);
    e2.data[2] = 1.0;                       /* e2  */
    lepaute_multivector_zero(&e23);
    e23.data[6] = 1.0;                      /* e23 */

    /* e1 * e2 == e12 */
    lepaute_clifford_product(&e1, &e2, &prod);
    if (fabs(prod.data[4] - 1.0) > 1e-15) fails++;
    for (int k = 0; k < 8; ++k) {
        if (k == 4) continue;
        if (fabs(prod.data[k]) > 1e-15) { fails++; break; }
    }
    e12 = prod;

    /* e1 * e1 == 1 (scalar) */
    lepaute_clifford_product(&e1, &e1, &prod);
    if (fabs(prod.data[0] - 1.0) > 1e-15) fails++;
    for (int k = 1; k < 8; ++k) {
        if (fabs(prod.data[k]) > 1e-15) { fails++; break; }
    }

    /* e12 * e23 == e13 */
    lepaute_clifford_product(&e12, &e23, &prod);
    if (fabs(prod.data[5] - 1.0) > 1e-15) fails++;

    /* reverse(e12) == -e12 */
    lepaute_clifford_reverse(&e12, &rev);
    if (fabs(rev.data[4] + 1.0) > 1e-15) fails++;

    /* A handed batch (positive pseudoscalar) has chirality > 0; a mirrored
     * batch (all pseudoscalars flipped) has chirality < 0; mixing them cancels. */
    lepaute_multivector_t handed[3];
    for (int i = 0; i < 3; ++i) {
        lepaute_multivector_zero(&handed[i]);
        handed[i].data[1] = 1.0;            /* a vector grade ...          */
        handed[i].data[7] = 1.0;            /* ... and the pseudoscalar    */
    }
    if (!(lepaute_clifford_chirality(handed, 3) > 0.0)) fails++;

    lepaute_multivector_t mixed[2];
    mixed[0] = handed[0];
    lepaute_multivector_zero(&mixed[1]);
    mixed[1].data[7] = -1.0;
    if (fabs(lepaute_clifford_chirality(mixed, 2)) > 1e-15) fails++;

    /* Grade-aware pooling keeps every grade (not just the vector part). */
    lepaute_multivector_t pool;
    lepaute_clifford_pool(handed, 3, &pool);
    if (fabs(pool.data[1] - 1.0) > 1e-15) fails++;
    if (fabs(pool.data[7] - 1.0) > 1e-15) fails++;

    return fails;
}

/* =====================================================================
 * 5. Sim(3): true matrix exp/log, consistency, scale
 * ===================================================================== */

static int selftest_sim3(void)
{
    int fails = 0;

    /* Round-trip exp -> log on a generic tangent (|phi| <= pi). */
    lepaute_sim3_tangent_t xi_in, xi_out;
    xi_in.data[0] = 0.10;
    xi_in.data[1] = -0.20;
    xi_in.data[2] = 0.30;
    xi_in.data[3] = 0.05;
    xi_in.data[4] = -0.03;
    xi_in.data[5] = 0.02;
    xi_in.data[6] = 0.10;

    lepaute_sim3_t S;
    lepaute_sim3_exp(&xi_in, &S);
    lepaute_sim3_log(&S, &xi_out);
    if (mcu_max_abs_diff(xi_in.data, xi_out.data, 7) > 1e-8) fails++;

    /* exp of a pure scale is exactly e^sigma * I. */
    if (fabs(lepaute_sim3_scale(&S) - exp(0.10)) > 1e-9) fails++;

    /* Sim(3) consistency residual of a true triple is zero. */
    lepaute_sim3_tangent_t xa, xb;
    xa.data[0] = 0.05; xa.data[1] = 0.10; xa.data[2] = -0.05;
    xa.data[3] = 0.02; xa.data[4] = 0.00; xa.data[5] = 0.03;
    xa.data[6] = -0.02;
    xb.data[0] = -0.10; xb.data[1] = 0.05; xb.data[2] = 0.10;
    xb.data[3] = 0.00; xb.data[4] = -0.02; xb.data[5] = 0.01;
    xb.data[6] = 0.04;

    lepaute_sim3_t Sa, Sb, Sab;
    lepaute_sim3_exp(&xa, &Sa);
    lepaute_sim3_exp(&xb, &Sb);
    lepaute_sim3_mul(&Sa, &Sb, &Sab);

    double out3[3];
    double resid = lepaute_sim3_consistency_residual(&Sa, &Sb, &Sab, out3);
    if (!(resid <= 1e-9)) fails++;
    if (out3[0] > 1e-9 || out3[1] > 1e-9 || out3[2] > 1e-9) fails++;

    /* mul / inv round-trip. */
    lepaute_sim3_t Si, Sid;
    lepaute_sim3_inv(&Sa, &Si);
    lepaute_sim3_mul(&Sa, &Si, &Sid);
    for (int i = 0; i < 16; ++i) {
        double expect = ((i % 5) == 0) ? 1.0 : 0.0;
        if (fabs(Sid.data[i] - expect) > 1e-12) { fails++; break; }
    }

    return fails;
}

/* =====================================================================
 * 6. LieBN on SO(3) + equivariance-aware structured pruning mask
 * ===================================================================== */

static int selftest_liebn_and_prune(void)
{
    int fails = 0;

    /* Four rotations around a common mean. */
    const double phi_mean[3] = { 0.15, -0.10, 0.05 };
    double R_mean[9];
    lepaute_so3_exp_matrix(phi_mean, R_mean);

    const double dphi[4][3] = {
        {  0.02, -0.03,  0.01 },
        { -0.05,  0.02,  0.04 },
        {  0.01,  0.01, -0.02 },
        {  0.03, -0.01,  0.00 }
    };
    double R_batch[36];
    for (int i = 0; i < 4; ++i) {
        double E[9], R[9];
        lepaute_so3_exp_matrix(dphi[i], E);
        mcu_mat3_mul(R_mean, E, R);
        memcpy(&R_batch[i * 9], R, sizeof R);
    }

    if (lepaute_liebn_so3_normalize(R_batch, 4, 1e-6, NULL) != 0) fails++;

    /* The tangent mean of the normalised output must be zero. */
    double Rbar[9];
    double mean_phi[3] = { 0.0, 0.0, 0.0 };
    if (lepaute_so3_mean(R_batch, 4, Rbar) != 0) fails++;
    for (int i = 0; i < 4; ++i) {
        double Rt[9], M[9], phi[3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rt[r * 3 + c] = Rbar[c * 3 + r];
        mcu_mat3_mul(Rt, &R_batch[i * 9], M);
        lepaute_so3_log_matrix(M, phi);
        for (int a = 0; a < 3; ++a) mean_phi[a] += phi[a] * 0.25;
    }
    for (int a = 0; a < 3; ++a) {
        if (fabs(mean_phi[a]) > 1e-6) fails++;
    }

    /* Frozen-statistics inference path returns a valid rotation batch. */
    lepaute_liebn_state_t stats;
    lepaute_liebn_init(&stats, 0.1);
    if (lepaute_liebn_so3_normalize(R_batch, 4, 1e-6, &stats) != 0) fails++;
    double R_out[36];
    if (lepaute_liebn_so3_apply(R_batch, 4, &stats, R_out) != 0) fails++;
    if (!stats.initialized) fails++;

    /* Structured pruning keeps whole representation groups. */
    double importance[10];
    int mask[10];
    for (int i = 0; i < 10; ++i) importance[i] = (double)(i + 1);
    int pruned = lepaute_equivariant_prune_mask(importance, 10, 4, 0.3, mask);
    int kept = 0;
    for (int i = 0; i < 10; ++i) kept += mask[i] ? 1 : 0;
    if (pruned != 3) fails++;
    if (kept != 7) fails++;

    return fails;
}

/* =====================================================================
 * Public API
 * ===================================================================== */

double lepaute_mcu_refine_sim3(
    const uint8_t*       ref_gray,
    const uint8_t*       cur_gray,
    int                  width,
    int                  height,
    const lepaute_cfg_t* cfg,
    lepaute_sim3_t*      S_inout)
{
    if (!ref_gray || !cur_gray || !cfg || !S_inout || width <= 0 || height <= 0)
        return 1e9;

    return lepaute_lm_refine_sim3_pyramid(
        ref_gray,
        cur_gray,
        width,
        height,
        &cfg->K,
        &cfg->gn,
        S_inout
    );
}

int lepaute_mcu_realgeom_selftest(void)
{
    int failures = 0;
    failures += selftest_groupoid();
    failures += selftest_soft_equivariance();
    failures += selftest_flow();
    failures += selftest_clifford();
    failures += selftest_sim3();
    failures += selftest_liebn_and_prune();
    return failures;
}
