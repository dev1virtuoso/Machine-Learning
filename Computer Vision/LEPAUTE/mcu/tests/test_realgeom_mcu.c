/*
 * Plain-C acceptance test for the L.E.P.A.U.T.E. MCU real-geometry layer.
 *
 * No GoogleTest: a static-memory `main()` that returns non-zero on failure so
 * it can be driven by ctest on a bare-metal / minimal toolchain.
 */

#include "lepaute_realgeom.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define TEST_W 160
#define TEST_H 120

static int g_failures = 0;

static void check(int cond, const char* what)
{
    if (!cond) {
        printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

static void check_near(double got, double want, double tol, const char* what)
{
    if (!(fabs(got - want) <= tol)) {
        printf("FAIL: %s (got %.12g, want %.12g +/- %.3g)\n", what, got, want, tol);
        ++g_failures;
    }
}

static void mat3_mul(const double A[9], const double B[9], double C[9])
{
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += A[i * 3 + k] * B[k * 3 + j];
            C[i * 3 + j] = s;
        }
    }
}

static double frob4_diff(const double* A, const double* B)
{
    double s = 0.0;
    for (int i = 0; i < 16; ++i) {
        double d = A[i] - B[i];
        s += d * d;
    }
    return sqrt(s);
}

static void make_test_pattern(uint8_t* img, int w, int h)
{
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double dx = x - 0.45 * w;
            double dy = y - 0.50 * h;
            double v = 120.0
                     + 55.0 * sin((double)x * 0.18) * cos((double)y * 0.13)
                     + 70.0 * exp(-(dx * dx + dy * dy) / (2.0 * 25.0 * 25.0));
            if (v < 0.0) v = 0.0;
            if (v > 255.0) v = 255.0;
            img[y * w + x] = (uint8_t)v;
        }
    }
}

/* ---------------------------------------------------------------------
 * 5. Sim(3): exp/log round-trip + scale, direct kernel check
 * --------------------------------------------------------------------- */
static void test_sim3_primitives(void)
{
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

    double worst = 0.0;
    for (int i = 0; i < 7; ++i) {
        double d = fabs(xi_in.data[i] - xi_out.data[i]);
        if (d > worst) worst = d;
    }
    check(worst <= 1e-8, "Sim(3) exp/log round-trip <= 1e-8");
    check_near(lepaute_sim3_scale(&S), exp(0.10), 1e-9, "Sim(3) scale == e^sigma");

    /* mul / inv */
    lepaute_sim3_t Si, Sid;
    lepaute_sim3_inv(&S, &Si);
    lepaute_sim3_mul(&S, &Si, &Sid);
    for (int i = 0; i < 16; ++i) {
        double expect = ((i % 5) == 0) ? 1.0 : 0.0;
        if (fabs(Sid.data[i] - expect) > 1e-12) {
            printf("FAIL: Sim(3) mul*inv != identity at %d\n", i);
            ++g_failures;
            break;
        }
    }
}

/* ---------------------------------------------------------------------
 * 6a. LieBN on SO(3)
 * --------------------------------------------------------------------- */
static void test_liebn(void)
{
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
        mat3_mul(R_mean, E, R);
        memcpy(&R_batch[i * 9], R, sizeof R);
    }

    check(lepaute_liebn_so3_normalize(R_batch, 4, 1e-6, NULL) == 0,
          "LieBN SO(3) normalize succeeds");

    double Rbar[9];
    check(lepaute_so3_mean(R_batch, 4, Rbar) == 0, "Karcher mean of LieBN output");

    double mean_phi[3] = { 0.0, 0.0, 0.0 };
    for (int i = 0; i < 4; ++i) {
        double Rt[9], M[9], phi[3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rt[r * 3 + c] = Rbar[c * 3 + r];
        mat3_mul(Rt, &R_batch[i * 9], M);
        lepaute_so3_log_matrix(M, phi);
        for (int a = 0; a < 3; ++a) mean_phi[a] += phi[a] * 0.25;
    }
    for (int a = 0; a < 3; ++a)
        check_near(mean_phi[a], 0.0, 1e-6, "LieBN output tangent mean == 0");

    lepaute_liebn_state_t stats;
    lepaute_liebn_init(&stats, 0.1);
    check(lepaute_liebn_so3_normalize(R_batch, 4, 1e-6, &stats) == 0,
          "LieBN running stats update");
    check(stats.initialized == 1, "LieBN running stats initialised");
    double R_out[36];
    check(lepaute_liebn_so3_apply(R_batch, 4, &stats, R_out) == 0,
          "LieBN frozen-statistics apply");
}

/* ---------------------------------------------------------------------
 * 4. Clifford Cl(3,0)
 * --------------------------------------------------------------------- */
static void test_clifford(void)
{
    lepaute_multivector_t e1, e2, prod, rev;

    lepaute_multivector_zero(&e1);
    e1.data[1] = 1.0;
    lepaute_multivector_zero(&e2);
    e2.data[2] = 1.0;

    lepaute_clifford_product(&e1, &e2, &prod);
    check_near(prod.data[4], 1.0, 1e-15, "Clifford e1*e2 == e12");

    lepaute_clifford_product(&e1, &e1, &prod);
    check_near(prod.data[0], 1.0, 1e-15, "Clifford e1*e1 == 1");

    lepaute_multivector_t e12 = prod;  /* not used further; keep e1*e1 result */
    (void)e12;

    /* reverse rules: reverse(e12) = -e12, reverse(e123) = -e123 */
    lepaute_multivector_t m;
    lepaute_multivector_zero(&m);
    m.data[4] = 2.0;
    lepaute_clifford_reverse(&m, &rev);
    check_near(rev.data[4], -2.0, 1e-15, "Clifford reverse(e12) == -e12");
    lepaute_multivector_zero(&m);
    m.data[7] = 3.0;
    lepaute_clifford_reverse(&m, &rev);
    check_near(rev.data[7], -3.0, 1e-15, "Clifford reverse(e123) == -e123");

    /* Chirality of a handed batch > 0, mixed batch == 0. */
    lepaute_multivector_t handed[3];
    for (int i = 0; i < 3; ++i) {
        lepaute_multivector_zero(&handed[i]);
        handed[i].data[1] = 1.0;
        handed[i].data[7] = 1.0;
    }
    check(lepaute_clifford_chirality(handed, 3) > 0.0,
          "Clifford handed batch chirality > 0");

    lepaute_multivector_t mixed[2];
    mixed[0] = handed[0];
    lepaute_multivector_zero(&mixed[1]);
    mixed[1].data[7] = -1.0;
    check_near(lepaute_clifford_chirality(mixed, 2), 0.0, 1e-15,
               "Clifford mirrored batch cancels chirality");

    lepaute_multivector_t pooled;
    lepaute_clifford_pool(handed, 3, &pooled);
    check_near(pooled.data[7], 1.0, 1e-15, "Clifford pool keeps pseudoscalar grade");
}

/* ---------------------------------------------------------------------
 * 1. Lie groupoid
 * --------------------------------------------------------------------- */
static void test_groupoid(void)
{
    lepaute_groupoid_t G;
    lepaute_groupoid_init(&G);

    lepaute_se3_t a0, a1, a2;
    lepaute_se3_identity(&a0);
    lepaute_tangent_t t1 = { { 0.1, 0.0, 0.2, 0.0, 0.0, 0.2 } };
    lepaute_tangent_t t2 = { { -0.1, 0.1, 0.0, 0.0, -0.1, 0.0 } };
    lepaute_se3_exp(&t1, &a1);
    lepaute_se3_exp(&t2, &a2);

    check(lepaute_groupoid_add_object(&G, &a0, 1.0) == 0, "groupoid add object 0");
    check(lepaute_groupoid_add_object(&G, &a1, 0.5) == 1, "groupoid add object 1");
    check(lepaute_groupoid_add_object(&G, &a2, 0.8) == 2, "groupoid add object 2");

    lepaute_se3_t g01 = a1, g12 = a2;
    check(lepaute_groupoid_add_arrow(&G, 0, 1, &g01, 0.8) == 0, "add arrow 0->1");
    check(lepaute_groupoid_add_arrow(&G, 1, 2, &g12, 0.5) == 1, "add arrow 1->2");
    check(lepaute_groupoid_add_arrow(&G, 0, 1, &g01, 0.8) == -1,
          "duplicate arrow rejected");
    check(lepaute_groupoid_add_arrow(&G, 0, 2, &g01, 1.5) == -1,
          "out-of-range admissibility rejected");

    lepaute_se3_t g_out, g_expect;
    double adm = -1.0;
    check(lepaute_groupoid_compose(&G, 0, 1, &g_out, &adm) == 0,
          "admissible arrows compose");
    lepaute_se3_mul(&g01, &g12, &g_expect);
    check_near(frob4_diff(g_out.data, g_expect.data), 0.0, 1e-12,
               "groupoid composition == SE(3) product");
    check_near(adm, 0.4, 1e-12, "groupoid admissibility multiplies");
    check(lepaute_groupoid_compose(&G, 1, 0, &g_out, &adm) == -1,
          "non-matching endpoints do not compose");

    check_near(lepaute_groupoid_partial_gain(&G), 0.65, 1e-12,
               "groupoid partial gain == mean admissibility");
    check_near(lepaute_groupoid_global_leak(&G), 0.35, 1e-12,
               "groupoid global leak == 1 - partial gain");

    lepaute_se3_t inv;
    int inv_src = -1, inv_dst = -1;
    check(lepaute_groupoid_inverse(&G, 0, &inv, &inv_src, &inv_dst) == 0,
          "groupoid inverse");
    check(inv_src == 1 && inv_dst == 0, "groupoid inverse swaps endpoints");
    lepaute_se3_t round;
    lepaute_se3_mul(&g01, &inv, &round);
    for (int i = 0; i < 16; ++i) {
        double expect = ((i % 5) == 0) ? 1.0 : 0.0;
        if (fabs(round.data[i] - expect) > 1e-12) {
            printf("FAIL: groupoid inverse round-trip at %d\n", i);
            ++g_failures;
            break;
        }
    }
}

/* ---------------------------------------------------------------------
 * 3. Flow equivariance
 * --------------------------------------------------------------------- */
static void test_flow(void)
{
    lepaute_se3_t T0, g, T_pred, E;
    lepaute_tangent_t t0 = { { 0.1, -0.2, 0.3, 0.05, 0.1, -0.05 } };
    lepaute_tangent_t tg = { { -0.3, 0.1, 0.0, 0.0, 0.2, 0.1 } };
    lepaute_se3_exp(&t0, &T0);
    lepaute_se3_exp(&tg, &g);

    const double twist[6] = { 0.1, -0.2, 0.1, 0.02, 0.03, -0.01 };
    const double dt = 0.1;

    lepaute_flow_propagate(&T0, twist, dt, &T_pred);

    lepaute_tangent_t step;
    for (int i = 0; i < 6; ++i) step.data[i] = twist[i] * dt;
    lepaute_se3_exp(&step, &E);
    lepaute_se3_t expect;
    lepaute_se3_mul(&T0, &E, &expect);
    check_near(frob4_diff(T_pred.data, expect.data), 0.0, 1e-12,
               "flow_propagate == T0 * exp(twist*dt)");

    double residual = lepaute_flow_equivariance_residual(&T0, &g, twist, dt);
    check(residual <= 1e-9, "flow equivariance residual <= 1e-9");

    /* Gated fusion endpoints. */
    lepaute_se3_t T_obs, T_out;
    lepaute_tangent_t tobs = { { 0.2, 0.2, -0.1, -0.1, 0.05, 0.08 } };
    lepaute_se3_exp(&tobs, &T_obs);

    lepaute_flow_equivariant_update(&T0, twist, dt, &T_obs, 0.0, &T_out);
    check_near(frob4_diff(T_out.data, T_pred.data), 0.0, 1e-12,
               "flow update alpha=0 recovers prediction");
    lepaute_flow_equivariant_update(&T0, twist, dt, &T_obs, 1.0, &T_out);
    check(frob4_diff(T_out.data, T_obs.data) <= 1e-9,
          "flow update alpha=1 recovers observation");
}

/* ---------------------------------------------------------------------
 * 2. Soft equivariance
 * --------------------------------------------------------------------- */
static void test_soft_equivariance(void)
{
    const double raw[3] = { 1.0, 2.0, -1.0 };
    const double eq[3]  = { 3.0, 4.0, 5.0 };
    double out[3];

    lepaute_soft_equivariance_blend(raw, eq, 3, 0.0, out);
    check_near(out[0], raw[0], 1e-15, "soft blend alpha=0 -> raw");
    check_near(out[2], raw[2], 1e-15, "soft blend alpha=0 -> raw (z)");

    lepaute_soft_equivariance_blend(raw, eq, 3, 1.0, out);
    check_near(out[0], eq[0], 1e-15, "soft blend alpha=1 -> equivariant");
    check_near(out[2], eq[2], 1e-15, "soft blend alpha=1 -> equivariant (z)");

    lepaute_soft_equivariance_blend(raw, eq, 3, 0.5, out);
    check_near(out[1], 0.5 * (raw[1] + eq[1]), 1e-15, "soft blend alpha=0.5 midpoint");

    check_near(lepaute_soft_equivariance_bound(0.5, 0.1, 2.0), 0.1, 1e-15,
               "soft equivariance bound == |alpha| b L");
}

/* ---------------------------------------------------------------------
 * 6b. Equivariance-aware structured pruning mask
 * --------------------------------------------------------------------- */
static void test_prune_mask(void)
{
    const double importance[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    int mask[10];
    int pruned = lepaute_equivariant_prune_mask(importance, 10, 4, 0.3, mask);

    int kept = 0;
    for (int i = 0; i < 10; ++i) kept += mask[i] ? 1 : 0;

    check(pruned == 3, "prune: 30% of 10 groups == 3 pruned");
    check(kept == 7, "prune: keeps ceil(0.7*10) == 7 whole groups");
    check(mask[9] == 1 && mask[8] == 1, "prune: keeps the most important groups");
    check(mask[0] == 0 && mask[1] == 0 && mask[2] == 0,
          "prune: drops the least important groups");
}

int main(void)
{
    printf("LEPAUTE MCU real-geometry acceptance test\n");

    /* Capability macros: the reduced-but-correct MCU subset covers all six. */
    check(LEPAUTE_MCU_HAS_SIM3 == 1, "capability macro SIM3");
    check(LEPAUTE_MCU_HAS_LIEBN == 1, "capability macro LIEBN");
    check(LEPAUTE_MCU_HAS_CLIFFORD == 1, "capability macro CLIFFORD");
    check(LEPAUTE_MCU_HAS_GROUPOID == 1, "capability macro GROUPOID");
    check(LEPAUTE_MCU_HAS_FLOW == 1, "capability macro FLOW");
    check(LEPAUTE_MCU_HAS_SOFT_EQUIVARIANCE == 1, "capability macro SOFT_EQUIVARIANCE");

    /* The scalar self-test must pass completely. */
    int selftest_failures = lepaute_mcu_realgeom_selftest();
    check(selftest_failures == 0, "lepaute_mcu_realgeom_selftest() == 0");

    /* Sim(3) photometric refinement on an identical image pair. */
    static uint8_t ref_img[TEST_W * TEST_H];
    static uint8_t cur_img[TEST_W * TEST_H];
    make_test_pattern(ref_img, TEST_W, TEST_H);
    memcpy(cur_img, ref_img, sizeof ref_img);

    lepaute_cfg_t cfg;
    lepaute_default_cfg(&cfg);
    cfg.K.fx = 120.0f;
    cfg.K.fy = 120.0f;
    cfg.K.cx = TEST_W / 2.0f;
    cfg.K.cy = TEST_H / 2.0f;
    cfg.gn.num_levels = 3;
    cfg.gn.max_iters_per_level = 8;
    cfg.gn.min_grad_thresh = 5.0;

    lepaute_sim3_t S;
    lepaute_sim3_identity(&S);
    double cost = lepaute_mcu_refine_sim3(ref_img, cur_img, TEST_W, TEST_H, &cfg, &S);

    check(isfinite(cost), "Sim(3) refine cost is finite");
    check(cost >= 0.0 && cost < 1e-3, "Sim(3) refine identical-pair cost < 1e-3");
    double scale = lepaute_sim3_scale(&S);
    check(scale >= 0.99 && scale <= 1.01, "Sim(3) refine scale in [0.99,1.01]");

    /* Argument validation mirrors lepaute_refine(). */
    check(lepaute_mcu_refine_sim3(NULL, cur_img, TEST_W, TEST_H, &cfg, &S) == 1e9,
          "refine rejects NULL ref");
    check(lepaute_mcu_refine_sim3(ref_img, cur_img, 0, TEST_H, &cfg, &S) == 1e9,
          "refine rejects zero width");
    check(lepaute_mcu_refine_sim3(ref_img, cur_img, TEST_W, TEST_H, NULL, &S) == 1e9,
          "refine rejects NULL cfg");

    /* Each primitive checked directly. */
    test_sim3_primitives();
    test_liebn();
    test_clifford();
    test_groupoid();
    test_flow();
    test_soft_equivariance();
    test_prune_mask();

    if (g_failures == 0) {
        printf("ALL CHECKS PASSED\n");
        return 0;
    }
    printf("%d CHECK(S) FAILED\n", g_failures);
    return 1;
}
