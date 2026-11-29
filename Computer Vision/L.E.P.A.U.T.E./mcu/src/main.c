#include "lepaute.h"
#include "lepaute_realgeom.h"
#include <stdio.h>
#include <string.h>
#include <math.h>

#define IMG_W 160
#define IMG_H 120

static void make_test_image(uint8_t* img, int w, int h, int shift_x)
{
    memset(img, 40, (size_t)w * h);

    int cx = w / 2 + shift_x;
    int cy = h / 2;
    int size = 16;

    for (int y = cy - size; y < cy + size; ++y) {
        for (int x = cx - size; x < cx + size; ++x) {
            if (x >= 0 && x < w && y >= 0 && y < h)
                img[y * w + x] = 200;
        }
    }

    for (int i = 0; i < w; i += 12)
        for (int y = 0; y < h; ++y)
            img[y * w + i] = 90;
}

/* Real-Geometry demo block: all six primitive directions in cheap scalar
 * form, never touching the heap. */
static void demo_real_geometry(const uint8_t* ref_img, const uint8_t* cur_img,
                               const lepaute_cfg_t* cfg)
{
    printf("\nReal-Geometry (MCU reduced-but-correct subset)\n");
    printf("capabilities  : SIM3=%d LIEBN=%d CLIFFORD=%d GROUPOID=%d FLOW=%d SOFT=%d\n",
           LEPAUTE_MCU_HAS_SIM3, LEPAUTE_MCU_HAS_LIEBN,
           LEPAUTE_MCU_HAS_CLIFFORD, LEPAUTE_MCU_HAS_GROUPOID,
           LEPAUTE_MCU_HAS_FLOW, LEPAUTE_MCU_HAS_SOFT_EQUIVARIANCE);

    int failures = lepaute_mcu_realgeom_selftest();
    printf("selftest      : %s (%d failed checks)\n",
           failures == 0 ? "PASS" : "FAIL", failures);

    /* --- 5. Sim(3) photometric refinement on the same image pair --------- */
    lepaute_sim3_t S;
    lepaute_sim3_identity(&S);

    lepaute_cfg_t s3cfg = *cfg;
    s3cfg.gn.num_levels          = 2;
    s3cfg.gn.max_iters_per_level = 10;
    s3cfg.gn.min_grad_thresh     = 4.0;

    /* Cost before refinement: a zero-iteration solve still evaluates it. */
    lepaute_cfg_t s3probe = s3cfg;
    s3probe.gn.max_iters_per_level = 0;
    lepaute_sim3_t S_probe;
    lepaute_sim3_identity(&S_probe);
    double s3_init = lepaute_mcu_refine_sim3(
        ref_img, cur_img, IMG_W, IMG_H, &s3probe, &S_probe);

    double s3_cost = lepaute_mcu_refine_sim3(
        ref_img, cur_img, IMG_W, IMG_H, &s3cfg, &S);

    lepaute_sim3_tangent_t xi7;
    lepaute_sim3_log(&S, &xi7);

    printf("Sim(3) cost   : %.4f (identity init %.4f)\n", s3_cost, s3_init);
    printf("Sim(3) scale  : %.6f (gauge-pinned, identity init = 1.000000)\n",
           lepaute_sim3_scale(&S));
    printf("Sim(3) tangent: rho=[%.4f, %.4f, %.4f] phi=[%.4f, %.4f, %.4f] sigma=%.4f\n",
           xi7.data[0], xi7.data[1], xi7.data[2],
           xi7.data[3], xi7.data[4], xi7.data[5], xi7.data[6]);

    /* --- 4. Clifford: handed multivector batch keeps chirality ----------- */
    lepaute_multivector_t handed[3];
    for (int i = 0; i < 3; ++i) {
        lepaute_multivector_zero(&handed[i]);
        handed[i].data[1] = 1.0;
        handed[i].data[7] = 1.0;
    }
    printf("Clifford      : e1*e2=e12? ");
    {
        lepaute_multivector_t e1, e2, prod;
        lepaute_multivector_zero(&e1);
        e1.data[1] = 1.0;
        lepaute_multivector_zero(&e2);
        e2.data[2] = 1.0;
        lepaute_clifford_product(&e1, &e2, &prod);
        printf("%s", (fabs(prod.data[4] - 1.0) < 1e-12) ? "yes" : "no");
    }
    printf(", chirality=%.3f\n", lepaute_clifford_chirality(handed, 3));

    /* --- 1. Groupoid: partial, gravity-anchored symmetry ----------------- */
    {
        lepaute_groupoid_t G;
        lepaute_groupoid_init(&G);

        lepaute_se3_t a0, a1;
        lepaute_se3_identity(&a0);
        lepaute_tangent_t t1 = { { 0.1, 0.0, 0.2, 0.0, 0.0, 0.2 } };
        lepaute_se3_exp(&t1, &a1);

        lepaute_groupoid_add_object(&G, &a0, 1.0);
        lepaute_groupoid_add_object(&G, &a1, 0.5);
        lepaute_groupoid_add_arrow(&G, 0, 1, &a1, 0.75);

        double gain = lepaute_groupoid_partial_gain(&G);
        printf("Groupoid      : objects=2 arrows=1 partial_gain=%.3f global_leak=%.3f\n",
               gain, lepaute_groupoid_global_leak(&G));
    }

    /* --- 3. Flow: body-frame one-parameter subgroup is g-equivariant ----- */
    {
        lepaute_se3_t T0, g;
        lepaute_tangent_t t0 = { { 0.1, -0.2, 0.3, 0.05, 0.1, -0.05 } };
        lepaute_tangent_t tg = { { -0.3, 0.1, 0.0, 0.0, 0.2, 0.1 } };
        lepaute_se3_exp(&t0, &T0);
        lepaute_se3_exp(&tg, &g);

        const double twist[6] = { 0.1, -0.2, 0.1, 0.02, 0.03, -0.01 };
        double residual = lepaute_flow_equivariance_residual(&T0, &g, twist, 0.1);
        printf("Flow          : equivariance residual=%.3e\n", residual);
    }

    /* --- 2. Tunable soft equivariance ------------------------------------ */
    {
        const double raw[3] = { 1.0, 2.0, -1.0 };
        const double eq[3]  = { 3.0, 4.0, 5.0 };
        double blended[3];
        lepaute_soft_equivariance_blend(raw, eq, 3, 0.5, blended);
        printf("Soft equiv    : blend(alpha=0.5)=[%.2f, %.2f, %.2f] bound=%.3f\n",
               blended[0], blended[1], blended[2],
               lepaute_soft_equivariance_bound(0.5, 0.1, 2.0));
    }

    /* --- 6b. Equivariance-aware structured pruning ----------------------- */
    {
        const double importance[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        int mask[8];
        int pruned = lepaute_equivariant_prune_mask(importance, 8, 4, 0.25, mask);
        int kept = 0;
        for (int i = 0; i < 8; ++i) kept += mask[i] ? 1 : 0;
        printf("Prune mask    : kept=%d pruned=%d (of 8 groups)\n", kept, pruned);
    }

    /* --- 6a. LieBN on four SO(3) rotations ------------------------------- */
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
            double E[9];
            lepaute_so3_exp_matrix(dphi[i], E);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < 3; ++k)
                        s += R_mean[r * 3 + k] * E[k * 3 + c];
                    R_batch[i * 9 + r * 3 + c] = s;
                }
        }
        int ok = lepaute_liebn_so3_normalize(R_batch, 4, 1e-6, NULL);
        printf("LieBN         : normalize=%s\n", (ok == 0) ? "ok" : "failed");
    }
}

int main(void)
{
    static uint8_t ref_img[IMG_W * IMG_H];
    static uint8_t cur_img[IMG_W * IMG_H];

    make_test_image(ref_img, IMG_W, IMG_H, 0);
    make_test_image(cur_img, IMG_W, IMG_H, 5);

    lepaute_cfg_t cfg;
    lepaute_default_cfg(&cfg);

    cfg.K.fx = 100.0f;
    cfg.K.fy = 100.0f;
    cfg.K.cx = IMG_W / 2.0f;
    cfg.K.cy = IMG_H / 2.0f;
    cfg.scale_prior = 1.2f;

    cfg.gn.num_levels          = 2;
    cfg.gn.max_iters_per_level = 5;
    cfg.gn.min_grad_thresh     = 4.0;

    lepaute_se3_t T;
    lepaute_se3_identity(&T);

    printf("LEPAUTE MCU Demo\n");
    printf("Resolution : %d x %d\n", IMG_W, IMG_H);
    printf("Running photometric LM...\n");

    double cost = lepaute_refine(ref_img, cur_img, IMG_W, IMG_H, &cfg, &T);

    double xi[6];
    lepaute_xi_from_se3(&T, xi);

    printf("Final cost : %.4f\n", cost);
    printf("xi = [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]\n",
           xi[0], xi[1], xi[2], xi[3], xi[4], xi[5]);

    if (cost < 80.0)
        printf("Quality: GOOD\n");
    else if (cost < 250.0)
        printf("Quality: ACCEPTABLE\n");
    else
        printf("Quality: POOR\n");

    demo_real_geometry(ref_img, cur_img, &cfg);

    return 0;
}
