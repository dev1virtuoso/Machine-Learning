#ifndef LEPAUTE_REALGEOM_MCU_H
#define LEPAUTE_REALGEOM_MCU_H

/*
 * L.E.P.A.U.T.E. MCU real-geometry layer.
 *
 * Thin, static-memory API on top of the shared core kernels (se3.c,
 * optimization.c, realgeom.c).  The MCU build provides a *reduced but correct*
 * subset of all six real-geometry primitives:
 *
 *   1. Lie groupoid / algebroid   (objects, arrows, partial composition)
 *   2. soft (tunable) equivariance (blend + proven error bound)
 *   3. flow equivariance           (one-parameter subgroups, SE(3))
 *   4. Clifford Cl(3,0)            (graded multivectors, chirality)
 *   5. Sim(3)                      (true matrix exp/log, 7-DoF pyramid LM)
 *   6. LieBN + equivariance-aware structured pruning masks
 *
 * Everything is allocation-free (no heap), no printf, plain C99, so it runs
 * inside the LEPAUTE_STATIC_MEM build.  Training / dense pruning machinery is
 * left to the standard (host) build.
 */

#include "lepaute.h"
#include "realgeom.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Capability macros ------------------------------------------------ */
/* Each real-geometry capability is present in the MCU build, in reduced scalar form. */
#define LEPAUTE_MCU_HAS_SIM3              1
#define LEPAUTE_MCU_HAS_LIEBN             1
#define LEPAUTE_MCU_HAS_CLIFFORD          1
#define LEPAUTE_MCU_HAS_GROUPOID          1
#define LEPAUTE_MCU_HAS_FLOW              1
#define LEPAUTE_MCU_HAS_SOFT_EQUIVARIANCE 1

/* 7-DoF Sim(3) photometric refinement wrapper: validates the arguments like
 * lepaute_refine() and runs lepaute_lm_refine_sim3_pyramid() with cfg->K and
 * cfg->gn.  Returns the final average photometric cost (1e9 on bad input). */
double lepaute_mcu_refine_sim3(
    const uint8_t*       ref_gray,
    const uint8_t*       cur_gray,
    int                  width,
    int                  height,
    const lepaute_cfg_t* cfg,
    lepaute_sim3_t*      S_inout
);

/* Cheap scalar self-test of every real-geometry primitive in the MCU subset.
 * Returns 0 when all pass, otherwise the cumulative number of failed checks.
 * No heap, no printf. */
int lepaute_mcu_realgeom_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEPAUTE_REALGEOM_MCU_H */
