#ifndef QDP4A_H
#define QDP4A_H

#include <stddef.h>
#include <stdint.h>

#define QK_DP4A_BLOCK 256
#define QK_MOE_MAX_SEL 16

typedef struct {
    float d;
    int16_t sums32[8];
    int8_t qs[QK_DP4A_BLOCK];
} qk_act_block;

typedef struct {
    uint64_t wg;
    uint64_t wu;
    uint64_t wd;
    float w;
    uint32_t pad;
} qk_moe_slot;

#endif
