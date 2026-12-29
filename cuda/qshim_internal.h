#ifndef QSHIM_INTERNAL_H
#define QSHIM_INTERNAL_H

/*
 * Private interfaces shared between the kernel library and the host shim
 * translation units. Not part of the public qkernels.h ABI.
 */

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Device buffer holding the current hyper-connection residual stream
 * (defined in qshim_dp4a.c). Returns NULL if it has not been allocated or
 * after qk_shutdown().
 */
float* qk_h_hc_resdev(void);

/*
 * Per-translation-unit teardown hooks called from qk_shutdown() before
 * cudaDeviceReset(). Each frees cached host/device buffers, clears pointer
 * caches and pointer-identity caches, and resets one-time init guards so a
 * subsequent qk_init() starts from a clean state.
 */
void qk_shim_core_shutdown(void);
void qk_shim2_shutdown(void);
void qk_shim_dp4a_shutdown(void);
void qk_phase2_shutdown(void);
void qk_dp4a_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
