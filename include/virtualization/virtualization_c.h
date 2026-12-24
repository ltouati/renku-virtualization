/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 RenkuOS Contributors
 *
 * C ABI for libvirtualization.so (Renku Virtualization Kit).
 */

#ifndef RENKU_VIRTUALIZATION_C_H
#define RENKU_VIRTUALIZATION_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RV_ABI_VERSION 1U

/* Status codes (0 = OK, negative = error) */
enum {
	RV_OK = 0,
	RV_ERR_INVALID_ARG = -1,
	RV_ERR_NO_MEMORY = -2,
	RV_ERR_UNSUPPORTED = -3,
	RV_ERR_IO = -4,
	RV_ERR_BUSY = -5,
	RV_ERR_STATE = -6,
	RV_ERR_DMA_QUARANTINE = -7,
	RV_ERR_INTERNAL = -8
};

/* VM lifecycle states */
enum {
	RV_STATE_CREATED = 0,
	RV_STATE_RUNNING = 1,
	RV_STATE_PAUSED = 2,
	RV_STATE_STOPPED = 3,
	RV_STATE_FAILED = 4
};

/* VM lifecycle events delivered to RvEventCallback */
enum {
	RV_EVENT_STARTED = 1,
	RV_EVENT_PAUSED = 2,
	RV_EVENT_RESUMED = 3,
	RV_EVENT_STOPPED = 4,
	RV_EVENT_ERROR = 5,
	RV_EVENT_DMA_QUARANTINE = 6
};

typedef struct RvVmConfig RvVmConfig;
typedef struct RvVm RvVm;

typedef void (*RvEventCallback)(int32_t event, int32_t code, void* user_data);

/* Version, diagnostics & host capabilities */
uint32_t rv_abi_version(void);
size_t rv_last_error(char* buf, size_t buf_len);
bool rv_has_iommu(void);

/* Configuration builder */
RvVmConfig* rv_config_new(void);
void rv_config_free(RvVmConfig* cfg);
int32_t rv_config_set_kernel(RvVmConfig* cfg, const char* path);
int32_t rv_config_set_initrd(RvVmConfig* cfg, const char* path);
int32_t rv_config_set_cmdline(RvVmConfig* cfg, const char* cmdline);
int32_t rv_config_set_memory_mib(RvVmConfig* cfg, uint64_t mib);
int32_t rv_config_set_cpus(RvVmConfig* cfg, uint8_t cpus);
int32_t rv_config_add_disk(RvVmConfig* cfg, const char* path, bool read_only);
int32_t rv_config_add_passthrough(RvVmConfig* cfg, uint16_t segment,
	uint8_t bus, uint8_t dev, uint8_t func);
int32_t rv_config_add_acpi_table(RvVmConfig* cfg, const char* path);
int32_t rv_config_set_vsock_socket(RvVmConfig* cfg, const char* path);
int32_t rv_config_set_ivshmem_mib(RvVmConfig* cfg, uint64_t mib);
int32_t rv_config_validate(const RvVmConfig* cfg);

/* Virtual Machine lifecycle */
int32_t rv_vm_create(const RvVmConfig* cfg, RvVm** out_vm);
int32_t rv_vm_set_event_callback(RvVm* vm, RvEventCallback cb, void* user_data);
int32_t rv_vm_start(RvVm* vm);
int32_t rv_vm_pause(RvVm* vm);
int32_t rv_vm_resume(RvVm* vm);
int32_t rv_vm_stop(RvVm* vm);
int32_t rv_vm_state(const RvVm* vm);
void rv_vm_destroy(RvVm* vm);

#ifdef __cplusplus
}
#endif

#endif /* RENKU_VIRTUALIZATION_C_H */
