/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 RenkuOS Contributors
 *
 * Native RenkuOS / Haiku C++ Virtualization Kit header.
 * Link with: -lvirtualization (-lbe on RenkuOS for BMessenger events).
 * IMPORTANT: Do NOT compile RenkuOS libbe.so consumers with -fno-rtti.
 */

#ifndef _VIRTUALIZATION_VIRTUAL_MACHINE_H
#define _VIRTUALIZATION_VIRTUAL_MACHINE_H

#include <virtualization/virtualization_c.h>

#include <string>

#ifdef __HAIKU__
#include <Errors.h>
#include <Message.h>
#include <Messenger.h>
#else
#include <cerrno>
typedef int32_t status_t;
#ifndef B_OK
#define B_OK ((status_t)0)
#endif
#ifndef B_BAD_VALUE
#define B_BAD_VALUE ((status_t)-EINVAL)
#endif
#ifndef B_NO_MEMORY
#define B_NO_MEMORY ((status_t)-ENOMEM)
#endif
#ifndef B_NOT_SUPPORTED
#define B_NOT_SUPPORTED ((status_t)-ENOTSUP)
#endif
#ifndef B_IO_ERROR
#define B_IO_ERROR ((status_t)-EIO)
#endif
#ifndef B_BUSY
#define B_BUSY ((status_t)-EBUSY)
#endif
#ifndef B_ERROR
#define B_ERROR ((status_t)-1)
#endif
#ifndef B_NO_INIT
#define B_NO_INIT ((status_t)-2)
#endif
#endif

namespace BVirtualization {

static constexpr uint32_t B_VM_STATE_CHANGED = 0x766D5343U; /* 'vmSC' */

struct BVMPciPassthrough {
	uint16_t segment;
	uint8_t bus;
	uint8_t device;
	uint8_t function;
};

inline status_t
MapRvError(int32_t rc)
{
	switch (rc) {
		case RV_OK:
			return B_OK;
		case RV_ERR_INVALID_ARG:
			return B_BAD_VALUE;
		case RV_ERR_NO_MEMORY:
			return B_NO_MEMORY;
		case RV_ERR_UNSUPPORTED:
			return B_NOT_SUPPORTED;
		case RV_ERR_IO:
			return B_IO_ERROR;
		case RV_ERR_BUSY:
			return B_BUSY;
		default:
			return B_ERROR;
	}
}

inline std::string
LastErrorString()
{
	char buf[512];
	size_t n = rv_last_error(buf, sizeof(buf));
	if (n == 0)
		return std::string();
	return std::string(buf);
}

class BVMConfig {
public:
	BVMConfig()
		: fHandle(rv_config_new())
	{
	}

	~BVMConfig()
	{
		if (fHandle != nullptr) {
			rv_config_free(fHandle);
			fHandle = nullptr;
		}
	}

	BVMConfig(const BVMConfig&) = delete;
	BVMConfig& operator=(const BVMConfig&) = delete;

	BVMConfig(BVMConfig&& other) noexcept
		: fHandle(other.fHandle)
	{
		other.fHandle = nullptr;
	}

	BVMConfig& operator=(BVMConfig&& other) noexcept
	{
		if (this != &other) {
			if (fHandle != nullptr)
				rv_config_free(fHandle);
			fHandle = other.fHandle;
			other.fHandle = nullptr;
		}
		return *this;
	}

	status_t InitCheck() const
	{
		return fHandle != nullptr ? B_OK : B_NO_MEMORY;
	}

	status_t SetKernel(const char* path)
	{
		return MapRvError(rv_config_set_kernel(fHandle, path));
	}

	status_t SetInitrd(const char* path)
	{
		return MapRvError(rv_config_set_initrd(fHandle, path));
	}

	status_t SetCmdline(const char* cmdline)
	{
		return MapRvError(rv_config_set_cmdline(fHandle, cmdline));
	}

	status_t SetMemoryMiB(uint64_t mib)
	{
		return MapRvError(rv_config_set_memory_mib(fHandle, mib));
	}

	status_t SetCpus(uint8_t cpus)
	{
		return MapRvError(rv_config_set_cpus(fHandle, cpus));
	}

	status_t AddDisk(const char* path, bool readOnly = false)
	{
		return MapRvError(rv_config_add_disk(fHandle, path, readOnly));
	}

	status_t AddPassthrough(const BVMPciPassthrough& bdf)
	{
		return MapRvError(rv_config_add_passthrough(
			fHandle, bdf.segment, bdf.bus, bdf.device, bdf.function));
	}

	status_t AddAcpiTable(const char* path)
	{
		return MapRvError(rv_config_add_acpi_table(fHandle, path));
	}

	status_t SetVsockSocket(const char* path)
	{
		return MapRvError(rv_config_set_vsock_socket(fHandle, path));
	}

	status_t SetIvshmemMiB(uint64_t mib)
	{
		return MapRvError(rv_config_set_ivshmem_mib(fHandle, mib));
	}

	status_t Validate() const
	{
		return MapRvError(rv_config_validate(fHandle));
	}

	const RvVmConfig* RawHandle() const { return fHandle; }

private:
	RvVmConfig* fHandle;
};

class BVirtualMachine {
public:
	explicit BVirtualMachine(const BVMConfig& config)
		: fHandle(nullptr),
		  fInitStatus(B_NO_INIT)
	{
		int32_t rc = rv_vm_create(config.RawHandle(), &fHandle);
		fInitStatus = MapRvError(rc);
	}

	~BVirtualMachine()
	{
		if (fHandle != nullptr) {
			rv_vm_set_event_callback(fHandle, nullptr, nullptr);
			rv_vm_destroy(fHandle);
			fHandle = nullptr;
		}
	}

	BVirtualMachine(const BVirtualMachine&) = delete;
	BVirtualMachine& operator=(const BVirtualMachine&) = delete;

	status_t InitCheck() const { return fInitStatus; }

	status_t Start() { return MapRvError(rv_vm_start(fHandle)); }
	status_t Pause() { return MapRvError(rv_vm_pause(fHandle)); }
	status_t Resume() { return MapRvError(rv_vm_resume(fHandle)); }
	status_t Stop() { return MapRvError(rv_vm_stop(fHandle)); }

	int32_t State() const { return rv_vm_state(fHandle); }

	status_t SetEventCallback(RvEventCallback cb, void* userData)
	{
		return MapRvError(rv_vm_set_event_callback(fHandle, cb, userData));
	}

#ifdef __HAIKU__
	status_t SetEventTarget(const BMessenger& target)
	{
		// Detach callback first so the worker thread cannot read fMessenger during update.
		rv_vm_set_event_callback(fHandle, nullptr, nullptr);
		fMessenger = target;
		if (!fMessenger.IsValid())
			return B_OK;
		return MapRvError(rv_vm_set_event_callback(
			fHandle, &BVirtualMachine::_HandleEvent, this));
	}
#endif

private:
#ifdef __HAIKU__
	static void _HandleEvent(int32_t event, int32_t code, void* userData)
	{
		auto* self = static_cast<BVirtualMachine*>(userData);
		if (self == nullptr || !self->fMessenger.IsValid())
			return;
		BMessage msg(B_VM_STATE_CHANGED);
		msg.AddInt32("rv_event", event);
		msg.AddInt32("rv_code", code);
		self->fMessenger.SendMessage(&msg);
	}

	BMessenger fMessenger;
#endif

	RvVm* fHandle;
	status_t fInitStatus;
};

} // namespace BVirtualization

#endif /* _VIRTUALIZATION_VIRTUAL_MACHINE_H */
