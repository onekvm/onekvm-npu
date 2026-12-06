/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/*
 * Handle-based user interface of the OneKVM RV1106 NPU driver.
 *
 * Device node: /dev/onekvm-rknpu, mode 0600, root only.
 *
 * SECURITY: the NPU has no IOMMU. Every buffer is physically contiguous and
 * the register command (regcmd) buffers submitted through
 * ONEKVM_RKNPU_IOCTL_SUBMIT program the DMA engines directly. A regcmd
 * buffer can therefore make the NPU read or write any physical address, and
 * the kernel does not validate regcmd contents. This is why the node is
 * restricted to root (and to CAP_SYS_RAWIO at open time) and must never be
 * exposed to unprivileged users or containers. A kernel regcmd validator is
 * a possible future addition.
 *
 * The call structure mirrors the mainline Rockchip "rocket" accel UAPI
 * (CREATE_BO / PREP_BO / FINI_BO / SUBMIT with regcmd tasks and BO handle
 * lists) so that a later move to rocket needs only a thin shim. Differences:
 * this is a plain character device without DRM, SUBMIT is synchronous, and
 * PREP_BO timeouts are absolute CLOCK_MONOTONIC nanoseconds as in rocket.
 *
 * No kernel pointer is ever returned to user space. Buffers are identified
 * by per-file-descriptor handles; handles are not valid across descriptors
 * (use EXPORT_BO / IMPORT_BO to share a buffer between processes).
 */
#ifndef _UAPI_LINUX_ONEKVM_RKNPU_H
#define _UAPI_LINUX_ONEKVM_RKNPU_H

#include <linux/ioctl.h>
#include <linux/types.h>

#if defined(__cplusplus)
extern "C" {
#endif

#define ONEKVM_RKNPU_UAPI_VERSION	2

#define ONEKVM_RKNPU_IOC_MAGIC		0xB9

/* Limits enforced by the kernel. */
#define ONEKVM_RKNPU_MAX_BO_SIZE	(64u << 20)
#define ONEKVM_RKNPU_MAX_JOBS		64u
#define ONEKVM_RKNPU_MAX_TASKS		4096u
#define ONEKVM_RKNPU_MAX_BO_HANDLES	256u
#define ONEKVM_RKNPU_MAX_TIMEOUT_NS	(60ull * 1000000000ull)

/**
 * struct onekvm_rknpu_create_bo - ioctl argument for ONEKVM_RKNPU_IOCTL_CREATE_BO.
 *
 * Allocates a physically contiguous, write-combined buffer.
 */
struct onekvm_rknpu_create_bo {
	/** Input: Requested size in bytes; rounded up to a page multiple. */
	__u32 size;

	/** Output: Handle of the new BO. Never zero. */
	__u32 handle;

	/** Output: DMA address of the BO as seen by the NPU. */
	__u64 dma_address;

	/**
	 * Output: Offset to pass to mmap() on the device fd to map the BO.
	 * The mapping is write-combined and must be MAP_SHARED.
	 */
	__u64 offset;
};

/** struct onekvm_rknpu_destroy_bo - argument of ONEKVM_RKNPU_IOCTL_DESTROY_BO. */
struct onekvm_rknpu_destroy_bo {
	/** Input: Handle of the BO. Running jobs keep their own reference. */
	__u32 handle;

	/** Reserved, must be zero. */
	__u32 reserved;
};

/**
 * struct onekvm_rknpu_prep_bo - start CPU ownership of a BO.
 *
 * Waits for queued or running jobs that reference the BO, then prepares the
 * buffer for CPU access.
 */
struct onekvm_rknpu_prep_bo {
	/** Input: Handle of the BO. */
	__u32 handle;

	/** Reserved, must be zero. */
	__u32 reserved;

	/**
	 * Input: Absolute CLOCK_MONOTONIC deadline in nanoseconds. A deadline
	 * in the past polls once. Fails with -ETIMEDOUT if the BO is still
	 * busy at the deadline.
	 */
	__s64 timeout_ns;
};

/** struct onekvm_rknpu_fini_bo - end CPU ownership, make writes visible to the NPU. */
struct onekvm_rknpu_fini_bo {
	/** Input: Handle of the BO. */
	__u32 handle;

	/** Reserved, must be zero. */
	__u32 reserved;
};

/** Task flags. */
#define ONEKVM_RKNPU_TASK_PINGPONG	(1u << 0) /* Set TASK_CON ping-pong enable. */
#define ONEKVM_RKNPU_TASK_FLAGS_MASK	ONEKVM_RKNPU_TASK_PINGPONG

/**
 * struct onekvm_rknpu_task - one register command stream run on the NPU.
 *
 * The kernel kicks every task on its own (task number 1) and waits for the
 * completion interrupt described by @int_mask before starting the next one.
 */
struct onekvm_rknpu_task {
	/** Input: Handle of the BO holding the regcmd buffer. */
	__u32 regcmd_handle;

	/** Input: Byte offset of the regcmd buffer inside the BO, 16-byte aligned. */
	__u32 regcmd_offset;

	/**
	 * Input: Number of 64-bit commands the PC front end fetches,
	 * including any trailing PC-chain / operation-enable entries that the
	 * regcmd generator appended. Must be at least 1. The fetch is
	 * rounded up to the PC data beat (two commands on RV1106), and the
	 * rounded range must fit in the BO.
	 */
	__u32 regcmd_count;

	/**
	 * Input: Interrupt status bits that signal completion (INT_MASK
	 * register). Non-zero, only bits 0..16. Status bits are compared in
	 * pairs (bit 2n and 2n+1 count as one), as the vendor driver does.
	 */
	__u32 int_mask;

	/** Input: ONEKVM_RKNPU_TASK_* flags. */
	__u32 flags;

	/** Reserved, must be zero. */
	__u32 reserved;
};

/**
 * struct onekvm_rknpu_job - tasks run back to back on the NPU.
 *
 * Jobs are serialized across all file descriptors; the NPU runs one task at
 * a time. The timeout of ONEKVM_RKNPU_IOCTL_SUBMIT applies to each job.
 */
struct onekvm_rknpu_job {
	/** Input: Pointer to an array of struct onekvm_rknpu_task. */
	__u64 tasks;

	/** Input: Pointer to a __u32 array of BO handles the job reads. */
	__u64 in_bo_handles;

	/** Input: Pointer to a __u32 array of BO handles the job writes. */
	__u64 out_bo_handles;

	/** Input: Number of tasks, 1..ONEKVM_RKNPU_MAX_TASKS. */
	__u32 task_count;

	/** Input: Size in bytes of one struct onekvm_rknpu_task in @tasks. */
	__u32 task_struct_size;

	/** Input: Number of input handles. */
	__u32 in_bo_handle_count;

	/** Input: Number of output handles. */
	__u32 out_bo_handle_count;
};

/**
 * struct onekvm_rknpu_submit - argument of ONEKVM_RKNPU_IOCTL_SUBMIT.
 *
 * Blocks until all jobs finished or one failed. BOs named in the handle
 * lists, and every regcmd BO, are marked busy from the time the ioctl
 * validates them, so PREP_BO on another thread waits for the job. On
 * failure the NPU is soft reset and the remaining jobs are not run.
 * Errors: -ETIMEDOUT (job timeout, NPU reset), -EINTR (interrupted while
 * waiting for the NPU, nothing of that job ran), -EINVAL, -ENOENT (bad
 * handle), -EFAULT.
 */
struct onekvm_rknpu_submit {
	/** Input: Pointer to an array of struct onekvm_rknpu_job. */
	__u64 jobs;

	/** Input: Number of jobs, 1..ONEKVM_RKNPU_MAX_JOBS. */
	__u32 job_count;

	/** Input: Size in bytes of one struct onekvm_rknpu_job in @jobs. */
	__u32 job_struct_size;

	/**
	 * Input: Per-job timeout in nanoseconds, relative. 0 selects the
	 * module default. Limited to ONEKVM_RKNPU_MAX_TIMEOUT_NS.
	 */
	__u64 timeout_ns;

	/** Input: Reserved, must be zero. */
	__u64 flags;

	/** Output: Number of jobs that completed successfully. */
	__u32 completed_jobs;

	/** Output: Number of tasks that completed successfully. */
	__u32 completed_tasks;

	/** Output: Time the NPU was busy with the completed tasks, in nanoseconds. */
	__u64 hw_time_ns;

	/*
	 * Debug outputs for the last job that ran in this call, filled on
	 * success and on -ETIMEDOUT (read before the reset). All values are
	 * raw register values, not multiplied by pc_data_amount_scale.
	 * The DMA counters were cleared before that job and are cumulative
	 * over its tasks.
	 */

	/** Output: PC INTERRUPT_RAW_STATUS (0x2c) of the last task: bits seen by the
	 * interrupt handler before it cleared them, ORed with the live register
	 * at completion or timeout. */
	__u32 last_int_raw_status;

	/** Output: PC TASK_STATUS (0x3c) after the last task, masked to the task number field. */
	__u32 last_task_status;

	/** Output: DMA data read counter (old_top 0x8038). */
	__u32 dma_data_read;

	/** Output: DMA weight read counter (old_top 0x803c). */
	__u32 dma_weight_read;

	/** Output: DMA data write counter (old_top 0x8034). */
	__u32 dma_data_write;

	/** Reserved, zero. */
	__u32 reserved;
};

/** struct onekvm_rknpu_query - argument of ONEKVM_RKNPU_IOCTL_QUERY. */
struct onekvm_rknpu_query {
	/** Output: VERSION register (offset 0x0). */
	__u32 hw_version;

	/** Output: VERSION_NUM register (offset 0x4), low 16 bits. */
	__u32 hw_version_num;

	/** Output: Driver version as major * 10000 + minor * 100 + patch. */
	__u32 drv_version;

	/** Output: ONEKVM_RKNPU_UAPI_VERSION. */
	__u32 uapi_version;

	/** Output: ACLK rate in Hz. */
	__u32 aclk_rate_hz;

	/** Output: HCLK rate in Hz. */
	__u32 hclk_rate_hz;

	/** Output: Width of the TASK_CON task number field in bits. */
	__u32 pc_task_number_bits;

	/** Output: Commands fetched per PC data beat. */
	__u32 pc_data_amount_scale;

	/** Output: Required alignment of regcmd_offset and DMA addresses. */
	__u32 regcmd_align;

	/** Output: ONEKVM_RKNPU_MAX_BO_SIZE. */
	__u32 max_bo_size;

	/** Reserved, zero. */
	__u32 reserved[6];
};

/** struct onekvm_rknpu_export_bo - argument of ONEKVM_RKNPU_IOCTL_EXPORT_BO. */
struct onekvm_rknpu_export_bo {
	/** Input: Handle of the BO. */
	__u32 handle;

	/** Input: O_CLOEXEC or 0. */
	__u32 flags;

	/** Output: dma-buf file descriptor. */
	__s32 fd;

	/** Reserved, must be zero. */
	__u32 reserved;
};

/**
 * struct onekvm_rknpu_import_bo - argument of ONEKVM_RKNPU_IOCTL_IMPORT_BO.
 *
 * Imports a dma-buf that maps to a single contiguous DMA range below 4 GiB,
 * for example one exported by EXPORT_BO from another process.
 */
struct onekvm_rknpu_import_bo {
	/** Input: dma-buf file descriptor. */
	__s32 fd;

	/** Reserved, must be zero. */
	__u32 flags;

	/** Output: Handle in this file descriptor. */
	__u32 handle;

	/** Reserved, must be zero. */
	__u32 reserved;

	/** Output: DMA address as seen by the NPU. */
	__u64 dma_address;

	/** Output: mmap() offset, as in struct onekvm_rknpu_create_bo. */
	__u64 offset;

	/** Output: Size of the BO in bytes. */
	__u64 size;
};

#define ONEKVM_RKNPU_IOCTL_CREATE_BO	_IOWR(ONEKVM_RKNPU_IOC_MAGIC, 0x00, struct onekvm_rknpu_create_bo)
#define ONEKVM_RKNPU_IOCTL_DESTROY_BO	_IOW(ONEKVM_RKNPU_IOC_MAGIC, 0x01, struct onekvm_rknpu_destroy_bo)
#define ONEKVM_RKNPU_IOCTL_PREP_BO	_IOW(ONEKVM_RKNPU_IOC_MAGIC, 0x02, struct onekvm_rknpu_prep_bo)
#define ONEKVM_RKNPU_IOCTL_FINI_BO	_IOW(ONEKVM_RKNPU_IOC_MAGIC, 0x03, struct onekvm_rknpu_fini_bo)
#define ONEKVM_RKNPU_IOCTL_SUBMIT	_IOWR(ONEKVM_RKNPU_IOC_MAGIC, 0x04, struct onekvm_rknpu_submit)
#define ONEKVM_RKNPU_IOCTL_QUERY	_IOR(ONEKVM_RKNPU_IOC_MAGIC, 0x05, struct onekvm_rknpu_query)
#define ONEKVM_RKNPU_IOCTL_EXPORT_BO	_IOWR(ONEKVM_RKNPU_IOC_MAGIC, 0x06, struct onekvm_rknpu_export_bo)
#define ONEKVM_RKNPU_IOCTL_IMPORT_BO	_IOWR(ONEKVM_RKNPU_IOC_MAGIC, 0x07, struct onekvm_rknpu_import_bo)

#if defined(__cplusplus)
}
#endif

#endif /* _UAPI_LINUX_ONEKVM_RKNPU_H */
