/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef TFACC_HEALTH_UAPI_H
#define TFACC_HEALTH_UAPI_H

#include <linux/types.h>
#ifdef __KERNEL__
#include <linux/ioctl.h>
#else
#include <sys/ioctl.h>
#endif

/* Queue 0 only. Report while the timed-out command is still owned. */
struct tf_queue_timeout {
    __u32 api_version;
    __s32 core;
    __u32 target;
    __u32 wait_ms;
};

#define TF_REPORT_TIMEOUT _IOW('x', 16, struct tf_queue_timeout)
#endif
