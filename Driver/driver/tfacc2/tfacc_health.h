/* Queue 0 telemetry, fault containment and offline TFACC pair maintenance. */
#ifndef TFACC_HEALTH_H
#define TFACC_HEALTH_H

#define TF_CMD_TAIL 0x12
#define TF_CMD_HEAD 0x13
#define TF_RESULT_HEAD 0x16
#define TF_QUEUE_RESET 0xfa
#define TF_SOFT_RESET (0xc012U | BIT(31) | BIT(5))

/* Exclude passive MMIO readers from reset and last-close register writes.
 * Lock order: tf_memory_mutex -> tf_monitor_mutex -> app_mutex. */
static DEFINE_MUTEX(tf_monitor_mutex);

static int tf_latch_timeout(struct tf_device *dev, const struct tf_queue_timeout *r,
                            pid_t owner)
{
    struct tf_core_health *health;
    u32 __iomem *reg;

    if (r->api_version != 1 || r->core < 0 || r->core >= chips * TFACC_REG_CNT ||
        !r->target || r->target > 64000 || r->wait_ms < 5000)
        return -EINVAL;
    if (dev->holdTFACCTgid[r->core] != owner)
        return -EPERM;
    reg = dev->ioreg[r->core];
    if (readl(reg + TF_CMD_TAIL) != r->target ||
        readl(reg + TF_RESULT_HEAD) == r->target)
        return -ESTALE;

    health = &dev->health[r->core];
    if (!health->timeout_ns) {
        health->timeout_ns = ktime_get_ns();
        health->wait_ms = r->wait_ms;
        dev->cache_pair[r->core / 2].faulted = true;
        pr_err("tfacc: result timeout on core %d, quarantining pair %d\n",
               r->core, r->core / 2);
    }
    return 0;
}

static int tf_report_timeout(struct tf_device *dev, void __user *arg)
{
    struct tf_queue_timeout report;
    int err;

    if (copy_from_user(&report, arg, sizeof(report)))
        return -EFAULT;
    mutex_lock(&app_mutex);
    err = tf_latch_timeout(dev, &report, current->tgid);
    mutex_unlock(&app_mutex);
    return err;
}

/* Use the permanent mappings, including the chip offset. No ioremap or
 * unbounded polling under the last-close spinlock. Cache offsets are bytes. */
static int tf_enable_cache_checked(struct tf_device *dev, int core)
{
    u8 __iomem *cache = dev->ioreg_cache[core];
    u32 ack;

    writel(1, cache + 0x50);
    if (readl_poll_timeout(cache + 0x54, ack, ack == 1, 1,
                           TF_CACHE_INVALID_TIMEOUT_US))
        return -ETIMEDOUT;
    writel(readl(cache + 4) | BIT(6), cache + 4);
    return (readl(cache + 4) & BIT(6)) ? 0 : -EIO;
}

/* Keep normal last-close behaviour for healthy pairs. A fault can mean an
 * outstanding cache request. Do not overwrite it or clear evidence here. */
static void tf_last_close(struct tf_device *dev)
{
    int first, i;

    mutex_lock(&tf_monitor_mutex);
    for (first = 0; first < chips * TFACC_REG_CNT; first += 2) {
        struct tf_cache_pair *pair = &dev->cache_pair[first / 2];

        if (pair->faulted)
            continue;
        if (first % TFACC_REG_CNT >= 4) {
            for (i = first; i < first + 2; ++i) {
                u32 __iomem *reg = dev->ioreg[i];

                writel(TF_SOFT_RESET, reg + REG_CHICKEN_BASE);
            }
        }
        for (i = first; i < first + 2; ++i) {
            if (tf_enable_cache_checked(dev, i)) {
                pair->faulted = true;
                pr_err("tfacc: cache enable failed at last close on core %d\n", i);
                break;
            }
        }
    }
    mutex_unlock(&tf_monitor_mutex);
}

/* Mirror the driver's cold-start sequence, including MAU and cache reset.
 * Full cores reset together. Reset both Lite siblings too: L1 ownership,
 * cache faults and re-admission all operate on pairs. No PLL/ACP changes. */
static void tf_soft_reset_pair(struct tf_device *dev, int first)
{
    u32 __iomem *a = dev->ioreg[first];
    u32 __iomem *b = dev->ioreg[first + 1];
    int i;

    for (i = first + 1; i >= first; --i) {
        u8 __iomem *cache = dev->ioreg_cache[i];

        writel(0, cache + 0xe0);
        writel(0, cache + 0xf8);
        writel(0, cache + 0xfc);
    }
    if (first % TFACC_REG_CNT < 4) {
        writel(0x101, b + TF_QUEUE_RESET);
        writel(0x101, a + TF_QUEUE_RESET);
        writel(BIT(5), b + REG_CHICKEN_BASE);
        writel(BIT(5), a + REG_CHICKEN_BASE);
        writel(readl(b + REG_CHICKEN_BASE) | BIT(5), b + REG_CHICKEN_BASE);
        writel(readl(b + REG_CHICKEN_BASE) & ~BIT(5), b + REG_CHICKEN_BASE);
        writel(TF_SOFT_RESET, a + REG_CHICKEN_BASE);
        wmb();
        writel(0, a + TF_QUEUE_RESET);
        writel(0, b + TF_QUEUE_RESET);
    } else {
        writel(1, a + TF_QUEUE_RESET);
        writel(TF_SOFT_RESET, a + REG_CHICKEN_BASE);
        writel(1, b + TF_QUEUE_RESET);
        writel(TF_SOFT_RESET, b + REG_CHICKEN_BASE);
    }

    /* Same queue initialization as RuntimeState::SetupQueue, without a
     * command submission or access to a former user's DMA buffers. */
    for (i = first; i < first + 2; ++i) {
        u32 __iomem *reg = dev->ioreg[i];
        int q;

        writel(BIT(4), reg + TF_QUEUE_RESET);
        wmb();
        for (q = 0; q < 4; ++q) {
            writel(0, reg + TF_RESULT_HEAD + q * 0x20);
            writel(0, reg + TF_CMD_TAIL + q * 0x20);
        }
        wmb();
        writel(0, reg + TF_QUEUE_RESET);
        readl(reg + TF_QUEUE_RESET);
    }
}

/* Offline self-test: identity, queue state and a full cache discard with a
 * bounded ACK on each controller. Does not submit a tensor workload. */
static int tf_test_pair(struct tf_device *dev, int first, bool after_reset)
{
    int i, err;

    for (i = first; i < first + 2; ++i) {
        u32 __iomem *reg = dev->ioreg[i];
        u32 version = readl(reg), id = readl(reg + 1);
        u32 tail = readl(reg + TF_CMD_TAIL);

        if (!version || version == U32_MAX || !id || id == U32_MAX)
            return -EIO;
        if ((after_reset && tail) || (readl(reg + TF_CMD_HEAD) & 0xffff) != tail ||
            readl(reg + TF_RESULT_HEAD) != tail)
            return -EIO;
        if (after_reset) {
            err = tf_enable_cache_checked(dev, i);
            if (err)
                return err;
        }
    }
    return tf_cache_issue(dev, first, 0, 0);
}

/* tf_memory_mutex spans preflight, hardware and publication. isBusy counts
 * open files (including mmap references), unlike the bounded PID history.
 * No ioctl can run and tf_open cannot admit a new client while we test. */
static int tf_maintain(struct tf_device *dev, int core, bool reset)
{
    int count = chips * TFACC_REG_CNT;
    int start, end, i, first, err = 0;

    if (efuse || !dev)
        return -ENODEV;
    if (core < -1 || core >= count)
        return -EINVAL;
    start = core < 0 ? 0 : core & ~1;
    end = core < 0 ? count : start + 2;
    if (!mutex_trylock(&tf_memory_mutex))
        return -EBUSY;
    if (dev->isBusy) {
        mutex_unlock(&tf_memory_mutex);
        return -EBUSY;
    }
    mutex_lock(&tf_monitor_mutex);
    for (i = start; i < end; ++i) {
        if (dev->holdTFACCTgid[i] != -1 || dev->cache_pair[i / 2].servicing) {
            err = -EBUSY;
            goto out;
        }
        if (!reset && dev->cache_pair[i / 2].faulted) {
            err = -EIO;
            goto out;
        }
    }

    for (first = start; first < end; first += 2) {
        struct tf_cache_pair *pair = &dev->cache_pair[first / 2];

        if (reset)
            tf_soft_reset_pair(dev, first);
        err = tf_test_pair(dev, first, reset);
        pair->faulted = !!err;
        if (err) {
            pr_err("tfacc: %s failed on cores %d-%d (%d), pair quarantined\n",
                   reset ? "reset" : "self-test", first, first + 1, err);
            break;
        }
        pair->cached_tgid = -1;
        pair->retired = false;
        if (reset) {
            for (i = first; i < first + 2; ++i) {
                dev->health[i].reset_total++;
                dev->health[i].timeout_ns = 0;
            }
            pr_info("tfacc: reset and self-test passed on cores %d-%d\n",
                    first, first + 1);
        }
    }
out:
    mutex_unlock(&tf_monitor_mutex);
    mutex_unlock(&tf_memory_mutex);
    return err;
}

#endif
