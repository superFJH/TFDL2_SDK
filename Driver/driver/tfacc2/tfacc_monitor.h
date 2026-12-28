/* Telemetry reads never open the device or write MMIO. Maintenance has
 * separate write-only attributes. Removal drains both before iounmap. */
#ifndef TFACC_MONITOR_H
#define TFACC_MONITOR_H

/* The SDK submits to queue 0. Its head shares a word with queue depth.
 * Queue indices in register.h are words, cache.h offsets below are bytes. */
static ssize_t tf_pending_show(struct device *device,
                               struct device_attribute *attr, char *buf)
{
    struct tf_device *dev = dev_get_drvdata(device);
    u32 mask = 0;
    int i;

    if (!dev)
        return -ENODEV;
    mutex_lock(&tf_monitor_mutex);
    for (i = 0; i < chips * TFACC_REG_CNT; ++i) {
        u32 __iomem *reg = dev->ioreg[i];
        u32 tail = readl(reg + 0x12);
        u32 head = readl(reg + 0x13) & 0xffff;

        if (tail && head != tail)
            mask |= BIT(i);
    }
    mutex_unlock(&tf_monitor_mutex);
    return scnprintf(buf, PAGE_SIZE, "%u\n", mask);
}

/* Queue head, tail, acknowledged result, lease generation, successful
 * maintenance resets, quarantine flag and latched SDK timeout age in ms.
 * 32 rows fit in 4 KiB. No DMA addresses or client identifiers. */
static ssize_t tf_progress_show(struct device *device,
                                struct device_attribute *attr, char *buf)
{
    struct tf_device *dev = dev_get_drvdata(device);
    int i, n = 0;

    if (!dev)
        return -ENODEV;
    mutex_lock(&tf_monitor_mutex);
    for (i = 0; i < chips * TFACC_REG_CNT; ++i) {
        u32 __iomem *reg = dev->ioreg[i];
        struct tf_core_health health;
        u64 age_ms = 0;
        bool faulted;

        mutex_lock(&app_mutex);
        health = dev->health[i];
        faulted = dev->cache_pair[i / 2].faulted;
        mutex_unlock(&app_mutex);
        if (health.timeout_ns)
            age_ms = health.wait_ms + div_u64(ktime_get_ns() - health.timeout_ns,
                                               NSEC_PER_MSEC);
        n += scnprintf(buf + n, PAGE_SIZE - n, "%u %u %u %u %llu %u %llu\n",
                       readl(reg + TF_CMD_HEAD) & 0xffff, readl(reg + TF_CMD_TAIL),
                       readl(reg + TF_RESULT_HEAD), health.lease, health.reset_total,
                       faulted, age_ms);
    }
    mutex_unlock(&tf_monitor_mutex);
    return n;
}

/* M0_R, M1_R, M0_W, M1_W. One row per controller, in global core order. */
static ssize_t tf_axi_show(struct device *device,
                           struct device_attribute *attr, char *buf)
{
    struct tf_device *dev = dev_get_drvdata(device);
    int i, n = 0;

    if (!dev)
        return -ENODEV;
    mutex_lock(&tf_monitor_mutex);
    for (i = 0; i < chips * TFACC_REG_CNT; ++i) {
        u8 __iomem *cache = dev->ioreg_cache[i];

        n += scnprintf(buf + n, PAGE_SIZE - n, "%u %u %u %u\n",
                       readl(cache + 0x118), readl(cache + 0x11c),
                       readl(cache + 0x108), readl(cache + 0x10c));
    }
    mutex_unlock(&tf_monitor_mutex);
    return n;
}

/* v1: version, cores, open PID slots, three sums in per mille.
 * Then one (15s per mille, owner TGID) per core and one
 * (reserved capacity, allocated, HugePage capacity, allocated) per chip.
 * The individual snapshots are independent. Never nest the three mutexes. */
static ssize_t tf_status_show(struct device *device,
                              struct device_attribute *attr, char *buf)
{
    struct tf_device *dev = dev_get_drvdata(device);
    struct tf_huge_region *region;
    struct {
        u64 capacity, allocated, huge, huge_allocated;
    } pool[MAX_TFACC_CNT / TFACC_REG_CNT] = {};
    int usage[MAX_TFACC_CNT + 3], owner[MAX_TFACC_CNT];
    int i, n, clients = 0;

    if (!dev)
        return -ENODEV;
    mutex_lock(&pid_mutex);
    for (i = 0; i < MAXPINLIST; ++i)
        clients += app_infos[i].pid >= 0;
    mutex_unlock(&pid_mutex);

    tf_collect_app_usage(usage);
    mutex_lock(&app_mutex);
    memcpy(owner, dev->holdTFACCTgid, sizeof(owner));
    mutex_unlock(&app_mutex);

    mutex_lock(&tf_memory_mutex);
    for (i = 0; i < reserveDDRBlcokCnt; ++i) {
        struct ReserveDDRBlock *block = &reserveDDRBlocks[i];

        pool[block->chipId].capacity += block->len;
        pool[block->chipId].allocated += block->offset;
    }
    list_for_each_entry(region, &tf_huge_regions, list) {
        pool[region->chip_id].huge += region->length;
        pool[region->chip_id].huge_allocated += region->offset;
    }
    mutex_unlock(&tf_memory_mutex);

    n = scnprintf(buf, PAGE_SIZE, "1 %d %d %d %d %d\n", chips * TFACC_REG_CNT,
                  clients, usage[0], usage[1], usage[2]);
    for (i = 0; i < chips * TFACC_REG_CNT; ++i)
        n += scnprintf(buf + n, PAGE_SIZE - n, "%d %d\n", usage[3 + i], owner[i]);
    for (i = 0; i < chips; ++i)
        n += scnprintf(buf + n, PAGE_SIZE - n, "%llu %llu %llu %llu\n",
                       pool[i].capacity, pool[i].allocated,
                       pool[i].huge, pool[i].huge_allocated);
    return n;
}

static struct device_attribute tf_attr_pending = __ATTR(pending, 0440, tf_pending_show, NULL);
static struct device_attribute tf_attr_axi = __ATTR(axi, 0440, tf_axi_show, NULL);
static struct device_attribute tf_attr_status = __ATTR(status, 0440, tf_status_show, NULL);
static struct device_attribute tf_attr_progress = __ATTR(progress, 0440, tf_progress_show, NULL);

static ssize_t tf_maintenance_store(struct device *device, struct device_attribute *attr,
                                    const char *buf, size_t count)
{
    int core = -1, err;

    if (!capable(CAP_SYS_ADMIN))
        return -EPERM;
    if (!sysfs_streq(buf, "all") && (kstrtoint(buf, 10, &core) || core < 0))
        return -EINVAL;
    err = tf_maintain(dev_get_drvdata(device), core, !strcmp(attr->attr.name, "reset"));
    if (err)
        return err;
    return count;
}

static struct device_attribute tf_attr_reset = __ATTR(reset, 0200, NULL, tf_maintenance_store);
static struct device_attribute tf_attr_test = __ATTR(self_test, 0200, NULL, tf_maintenance_store);

static struct attribute *tf_monitor_attrs[] = {
    &tf_attr_pending.attr, &tf_attr_axi.attr, &tf_attr_status.attr,
    &tf_attr_progress.attr, &tf_attr_reset.attr, &tf_attr_test.attr, NULL,
};
static const struct attribute_group tf_monitor_group = {
    .name = "tfsmi",
    .attrs = tf_monitor_attrs,
};
static const struct attribute_group *tf_monitor_groups[] = { &tf_monitor_group, NULL };

#endif
