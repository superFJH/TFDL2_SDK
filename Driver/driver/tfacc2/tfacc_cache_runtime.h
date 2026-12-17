/* Internal tfacc2 cache helpers. No change to the userspace ioctl layout. */
#ifndef TFACC_CACHE_RUNTIME_H
#define TFACC_CACHE_RUNTIME_H

#define TF_CACHE_INVALID_REQ_OFFSET       0x0058
#define TF_CACHE_INVALID_ADDR_OFFSET      0x005c
#define TF_CACHE_INVALID_ADDR_HI_OFFSET   0x0060
#define TF_CACHE_INVALID_LEN_OFFSET       0x0064
#define TF_CACHE_INVALID_ACK_OFFSET       0x0068
#define TF_CACHE_INVALID_NUM_OFFSET       0x0240
#define TF_CACHE_INVALID_STRIDE_OFFSET    0x0244
#define TF_CACHE_MAKE_INVALID_RANGE       1U
#define TF_CACHE_MAKE_INVALID_ALL         7U
#define TF_CACHE_INVALID_TIMEOUT_US       1000000U
#define TF_CACHE_IDLE_TIMEOUT_MS          5000U

/* Only called for a reserved, idle pair. A zero length is the internal
 * full discard used at a lifetime boundary, never a user range request. */
static int tf_cache_issue(struct tf_device *dev, int first, u64 addr, u32 length)
{
    int core;

    for (core = first; core < first + 2; ++core) {
        u8 __iomem *cache = dev->ioreg_cache[core];
        u32 ack;

        if (!cache)
            return -ENODEV;
        /* A previous command may have selected strided maintenance. */
        writel(0, cache + TF_CACHE_INVALID_NUM_OFFSET);
        writel(0, cache + TF_CACHE_INVALID_STRIDE_OFFSET);
        writel(lower_32_bits(addr), cache + TF_CACHE_INVALID_ADDR_OFFSET);
        writel(upper_32_bits(addr), cache + TF_CACHE_INVALID_ADDR_HI_OFFSET);
        writel(length ? length : U32_MAX, cache + TF_CACHE_INVALID_LEN_OFFSET);
        writel(length ? TF_CACHE_MAKE_INVALID_RANGE : TF_CACHE_MAKE_INVALID_ALL,
               cache + TF_CACHE_INVALID_REQ_OFFSET);
        if (readl_poll_timeout(cache + TF_CACHE_INVALID_ACK_OFFSET, ack,
                               ack == 1U, 1, TF_CACHE_INVALID_TIMEOUT_US)) {
            pr_err("tfacc: cache ACK timeout core %d, quarantining pair %d\n",
                   core, first / 2);
            return -ETIMEDOUT;
        }
    }
    return 0;
}

/* Called and returned with app_mutex held. Reserve BOTH siblings before
 * dropping the mutex, so TF_APP_LOCK cannot race ADDR..REQ..ACK. Never
 * wait for hardware while holding the lock protecting unrelated pairs. */
static int tf_cache_service_locked(struct tf_device *dev, int first,
                                   u64 addr, u32 length)
{
    struct tf_cache_pair *pair = &dev->cache_pair[first / 2];
    int err;

    if (pair->faulted)
        return -EIO;
    if (pair->servicing || dev->holdTFACCTgid[first] != -1 ||
        dev->holdTFACCTgid[first + 1] != -1)
        return -EAGAIN;

    pair->servicing = true;
    mutex_unlock(&app_mutex);
    err = tf_cache_issue(dev, first, addr, length);
    mutex_lock(&app_mutex);
    pair->servicing = false;
    if (err) {
        /* Never replace a possibly outstanding request, even on retry. */
        pair->faulted = true;
    } else if (!length) {
        /* There were no users throughout the discard. A concurrent free
         * cannot have populated this pair while it was reserved. */
        pair->cached_tgid = -1;
        pair->retired = false;
    }
    wake_up_all(&pair->idle);
    return err;
}

/* Always under app_mutex, immediately before inserting a new owner.
 * Keep a conservative history, including both halves of a shared L1.
 * A pair that has served multiple processes may contain lines from any
 * of them until a full discard has completed. */
static int tf_cache_before_lock(struct tf_device *dev, int core, pid_t tgid)
{
    struct tf_cache_pair *pair = &dev->cache_pair[core / 2];
    int err;

    if (pair->faulted)
        return -EIO;
    if (pair->servicing)
        return -EAGAIN;
    /* A new process may use just one sibling on entry and attach the
     * other later without another driver call. Discard both before that
     * first grant, while the outgoing owner has finished its writeback. */
    if (pair->retired || (dev->holdTFACCTgid[core ^ 1] == -1 &&
                          pair->cached_tgid != -1 && pair->cached_tgid != tgid)) {
        err = tf_cache_service_locked(dev, core & ~1, 0, 0);
        if (err)
            return err;
    }
    if (pair->cached_tgid == -1)
        pair->cached_tgid = tgid;
    else if (pair->cached_tgid != tgid)
        pair->cached_tgid = 0;
    return 0;
}

/* Caller holds tf_memory_mutex, before publishing a reusable DMA hole.
 * chip == -1 covers process close; tgid == 0 covers a global reset. */
static void tf_cache_retire(struct tf_device *dev, int chip, pid_t tgid)
{
    int first = chip < 0 ? 0 : chip * TFACC_REG_CNT;
    int end = chip < 0 ? chips * TFACC_REG_CNT : first + TFACC_REG_CNT;

    mutex_lock(&app_mutex);
    for (; first < end; first += 2) {
        struct tf_cache_pair *pair = &dev->cache_pair[first / 2];

        if (!tgid || !pair->cached_tgid || pair->cached_tgid == tgid)
            pair->retired = true;
    }
    mutex_unlock(&app_mutex);
}

/* Both callers retry from a point with no live kbuf pointers. Release the
 * allocator mutex so a holder can finish, close its fd or free other buffers. */
static int tf_cache_retry(struct tf_device *dev, int first, bool allocation,
                          unsigned long deadline)
{
    struct tf_cache_pair *pair = &dev->cache_pair[first / 2];
    long remaining = (long)(deadline - jiffies);

    if (remaining <= 0)
        return -EBUSY;
    mutex_unlock(&tf_memory_mutex);
    /* Read only hints here. Recheck ownership and reserve under app_mutex
     * on every retry. Another acquirer can complete our discard for us. */
    remaining = wait_event_timeout(pair->idle,
            (allocation && !READ_ONCE(pair->retired)) ||
            (!READ_ONCE(pair->servicing) &&
             READ_ONCE(dev->holdTFACCTgid[first]) == -1 &&
             READ_ONCE(dev->holdTFACCTgid[first + 1]) == -1), remaining);
    mutex_lock(&tf_memory_mutex);
    return remaining ? 0 : -EBUSY;
}

/* Called under tf_memory_mutex before selecting any allocation. No MMIO
 * for fresh growth. Before reuse, each affected pair must independently
 * reach an idle point; never require all eight cores idle at once. */
static int tf_cache_prepare_allocation(struct tf_device *dev, int chip)
{
    unsigned long deadline = jiffies + msecs_to_jiffies(TF_CACHE_IDLE_TIMEOUT_MS);
    int start = chip * TFACC_REG_CNT;
    int first, err;

    do {
        err = 0;
        mutex_lock(&app_mutex);
        for (first = start; first < start + TFACC_REG_CNT; first += 2) {
            if (!dev->cache_pair[first / 2].retired)
                continue;
            err = tf_cache_service_locked(dev, first, 0, 0);
            if (err)
                break;
        }
        mutex_unlock(&app_mutex);
        if (err != -EAGAIN)
            return err;
        /* A concurrent free during the wait can dirty earlier pairs. */
        err = tf_cache_retry(dev, first, true, deadline);
    } while (!err);
    return err;
}

#endif
