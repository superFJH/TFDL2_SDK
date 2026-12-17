#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace tfllm::detail {
// A synchronous forward may recycle *released* host allocations across layers.
// Live vectors own ordinary allocator storage and never point back to the pool.
// In particular a returned image embedding may outlive this scope or be freed
// on another thread. Device buffers, DMA addresses and HIGHs never enter here.
class HostActivationPool {
    struct Block {uint16_t* data;size_t count;};
    static constexpr size_t MaxBlocks=24;
    Block free_[MaxBlocks];
    size_t size_=0,bytes_=0;
    const size_t limit_;
    inline static thread_local HostActivationPool* current_=nullptr;
    HostActivationPool* const previous_=current_;
public:
    static constexpr size_t MinElements=(256*1024)/sizeof(uint16_t);
    static size_t ConfiguredBytes();
    explicit HostActivationPool(size_t limit=ConfiguredBytes()) noexcept :limit_(limit) {
        current_=this;
    }
    HostActivationPool(const HostActivationPool&)=delete;
    HostActivationPool& operator=(const HostActivationPool&)=delete;
    ~HostActivationPool() {
        current_=previous_;
        for(size_t i=0;i<size_;++i)
            std::allocator<uint16_t>{}.deallocate(free_[i].data,free_[i].count);
    }
    size_t CachedBytes() const noexcept {return bytes_;}
    static HostActivationPool* Current() noexcept {return current_;}
    uint16_t* Take(size_t n) noexcept {
        for(size_t i=size_;i>0;--i)if(free_[i-1].count==n) {
            auto* data=free_[i-1].data;
            free_[i-1]=free_[--size_];
            bytes_-=n*sizeof(uint16_t);
            return data;
        }
        return nullptr;
    }
    bool Recycle(uint16_t* data,size_t n) noexcept {
        if(size_==MaxBlocks || n>(limit_-bytes_)/sizeof(uint16_t))return false;
        free_[size_++]={data,n};
        bytes_+=n*sizeof(uint16_t);
        return true;
    }
};
}
