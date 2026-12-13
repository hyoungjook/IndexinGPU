/*
 * Copyright 2026 Hyoungjoo Kim, Carnegie Mellon University
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#pragma once

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <dynamic_stack.hpp>
#include <nodes.hpp>

namespace GpuMasstree::traversal {

struct Slot {
  uint64_t sequence;
  uint32_t node;
  uint32_t job;
};

struct Counters {
  uint64_t head, tail, outstanding;
};

struct Queue {
  Slot* slots;
  Counters* counters;
  uint32_t capacity;  // Power of two, at least two.

  template <typename Tile>
  DEVICE_QUALIFIER void add_work(uint32_t count, const Tile& tile) const {
    if (count && tile.thread_rank() == 0)
      cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->outstanding)
          .fetch_add(count, cuda::memory_order_relaxed);
  }

  template <typename Tile>
  DEVICE_QUALIFIER void complete(const Tile& tile) const {
    tile.sync();
    if (tile.thread_rank() == 0)
      cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->outstanding)
          .fetch_sub(1, cuda::memory_order_release);
  }

  template <typename Tile>
  DEVICE_QUALIFIER bool done(const Tile& tile) const {
    uint32_t result = 0;
    if (tile.thread_rank() == 0)
      result = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->outstanding)
                   .load(cuda::memory_order_acquire) == 0;
    return tile.shfl(result, 0);
  }

  // Used only by the seeding kernel, before workers start; roots must fit.
  DEVICE_QUALIFIER void seed(uint32_t node, uint32_t job = 0) const {
    if (node == UINT32_MAX) return;
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->outstanding)
        .fetch_add(1, cuda::memory_order_relaxed);
    const auto position = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->tail)
                              .fetch_add(1, cuda::memory_order_relaxed);
    auto& slot = slots[position & (capacity - 1)];
    slot.node = node;
    slot.job = job;
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(slot.sequence)
        .store(position + 1, cuda::memory_order_release);
  }

  // Each set bit supplies one lane's node. Return the lanes actually published.
  template <typename Tile>
  DEVICE_QUALIFIER uint32_t publish(uint32_t node, uint32_t job, uint32_t mask,
                                   const Tile& tile) const {
    if (!mask) return 0;
    uint64_t position = 0;
    if (tile.thread_rank() == 0)
      position = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->tail)
                     .load(cuda::memory_order_relaxed);
    position = tile.shfl(position, 0);
    const uint32_t rank = __popc(mask & ((uint32_t{1} << tile.thread_rank()) - 1));
    const bool active = (mask & (uint32_t{1} << tile.thread_rank())) != 0;
    bool ready = false;
    if (active && rank < capacity)
      ready = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                  slots[(position + rank) & (capacity - 1)].sequence)
                  .load(cuda::memory_order_acquire) == position + rank;
    const uint32_t blocked = tile.ballot(active && !ready);
    const uint32_t prefix = blocked ? (uint32_t{1} << (__ffs(blocked) - 1)) - 1 : UINT32_MAX;
    const uint32_t accepted = __popc(mask & prefix);
    uint32_t reserved = 0;
    if (accepted && tile.thread_rank() == 0)
      reserved = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->tail)
                     .compare_exchange_strong(position, position + accepted,
                                              cuda::memory_order_relaxed);
    if (!tile.shfl(reserved, 0)) return 0;
    if (active && rank < accepted) {
      auto& slot = slots[(position + rank) & (capacity - 1)];
      slot.node = node;
      slot.job = job;
      cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(slot.sequence)
          .store(position + rank + 1, cuda::memory_order_release);
    }
    return tile.ballot(active && rank < accepted);
  }

  template <typename Tile>
  DEVICE_QUALIFIER bool pop(uint32_t& node, uint32_t& job, uint64_t& ticket,
                            const Tile& tile) const {
    // An idle worker retains its ticket until publication or global termination.
    // This avoids head-CAS contention without spinning a producer on a full ring.
    if (ticket == UINT64_MAX) {
      if (tile.thread_rank() == 0)
        ticket = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(counters->head)
                     .fetch_add(1, cuda::memory_order_relaxed);
      ticket = tile.shfl(ticket, 0);
    }
    uint32_t found = 0;
    if (tile.thread_rank() == 0) {
      auto& slot = slots[ticket & (capacity - 1)];
      auto sequence = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(slot.sequence);
      if (sequence.load(cuda::memory_order_acquire) == ticket + 1) {
        node = slot.node;
        job = slot.job;
        sequence.store(ticket + capacity, cuda::memory_order_release);
        found = true;
      }
    }
    node = tile.shfl(node, 0);
    job = tile.shfl(job, 0);
    found = tile.shfl(found, 0);
    tile.sync();
    if (found) ticket = UINT64_MAX;
    return found;
  }
};

__global__ inline void reset(Queue queue) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < queue.capacity;
       i += blockDim.x * gridDim.x)
    queue.slots[i].sequence = i;
  if (blockIdx.x == 0 && threadIdx.x == 0) *queue.counters = {};
}

template <typename Context>
struct StackAllocator {
  Context& allocator;
  template <typename Tile>
  DEVICE_QUALIFIER uint32_t allocate(const Tile& tile) { return allocator.allocate(tile); }
  DEVICE_QUALIFIER void* address(uint32_t node) const { return allocator.address(node); }
  template <typename Tile>
  DEVICE_QUALIFIER void deallocate_coop(uint32_t node, const Tile& tile) {
    // All lanes must finish reloading a spill before another warp can reuse it.
    tile.sync();
    allocator.deallocate_coop(node, tile);
    tile.sync();
  }
};

template <typename Stack, typename Tile>
DEVICE_QUALIFIER void publish_or_keep(Queue queue, uint32_t node, uint32_t job, uint32_t mask,
                                      Stack& stack, uint32_t& local_count, const Tile& tile) {
  mask &= ~queue.publish(node, job, mask, tile);
  while (mask) {
    const uint32_t lane = __ffs(mask) - 1;
    stack.push(tile.shfl(node, lane), tile.shfl(job, lane));
    ++local_count;
    mask &= mask - 1;
  }
}

// Quiescent ownership edges only. Visitors may free the current node, not children.
template <typename Context, typename Visitor, typename Tile>
DEVICE_QUALIFIER void cooperative_traverse(Queue queue, Context& allocator, Visitor visitor,
                                           const Tile& tile, uint32_t worker) {
  using Node = masstree_node<Tile, Context>;
  StackAllocator<Context> stack_allocator{allocator};
  utils::dynamic_stack_u32<2, Tile, StackAllocator<Context>> stack(stack_allocator, tile);
  uint32_t local_count = 0;
  uint64_t ticket = UINT64_MAX;
  for (;;) {
    uint32_t current = UINT32_MAX;
    uint32_t job = 0;
    if (local_count) {
      stack.pop(current, job);
      --local_count;
      const uint32_t count = min(local_count, uint32_t{15});
      uint32_t donation = UINT32_MAX;
      uint32_t donation_job = 0;
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t pending, pending_job;
        stack.pop(pending, pending_job);
        if (tile.thread_rank() == i) {
          donation = pending;
          donation_job = pending_job;
        }
      }
      local_count -= count;
      publish_or_keep(queue, donation, donation_job, (uint32_t{1} << count) - 1,
                      stack, local_count, tile);
    } else if (!queue.pop(current, job, ticket, tile)) {
      if (queue.done(tile)) break;
      __nanosleep(64);
      continue;
    }
    Node node(current, tile, allocator);
    node.template load<utils::memory_order::weak>();
    const uint32_t location = tile.thread_rank() < node.num_keys() ? tile.thread_rank() : 0;
    const uint32_t child = node.get_value_from_location(location);
    const uint32_t state = node.get_keystate_from_location(location);
    const uint32_t children = tile.ballot(tile.thread_rank() < node.num_keys() &&
        (!node.is_border() || state == Node::KEYSTATE_LINK));
    queue.add_work(__popc(children), tile);
    publish_or_keep(queue, child, job, children, stack, local_count, tile);
    visitor.exec(node, tile, allocator, worker, job);
    queue.complete(tile);
  }
}

template <typename Context, typename Visitor>
__global__ void traverse(typename Context::device_instance_type instance,
                         Queue queue, Visitor visitor) {
  const auto tile = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  Context allocator(instance, tile);
  cooperative_traverse(queue, allocator, visitor, tile,
      (blockIdx.x * blockDim.x + threadIdx.x) / 32);
}

}  // namespace GpuMasstree::traversal
