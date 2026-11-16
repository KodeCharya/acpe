// ACPE - small bounded thread pool with low-dispatch-overhead parallel_for.
#pragma once

#include <cstddef>
#include <functional>

namespace acpe {

int pool_capacity();

// Execute body(tid, nthreads) on exactly nthreads participants, caller is tid 0.
// nthreads is clamped to [1, pool_capacity()]. Blocks until all finish.
void parallel_region(int nthreads, const std::function<void(int, int)>& body);

// Split [0, n) into contiguous chunks, one per participant.
void parallel_for(int nthreads, size_t n,
                  const std::function<void(size_t, size_t)>& fn);

}  // namespace acpe
