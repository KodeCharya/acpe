#include "threadpool.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "hardware.h"

namespace acpe {
namespace {

class Pool {
 public:
  explicit Pool(int n) : n_(n) {
    workers_.reserve(n_);
    for (int i = 0; i < n_; ++i)
      workers_.emplace_back([this, i] { worker_loop(i); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }

  int capacity() const { return n_ + 1; }

  void run(int participants, const std::function<void(int, int)>& body) {
    if (participants <= 1) {
      body(0, 1);
      return;
    }
    if (participants > capacity()) participants = capacity();
    {
      std::lock_guard<std::mutex> lk(m_);
      job_ = &body;
      job_nt_ = participants;
      pending_ = participants - 1;
      ++gen_;
    }
    cv_.notify_all();
    body(0, participants);
    std::unique_lock<std::mutex> lk(m_);
    done_cv_.wait(lk, [this] { return pending_ == 0; });
    job_ = nullptr;
  }

 private:
  void worker_loop(int idx) {
    uint64_t seen = 0;
    for (;;) {
      const std::function<void(int, int)>* fn = nullptr;
      int nt = 0;
      int tid = idx + 1;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
        if (job_ && tid < job_nt_) {
          fn = job_;
          nt = job_nt_;
        }
      }
      if (fn) {
        (*fn)(tid, nt);
        std::lock_guard<std::mutex> lk(m_);
        if (--pending_ == 0) done_cv_.notify_one();
      }
    }
  }

  int n_;
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(int, int)>* job_ = nullptr;
  int job_nt_ = 0;
  int pending_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

Pool& pool() {
  static Pool p(static_cast<int>(hw_info().physical_cores) - 1);
  return p;
}

}  // namespace

int pool_capacity() { return pool().capacity(); }

void parallel_region(int nthreads, const std::function<void(int, int)>& body) {
  pool().run(nthreads, body);
}

void parallel_for(int nthreads, size_t n,
                  const std::function<void(size_t, size_t)>& fn) {
  if (n == 0) return;
  int nt = nthreads;
  if (nt < 1) nt = 1;
  if (nt > pool_capacity()) nt = pool_capacity();
  if (static_cast<size_t>(nt) > n) nt = static_cast<int>(n);
  if (nt <= 1) {
    fn(0, n);
    return;
  }
  parallel_region(nt, [&](int tid, int tnt) {
    size_t chunk = (n + tnt - 1) / tnt;
    size_t b = static_cast<size_t>(tid) * chunk;
    size_t e = b + chunk;
    if (b >= n) return;
    if (e > n) e = n;
    fn(b, e);
  });
}

}  // namespace acpe
