/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * See LICENSE in the root of the software repository for the full text of the license.
 */

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Parallel.h>
#include <ATen/ops/empty.h>
#include <c10/util/BFloat16.h>

#include <algorithm>
#include <array>
#include <future>
#include <mutex>
#include <vector>

namespace cann_bench_utils {
namespace {
constexpr int kStateSize = at::MERSENNE_STATE_N;
constexpr int kStateOffset = at::MERSENNE_STATE_M;
constexpr int kMaxWorkers = 4;

uint32_t transition(uint32_t first, uint32_t second)
{
    const auto joined = (first & at::UMASK) | (second & at::LMASK);
    return (joined >> 1U) ^ ((second & 1U) != 0 ? at::MATRIX_A : 0U);
}

// Advance by whole MT19937 blocks without tempering the skipped words.
// The two ranges preserve the in-place recurrence in PyTorch's engine.
void twist(at::mt19937_data_pod &state)
{
    auto &words = state.state_;
    for (int index = 0; index < kStateSize - kStateOffset; ++index) {
        words[index] = words[index + kStateOffset] ^ transition(words[index], words[index + 1]);
    }
    for (int index = kStateSize - kStateOffset; index < kStateSize - 1; ++index) {
        words[index] = words[index + kStateOffset - kStateSize] ^ transition(words[index], words[index + 1]);
    }
    words.back() = words[kStateOffset - 1] ^ transition(words.back(), words.front());
}

at::mt19937 advance(at::mt19937 engine, int64_t words)
{
    auto state = engine.data();
    while (words > 0) {
        if (state.left_ == 1) {
            twist(state);
            state.next_ = 0;
            state.left_ = kStateSize + 1;
        }
        const auto used = static_cast<int>(std::min<int64_t>(words, state.left_ - 1));
        state.left_ -= used;
        state.next_ += used;
        words -= used;
    }
    engine.set_data(state);
    return engine;
}

// torch.rand(float64) uses the low 53 bits of two consecutive engine words.
// In [-1, 1], scaling by 2 and subtracting 1 are exact in FP64 and the
// dtype clamp is a no-op. PyTorch converts through FP32 on its BF16 path.
c10::BFloat16 sample(at::mt19937 &engine)
{
    const uint64_t high = engine();
    const uint64_t low = engine();
    const uint64_t bits = ((high << 32U) | low) & ((1ULL << 53U) - 1U);
    const double uniform = static_cast<double>(bits) * 0x1p-53;
    return c10::BFloat16(static_cast<float>(uniform * 2.0 - 1.0));
}
} // namespace

at::Tensor sample_bf16_uniform_cpu(const std::vector<int64_t> &shape, at::Generator generator)
{
    auto *cpu_generator = at::check_generator<at::CPUGeneratorImpl>(generator);
    auto output = at::empty(shape, at::TensorOptions().device(at::kCPU).dtype(at::kBFloat16));
    auto *values = output.data_ptr<c10::BFloat16>();
    const auto count = output.numel();
    const int workers = count < (1 << 16) ? 1 : std::min(kMaxWorkers, at::get_num_threads());
    const auto block_size = count / workers;

    // Keep other draws from interleaving. Updating the engine leaves any
    // cached normal samples on this generator untouched.
    std::lock_guard<std::mutex> lock(generator.mutex());
    std::array<at::mt19937, kMaxWorkers> starts;
    starts[0] = cpu_generator->engine();
    for (int worker = 1; worker < workers; ++worker) {
        starts[worker] = advance(starts[worker - 1], 2 * block_size);
    }
    const auto fill = [&](int worker, int64_t finish) {
        auto engine = starts[worker];
        for (auto index = worker * block_size; index < finish; ++index) {
            values[index] = sample(engine);
        }
        return engine;
    };
    // Sample disjoint blocks while the caller fills the last one. Futures
    // join their workers during unwinding and no state is committed on error.
    std::array<std::future<at::mt19937>, kMaxWorkers - 1> tasks;
    for (int worker = 0; worker < workers - 1; ++worker) {
        tasks[worker] = std::async(std::launch::async, fill, worker, (worker + 1) * block_size);
    }
    const auto end = fill(workers - 1, count);
    for (int worker = 0; worker < workers - 1; ++worker) {
        tasks[worker].get();
    }
    cpu_generator->set_engine(end);
    return output;
}
} // namespace cann_bench_utils
