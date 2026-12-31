/*
 * ============================================================================
 * day41_async_barrier.cu — 异步 Barrier (Asynchronous Barrier)
 * ============================================================================
 *
 * 学习目标:
 *   1. 掌握 cuda::barrier 的声明和使用
 *   2. 理解 arrival_token 机制
 *   3. 使用 arrive_and_wait() 同步
 *   4. 使用 arrive()/wait() 分离模式实现生产者-消费者
 *   5. 实现 warp specialization: 生产者 warp 加载，消费者 warp 计算
 *   6. 对比 __syncthreads() 的同步开销
 *
 * 核心概念:
 *   - 异步 Barrier 是 CUDA 11 引入的灵活同步原语
 *   - cuda::barrier: 可配置参与线程数的同步屏障
 *   - arrive_and_wait(): 到达并等待（等价于 __syncthreads 但更灵活）
 *   - arrive() + wait(): 分离模式，允许生产者到达后继续工作
 *     - 生产者: arrive() 通知完成
 *     - 消费者: wait() 等待所有生产者到达
 *   - Warp Specialization: 不同 warp 承担不同角色
 *     - 生产者 warp: 负责从全局内存加载数据到共享内存
 *     - 消费者 warp: 负责从共享内存读取数据并计算
 *   - 双缓冲流水线: 加载和计算重叠，隐藏内存延迟
 *
 * 对应官方指南:
 *   - CUDA C++ Programming Guide (PG) Ch10.26 Asynchronous Barrier
 *
 * 编译运行:
 *   nvcc -O2 -std=c++14 -arch=sm_89 day41_async_barrier.cu -o day41
 *   ./day41
 * ============================================================================
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda/barrier>

// ============================================================================
// 辅助宏
// ============================================================================
#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = call;                                    \
    if (err != cudaSuccess) {                                  \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",           \
                __FILE__, __LINE__, cudaGetErrorString(err));  \
        exit(EXIT_FAILURE);                                    \
    }                                                          \
} while(0)


// ============================================================================
// GPU Kernel 1: 使用 __syncthreads() 的传统同步方式（对比基准）
// ============================================================================
__global__ void sync_traditional(const float *input, float *output, int n) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;

    // 第一步: 所有线程加载数据到共享内存
    if (tid < n) {
        smem[tid] = input[tid];
    }
    __syncthreads();

    // 第二步: 3 点平均滤波
    if (tid < n) {
        float left = (tid > 0) ? smem[tid - 1] : 0.0f;
        float right = (tid < n - 1) ? smem[tid + 1] : 0.0f;
        output[tid] = (left + smem[tid] + right) / 3.0f;
    }
    __syncthreads();

    // 第三步: 倍乘后写回
    if (tid < n) {
        smem[tid] = output[tid] * 2.0f;
    }
    __syncthreads();

    if (tid < n) {
        output[tid] = smem[tid];
    }
}

// ============================================================================
// GPU Kernel 2: 使用 cuda::barrier 的 arrive_and_wait 方式
// ============================================================================
__global__ void sync_barrier_wait(const float *input, float *output, int n) {
    extern __shared__ float smem[];

#pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;

    if (threadIdx.x == 0) {
        init(&bar, blockDim.x);
    }
    __syncthreads();

    int tid = threadIdx.x;

    // 第一步: 加载数据
    if (tid < n) {
        smem[tid] = input[tid];
    }
    bar.arrive_and_wait();

    // 第二步: 3 点平均滤波
    if (tid < n) {
        float left = (tid > 0) ? smem[tid - 1] : 0.0f;
        float right = (tid < n - 1) ? smem[tid + 1] : 0.0f;
        output[tid] = (left + smem[tid] + right) / 3.0f;
    }
    bar.arrive_and_wait();

    // 第三步: 倍乘后写回
    if (tid < n) {
        smem[tid] = output[tid] * 2.0f;
    }
    bar.arrive_and_wait();

    if (tid < n) {
        output[tid] = smem[tid];
    }
}

// ============================================================================
// GPU Kernel 3: Warp Specialization + 双缓冲流水线
// 生产者 warp (warp 0): 加载数据到共享内存双缓冲 buffer[0] / buffer[1]
// 消费者 warp (warp 1-7): 从共享内存读取数据并计算
// ============================================================================
__global__ void sync_warp_specialization(const float *input, float *output,
                                         int n, int iterations) {
    extern __shared__ float smem[];
    float *buffers[2] = { smem, smem + n };

    // 每个缓冲槽位配对两个 barrier:
    // ready[b]: 生产者加载完成后 arrive，消费者 arrive + wait(token) 等待数据就绪
    // empty[b]: 消费者读取完成后 arrive，生产者复用该槽位前 arrive_and_wait 等待空闲
#pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ cuda::barrier<cuda::thread_scope_block> ready[2];
#pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ cuda::barrier<cuda::thread_scope_block> empty[2];

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_consumer_threads = blockDim.x - 32;

    if (tid == 0) {
        init(&ready[0], blockDim.x);
        init(&ready[1], blockDim.x);
        init(&empty[0], blockDim.x);
        init(&empty[1], blockDim.x);
    }
    __syncthreads();

    bool is_producer = (warp_id == 0);

    for (int iter = 0; iter < iterations; iter++) {
        int buf_idx = iter & 1; // 双缓冲槽位 0 / 1

        if (is_producer) {
            // 前 2 轮缓冲区均为空，可直接写入；从第 3 轮起需等待消费者释放旧槽位
            if (iter >= 2) {
                empty[buf_idx].arrive_and_wait();
            }

            const float *src = input + iter * n;
            float *dst_buf = buffers[buf_idx];
            for (int i = lane_id; i < n; i += 32) {
                dst_buf[i] = src[i];
            }

            // 非阻塞通知消费者数据就绪，生产者立刻进入下一轮加载另一个缓冲区
            auto token = ready[buf_idx].arrive();
            (void)token;
        } else {
            // 演示 arrival_token 分离模式: 先 arrive 拿到 token，做些无关准备后再 wait
            auto token = ready[buf_idx].arrive();
            float *out_ptr = output + iter * n;
            const float *compute_buf = buffers[buf_idx];

            // 等待生产者完成当前槽位加载
            ready[buf_idx].wait(std::move(token));

            // 消费者跨步计算（与 cpu_filter 保持一致: 3 点平均 * 2.0f）
            for (int idx = tid - 32; idx < n; idx += num_consumer_threads) {
                float left = (idx > 0) ? compute_buf[idx - 1] : 0.0f;
                float right = (idx < n - 1) ? compute_buf[idx + 1] : 0.0f;
                out_ptr[idx] = ((left + compute_buf[idx] + right) / 3.0f) * 2.0f;
            }

            // 非阻塞通知生产者该槽位已消费完毕，可被覆盖
            auto empty_token = empty[buf_idx].arrive();
            (void)empty_token;
        }
    }
}

// ============================================================================
// CPU 参考实现: 3 点平均滤波 + 倍乘
// ============================================================================
void cpu_filter(const float *input, float *output, int n) {
    std::vector<float> temp(n);
    for (int i = 0; i < n; i++) {
        float left = (i > 0) ? input[i - 1] : 0.0f;
        float right = (i < n - 1) ? input[i + 1] : 0.0f;
        temp[i] = (left + input[i] + right) / 3.0f;
    }
    for (int i = 0; i < n; i++) {
        output[i] = temp[i] * 2.0f;
    }
}

// ============================================================================
// 主函数
// ============================================================================
int main() {
    const int N = 224;  // 7 个 warp x 32 线程的数据量
    const int BYTES = N * sizeof(float);

    std::vector<float> h_input(N);
    srand(42);
    for (int i = 0; i < N; i++) {
        h_input[i] = (float)rand() / RAND_MAX * 10.0f;
    }

    // ---- CPU 参考实现 ----
    std::vector<float> h_output_cpu(N);
    cpu_filter(h_input.data(), h_output_cpu.data(), N);

    // ---- GPU 内存分配 ----
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, BYTES));
    CUDA_CHECK(cudaMalloc(&d_output, BYTES));
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), BYTES, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int smem_traditional = N * sizeof(float);
    int smem_barrier = N * sizeof(float);
    int smem_warp_spec = 2 * N * sizeof(float);

    // ---- 1. 传统 __syncthreads() 方式 ----
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 1000; i++) {
        sync_traditional<<<1, N, smem_traditional>>>(d_input, d_output, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms_trad = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_trad, start, stop));
    ms_trad /= 1000.0f;

    std::vector<float> h_output_trad(N, 0);
    CUDA_CHECK(cudaMemcpy(h_output_trad.data(), d_output, BYTES, cudaMemcpyDeviceToHost));

    // ---- 2. barrier arrive_and_wait 方式 ----
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 1000; i++) {
        sync_barrier_wait<<<1, N, smem_barrier>>>(d_input, d_output, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms_barrier = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_barrier, start, stop));
    ms_barrier /= 1000.0f;

    std::vector<float> h_output_barrier(N, 0);
    CUDA_CHECK(cudaMemcpy(h_output_barrier.data(), d_output, BYTES, cudaMemcpyDeviceToHost));

    // ---- 3. warp specialization 方式 ----
    int iterations = 3;
    int threads_warp_spec = N + 32; // 1 个生产者 warp (32) + 7 个消费者 warp (224) = 256
    float *d_input_multi, *d_output_multi;
    CUDA_CHECK(cudaMalloc(&d_input_multi, iterations * BYTES));
    CUDA_CHECK(cudaMalloc(&d_output_multi, iterations * BYTES));
    for (int i = 0; i < iterations; i++) {
        CUDA_CHECK(cudaMemcpy(d_input_multi + i * N, h_input.data(), BYTES, cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 100; i++) {
        sync_warp_specialization<<<1, threads_warp_spec, smem_warp_spec>>>(
            d_input_multi, d_output_multi, N, iterations);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms_warp_spec = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_warp_spec, start, stop));
    ms_warp_spec /= 100.0f;

    std::vector<float> h_output_warp(iterations * N, 0);
    CUDA_CHECK(cudaMemcpy(h_output_warp.data(), d_output_multi,
                          iterations * BYTES, cudaMemcpyDeviceToHost));

    // ---- 验证正确性 ----
    bool correct_trad = true, correct_barrier = true, correct_warp = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_output_trad[i] - h_output_cpu[i]) > 1e-4f) correct_trad = false;
        if (fabs(h_output_barrier[i] - h_output_cpu[i]) > 1e-4f) correct_barrier = false;
    }
    // 校验 warp specialization 的全部迭代段
    for (int iter = 0; iter < iterations; iter++) {
        for (int i = 0; i < N; i++) {
            if (fabs(h_output_warp[iter * N + i] - h_output_cpu[i]) > 1e-4f) {
                correct_warp = false;
            }
        }
    }

    // ---- 打印结果 ----
    printf("===== 异步 Barrier 同步对比 =====\n");
    printf("数据量: %d 元素/block\n\n", N);

    printf("--- 正确性验证 ---\n");
    printf("  传统 __syncthreads : %s\n", correct_trad ? "通过" : "失败");
    printf("  barrier arrive/wait: %s\n", correct_barrier ? "通过" : "失败");
    printf("  warp specialization: %s\n\n", correct_warp ? "通过" : "失败");

    printf("--- 性能对比 (单次 kernel 平均耗时) ---\n");
    printf("  __syncthreads()      : %.4f ms\n", ms_trad);
    printf("  barrier arrive/wait  : %.4f ms\n", ms_barrier);
    printf("  warp specialization  : %.4f ms (含 %d 次迭代)\n", ms_warp_spec, iterations);
    printf("  warp spec 每次迭代   : %.4f ms\n\n", ms_warp_spec / iterations);

    // ---- 清理 ----
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_input_multi));
    CUDA_CHECK(cudaFree(d_output_multi));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    printf("程序执行完毕。\n");
    return 0;
}