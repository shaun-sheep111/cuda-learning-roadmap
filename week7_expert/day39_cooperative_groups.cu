/*
 * ============================================================================
 * day39_cooperative_groups.cu — Cooperative Groups (协作组)
 * ============================================================================
 * 学习目标:
 *   1. 掌握 cooperative_groups 命名空间 cg 的基本用法
 *   2. 理解 thread_block_tile<32> warp 级分组
 *   3. 使用 coalesced_threads() 合并活跃线程
 *   4. 用 group.sync() 替代 __syncthreads()
 *   5. 掌握 tiled_partition 分区技术
 *   6. 学习 group collectives: reduce, scan
 *   7. 用 cooperative groups 实现归约，对比传统方式
 *
 * 核心概念:
 *   - Cooperative Groups 是 CUDA 9 引入的协作线程组抽象
 *   - cg::this_thread_block(): 获取当前线程块组
 *   - cg::tiled_partition<32>(block): 将 block 分区为 warp 级组
 *   - cg::coalesced_threads(): 获取当前活跃线程的合并组
 *   - group.sync(): 组内同步（比 __syncthreads 更灵活）
 *   - cg::reduce(group, val, op): 组内归约
 *   - cg::exclusive_scan(group, val, op): 组内前缀扫描
 *
 * 对应官方指南:
 *   - CUDA C++ Programming Guide (PG) Ch12 Cooperative Groups
 *
 * 编译运行:
 * nvcc -O2 -std=c++14 -arch=sm_89 day39_cooperative_groups.cu -o day39
 *   ./day39
 *
 * 注意: 本示例不使用 cudaLaunchCooperativeKernel（仅用 block 内协作组），
 *       因此不需要 -rdc=true。如果需要 grid 级协作组则需:
 *   nvcc -O2 -std=c++14 -arch=sm_89 -rdc=true day39.cu -o day39
 *   并使用 cudaLaunchCooperativeKernel 启动
 * ============================================================================
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>              // 新增：cudaMemsetAsync 等 Runtime API
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>   // 新增：exclusive_scan 必需

namespace cg = cooperative_groups;

__global__ void reduce_with_cg(const float *input, float *output, int n) {
    cg::thread_block block = cg::this_thread_block();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += gridDim.x * blockDim.x) {
        sum += input[i];
    }

    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    sum = cg::reduce(warp, sum, cg::plus<float>());

    __shared__ float warp_sums[32];
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    if (lane_id == 0) {
        warp_sums[warp_id] = sum;
    }

    block.sync();

    int num_warps = blockDim.x / 32;
    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? warp_sums[lane_id] : 0.0f;
        val = cg::reduce(warp, val, cg::plus<float>());
        if (lane_id == 0) {
            atomicAdd(output, val);
        }
    }
}

__global__ void reduce_traditional(const float *input, float *output, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += gridDim.x * blockDim.x) {
        sum += input[i];
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    __shared__ float warp_sums[32];
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    if (lane_id == 0) {
        warp_sums[warp_id] = sum;
    }
    __syncthreads();

    int num_warps = blockDim.x / 32;
    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? warp_sums[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            atomicAdd(output, val);
        }
    }
}

__global__ void tile_demo(int *output, int n) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    cg::thread_block_tile<8> sub_warp = cg::tiled_partition<8>(warp);

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int rank = sub_warp.thread_rank();
        int scan_result = cg::exclusive_scan(sub_warp, rank, cg::plus<int>());
        output[tid] = scan_result;
    }
}

float cpu_reduce(const float *data, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += data[i];
    return sum;
}

#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = call;                                    \
    if (err != cudaSuccess) {                                  \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",          \
                __FILE__, __LINE__, cudaGetErrorString(err));   \
        exit(EXIT_FAILURE);                                     \
    }                                                           \
} while(0)

int main() {
    const int N = 1024 * 1024;
    const int BYTES = N * sizeof(float);

    std::vector<float> h_data(N);
    srand(42);
    for (int i = 0; i < N; i++) h_data[i] = (float)rand() / RAND_MAX;

    float cpu_sum = cpu_reduce(h_data.data(), N);

    float *d_data, *d_output;
    CUDA_CHECK(cudaMalloc(&d_data, BYTES));
    CUDA_CHECK(cudaMalloc(&d_output, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), BYTES, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = 256;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    float cg_sum = 0.0f;
    CUDA_CHECK(cudaMemset(d_output, 0, sizeof(float)));

    cudaEventRecord(start);
    for (int i = 0; i < 100; i++) {
        CUDA_CHECK(cudaMemsetAsync(d_output, 0, sizeof(float)));
        reduce_with_cg<<<blocks, threads>>>(d_data, d_output, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_cg = 0;
    cudaEventElapsedTime(&ms_cg, start, stop);
    ms_cg /= 100.0f;

    CUDA_CHECK(cudaMemcpy(&cg_sum, d_output, sizeof(float), cudaMemcpyDeviceToHost));

    float trad_sum = 0.0f;
    CUDA_CHECK(cudaMemset(d_output, 0, sizeof(float)));

    cudaEventRecord(start);
    for (int i = 0; i < 100; i++) {
        CUDA_CHECK(cudaMemsetAsync(d_output, 0, sizeof(float)));
        reduce_traditional<<<blocks, threads>>>(d_data, d_output, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_trad = 0;
    cudaEventElapsedTime(&ms_trad, start, stop);
    ms_trad /= 100.0f;

    CUDA_CHECK(cudaMemcpy(&trad_sum, d_output, sizeof(float), cudaMemcpyDeviceToHost));

    int tile_n = 32;
    int *d_tile_out;
    CUDA_CHECK(cudaMalloc(&d_tile_out, tile_n * sizeof(int)));
    tile_demo<<<1, 32>>>(d_tile_out, tile_n);
    std::vector<int> h_tile_out(tile_n, 0);
    CUDA_CHECK(cudaMemcpy(h_tile_out.data(), d_tile_out,
                          tile_n * sizeof(int), cudaMemcpyDeviceToHost));

    bool correct = (fabs(cg_sum - cpu_sum) / cpu_sum < 1e-4) &&
                   (fabs(trad_sum - cpu_sum) / cpu_sum < 1e-4);

    printf("===== Cooperative Groups 归约对比 =====\n");
    printf("数据量: %d 元素 (%.2f MB)\n", N, (float)BYTES / 1e6);
    printf("正确性验证: %s\n\n", correct ? "通过" : "失败");
    printf("CPU 参考结果 : %.4f\n", cpu_sum);
    printf("CG 归约结果  : %.4f\n", cg_sum);
    printf("传统归约结果 : %.4f\n\n", trad_sum);
    printf("CG 耗时  : %.4f ms\n", ms_cg);
    printf("传统耗时 : %.4f ms\n", ms_trad);
    printf("性能比   : %.2fx\n\n", ms_trad / ms_cg);

    printf("--- tiled_partition<8> exclusive_scan 结果 ---\n");
    for (int i = 0; i < 32; i++) {
        printf("%d ", h_tile_out[i]);
        if ((i + 1) % 8 == 0) printf("| ");
    }
    printf("\n");

    cudaFree(d_data);
    cudaFree(d_output);
    cudaFree(d_tile_out);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}