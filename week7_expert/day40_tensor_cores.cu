/*
- ============================================================================
- day40_tensor_cores.cu — Tensor Cores / WMMA (Warp Matrix Functions)
- ============================================================================
 *
- 学习目标:
-   1. 掌握 WMMA (Warp Matrix Multiply-Accumulate) API 的使用
-   2. 理解 wmma::fragment 的概念和操作
-   3. 实现 FP16 半精度矩阵乘法 (16x16x16)
-   4. 对比 FP32 朴素矩阵乘法 vs WMMA 性能
 *
- 核心概念:
-   - Tensor Core: 专用矩阵计算单元，每个时钟周期执行 D = A*B + C
-   - WMMA API: warp 级矩阵操作接口，一个 warp 协作处理矩阵分块
-   - wmma::fragment: 存储矩阵分块的寄存器片段
-     - matrix_a:     输入矩阵 A（行主序或列主序）
-     - matrix_b:     输入矩阵 B
-     - accumulator:  累加器矩阵 C/D
-   - 三个核心操作:
-     - load_matrix_sync: 从全局/共享内存加载到 fragment
-     - mma_sync:         执行矩阵乘加 D = A*B + C
-     - store_matrix_sync:将 fragment 存回全局内存
-   - 标准 tile 尺寸: 16x16x16 (M=N=K=16)
-   - FP16 精度: half 类型，占用一半显存，2x 计算吞吐
 *
- 编译运行:
-   nvcc -O2 -std=c++14 -arch=sm_89 day40_tensor_cores.cu -o day40
-   ./day40
 *
- 注意: 需要 compute capability 7.0+ (sm_70), 4090 是 sm_89 完全支持
- ============================================================================
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// ============================================================================
// GPU Kernel: WMMA FP16 矩阵乘法
// 每个 warp 负责一个 16x16 的输出分块
// ============================================================================
__global__ void wmma_matmul(const half *A, const half *B, float *C,
                            int M, int N, int K) {
    const int WMMA_M = 16;
    const int WMMA_N = 16;
    const int WMMA_K = 16;

    // ---- 正确的 warp 全局编号 ----
    // 每个 warp 32 线程；block 总线程数必须是 32 的倍数
    int warps_per_block = (blockDim.x * blockDim.y * blockDim.z) / 32;
    int tid_in_block = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    int warp_id_in_block = tid_in_block / 32;
    int global_warp_id = blockIdx.x * warps_per_block + warp_id_in_block;

    // 把全局 warp 编号映射为输出 tile 的 (m, n) 索引
    int tiles_n = N / WMMA_N;
    int warp_m = global_warp_id / tiles_n;
    int warp_n = global_warp_id % tiles_n;

    if (warp_m >= M / WMMA_M || warp_n >= N / WMMA_N) return;

    // ---- 声明 fragment ----
    // A: 行主序，B: 行主序（与内存布局一致）
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    // ---- 沿 K 迭代 ----
    for (int k = 0; k < K; k += WMMA_K) {
        // A 的 16x16 子块: 起始 (warp_m*16, k), 行主序, ld = K
        wmma::load_matrix_sync(a_frag,
                               A + (warp_m * WMMA_M) * K + k, K);

        // B 的 16x16 子块: 起始 (k, warp_n*16), 行主序, ld = N
        wmma::load_matrix_sync(b_frag,
                               B + k * N + (warp_n * WMMA_N), N);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // ---- 写回 ----
    wmma::store_matrix_sync(C + (warp_m * WMMA_M) * N + (warp_n * WMMA_N),
                            c_frag, N, wmma::mem_row_major);
}

// ============================================================================
// GPU Kernel: FP32 朴素矩阵乘法（对比基准）
// 每个线程计算 C 的一个元素: C[row][col] = sum(A[row][k] * B[k][col])
// ============================================================================
__global__ void naive_matmul(const float *A, const float *B, float *C,
                             int M, int N, int K) {
    // x 映射列、y 映射行，保证同一个 warp 内相邻线程合并访存
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col]; // A、B 均为行主序
    }
    C[row * N + col] = sum;
}

// ============================================================================
// CPU 参考实现: FP32 矩阵乘法
// ============================================================================
void cpu_matmul(const float *A, const float *B, float *C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// ============================================================================
// 辅助宏
// ============================================================================
#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = call;                                    \
    if (err != cudaSuccess) {                                  \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",          \
                __FILE__, __LINE__, cudaGetErrorString(err));   \
        exit(EXIT_FAILURE);                                     \
    }                                                           \
} while(0)

// ============================================================================
// 主函数
// ============================================================================
int main() {
    // 注：256 适合快速 CPU 验证；若要测 RTX 4090 的真实加速比，可调大至 1024 或 2048（需注意 CPU 验证耗时）
    const int M = 256;
    const int N = 256;
    const int K = 256;

    std::vector<float> h_A(M * K), h_B(K * N), h_C_cpu(M * N, 0);
    std::vector<half> h_A_half(M * K), h_B_half(K * N);

    srand(42);
    for (int i = 0; i < M * K; i++) {
        h_A[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        h_A_half[i] = __float2half(h_A[i]);
    }
    for (int i = 0; i < K * N; i++) {
        h_B[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        h_B_half[i] = __float2half(h_B[i]);
    }

    cpu_matmul(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);

    half *d_A, *d_B;
    float *d_C, *d_A_f, *d_B_f;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_A_f, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B_f, K * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A_half.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B_half.data(), K * N * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A_f, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_f, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // ---- 1. WMMA FP16 ----
    // 每个 block 2 个 warp (64 线程), 每个 warp 负责一个 16x16 tile
    const int WMMA_THREADS = 64;
    const int WARPS_PER_BLOCK = WMMA_THREADS / 32; // = 2
    int tiles_m = M / 16;
    int tiles_n = N / 16;
    int total_tiles = tiles_m * tiles_n;
    int wmma_blocks = (total_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    dim3 wmma_threads(WMMA_THREADS, 1);
    dim3 wmma_blocks_dim(wmma_blocks, 1);

    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));

    // 预热
    wmma_matmul<<<wmma_blocks_dim, wmma_threads>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 100; i++) {
        wmma_matmul<<<wmma_blocks_dim, wmma_threads>>>(d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms_wmma = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_wmma, start, stop));
    ms_wmma /= 100.0f;

    std::vector<float> h_C_wmma(M * N, 0);
    CUDA_CHECK(cudaMemcpy(h_C_wmma.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    // ---- 2. FP32 朴素 ----
    dim3 naive_threads(16, 16);
    dim3 naive_blocks((N + 15) / 16, (M + 15) / 16);

    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));

    // 预热
    naive_matmul<<<naive_blocks, naive_threads>>>(d_A_f, d_B_f, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 100; i++) {
        naive_matmul<<<naive_blocks, naive_threads>>>(d_A_f, d_B_f, d_C, M, N, K);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms_naive = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_naive, start, stop));
    ms_naive /= 100.0f;

    std::vector<float> h_C_naive(M * N, 0);
    CUDA_CHECK(cudaMemcpy(h_C_naive.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    // ---- 验证 ----
    float max_err_wmma = 0, max_err_naive = 0;
    for (int i = 0; i < M * N; i++) {
        float err_w = fabs(h_C_wmma[i] - h_C_cpu[i]);
        float err_n = fabs(h_C_naive[i] - h_C_cpu[i]);
        if (err_w > max_err_wmma) max_err_wmma = err_w;
        if (err_n > max_err_naive) max_err_naive = err_n;
    }

    double flops = 2.0 * M * N * K;
    double wmma_tflops = (flops / (ms_wmma / 1000.0)) / 1e12;
    double naive_tflops = (flops / (ms_naive / 1000.0)) / 1e12;

    printf("===== Tensor Cores / WMMA 矩阵乘法对比 (FIXED) =====\n");
    printf("矩阵尺寸: %dx%d x %dx%d = %dx%d\n", M, K, K, N, M, N);
    printf("WMMA tile: 16x16x16 (FP16 输入, FP32 累加)\n\n");

    printf("--- 正确性验证 ---\n");
    printf("  WMMA 最大误差: %e (FP16 精度)\n", max_err_wmma);
    printf("  朴素 最大误差: %e (FP32 精度)\n\n", max_err_naive);

    printf("--- 性能对比 (单次 kernel 平均耗时) ---\n");
    printf("  WMMA (Tensor Core):    %.4f ms  =>  %.2f TFLOPS\n", ms_wmma, wmma_tflops);
    printf("  朴素 FP32 (CUDA Core): %.4f ms  =>  %.2f TFLOPS\n", ms_naive, naive_tflops);
    printf("  加速比: %.2fx\n\n", ms_naive / ms_wmma);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    cudaFree(d_A_f); cudaFree(d_B_f);
    cudaEventDestroy(start); cudaEventDestroy(stop);

    printf("\n程序执行完毕。\n");
    return 0;
}