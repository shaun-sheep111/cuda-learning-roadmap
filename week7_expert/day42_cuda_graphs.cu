/*
 * ============================================================================
 * day42_cuda_graphs.cu — CUDA Graphs (CUDA 图)
 * ============================================================================
 *
 * 学习目标:
 *   1. 掌握手动构建 CUDA Graph: cudaGraphCreate, cudaGraphAddKernelNode 等
 *   2. 掌握流捕获构建图: cudaStreamBeginCapture, cudaStreamEndCapture
 *   3. 理解图实例化: cudaGraphInstantiate
 *   4. 使用图启动: cudaGraphLaunch
 *   5. 对比普通 kernel 启动 vs Graph 启动的性能
 *   6. 了解图更新: cudaGraphExecUpdate
 *
 * 核心概念:
 *   - CUDA Graph: 将一系列 kernel/memcpy 操作组织为图结构，一次性提交执行
 *   - 优势: 减少 CPU 端的 kernel 启动开销，特别适合多 kernel 场景
 *   - 两种构建方式:
 *     1) 手动构建: 显式创建节点和边（精确控制依赖关系）
 *     2) 流捕获: 在 stream 上正常调用 API，自动捕获为图（更简单）
 *   - 工作流: 创建图 -> 实例化 (Instantiate) -> 启动 (Launch)
 *   - 图更新: 可在不重新实例化的情况下更新图参数
 *
 * 对应官方指南:
 *   - CUDA C++ Programming Guide (PG) Ch6.2.8.7 CUDA Graphs
 *
 * 编译运行:
 *   nvcc -O2 -std=c++17 -arch=sm_89 ./week7_expert/day42_cuda_graphs.cu -o day42
 *   ./day42
 * ============================================================================
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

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
// GPU Kernel: 向量加法
// ============================================================================
__global__ void vector_add(const float *a, const float *b, float *c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}
// ============================================================================
// GPU Kernel: 向量缩放
// ============================================================================
__global__ void vector_scale(float *data, float scale, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] *= scale;
    }
}

// ============================================================================
// GPU Kernel: 向量偏移
// ============================================================================
__global__ void vector_offset(float *data, float offset, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] += offset;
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
// 方式1: 手动构建 CUDA Graph
// 创建包含 3 个 kernel 节点的图: add -> scale -> offset
// ============================================================================
cudaGraphExec_t build_graph_manual(float *d_a, float *d_b, float *d_c,
                                   int n, int threads,
                                   float scale = 2.0f, float offset = 1.0f) {
    cudaGraph_t graph;
    CUDA_CHECK(cudaGraphCreate(&graph, 0));

    dim3 grid((n + threads - 1) / threads);
    dim3 block(threads);

    // --- 节点1:vector_add ---
    cudaKernelNodeParams add_params = {};
    void *add_args[] = {&d_a, &d_b, &d_c, &n};
    add_params.func = (void *)vector_add;
    add_params.gridDim = grid;
    add_params.blockDim = block;
    add_params.sharedMemBytes = 0;
    add_params.kernelParams = add_args;
    add_params.extra = nullptr;

    cudaGraphNode_t add_node;
    CUDA_CHECK(cudaGraphAddKernelNode(&add_node, graph, nullptr, 0, &add_params));

    // ---- 节点 2: vector_scale (依赖 add_node) ----
    cudaKernelNodeParams scale_params = {};
    void *scale_args[] = {&d_c, &scale, &n};
    scale_params.func = (void *)vector_scale;
    scale_params.gridDim = grid;
    scale_params.blockDim = block;
    scale_params.sharedMemBytes = 0;
    scale_params.kernelParams = scale_args;
    scale_params.extra = nullptr;

    cudaGraphNode_t scale_node;
    CUDA_CHECK(cudaGraphAddKernelNode(&scale_node, graph, &add_node, 1, &scale_params));

    // ---- 节点 3: vector_offset (依赖 scale_node) ----
    cudaKernelNodeParams offset_params = {};
    void *offset_args[] = {&d_c, &offset, &n};
    offset_params.func = (void *)vector_offset;
    offset_params.gridDim = grid;
    offset_params.blockDim = block;
    offset_params.sharedMemBytes = 0;
    offset_params.kernelParams = offset_args;
    offset_params.extra = nullptr;

    cudaGraphNode_t offset_node;
    CUDA_CHECK(cudaGraphAddKernelNode(&offset_node, graph, &scale_node, 1, &offset_params));

    // ---- 实例化图 (CUDA 12+ 推荐签名) ----
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));

    return graph_exec;
}

// ============================================================================
// 辅助函数: 通过流捕获生成一个未实例化的 cudaGraph_t（便于复用在创建与更新中）
// ============================================================================
cudaGraph_t capture_pipeline_graph(float *d_a, float *d_b, float *d_c,
                                   int n, int threads,
                                   float scale, float offset) {
    cudaGraph_t graph;
    cudaStream_t capture_stream;
    CUDA_CHECK(cudaStreamCreate(&capture_stream));

    int blocks = (n + threads - 1) / threads;

    // 使用 ThreadLocal 模式避免阻塞其他线程的 CUDA 调用
    CUDA_CHECK(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal));
    vector_add<<<blocks, threads, 0, capture_stream>>>(d_a, d_b, d_c, n);
    vector_scale<<<blocks, threads, 0, capture_stream>>>(d_c, scale, n);
    vector_offset<<<blocks, threads, 0, capture_stream>>>(d_c, offset, n);
    CUDA_CHECK(cudaStreamEndCapture(capture_stream, &graph));

    CUDA_CHECK(cudaStreamDestroy(capture_stream));
    return graph;
}


// ============================================================================
// 方式 2: 流捕获构建并实例化 CUDA Graph
// ============================================================================
cudaGraphExec_t build_graph_capture(float *d_a, float *d_b, float *d_c,
                                    int n, int threads,
                                    float scale = 2.0f, float offset = 1.0f) {
    cudaGraph_t graph = capture_pipeline_graph(d_a, d_b, d_c, n, threads, scale, offset);

    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));

    return graph_exec;
}
// ============================================================================
// CPU 参考实现
// ============================================================================
void cpu_pipeline(const float *a, const float *b, float *c, int n,
                  float scale = 2.0f, float offset = 1.0f) {
    for (int i = 0; i < n; i++) {
        c[i] = (a[i] + b[i]) * scale + offset;
    }
}

bool verify_result(const std::vector<float> &got, const std::vector<float> &ref) {
    for (size_t i = 0; i < ref.size(); i++) {
        if (fabs(got[i] - ref[i]) > 1e-4f) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 主函数
// ============================================================================
int main() {
    const int N = 1024 * 64; // 64K 元素
    const size_t BYTES = N * sizeof(float);
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    const int REPEAT = 1000;

    std::vector<float> h_a(N), h_b(N), h_c_cpu(N);
    srand(42);
    for (int i = 0; i < N; i++) {
        h_a[i] = (float)rand() / RAND_MAX;
        h_b[i] = (float)rand() / RAND_MAX;
    }

    cpu_pipeline(h_a.data(), h_b.data(), h_c_cpu.data(), N, 2.0f, 1.0f);

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, BYTES));
    CUDA_CHECK(cudaMalloc(&d_b, BYTES));
    CUDA_CHECK(cudaMalloc(&d_c, BYTES));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), BYTES, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), BYTES, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // ---- 1. 普通流式启动（每次启动 3 个 kernel）----
    CUDA_CHECK(cudaMemset(d_c, 0, BYTES));
    for (int i = 0; i < 10; i++) {
        vector_add<<<blocks, threads, 0, stream>>>(d_a, d_b, d_c, N);
        vector_scale<<<blocks, threads, 0, stream>>>(d_c, 2.0f, N);
        vector_offset<<<blocks, threads, 0, stream>>>(d_c, 1.0f, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < REPEAT; i++) {
        vector_add<<<blocks, threads, 0, stream>>>(d_a, d_b, d_c, N);
        vector_scale<<<blocks, threads, 0, stream>>>(d_c, 2.0f, N);
        vector_offset<<<blocks, threads, 0, stream>>>(d_c, 1.0f, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_normal = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_normal, start, stop));
    ms_normal /= REPEAT;

    std::vector<float> h_c_normal(N);
    CUDA_CHECK(cudaMemcpy(h_c_normal.data(), d_c, BYTES, cudaMemcpyDeviceToHost));

    // ---- 2. 手动构建 Graph 启动 ----
    cudaGraphExec_t graph_manual = build_graph_manual(d_a, d_b, d_c, N, threads);

    CUDA_CHECK(cudaMemset(d_c, 0, BYTES));
    for (int i = 0; i < 10; i++) {
        CUDA_CHECK(cudaGraphLaunch(graph_manual, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < REPEAT; i++) {
        CUDA_CHECK(cudaGraphLaunch(graph_manual, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_graph_manual = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_graph_manual, start, stop));
    ms_graph_manual /= REPEAT;

    std::vector<float> h_c_graph_m(N);
    CUDA_CHECK(cudaMemcpy(h_c_graph_m.data(), d_c, BYTES, cudaMemcpyDeviceToHost));

    // ---- 3. 流捕获构建 Graph 启动 ----
    cudaGraphExec_t graph_capture = build_graph_capture(d_a, d_b, d_c, N, threads);

    CUDA_CHECK(cudaMemset(d_c, 0, BYTES));
    // 补充预热，排除首次图上传开销，保证与方式 1/2 公平对比
    for (int i = 0; i < 10; i++) {
        CUDA_CHECK(cudaGraphLaunch(graph_capture, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < REPEAT; i++) {
        CUDA_CHECK(cudaGraphLaunch(graph_capture, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_graph_capture = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_graph_capture, start, stop));
    ms_graph_capture /= REPEAT;

    std::vector<float> h_c_graph_c(N);
    CUDA_CHECK(cudaMemcpy(h_c_graph_c.data(), d_c, BYTES, cudaMemcpyDeviceToHost));

    // ---- 4. 图更新演示 (cudaGraphExecUpdate) ----
    // 不重新实例化，将参数更新为 scale = 3.0f, offset = 5.0f
    const float new_scale = 3.0f;
    const float new_offset = 5.0f;
    cudaGraph_t updated_graph =
        capture_pipeline_graph(d_a, d_b, d_c, N, threads, new_scale, new_offset);

    cudaGraphExecUpdateResultInfo update_info = {};
    CUDA_CHECK(cudaGraphExecUpdate(graph_capture, updated_graph, &update_info));
    CUDA_CHECK(cudaGraphDestroy(updated_graph));

    bool update_ok = (update_info.result == cudaGraphExecUpdateSuccess);
    CUDA_CHECK(cudaMemset(d_c, 0, BYTES));
    CUDA_CHECK(cudaGraphLaunch(graph_capture, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_c_updated(N), h_c_cpu_updated(N);
    CUDA_CHECK(cudaMemcpy(h_c_updated.data(), d_c, BYTES, cudaMemcpyDeviceToHost));
    cpu_pipeline(h_a.data(), h_b.data(), h_c_cpu_updated.data(), N, new_scale, new_offset);

    // ---- 验证正确性 ----
    bool ok_normal  = verify_result(h_c_normal, h_c_cpu);
    bool ok_manual  = verify_result(h_c_graph_m, h_c_cpu);
    bool ok_capture = verify_result(h_c_graph_c, h_c_cpu);
    bool ok_updated = update_ok && verify_result(h_c_updated, h_c_cpu_updated);

    // ---- 打印结果 ----
    printf("===== CUDA Graphs 性能对比 =====\n");
    printf("数据量: %d 元素, 3 个 kernel, 重复 %d 次\n\n", N, REPEAT);

    printf("--- 正确性验证 ---\n");
    printf("  普通流式启动     : %s\n", ok_normal  ? "通过" : "失败");
    printf("  手动构建 Graph   : %s\n", ok_manual  ? "通过" : "失败");
    printf("  流捕获 Graph     : %s\n", ok_capture ? "通过" : "失败");
    printf("  图更新 (Update)  : %s (scale=%.1f, offset=%.1f)\n\n",
           ok_updated ? "通过" : "失败", new_scale, new_offset);

    printf("--- 性能对比 (单次启动平均耗时) ---\n");
    printf("  普通流式启动 (3 kernel): %.4f ms\n", ms_normal);
    printf("  手动构建 Graph 启动     : %.4f ms\n", ms_graph_manual);
    printf("  流捕获 Graph 启动       : %.4f ms\n\n", ms_graph_capture);

    printf("--- 加速比 ---\n");
    printf("  手动图 vs 普通: %.2fx\n", ms_normal / ms_graph_manual);
    printf("  捕获图 vs 普通: %.2fx\n", ms_normal / ms_graph_capture);

    // ---- 清理 ----
    CUDA_CHECK(cudaGraphExecDestroy(graph_manual));
    CUDA_CHECK(cudaGraphExecDestroy(graph_capture));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    printf("\n程序执行完毕。\n");
    return 0;
}
