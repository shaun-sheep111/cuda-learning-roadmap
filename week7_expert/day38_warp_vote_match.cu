/*
 * ============================================================================
 * day38_warp_vote_match.cu — Warp Vote Functions & Warp Match Functions
 * ============================================================================
 *
 * 学习目标:
 *   1. 掌握 __ballot_sync() 收集 warp 内线程谓词位
 *   2. 理解 __all_sync() / __any_sync() / __none_sync() 投票函数
 *   3. 学习 warp match: __match_any_sync() / __match_all_sync()
 *   4. 用 ballot_sync 实现 warp 级条件统计，对比传统 if 分支
 *
 * 核心概念:
 *   - Warp Vote: warp 内所有线程对谓词进行投票，返回统一结果
 *   - __ballot_sync(mask, pred): 收集 warp 内各线程的 pred 位，返回 32 位无符号
 *   - __all_sync(mask, pred):  warp 内所有 pred 为真才返回 1
 *   - __any_sync(mask, pred):  warp 内任一 pred 为真就返回 1
 *   - __none_sync(mask, pred): warp 内所有 pred 为假才返回 1
 *   - __match_any_sync(mask, val): 返回 warp 内 val 值相同的线程位掩码
 *   - __match_all_sync(mask, val): 仅当 warp 内所有 val 相同时返回非零掩码
 *   - __popc(): 计算位掩码中 1 的个数（统计满足条件的线程数）
 *
 *目标平台:
 *   GPU   : NVIDIA GeForce RTX 4060 8GB (Ada Lovelace, sm_89)
 *   CUDA  : 12.8
 *   驱动  : >= 570
 *
 * 编译命令 (RTX 4060):
 *   nvcc -O2 -std=c++14 -lineinfo \
 *        -gencode arch=compute_89,code=sm_89 \
 *        day38_warp_vote_match.cu -o day38
 *   ./day38
 * ============================================================================
 */

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>

// ---------------------------------------------------------------------------
// 常量定义
// ---------------------------------------------------------------------------
// Warp 大小固定为 32（所有 CUDA 架构，从 Kepler 到 Ada Lovelace 都是 32）
// 用常量而非硬编码 32，便于阅读与后续可能的抽象
constexpr int WARP_SIZE = 32;

// ---------------------------------------------------------------------------
// 错误检查宏
// 使用 do { ... } while(0) 是 C/C++ 惯用法，让宏在 if/else 中作为单语句
// 不会引发悬挂 else 问题；出错时打印文件/行号并立即退出
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = call;                                    \
    if (err != cudaSuccess) {                                  \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",          \
                __FILE__, __LINE__, cudaGetErrorString(err));   \
        exit(EXIT_FAILURE);                                     \
    }                                                           \
} while(0)

// ---------------------------------------------------------------------------
// 打印设备信息（RTX 4060 应显示 sm_89, 8GB, 24 SMs, 4 warp/SM 等）
// ---------------------------------------------------------------------------
void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int major = prop.major, minor = prop.minor;
    size_t free_mem, total_mem;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

    printf("===== 设备信息 =====\n");
    printf("  名称              : %s\n", prop.name);
    printf("  计算能力          : sm_%d%d (%d.%d)\n", major, major, minor, minor);
    printf("  SM 数量           : %d\n", prop.multiProcessorCount);
    printf("  每 SM 最大线程数  : %d\n", prop.maxThreadsPerMultiProcessor);
    printf("  Warp 大小         : %d\n", prop.warpSize);
    printf("  共享内存/Block    : %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("  显存总量          : %.2f GB (可用 %.2f GB)\n",
           total_mem / 1024.0 / 1024.0 / 1024.0,
           free_mem  / 1024.0 / 1024.0 / 1024.0);
    printf("  是否支持 match    : %s (需 sm_70+)\n",
           (major >= 7) ? "是" : "否（本示例无法运行）");
    printf("\n");

    if (major < 7) {
        fprintf(stderr, "错误: 本示例需要 compute capability >= 7.0，"
                        "当前设备为 %d.%d\n", major, minor);
        exit(EXIT_FAILURE);
    }
}

// ============================================================================
// Kernel 1: __ballot_sync 统计（核心高效版本）
// ----------------------------------------------------------------------------
// 每个 warp 处理 32 个连续元素，统计其中 > 0.5 的数量
// 输出到 results[warp_global_id * 4 + {0..3}]:
//   [0] count     : 满足条件的线程数
//   [1] all_true  : 是否所有线程都满足
//   [2] any_true  : 是否任一线程满足
//   [3] none_true : 是否所有线程都不满足
//
// 关键设计: all/any/none 全部从 ballot 的 mask 推导，
//          而不是调用 __all_sync / __any_sync / __none_sync
//          省去 3 次 warp vote 的硬件开销（每次 vote 都要 warp 内同步）
// ============================================================================
__global__ void count_with_ballot(const float *data, int n, int *results) {
    // 全局线程编号：blockIdx.x 是 block 编号，blockDim.x 是每 block 线程数
    // threadIdx.x 是 block 内线程编号
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // warp_id 是 block 内的 warp 编号（0..blockDim/32 - 1）
    // 例如 blockDim=256 时，warp_id 范围 0..7
    int warp_id = threadIdx.x / WARP_SIZE;

    // lane_id 是 warp 内的车道编号（0..31）
    // lane 0 通常负责写回 warp 级结果
    int lane_id = threadIdx.x % WARP_SIZE;

    // 谓词：越界视为flase,避免读越界显存
    // data[tid] > 0.5f时true
    bool pred = (tid < n) && (data[tid] > 0.5f);

    // __activemask() 返回当前已到达此处的线程位掩码
    // 正常 uniform 执行路径下所有 32 个 lane 都到达，返回 0xffffffff
    // 若未来在某分支内调用，它能自动适配为实际活跃的线程子集
    // 这里用它而不是硬编码 0xffffffff，是防御性写法
    unsigned int active = __activemask();

    // __ballot_sync(active, pred):
    //   - active 中每个线程贡献 1 bit：pred=true 则该 lane 位为 1
    //   - 返回 32 位掩码，例如 mask=0x0000_000F 表示 lane 0~3 满足条件
    //   - 这是一个 warp 级 collective，会等待 active 中所有线程到达
    unsigned int mask = __ballot_sync(active, pred);

    // __proc)population count):计算32位整数中1的个数
    // 等价于统计 warp 内满足 pred 的线程数
    int count = __popc(mask);

     // 从 mask 直接推导 all/any/none，零额外开销：
    //   all_true  : mask 包含 active 中所有位 => 所有活跃线程都 pred=true
    //   any_true  : mask 非零                 => 至少一个活跃线程 pred=true
    //   none_true : mask 为零                 => 所有活跃线程 pred=false
    // 注意：这三个判断是纯整数比较，不涉及 warp 同步，比调用
    //      __all_sync/__any_sync/__none_sync 更快
    int all_true = (mask == active) ? 1 : 0;
    int any_true = (mask != 0) ? 1 : 0;
    int none_true = (mask == 0) ? 1 : 0;

    // 只有 lane 0 写出结果，避免同 warp 32 个线程写同一地址（冲突）
    // 这也是 warp 级归约的常见模式：collective 后由 leader 线程落盘
    if (lane_id == 0) {
        // 全局 warp 编号：blockIdx.x * (blockDim.x/WARP_SIZE) + warp_id
        // 注意不能直接写 tid/32，那只在 blockDim.x 为 32 倍数时才正确
        int warp_global_id = blockIdx.x * (blockDim.x / WARP_SIZE) + warp_id;

        // 布局:[warp_global_id * 4 + 0..3]分别存count/all/any/none
        //4个int一组，便于coalesced写回和主机侧读取
        results[warp_global_id * 4 + 0] = count;
        results[warp_global_id * 4 + 1] = all_true;
        results[warp_global_id * 4 + 2] = any_true;
        results[warp_global_id * 4 + 3] = none_true;
    }
}

// ============================================================================
// Kernel 2: 演示 __all_sync / __any_sync / __none_sync（教学用）
// ----------------------------------------------------------------------------
// 与 Kernel 1 功能完全等价，但显式调用三个 vote 函数，
// 便于读者对比：ballot + 推导 vs 显式 vote
// 性能上会多出约 3 次 warp vote 开销
// ============================================================================
__global__ void count_with_vote_funcs(const float *data, int n, int *results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    // 与 Kernel 1 相同的谓词定义
    bool pred = (tid < n) && (data[tid] > 0.5f);

    unsigned int active = __activemask();

    // 同样先拿 ballot 结果（本 kernel 需要 count）
    unsigned int mask = __ballot_sync(active, pred);
    int count = __popc(mask);

    int all_true  = __all_sync(active, pred);
    int any_true  = __any_sync(active, pred);
    // __none_sync 不存在；用 __all_sync 对谓词取反等价实现
    int none_true = __all_sync(active, !pred);
    // lane 0 写出结果
    if (lane_id == 0) {
        int warp_global_id = blockIdx.x * (blockDim.x / WARP_SIZE) + warp_id;
        results[warp_global_id * 4 + 0] = count;
        results[warp_global_id * 4 + 1] = all_true;
        results[warp_global_id * 4 + 2] = any_true;
        results[warp_global_id * 4 + 3] = none_true;
    }
}

// ============================================================================
// Kernel 3: __shfl_down_sync 归约（公平对比基准，无原子操作）
// ----------------------------------------------------------------------------
// 用 warp shuffle 做蝶形归约，把 32 个 pred 值求和汇总到 lane 0
// 这是"不用 vote、不用原子"的最经典 warp 归约方式
// 用于公平对比：如果只用 vote，看不出 warp 归约的相对优势
//
// __shfl_down_sync(active, var, delta):
//   把 lane i 的 var 值传给 lane i+delta（即向下移动 delta 个位置）
//   一个经典的"对折归约"模式，5 步 (16,8,4,2,1) 即可把 32 个值
//   求和到 lane 0
// ============================================================================
__global__ void count_with_shfl(const float *data, int n, int *results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    // 初始化为 0/1，作为归约的起点
    int pred = (tid < n && data[tid] > 0.5f) ? 1 : 0;

    unsigned int active = __activemask();

    // 蝶形归约：offset 从 16 开始，每次减半，共 5 步
    // 步骤 0: lane i 累加 lane i+16 的值（i<16 有效，i>=16 结果是垃圾但会被丢弃）
    // 步骤 1: lane i 累加 lane i+8 的值
    // ...
    // 步骤 4: lane 0 累加 lane 1 的值，最终 lane 0 持有 32 个值的总和
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        // __shfl_down_sync 的 delta 参数是"源 lane 相对目标的偏移"
        // 这里让 lane i 从 lane (i+offset) 取值并累加到自己
        pred += __shfl_down_sync(active, pred, offset);
    }

    if (lane_id == 0) {
        int warp_global_id = blockIdx.x * (blockDim.x / WARP_SIZE) + warp_id;
        results[warp_global_id * 4 + 0] = pred;
        results[warp_global_id * 4 + 1] = (pred == WARP_SIZE) ? 1 : 0;
        results[warp_global_id * 4 + 2] = (pred > 0) ? 1 : 0;
        results[warp_global_id * 4 + 3] = (pred == 0) ? 1 : 0;
    }
}

// ============================================================================
// Kernel 4: 传统 if + 共享内存原子加（不推荐示范）
// ----------------------------------------------------------------------------
// 缺点：
//   1. 同 warp 多个线程 atomically 加到同一地址会串行化（硬件级冲突）
//   2. 需要 __syncthreads() 两次，整个 block 都要等
//   3. warp 内分支 (if) 会导致部分线程闲置，虽然硬件有 predication
// 用途：展示"反面教材"，说明 warp vote 带来的真实加速
// ============================================================================
__global__ void count_with_if(const float *data, int n, int *results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    // 共享内存数组：每个 warp 一个计数器
    // 大小 32 是为兼容 blockDim 最大 1024（32 个 warp）的情况
    // 本示例 blockDim=256，实际只用 8 个元素
    __shared__ int warp_counts[32];

    // lane 0 负责初始化自己 warp 对应的计数器
    // 其他 lane 不写，避免冲突
    if (lane_id == 0) warp_counts[warp_id] = 0;

    // 所有线程等待初始化完成，否则下面的 atomicAdd 可能加到未初始化的值
    __syncthreads();

    // 满足条件的线程对共享内存做原子加
    // 同 warp 内多个线程竞争同一个 warp_counts[warp_id] 地址
    // 共享内存原子操作在硬件上通过比较-交换或串行仲裁实现，
    // 32 个线程同地址时会有明显的性能损失
    if (tid < n && data[tid] > 0.5f) {
        atomicAdd(&warp_counts[warp_id], 1);
    }
    // 等所有 atomicAdd 完成才能读出最终结果
    __syncthreads();

    // 由 lane 0 落盘结果
    if (lane_id == 0) {
        int warp_global_id = blockIdx.x * (blockDim.x / WARP_SIZE) + warp_id;
        int c = warp_counts[warp_id];
        results[warp_global_id * 4 + 0] = c;
        results[warp_global_id * 4 + 1] = (c == WARP_SIZE) ? 1 : 0;
        results[warp_global_id * 4 + 2] = (c > 0) ? 1 : 0;
        results[warp_global_id * 4 + 3] = (c == 0) ? 1 : 0;
    }
}

// ============================================================================
// Kernel 5: __match_any_sync / __match_all_sync 演示
// ----------------------------------------------------------------------------
// 语义：
//   每个线程传入自己的 val，硬件返回"跟我 val 相同的线程位掩码"
//   - __match_any_sync : 返回当前线程同值组的位掩码（每个线程可能不同）
//   - __match_all_sync : 仅当所有线程 val 相同时返回非零掩码，
//                        并通过 out 参数给出 bool 结果
// 典型用途：
//   - 去重、分组（例如 32 个线程按 key 分组）
//   - 检测 warp 内是否完全一致
//   - 替代 warp 内 hash 表
//
// 关键: 本 kernel 在 `if (tid < n)` 分支内调用 collective
//      -> 必须用 __activemask() 而不是硬编码 0xffffffff
//      -> 否则最后一个不完整 warp 会死锁/出错
// ============================================================================
__global__ void match_demo(const int *values, int n, int *match_results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane_id = threadIdx.x % WARP_SIZE;

    // 只有有效线程参与 match 操作
    // 若 N 不是 32 的倍数，最后一个 warp 只有部分 lane 进入
    if (tid < n) {
        //读取本线程的 key
        int val = values[tid];

        // 关键：获取当前分支内活跃线程的位掩码
        // 这样 match 函数的 mask 参数与实际参与线程精确一致
        // 若写死 0xffffffff 而实际只有部分 lane 到达，会引发未定义行为
        unsigned int active = __activemask();

        // __match_any_sync: 返回同值线程的位掩码
        //例如 lane 0, 3, 7 的 val 都是 42，则这三个线程返回值都是
        //0x0000_0089（二进制位 0,3,7 为 1），其他线程返回各自组的掩码
        unsigned int any_mask = __match_any_sync(active, val);

        // __match_all_sync: 若 active 中所有线程 val 相同则返回非零掩码
        // 第 3 个参数是 out bool（int*），告知是否"全部匹配"
        int all_match = 0;
        __match_all_sync(active, val, &all_match);

        // 仅 lane 0 落盘（演示用；实际应用可能每个 lane 都需要自己的 mask）
        // 注意：这里只展示 lane 0 所在组的匹配数，不代表整 warp 的匹配情况
        if (lane_id == 0) {
            int warp_global_id =
                blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
            match_results[warp_global_id * 2 + 0] = __popc(any_mask);
            match_results[warp_global_id * 2 + 1] = all_match;
        }
    }
}

// ============================================================================
// CPU 参考实现：与 GPU kernel 结果逐 warp 比对
// ----------------------------------------------------------------------------
// 纯串行遍历，逻辑简单直观，作为"金标准"验证 GPU 输出正确性
// ============================================================================
void cpu_count(const float *data, int n, int *results, int num_warps) {
    //外层按 warp 遍历
    for (int w = 0; w < num_warps; w++) {
        int count = 0;
        int base = w * WARP_SIZE;  // 本 warp 起始索引
        // 内层遍历本 warp 的 32 个元素（越界跳过）
        for (int i = 0; i < WARP_SIZE && base + i < n; i++) {
            if (data[base + i] > 0.5f) count++;
        }
        results[w * 4 + 0] = count;
        results[w * 4 + 1] = (count == WARP_SIZE) ? 1 : 0;
        results[w * 4 + 2] = (count > 0) ? 1 : 0;
        results[w * 4 + 3] = (count == 0) ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// 验证辅助：对比 GPU 输出与 CPU 参考，返回是否全部一致
// 若有差异，打印第一个不一致的 (warp, field) 便于调试
// ---------------------------------------------------------------------------
bool verify(const char *name, const std::vector<int> &gpu,
            const std::vector<int> &cpu, int num_warps) {
    for (int w = 0; w < num_warps; w++) {
        for (int j = 0; j < 4; j++) {
            if (gpu[w * 4 + j] != cpu[w * 4 + j]) {
                printf("验证失败 [%s]: warp %d 字段 %d: gpu=%d cpu=%d\n",
                       name, w, j, gpu[w * 4 + j], cpu[w * 4 + j]);
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// 性能基准宏
// ----------------------------------------------------------------------------
// 用法: BENCH_KERNEL(kernel_name, ms_out, host_result_vector)
// 步骤:
//   1. 先 warmup 1 次（第一次启动会载入 kernel、可能触发 JIT/缓存预热）
//   2. 同步一次，确保 warmup 完成
//   3. 启动 ITERS 次，用 cudaEvent 测总耗时
//   4. 同步后计算平均耗时（ms_out）
//   5. 拷回最后一次 kernel 输出到 host_result_vector
//   6. 检查最后一次启动的错误
// 注意: 宏内 kernel 必须是编译期确定的名字，不能用函数指针
// ============================================================================
#define BENCH_KERNEL(kernel, ms_out, h_out)                                    \
    do {                                                                        \
        /* warmup 一次 */                                                       \
        kernel<<<blocks, threads>>>(d_data, N, d_results);                      \
        CUDA_CHECK(cudaDeviceSynchronize());                                    \
        /* 循环 ITERS 次取平均 */                                               \
        const int ITERS = 100;                                                  \
        CUDA_CHECK(cudaEventRecord(start));                                     \
        for (int i = 0; i < ITERS; i++) {                                       \
            kernel<<<blocks, threads>>>(d_data, N, d_results);                  \
        }                                                                       \
        CUDA_CHECK(cudaEventRecord(stop));                                      \
        CUDA_CHECK(cudaEventSynchronize(stop));                                 \
        float ms = 0;                                                           \
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));                     \
        CUDA_CHECK(cudaGetLastError());                                         \
        ms_out = ms / ITERS;                                                    \
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_results,                          \
                              NUM_WARPS * 4 * sizeof(int),                      \
                              cudaMemcpyDeviceToHost));                         \
    } while (0)

// ============================================================================
// 主函数
// ============================================================================
int main() {
    // ---- 1. 打印设备信息（RTX 4060 应显示 sm_89 / 24 SMs / 8GB） ----
    print_device_info();

    // ---- 2. 数据准备 ----
    // N = 256 * 32 = 8192 元素 -> 256 个 warp
    // 选这个规模：足够大以覆盖 RTX 4060 的 24 个 SM，
    //            又足够小以在 8G 显存上毫无压力（约 40KB）
    const int N = 256 * 32;
    const int NUM_WARPS = N / 32;
    const int BYTES = N * sizeof(float);

    // 断言 N 是 32 的倍数，保证每个 warp 处理满 32 个元素
    // 这让示例更简单（避免处理"最后一 warp 不满"的边界）
    if (N % WARP_SIZE != 0) {
        fprintf(stderr, "本示例要求 N 为 %d 的倍数\n", WARP_SIZE);
        return EXIT_FAILURE;
    }

    // ---- 3. 显存需求预估 ----
    //提前算出需要多少显存，方便读者建立"数据量 vs 显存"的直觉
    size_t need_bytes = (size_t)BYTES                                  // d_data
                      + (size_t)NUM_WARPS * 4 * sizeof(int)            // d_results
                      + (size_t)N * sizeof(int)                        // d_values
                      + (size_t)NUM_WARPS * 2 * sizeof(int);           // d_match
    printf("===== 显存需求 =====\n");
    printf("  预计占用: %.2f KB\n\n", need_bytes / 1024.0);

    // ---- 4. 生成 host 端测试数据 ----
    // 均匀分布 0~1 的随机浮点数，让阈值 0.5 有约 50% 线程满足
    // 这样可以观察到各种 (all/any/none) 情况
    std::vector<float> h_data(N);
    srand(42);  // 固定种子，保证多次运行结果一致，便于调试
    for (int i = 0; i < N; i++) {
        h_data[i] = (float)rand() / RAND_MAX;
    }

    // ---- 5. CPU 参考实现（金标准） ----
    std::vector<int> h_cpu(NUM_WARPS * 4, 0);
    cpu_count(h_data.data(), N, h_cpu.data(), NUM_WARPS);

    // ---- 6. GPU 内存分配与上传 ----
    float *d_data;      // 输入数据（float 数组）
    int   *d_results;   // 输出（每 warp 4 个 int）

    // cudaMalloc 分配设备端显存，返回值指向设备地址
    CUDA_CHECK(cudaMalloc(&d_data, BYTES));
    CUDA_CHECK(cudaMalloc(&d_results, NUM_WARPS * 4 * sizeof(int)));

    // 把 host 数据拷贝到 device
    // cudaMemcpyHostToDevice 表示方向为 H2D
    CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), BYTES, cudaMemcpyHostToDevice));

    // ---- 7. Kernel 启动配置 ----
    // blockDim.x = 256 -> 每 block 8 个 warp
    // 这也是 RTX 4060 上常见配置：256 线程/block 便于 SM 调度器满占用
    const int threads = 256;

    // 运行时断言：blockDim 必须是 32 的倍数
    // 否则 warp 编号和 warp_global_id 计算会出错
    if (threads % WARP_SIZE != 0) {
        fprintf(stderr, "blockDim 必须是 %d 的倍数\n", WARP_SIZE);
        return EXIT_FAILURE;
    }

    // gridDim.x 向上取整，保证覆盖所有元素
    const int blocks = (N + threads - 1) / threads;

    // ---- 8. 创建 CUDA 事件用于计时 ----
    // cudaEventCreate 创建事件对象，cudaEventRecord 记录时间戳
    //cudaEventElapsedTime 计算两次记录之间的毫秒数
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // ---- 9. 基准测试：四种实现逐一计时 ----
    float ms_ballot, ms_vote, ms_shfl, ms_if;

    // host 端 4 个输出数组，分别接收 4 个 kernel 的结果
    std::vector<int> h_ballot(NUM_WARPS * 4), h_vote(NUM_WARPS * 4),
                     h_shfl(NUM_WARPS * 4),   h_if(NUM_WARPS * 4);

    // 分别 benchmark 四个 kernel
    // 注意：每次都会重新写到 d_results，所以前一次结果会被覆盖
    // 因此每个 kernel 计时后立即拷回到独立的 host vector
    BENCH_KERNEL(count_with_ballot,     ms_ballot, h_ballot);
    BENCH_KERNEL(count_with_vote_funcs, ms_vote,   h_vote);
    BENCH_KERNEL(count_with_shfl,       ms_shfl,   h_shfl);
    BENCH_KERNEL(count_with_if,         ms_if,     h_if);

    // ---- 10. 验证所有版本的正确性 ----
    // 原版只验证了 ballot；这里四个都验，防止"改了但没发现"的问题
    bool ok = true;
    ok &= verify("ballot", h_ballot, h_cpu, NUM_WARPS);
    ok &= verify("vote",   h_vote,   h_cpu, NUM_WARPS);
    ok &= verify("shfl",   h_shfl,   h_cpu, NUM_WARPS);
    ok &= verify("if",     h_if,     h_cpu, NUM_WARPS);

    // ---- 11. match demo ----
    // 用 0~4 的小整数作为 key，容易构造"部分匹配、部分不匹配"的场景
    std::vector<int> h_values(N);
    for (int i = 0; i < N; i++) h_values[i] = rand() % 5;

    int *d_values, *d_match;
    CUDA_CHECK(cudaMalloc(&d_values, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_match, NUM_WARPS * 2 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_values, h_values.data(), N * sizeof(int),
                          cudaMemcpyHostToDevice));

    // 启动 match_demo
    match_demo<<<blocks, threads>>>(d_values, N, d_match);
    // 立即检查错误，因为 match 用到 divergent collective，
    // 如果 mask 用错可能静默出错
    CUDA_CHECK(cudaGetLastError());
    // 同步确保 kernel 执行完毕
    CUDA_CHECK(cudaDeviceSynchronize());

    // 拷回 match 结果
    std::vector<int> h_match(NUM_WARPS * 2, 0);
    CUDA_CHECK(cudaMemcpy(h_match.data(), d_match,
                          NUM_WARPS * 2 * sizeof(int),
                          cudaMemcpyDeviceToHost));

    // ---- 12. 打印结果 ----
    printf("===== Warp Vote / Match 演示 (RTX 4060) =====\n");
    printf("数据量: %d 元素, %d 个 warp\n", N, NUM_WARPS);
    printf("正确性验证: %s\n\n", ok ? "全部通过" : "存在失败");

    printf("--- 性能对比 (单次 kernel 平均耗时) ---\n");
    printf("  __ballot_sync + mask 推导 : %.4f ms\n", ms_ballot);
    printf("  ballot + __all/any/none   : %.4f ms\n", ms_vote);
    printf("  __shfl_down_sync 归约     : %.4f ms\n", ms_shfl);
    printf("  if + shared atomicAdd     : %.4f ms\n", ms_if);
    printf("\n");
    // 加速比：if / ballot（越大于 1，说明 ballot 越有优势）
    printf("  加速比 (if / ballot): %.2fx\n", ms_if / ms_ballot);
    // 加速比：if / shfl（shfl 是公平基准：无 vote、无原子）
    printf("  加速比 (if / shfl)  : %.2fx\n\n", ms_if / ms_shfl);

    // 打印前 8 个 warp 的 ballot 结果，便于人工检查
    printf("--- ballot 统计结果 (前 8 个 warp) ---\n");
    printf("%-6s %-8s %-6s %-6s %-6s\n", "Warp", "Count", "All", "Any", "None");
    for (int w = 0; w < 8 && w < NUM_WARPS; w++) {
        printf("%-6d %-8d %-6d %-6d %-6d\n",
               w, h_ballot[w*4], h_ballot[w*4+1],
               h_ballot[w*4+2], h_ballot[w*4+3]);
    }

    // 打印前 8 个 warp 的 match 结果
    // 说明: MatchAnyCnt 是 lane 0 所在组的大小（不是整 warp 的匹配数）
    printf("\n--- Warp Match 结果 (前 8 个 warp, 仅 lane 0 写出) ---\n");
    printf("%-6s %-14s %-10s\n", "Warp", "MatchAnyCnt", "AllMatch");
    for (int w = 0; w < 8 && w < NUM_WARPS; w++) {
        printf("%-6d %-14d %-10d\n", w, h_match[w*2], h_match[w*2+1]);
    }

    // ---- 13. 打印最终显存占用 ----
    size_t free_mem, total_mem;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    printf("\n显存使用: %.2f MB / %.2f GB\n",
           (total_mem - free_mem) / 1024.0 / 1024.0,
           total_mem / 1024.0 / 1024.0 / 1024.0);

    // ---- 14. 资源清理 ----
    // 所有 cudaMalloc 都必须配对 cudaFree，否则显存泄漏
    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_results));
    CUDA_CHECK(cudaFree(d_values));
    CUDA_CHECK(cudaFree(d_match));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    printf("\n程序执行完毕。\n");
    // 返回非零值表示验证失败，便于脚本检测
    return ok ? 0 : 1;
}