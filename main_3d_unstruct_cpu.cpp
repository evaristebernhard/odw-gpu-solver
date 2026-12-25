// 三维 OpenMP 可执行程序 odw3d_cpu 的入口。
// 由 C++ 编译器构建，公共头文件据此选用主机端时间推进。
// 命令行指定网格、来流、物理模型、时间控制和快照前缀。
// OpenMP 分别并行处理面通量、单元更新和化学源项。
// 公共驱动负责写出快照，入口将其退出码返回给调用方。
#include "solver_3d_unstruct.hpp"

// 调用与 CUDA 入口共用的参数解析和运行接口，线程数由 OpenMP 环境控制。
int main(int argc, char** argv) {
    return odw3d::run(argc, argv);
}
