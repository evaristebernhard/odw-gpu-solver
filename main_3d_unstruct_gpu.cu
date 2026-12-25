// 三维 CUDA 可执行程序 odw3d_gpu 的入口。
// 由 nvcc 编译，公共头文件据此选用设备端时间推进。
// 命令行指定背景网格、物理模型、重叠网格和输出方式。
// GPU 按面计算通量并按单元推进 RK2 和化学源项。
// 公共驱动负责写出快照，入口将其退出码返回给调用方。
#include "solver_3d_unstruct.hpp"

// 帮助和参数解析统一放在 run 中，显示帮助时不创建设备缓冲区。
int main(int argc, char** argv) {
    return odw3d::run(argc, argv);
}
