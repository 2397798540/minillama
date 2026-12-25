cmake_minimum_required(VERSION 3.18)
project(MiniLlama-CPP LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86)
# 设置编译选项：-O3 优化性能，-march=native 开启当前 CPU 的 AVX 指令集
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")

# 包含头文件目录
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(/usr/local/cuda/include)
# 编译核心库


add_library(minillama_cu
    src/attention.cu
    src/embedding.cu
    src/ffn.cu
    src/gemm.cu
    src/gguf_loader.cu
    src/inputs.cu
    src/layernorm.cu
    src/lm_head.cu
    src/model.cu
    src/ops.cu
    src/repo.cu
    src/softmax.cu
    src/tensor.cu
    src/transformer_block.cu
    
)

# 编译主程序
add_executable(minillama_main src/main2.cpp)
target_link_libraries(minillama_main minillama_cu)