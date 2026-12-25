
#pragma once

#include <vector>
#include <string>
#include <cassert>
#include <iostream>
#include <fstream>
#include <cstring>
#include <cuda_runtime.h>
#include "tensor.cuh"

#ifndef CHECK_CUDA
#define CHECK_CUDA(err)                                                 \
    do                                                                  \
    {                                                                   \
        cudaError_t _e = (err);                                         \
        if (_e != cudaSuccess)                                          \
        {                                                               \
            std::cerr << "CUDA error: " << cudaGetErrorString(_e)       \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            exit(1);                                                    \
        }                                                               \
    } while (0)
#endif

namespace minillama
{

    class Inputs
    {
    public:
        Inputs(std::vector<int> shape, Device dev = Device::GPU);
        Inputs(std::vector<int> shape, const std::vector<int> &data,
               Device dev = Device::GPU);
        ~Inputs();

        // 禁止拷贝，允许移动（裸指针语义，避免双重 cudaFree）
        Inputs(const Inputs &) = delete;
        Inputs &operator=(const Inputs &) = delete;
        Inputs(Inputs &&other) noexcept;
        Inputs &operator=(Inputs &&other) noexcept;

        void to_gpu();
        void to_cpu();

        void fill(int value);
        void fill(const std::vector<int> &data);

        int *data();
        const int *data() const;
        int *gpu_data();
        const int *gpu_data() const;

        void print() const;

        static Inputs from_file(const std::string &path,
                                std::vector<int> shape,
                                Device dev = Device::GPU);

        int size() const { return size_; }
        const std::vector<int> &shape() const { return shape_; }
        Device device() const { return device_; }

    private:
        void allocate();
        void deallocate();

        std::vector<int> shape_;
        int size_ = 0;
        Device device_;
        int *data_ = nullptr;
        int *gpu_data_ = nullptr;
    };

} // namespace minillama