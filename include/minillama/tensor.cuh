
#pragma once

#include <vector>
#include <string>
#include <cassert>
#include <iostream>
#include <fstream>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

    enum class Device
    {
        CPU,
        GPU
    };

    class Tensor
    {
    public:
        Tensor();
        Tensor(std::vector<int> shape, Device dev = Device::CPU);
        Tensor(std::vector<int> shape, const std::vector<float> &data,
               Device dev = Device::CPU);
        ~Tensor();

        // 禁止拷贝，允许移动
        Tensor(const Tensor &) = delete;
        Tensor &operator=(const Tensor &) = delete;
        Tensor(Tensor &&other) noexcept;
        Tensor &operator=(Tensor &&other) noexcept;

        void to_gpu();
        void to_cpu();

        void fill(float value);
        void fill(const std::vector<float> &data);

        float *data();
        const float *data() const;
        float *gpu_data();
        const float *gpu_data() const;

        void print() const;

        static Tensor from_file(const std::string &path,
                                std::vector<int> shape,
                                Device dev = Device::GPU);

        int size() const { return size_; }
        const std::vector<int> &shape() const { return shape_; }
        Device device() const { return device_; }
        std::vector<float> to_vector() const;
        int lengthOfDim(int dim) const;

    private:
        void allocate();
        void deallocate();

        std::vector<int> shape_;
        int size_ = 0;
        Device device_;
        float *data_ = nullptr;
        float *gpu_data_ = nullptr;
    };

} // namespace minillama