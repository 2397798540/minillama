#include "minillama/tensor.cuh"

namespace minillama
{
    Tensor::Tensor()
        : shape_({0}), size_(0), device_(Device::CPU), data_(nullptr), gpu_data_(nullptr)
    {
    }

    Tensor::Tensor(std::vector<int> shape, Device dev)
        : shape_(shape), device_(dev), data_(nullptr), gpu_data_(nullptr)
    {
        size_ = 1;
        for (int d : shape)
            size_ *= d;
        allocate();
    }

    Tensor::Tensor(std::vector<int> shape, const std::vector<float> &data, Device device)
        : Tensor(shape, device)
    { // 委托调用原有构造函数分配内存

        // 安全校验：确保传入的 vector 长度和 Tensor 的总大小一致
        assert(data.size() == size_ && "Init data size mismatch with Tensor shape!");

        // 直接调用我们新写的 fill 方法来拷贝数据
        fill(data);
    }

    Tensor::~Tensor()
    {
        deallocate();
    }

    Tensor::Tensor(Tensor &&other) noexcept
        : shape_(std::move(other.shape_)), size_(other.size_), device_(other.device_), data_(other.data_), gpu_data_(other.gpu_data_)
    {
        other.data_ = nullptr;
        other.gpu_data_ = nullptr;
        other.size_ = 0;
        other.device_ = Device::CPU;
    }

    Tensor &Tensor::operator=(Tensor &&other) noexcept
    {
        if (this != &other)
        {
            deallocate();
            shape_ = std::move(other.shape_);
            size_ = other.size_;
            device_ = other.device_;
            data_ = other.data_;
            gpu_data_ = other.gpu_data_;
            other.data_ = nullptr;
            other.gpu_data_ = nullptr;
        }
        return *this;
    }

    void Tensor::allocate()
    {
        if (size_ == 0)
            return; // 空张量不分配

        if (device_ == Device::CPU)
        {
            data_ = new float[size_](); // () 表示零初始化
        }
        else
        {
            CHECK_CUDA(cudaMalloc((void **)&gpu_data_, size_ * sizeof(float)));
        }
    }

    void Tensor::deallocate()
    {
        if (data_)
        {
            delete[] data_;
            data_ = nullptr;
        }
        if (gpu_data_)
        {
            cudaFree(gpu_data_);
            gpu_data_ = nullptr;
        }
    }

    float *Tensor::data()
    {
        if (device_ == Device::GPU)
            to_cpu();
        return data_;
    }

    const float *Tensor::data() const
    {
        if (device_ == Device::GPU)
            const_cast<Tensor *>(this)->to_cpu();
        return data_;
    }

    float *Tensor::gpu_data()
    {
        if (device_ == Device::CPU)
            const_cast<Tensor *>(this)->to_gpu();
        return gpu_data_;
    }

    const float *Tensor::gpu_data() const
    {
        if (device_ == Device::CPU)
            const_cast<Tensor *>(this)->to_gpu();
        return gpu_data_;
    }

    void Tensor::to_gpu()
    {
        if (device_ == Device::GPU)
            return;
        if (size_ == 0)
        {
            device_ = Device::GPU;
            return;
        }

        CHECK_CUDA(cudaMalloc((void **)&gpu_data_, size_ * sizeof(float)));
        if (data_ != nullptr)
        {
            CHECK_CUDA(cudaMemcpy(gpu_data_, data_, size_ * sizeof(float), cudaMemcpyHostToDevice));
        }
        device_ = Device::GPU;
    }

    void Tensor::to_cpu()
    {
        if (device_ == Device::CPU)
            return;
        if (size_ == 0)
        {
            device_ = Device::CPU;
            return;
        }

        if (data_ == nullptr)
            data_ = new float[size_];

        CHECK_CUDA(cudaMemcpy(data_, gpu_data_, size_ * sizeof(float), cudaMemcpyDeviceToHost));
        device_ = Device::CPU;
    }

    void Tensor::fill(float value)
    {
        if (device_ == Device::CPU)
        {
            for (int i = 0; i < size_; ++i)
                data_[i] = value;
        }
        else
        {
            std::vector<float> h_data(size_, value);
            CHECK_CUDA(cudaMemcpy(gpu_data_, h_data.data(), size_ * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void Tensor::fill(const std::vector<float> &data)
    {

        assert(data.size() == size_ && "Fill data size mismatch with Tensor size!");

        if (device_ == Device::CPU)
        {

            std::memcpy(data_, data.data(), size_ * sizeof(float));
        }
        else
        {
            
            CHECK_CUDA(cudaMemcpy(gpu_data_, data.data(), size_ * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    int Tensor::lengthOfDim(int dim) const
    {
        int real_dim = dim;
        if (dim < 0)
        {
            real_dim = shape_.size() + dim; // -1 变成倒数第一个
        }
        if (real_dim < 0 || real_dim >= shape_.size())
        {
            throw std::out_of_range("Dimension out of range");
        }
        return shape_[real_dim];
    }

    void Tensor::print() const
    {
        std::vector<float> h_data(size_);
        if (device_ == Device::CPU)
        {
            memcpy(h_data.data(), data_, size_ * sizeof(float));
        }
        else
        {
            CHECK_CUDA(cudaMemcpy(h_data.data(), gpu_data_, size_ * sizeof(float), cudaMemcpyDeviceToHost));
        }

        int rows = shape_[0];
        int cols = shape_[1];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                std::cout << h_data[i * cols + j] << " ";
            }
            std::cout << std::endl;
        }
    }

    // ==========================================
    // 从二进制文件加载权重
    // ==========================================
    Tensor Tensor::from_file(const std::string &path,
                             std::vector<int> shape,
                             Device dev)
    {
        // 1. 创建 Tensor
        Tensor t(shape, Device::CPU); // 先加载到 CPU

        // 2. 打开文件
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            throw std::runtime_error("Cannot open file: " + path);
        }

        // 3. 读取数据
        size_t bytes = t.size() * sizeof(float);

        file.read(reinterpret_cast<char *>(t.data()), bytes);
        // 4. 如果需要 GPU，搬到显存
        if (dev == Device::GPU)
        {
            t.to_gpu();
        }

        return t;
    }
    std::vector<float> Tensor::to_vector() const
    {
        std::vector<float> host(size_ > 0 ? size_ : 0);
        if (size_ <= 0)
            return host;

        if (gpu_data_ != nullptr)
        {
            CHECK_CUDA(cudaMemcpy(host.data(), gpu_data_,
                                  size_ * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }
        else if (data_ != nullptr)
        {
            std::memcpy(host.data(), data_, size_ * sizeof(float));
        }
        return host;
    }
    /*
        Tensor Tensor::view(const std::vector<int> &new_shape) const
        {
            // 1. 计算新 shape 的元素总数
            int new_size = 1;
            for (int s : new_shape)
            {
                assert(s > 0 && "shape 中不能有非正数");
                new_size *= s;
            }

            // 2. 元素总数必须一致
            assert(new_size == size_ &&
                   "view 不改变元素总数，只改变形状解释方式");

            // 3. 浅拷贝构造（共享 gpu_ptr_，不分配新显存）
            Tensor result(*this);

            // 4. 只改 shape 和 numel，不动数据指针
            result.shape_ = new_shape;
            result.size_ = new_size;

            return result;
        }

        // 支持 [-1] 自动推断某一维（类似 PyTorch）
        // 例如 x.view({S, -1}) 会自动推断第二维
        Tensor Tensor::view_infer(const std::vector<int> &new_shape) const
        {
            std::vector<int> shape = new_shape;
            int infer_idx = -1;
            int known = 1;

            for (size_t i = 0; i < shape.size(); i++)
            {
                if (shape[i] == -1)
                {
                    assert(infer_idx == -1 && "只能有一个 -1");
                    infer_idx = i;
                }
                else
                {
                    known *= shape[i];
                }
            }

            if (infer_idx >= 0)
            {
                assert(size_ % known == 0 && "无法整除推断");
                shape[infer_idx] = size_ / known;
            }

            return view(shape);
        }
    */
}