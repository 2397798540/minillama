#pragma once
#include "tensor.cuh"
#include <string>
#include <unordered_map>
#include <vector>

namespace minillama
{

    // 权重索引项
    struct WeightMeta
    {
        std::vector<int> shape;
        long offset; // 以 float 为单位的偏移
        int size;
    };

    // 权重文件加载器：打开一次，按名字取
    class WeightFile
    {
    public:
        explicit WeightFile(const std::string &bin_path,
                            const std::string &idx_path);
        ~WeightFile();

        // 按名字读出一个 Tensor（host 内存）
        Tensor load(const std::string &name, Device dev = Device::CPU) const;

        bool has(const std::string &name) const;
        const WeightMeta &meta(const std::string &name) const;

    private:
        std::string bin_path_;
        std::unordered_map<std::string, WeightMeta> index_;
    };

} // namespace minillama