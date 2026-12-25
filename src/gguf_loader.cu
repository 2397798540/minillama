#include "minillama/gguf_loader.cuh"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>

namespace minillama
{

    WeightFile::WeightFile(const std::string &bin_path, const std::string &idx_path)
        : bin_path_(bin_path)
    {
        std::ifstream idx(idx_path);
        if (!idx)
            throw std::runtime_error("无法打开索引文件: " + idx_path);

        std::string line;
        while (std::getline(idx, line))
        {
            if (line.empty())
                continue;
            std::istringstream ss(line);

            WeightMeta m;
            std::string name, shape_str;
            ss >> name >> shape_str >> m.offset >> m.size;

            // 解析 "128x128" 这样的 shape
            size_t pos = 0;
            while (pos < shape_str.size())
            {
                size_t next = shape_str.find('x', pos);
                if (next == std::string::npos)
                    next = shape_str.size();
                m.shape.push_back(std::stoi(shape_str.substr(pos, next - pos)));
                pos = next + 1;
            }
            
            int calc = 1;
            for (int d : m.shape)
                calc *= d;
            if (calc != m.size)
                throw std::runtime_error("索引损坏: " + name +
                                         " shape 乘积与 size 不符");

            index_[name] = std::move(m);
        }

        // 校验二进制文件大小
        std::ifstream fb(bin_path_, std::ios::binary | std::ios::ate);
        if (!fb)
            throw std::runtime_error("无法打开权重文件: " + bin_path_);
        long file_floats = fb.tellg() / sizeof(float);
        long max_needed = 0;
        for (auto &kv : index_)
            max_needed = std::max(max_needed, kv.second.offset + kv.second.size);
        if (file_floats < max_needed)
            throw std::runtime_error("权重文件不完整: 需要 " +
                                     std::to_string(max_needed) + " floats, 实际 " +
                                     std::to_string(file_floats));

        std::cout << "权重索引加载完成: " << index_.size() << " 个张量" << std::endl;
    }

    WeightFile::~WeightFile() = default;

    bool WeightFile::has(const std::string &name) const
    {
        return index_.count(name) > 0;
    }

    const WeightMeta &WeightFile::meta(const std::string &name) const
    {
        auto it = index_.find(name);
        if (it == index_.end())
            throw std::runtime_error("权重不存在: " + name);
        return it->second;
    }

    Tensor WeightFile::load(const std::string &name, Device dev) const
    {
        const WeightMeta &m = meta(name);

        Tensor t(m.shape, dev); // 你的 Tensor 构造函数

        std::ifstream fb(bin_path_, std::ios::binary);
        if (!fb)
            throw std::runtime_error("无法打开权重文件: " + bin_path_);

        // 定位到偏移（以字节为单位）
        fb.seekg(m.offset * sizeof(float), std::ios::beg);

        // 先读到 host vector，再交给 Tensor（兼容 GPU 目标）
        std::vector<float> buf(m.size);
        fb.read(reinterpret_cast<char *>(buf.data()), m.size * sizeof(float));
        if (!fb)
            throw std::runtime_error("读取失败: " + name);

        t.fill(buf);

        if (dev == Device::GPU)
            t.to_gpu();

        return t;
    }

} // namespace minillama