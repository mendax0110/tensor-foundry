#include "data/synthetic_data.h"
#include "config.h"

using namespace data;

torch::Tensor SyntheticDataGenerator::GenerateLowRankTensor(int64_t size, int64_t rank, const double noise_std, const int64_t seed)
{
    torch::manual_seed(seed);

    const auto options = torch::TensorOptions().dtype(torch::kFloat32);
    auto a = torch::randn({size, rank}, options);
    auto b = torch::randn({size, rank}, options);
    auto c = torch::randn({size, rank}, options);

    const auto base = torch::einsum("ir,jr,kr->ijk", {a, b, c});
    const auto noise = torch::randn_like(base) * noise_std;
    return base + noise;
}

TensorSamples SyntheticDataGenerator::TensorToSamples(const torch::Tensor& tensor)
{
    const auto cpu_tensor = tensor.to(torch::kCPU).contiguous();
    const auto size = cpu_tensor.size(0);
    const auto total = size * size * size;

    const auto accessor = cpu_tensor.accessor<float, 3>();

    std::vector<float> coords(static_cast<size_t>(total * 3));
    std::vector<float> targets(static_cast<size_t>(total));

    int64_t row = 0;
    for (int64_t i = 0; i < size; ++i)
    {
        for (int64_t j = 0; j < size; ++j)
        {
            for (int64_t k = 0; k < size; ++k)
            {
                const auto base = static_cast<size_t>(row * 3);
                coords[base + 0] = static_cast<float>(i) / static_cast<float>(size - 1);
                coords[base + 1] = static_cast<float>(j) / static_cast<float>(size - 1);
                coords[base + 2] = static_cast<float>(k) / static_cast<float>(size - 1);
                targets[static_cast<size_t>(row)] = accessor[i][j][k];
                ++row;
            }
        }
    }

    const auto coord_tensor = torch::from_blob(
        coords.data(),
        {total, 3},
        torch::TensorOptions().dtype(torch::kFloat32)
    ).clone();

    const auto target_tensor = torch::from_blob(
        targets.data(),
        {total, 1},
        torch::TensorOptions().dtype(torch::kFloat32)
    ).clone();

    return TensorSamples(std::move(coord_tensor), std::move(target_tensor));
}
