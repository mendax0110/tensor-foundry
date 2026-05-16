#pragma once

#include <cstdint>
#include <utility>
#include <torch/torch.h>

/// @brief A namespace for synthetic data generation utilities. \namespace data
namespace data
{
    /// @brief Strcut to hold the coordinates and targets of synthetic data samples. \struct TensorSamples
    struct TensorSamples
    {
        torch::Tensor coordinates;
        torch::Tensor targets;

        TensorSamples() = default;
        TensorSamples(torch::Tensor coordinates_in, torch::Tensor targets_in)
            : coordinates(std::move(coordinates_in))
            , targets(std::move(targets_in))
        {

        }

        ~TensorSamples() = default;
        TensorSamples(const TensorSamples&) = default;
        TensorSamples& operator=(const TensorSamples&) = default;
        TensorSamples(TensorSamples&&) noexcept = default;
        TensorSamples& operator=(TensorSamples&&) noexcept = default;
    };

    /// @brief Generates synthetic data samples from a low-rank tensor. \class SyntheticDataGenerator
    class SyntheticDataGenerator final
    {
    public:

        SyntheticDataGenerator() = delete;
        ~SyntheticDataGenerator() = delete;

        /**
         * @brief Generates a low-rank tensor with specified size, rank, noise standard deviation, and random seed.
         * @param size The size of the tensor to generate.
         * @param rank The rank of the tensor to generate.
         * @param noise_std The standard deviation of the noise to add to the tensor.
         * @param seed The random seed for reproducibility.
         * @return A low-rank tensor of the specified size and rank noise and random seed.
         */
        static torch::Tensor GenerateLowRankTensor(int64_t size, int64_t rank, double noise_std, int64_t seed);

        /**
         * @brief Converts a tensor of synthetic data samples into a TensorSamples struct containing coordinates and targets.
         * @param tensor The input tensor containing synthetic data samples.
         * @return A TensorSamples struct containing the coordinates and targets extracted from the input tensor.
         */
        static TensorSamples TensorToSamples(const torch::Tensor& tensor);
    };
}