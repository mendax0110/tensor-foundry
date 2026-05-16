#pragma once

#include <cstdint>
#include <torch/torch.h>

/// @brief A namespace for configuration utilities. \namespace config
namespace config
{
    /// @brief A struct representing the training configuration for tensor regression models. \struct TrainConfig
    enum class ModelType
    {
        Factorized,
        Mlp
    };

    /// @brief A struct representing the data configuration for tensor regression models. \struct DataConfig
    struct DataConfig
    {
        int64_t size{24};
        int64_t rank{4};
        double noise_std{0.02};
        double train_ratio{0.8};
    };

    /// @brief A struct for training configuration parameters. \struct TrainConfig
    struct TrainConfig
    {
        int64_t epochs{60};
        int64_t batch_size{256};
        double learning_rate{1e-3};
        int64_t seed{7};
    };

    /// @brief A struct for holding model configuration parameters. \struct ModelConfig
    struct ModelConfig
    {
        ModelType type {ModelType::Factorized};
        int64_t hidden_dim{64};
        int64_t rank{4};
    };

    /// @brief A struct for holding the overall project configuration, including data, training, and model parameters. \struct ProjectConfig
    struct ProjectConfig
    {
        DataConfig data{};
        TrainConfig train{};
        ModelConfig model{};
    };

    /// @brief A class for selecting the appropriate device for training. \class DeviceSelector
    class DeviceSelector final
    {
    public:

        DeviceSelector() = delete;
        ~DeviceSelector() = delete;

        /**
         * @brief Selects the appropriate device (CPU or CUDA) for training based on availability.
         * @return A torch::Device object representing the selected device for training.
         */
        static torch::Device SelectDevice();
    };
}