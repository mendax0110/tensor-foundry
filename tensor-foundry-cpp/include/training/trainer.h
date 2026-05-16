#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include <torch/torch.h>
#include "config.h"
#include "models/tensor_model.h"

/// @brief A namespace for training utilities. \namespace training
namespace training
{
    /// @prief Struct representing the result of a training epoch. \struct EpocMetrics
    struct EpocMetrics
    {
        double train_loss{0.0};
        double val_loss{0.0};
    };

    /// @brief A class for training tensor regression models. \class Trainer
    class Trainer final
    {
    public:

        Trainer(std::shared_ptr<models::TensorModelStrategy> model,
                const config::TrainConfig &train_config, const config::DataConfig &data_config,
                torch::Device device);

        ~Trainer() = default;

        Trainer(const Trainer&) = delete;
        Trainer& operator=(const Trainer&) = delete;
        Trainer(Trainer&&) = delete;
        Trainer& operator=(Trainer&&) = delete;

        /**
         * @brief Fits the model to the provided training data and evaluates it on validation data. Returns a vector of epoch metrics containing training and validation losses for each epoch.
         * @param coordinates The input coordinates for training and validation.
         * @param targets The target values corresponding to the input coordinates for training and validation.
         * @return A vector of EpocMetrics objects containing training and validation losses for each epoch.
         */
        std::vector<EpocMetrics> Fit(const torch::Tensor& coordinates, const torch::Tensor& targets);

    private:
        /**
         * @brief Performs a single training epoch, updating the model's parameters based on the provided training data and optimizer.
         * @param optimizer The optimizer used to update the model's parameters during training.
         * @param coordinates The input coordinates for the training epoch.
         * @param targets The target values corresponding to the input coordinates for the training epoch.
         * @param indices The indices of the training samples to be used in the current epoch.
         * @return A double value representing the average training loss for the epoch.
         */
        double TrainEpoch(torch::optim::Optimizer& optimizer, const torch::Tensor& coordinates, const torch::Tensor& targets, const torch::Tensor& indices);

        /**
         * @brief Performs a single validation epoch, evaluating the model's performance on the provided validation data.
         * @param coordinates The input coordinates for the validation epoch.
         * @param targets The target values corresponding to the input coordinates for the validation epoch.
         * @param indices The indices of the validation samples to be used in the current epoch.
         * @return A double value representing the average validation loss for the epoch.
         */
        double ValidateEpoch(const torch::Tensor& coordinates, const torch::Tensor& targets, const torch::Tensor& indices) const;

        std::shared_ptr<models::TensorModelStrategy> model_;
        config::TrainConfig train_config_;
        config::DataConfig data_config_;
        torch::Device device_;
    };
}