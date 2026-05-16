#pragma once

#include <cstdint>
#include <torch/torch.h>
#include "models/tensor_model.h"

/// @brief A namespace for mlp model utilities. \namespace models
namespace models
{
    /// @brief A class representing a multi-layer perceptron (MLP) tensor regression model. \class MlpTensorRegressor
    class MlpTensorRegressor final : public TensorModelStrategy
    {
    public:

        explicit MlpTensorRegressor(int64_t hidden_dim);
        ~MlpTensorRegressor() override = default;

        MlpTensorRegressor(const MlpTensorRegressor&) = delete;
        MlpTensorRegressor& operator=(const MlpTensorRegressor&) = delete;
        MlpTensorRegressor(MlpTensorRegressor&&) = delete;
        MlpTensorRegressor& operator=(MlpTensorRegressor&&) = delete;

        /**
         * @brief Performs a forward pass through the MLP tensor regression model. Overrides the pure virtual function from the base class.
         * @param coords The input coordinates for the forward pass.
         * @return A tensor containing the model's output for the given input coordinates.
         */
        torch::Tensor forward(const torch::Tensor& coords) override;

    private:
        torch::nn::Sequential net_{nullptr};
    };
}