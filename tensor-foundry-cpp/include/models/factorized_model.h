#pragma once

#include <cstdint>
#include <torch/torch.h>
#include "models/tensor_model.h"

/// @brief A namespace for factorized model utilities. \namespace models
namespace models
{
    /// @brief A class representing a factorized tensor regression model. \class FactorizedTensorRegressor
    class FactorizedTensorRegressor final : public TensorModelStrategy
    {
    public:

        FactorizedTensorRegressor(int64_t size, int64_t rank);
        ~FactorizedTensorRegressor() override = default;

        FactorizedTensorRegressor(const FactorizedTensorRegressor&) = delete;
        FactorizedTensorRegressor& operator=(const FactorizedTensorRegressor&) = delete;
        FactorizedTensorRegressor(FactorizedTensorRegressor&&) = delete;
        FactorizedTensorRegressor& operator=(FactorizedTensorRegressor&&) = delete;

        /**
         * @brief Performs a forward pass through the factorized tensor regression model. Overrides the pure virtual function from the base class.
         * @param coords The input coordinates for the forward pass.
         * @return A tensor containing the model's output for the given input coordinates.
         */
        torch::Tensor forward(const torch::Tensor& coords) override;

    private:
        int64_t size_;
        int64_t rank_;
        torch::nn::Embedding a_{nullptr};
        torch::nn::Embedding b_{nullptr};
        torch::nn::Embedding c_{nullptr};
    };
}