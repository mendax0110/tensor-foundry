#pragma once

#include <torch/torch.h>

/// @brief A namespace for tensor model utilities. \namespace models
namespace models
{
    /// @brief An abstract base class for tensor regression models. \class TensorModelStrategy
    class TensorModelStrategy : public torch::nn::Module
    {
    public:

        TensorModelStrategy() = default;
        ~TensorModelStrategy() override = default;

        TensorModelStrategy(const TensorModelStrategy&) = delete;
        TensorModelStrategy& operator=(const TensorModelStrategy&) = delete;
        TensorModelStrategy(TensorModelStrategy&&) = delete;
        TensorModelStrategy& operator=(TensorModelStrategy&&) = delete;

        /**
         * @brief Pure virtual function to perform a forward pass through the model. Must be implemented by derived classes.
         * @param coords The input coordinates for the forward pass.
         * @return A tensor containing the model's output for the given input coordinates.
         */
        virtual torch::Tensor forward(const torch::Tensor& coords) = 0;
    };
}