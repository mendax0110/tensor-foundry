#pragma once

#include <memory>
#include "config.h"
#include "models/tensor_model.h"

/// @brief A namespace for model factory utilities. \namespace models
namespace models
{
    /// @brief A factory class for creating tensor regression models based on configuration. \class ModelFactory
    class ModelFactory final
    {
    public:

        ModelFactory() = delete;
        ~ModelFactory() = delete;

        /**
         * @brief Builds a tensor regression model based on the provided configuration and tensor size.
         * @param config The configuration object containing model parameters and settings.
         * @param tensor_size The size of the tensor for which the model will be built.
         * @return A shared pointer to a TensorModelStrategy object representing the built model.
         */
        static std::shared_ptr<TensorModelStrategy> Build(const config::ModelConfig& config, int64_t tensor_size);
    };
}