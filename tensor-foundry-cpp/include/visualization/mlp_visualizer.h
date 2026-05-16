#pragma once

#include <filesystem>
#include <string>
#include "config.h"

/// @brief A namespace for MLP visualization utilities. \namespace visualization
namespace visualization
{
    /// @brief A class for visualizing multi-layer perceptron (MLP) models. \class MlpVisualizer
    class MlpVisualizer final
    {
    public:
        MlpVisualizer() = delete;
        ~MlpVisualizer() = delete;

        /**
         * @brief Exports a DOT file representing the structure of an MLP model based on the provided configuration.
         * @param model_config The configuration object containing model parameters and settings.
         * @param output_path The file path where the DOT file will be saved.
         */
        static void ExportDot(const config::ModelConfig& model_config, const std::filesystem::path& output_path);

        /**
         * @brief Builds a DOT string representing the structure of an MLP model based on the provided configuration.
         * @param model_config The configuration object containing model parameters and settings.
         * @return A string in DOT format representing the MLP model's structure.
         */
        static std::string BuildDot(const config::ModelConfig& model_config);
    };
}
