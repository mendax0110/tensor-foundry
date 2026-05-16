#include "visualization/mlp_visualizer.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

using namespace visualization;

void MlpVisualizer::ExportDot(const config::ModelConfig& model_config, const std::filesystem::path& output_path)
{
    std::filesystem::create_directories(output_path.parent_path());

    std::ofstream out(output_path);
    if (!out.is_open())
    {
        throw std::runtime_error("Failed to open output file for MLP DOT visualization.");
    }

    out << BuildDot(model_config);
}

std::string MlpVisualizer::BuildDot(const config::ModelConfig& model_config)
{
    if (model_config.type != config::ModelType::Mlp)
    {
        throw std::invalid_argument("MLP visualization requested for non-MLP model config.");
    }

    std::ostringstream dot;
    dot << "digraph MLP {\n";
    dot << "    rankdir=LR;\n";
    dot << "    graph [pad=0.2, nodesep=0.45, ranksep=0.55];\n";
    dot << "    node [shape=box, style=rounded, fontname=\"Helvetica\"];\n";

    dot << "    input [label=\"Input\\n(3)\"];\n";
    dot << "    fc1 [label=\"Linear\\n3 -> " << model_config.hidden_dim << "\"];\n";
    dot << "    gelu1 [label=\"GELU\"];\n";
    dot << "    fc2 [label=\"Linear\\n" << model_config.hidden_dim << " -> " << model_config.hidden_dim << "\"];\n";
    dot << "    gelu2 [label=\"GELU\"];\n";
    dot << "    output [label=\"Linear\\n" << model_config.hidden_dim << " -> 1\"];\n";

    dot << "    input -> fc1 -> gelu1 -> fc2 -> gelu2 -> output;\n";
    dot << "}\n";

    return dot.str();
}
