#include <exception>
#include <iostream>

#include "config.h"
#include "visualization/mlp_visualizer.h"

using namespace config;
using namespace visualization;

int main()
{
    try
    {
        ProjectConfig cfg {};
        cfg.model.type = ModelType::Mlp;

        const std::filesystem::path output = "artifacts/mlp.dot";
        MlpVisualizer::ExportDot(cfg.model, output);

        std::cout << "Wrote MLP visualization to: " << output << std::endl;
        std::cout << "Render with: dot -Tpng artifacts/mlp.dot -o artifacts/mlp.png" << std::endl;
        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "Visualization failed: " << ex.what() << std::endl;
        return 1;
    }
}
