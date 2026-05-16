#include <algorithm>
#include "config.h"
#include "data/synthetic_data.h"
#include "models/model_factory.h"
#include "training/trainer.h"

using namespace config;
using namespace data;
using namespace models;
using namespace training;

int main()
{
    constexpr ProjectConfig config{};

    const auto device = DeviceSelector::SelectDevice();
    std::cout << "Selected device: " << device.str() << std::endl;

    const auto tensor = SyntheticDataGenerator::GenerateLowRankTensor(
        config.data.size,
        config.data.rank,
        config.data.noise_std,
        config.train.seed
    );

    const auto samples = SyntheticDataGenerator::TensorToSamples(tensor);
    const auto model = ModelFactory::Build(config.model, config.data.size);

    Trainer trainer(model, config.train, config.data, device);
    auto history = trainer.Fit(samples.coordinates, samples.targets);

    if (history.empty())
    {
        std::cout << "No epochs executed" << std::endl;
        return 1;
    }

    const auto best = std::ranges::min_element(history, [](const EpocMetrics& a, const EpocMetrics& b)
    {
        return a.val_loss < b.val_loss;
    });

    std::cout << "Best epoch: " << std::distance(history.begin(), best) << ", Train Loss: " << best->train_loss << ", Val Loss: " << best->val_loss << std::endl;

    return 0;
}