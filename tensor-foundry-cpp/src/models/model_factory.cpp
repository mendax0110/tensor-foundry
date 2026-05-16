#include "models/model_factory.h"
#include <stdexcept>
#include "models/factorized_model.h"
#include "models/mlp_model.h"

using namespace models;

std::shared_ptr<TensorModelStrategy> ModelFactory::Build(const config::ModelConfig& config, int64_t tensor_size)
{
    switch (config.type)
    {
        case config::ModelType::Factorized:
            return std::make_shared<FactorizedTensorRegressor>(tensor_size, config.rank);
        case config::ModelType::Mlp:
            return std::make_shared<MlpTensorRegressor>(config.hidden_dim);
        default:
            throw std::invalid_argument("Unsupported model type");
    }
}
