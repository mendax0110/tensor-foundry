#include "training/trainer.h"
#include <algorithm>

using namespace training;

Trainer::Trainer(std::shared_ptr<models::TensorModelStrategy> model, const config::TrainConfig& train_config, const config::DataConfig& data_config, torch::Device device)
    : model_(std::move(model))
    , train_config_(train_config)
    , data_config_(data_config)
    , device_(std::move(device))
{
    model_->to(device_);
}

std::vector<EpocMetrics> Trainer::Fit(const torch::Tensor& coordinates, const torch::Tensor& targets)
{
    torch::manual_seed(train_config_.seed);

    const auto count = coordinates.size(0);
    const auto train_count = static_cast<int64_t>(static_cast<double>(count) * data_config_.train_ratio);

    const auto permutation = torch::randperm(count, torch::TensorOptions().dtype(torch::kInt64));

    const auto train_indices = permutation.narrow(0, 0, train_count);
    const auto val_indices = permutation.narrow(0, train_count, count - train_count);

    torch::optim::Adam optimizer(model_->parameters(), torch::optim::AdamOptions(train_config_.learning_rate));

    std::vector<EpocMetrics> history;
    history.reserve(static_cast<size_t>(train_config_.epochs));

    for (int64_t epochs = 0; epochs < train_config_.epochs; ++epochs)
    {
        const auto train_loss = TrainEpoch(optimizer, coordinates, targets, train_indices);
        const auto val_loss = ValidateEpoch(coordinates, targets, val_indices);
        history.push_back({train_loss, val_loss});
    }

    return history;
}

double Trainer::TrainEpoch(torch::optim::Optimizer& optimizer, const torch::Tensor& coordinates, const torch::Tensor& targets, const torch::Tensor& indices)
{
    model_->train();

    const auto shuffled = indices.index_select(0, torch::randperm(indices.size(0), torch::TensorOptions().dtype(torch::kInt64)));

    double total_loss = 0.0;
    int64_t batches = 0;

    for (int64_t start = 0; start < shuffled.size(0); start += train_config_.batch_size)
    {
        const auto length = std::min(train_config_.batch_size, shuffled.size(0) - start);
        auto batch_indices = shuffled.narrow(0, start, length);

        auto batch_coordinates = coordinates.index_select(0, batch_indices).to(device_);
        auto batch_targets = targets.index_select(0, batch_indices).to(device_);

        auto prediction = model_->forward(batch_coordinates);
        auto loss = torch::mse_loss(prediction, batch_targets);

        optimizer.zero_grad();
        loss.backward();
        optimizer.step();

        total_loss += loss.item<double>();
        ++batches;
    }

    return total_loss / static_cast<double>(std::max<int64_t>(1, batches));
}

double Trainer::ValidateEpoch(const torch::Tensor& coordinates, const torch::Tensor& targets, const torch::Tensor& indices) const
{
    model_->eval();
    torch::NoGradGuard no_grad;

    double total_loss = 0.0;
    int64_t batches = 0;

    for (int64_t start = 0; start < indices.size(0); start += train_config_.batch_size)
    {
        const auto length = std::min(train_config_.batch_size, indices.size(0) - start);
        auto batch_indices = indices.narrow(0, start, length);

        auto batch_coordinates = coordinates.index_select(0, batch_indices).to(device_);
        auto batch_targets = targets.index_select(0, batch_indices).to(device_);

        auto prediction = model_->forward(batch_coordinates);
        auto loss = torch::mse_loss(prediction, batch_targets);

        total_loss += loss.item<double>();
        ++batches;
    }

    return total_loss / static_cast<double>(std::max<int64_t>(1, batches));
}
