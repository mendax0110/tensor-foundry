#include "models/mlp_model.h"

using namespace models;

MlpTensorRegressor::MlpTensorRegressor(int64_t hidden_dim)
    : net_(
        torch::nn::Linear(3, hidden_dim),
        torch::nn::GELU(),
        torch::nn::Linear(hidden_dim, hidden_dim),
        torch::nn::GELU(),
        torch::nn::Linear(hidden_dim, 1)
    )
{
    register_module("net", net_);
}

torch::Tensor MlpTensorRegressor::forward(const torch::Tensor& coords)
{
    return net_->forward(coords);
}
