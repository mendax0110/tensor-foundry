#include "models/factorized_model.h"

using namespace models;

auto BuildEmbedding(const int64_t size, const int64_t rank) -> torch::nn::Embedding
{
    auto embedding = torch::nn::Embedding(torch::nn::EmbeddingOptions(size, rank));
    torch::nn::init::normal_(embedding->weight, 0.0, 0.1);
    return embedding;
}

FactorizedTensorRegressor::FactorizedTensorRegressor(const int64_t size, const int64_t rank)
    : size_(size)
    , rank_(rank)
    , a_(BuildEmbedding(size, rank))
    , b_(BuildEmbedding(size, rank))
    , c_(BuildEmbedding(size, rank))
{
    register_module("a", a_);
    register_module("b", b_);
    register_module("c", c_);
}

torch::Tensor FactorizedTensorRegressor::forward(const torch::Tensor& coords)
{
    const auto idx = torch::clamp((coords * static_cast<double>(size_ - 1)).round().to(torch::kLong), 0, size_ - 1);
    const auto x = a_->forward(idx.select(1, 0)) * b_->forward(idx.select(1, 1)) * c_->forward(idx.select(1, 2));
    return x.sum(1, true);
}
