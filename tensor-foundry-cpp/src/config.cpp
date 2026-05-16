#include "../include/config.h"

using namespace config;

torch::Device DeviceSelector::SelectDevice()
{
    if (torch::cuda::is_available() && torch::cuda::device_count() > 0)
    {
        return {torch::kCUDA};
    }
    return {torch::kCPU};
}
