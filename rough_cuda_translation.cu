#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace std;

__global__ void ApplyInverseGainKernel(const float2* __restrict__ input, const float* __restrict__ gain, int numElements, float2* __restrict__ output, float scale)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numElements) return;

    float2 in = input[tid];
    float g = gain[tid];
    float inv = 1 - g * scale;
    output[tid] = make_float2(in.x * inv, in.y * inv);
}

// ---

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace std;

__global__ void GainMultiplyKernel(const float2* __restrict__ input, const float* __restrict__ gain, int numElements, float* __restrict__ output)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numElements) return;

    float2 in = input[tid];
    float g = gain[tid];
    output[tid] = (in.x * in.x + in.y * in.y) * g;
}