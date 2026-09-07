// gather / scatter of the free dofs on the device, for Apply on device vectors
#include <cuda_runtime.h>

namespace {
  __global__ void gather_kernel (const double * x, const int * idx, double * out, int n)
  {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[idx[i]];
  }
  __global__ void scatter_kernel (const double * in, const int * idx, double * y, int n)
  {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[idx[i]] = in[i];
  }
}

extern "C" void amgx_device_gather (const double * x, const int * idx, double * out, int n)
{
  if (n > 0) gather_kernel<<<(n + 255) / 256, 256>>> (x, idx, out, n);
}

extern "C" void amgx_device_scatter (const double * in, const int * idx, double * y, int n)
{
  if (n > 0) scatter_kernel<<<(n + 255) / 256, 256>>> (in, idx, y, n);
}
