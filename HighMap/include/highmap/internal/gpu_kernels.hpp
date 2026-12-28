/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file gpu_kernels.hpp
 * @brief Runs many different kernels on the same device buffers.
 *
 * clwrapper::Run holds one kernel and the buffers created for it. The solvers
 * made of tens of kernels, run hundreds of times on data which never leaves the
 * device, use this class instead: the buffers are plain cl::Buffer and the
 * arguments are given at each call.
 */
#pragma once
#include <cstddef>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "cl_wrapper/device_manager.hpp"
#include "cl_wrapper/kernel_manager.hpp"

#include "cl_error_lookup.hpp"

#include <CL/opencl.hpp>

namespace hmap::gpu
{

class Kernels
{
public:
  Kernels()
      : context(clwrapper::KernelManager::context()),
        queue(this->context, clwrapper::DeviceManager::device())
  {
  }

  template <typename T> cl::Buffer buffer(size_t count) const
  {
    cl_int     err = CL_SUCCESS;
    cl::Buffer b(this->context,
                 CL_MEM_READ_WRITE,
                 sizeof(T) * (count > 0 ? count : 1),
                 nullptr,
                 &err);
    clerror::throw_opencl_error(err);
    return b;
  }

  template <typename T>
  void write(const cl::Buffer &b, const std::vector<T> &v) const
  {
    check(this->queue.enqueueWriteBuffer(b,
                                         CL_TRUE,
                                         0,
                                         sizeof(T) * v.size(),
                                         v.data()));
  }

  template <typename T> void read(const cl::Buffer &b, std::vector<T> &v) const
  {
    check(this->queue.enqueueReadBuffer(b,
                                        CL_TRUE,
                                        0,
                                        sizeof(T) * v.size(),
                                        v.data()));
  }

  int read_int(const cl::Buffer &b) const
  {
    cl_int v = 0;
    check(this->queue.enqueueReadBuffer(b, CL_TRUE, 0, sizeof(v), &v));
    return v;
  }

  void set_int(const cl::Buffer &b, int value) const
  {
    check(this->queue.enqueueFillBuffer(b, cl_int(value), 0, sizeof(cl_int)));
  }

  void copy(const cl::Buffer &src, const cl::Buffer &dst, size_t bytes) const
  {
    check(this->queue.enqueueCopyBuffer(src, dst, 0, 0, bytes));
  }

  void finish() const
  {
    check(this->queue.finish());
  }

  /// Enqueue a kernel over n items (the kernels ignore the items beyond n).
  template <typename... Args>
  void run(const std::string &name, int n, const Args &...args)
  {
    if (n <= 0) return;
    this->enqueue(name, cl::NDRange(round_up(n, 64)), args...);
  }

  /// Enqueue a kernel over nx x ny items.
  template <typename... Args>
  void run_2d(const std::string &name, int nx, int ny, const Args &...args)
  {
    if (nx <= 0 || ny <= 0) return;
    this->enqueue(name, cl::NDRange(round_up(nx, 8), round_up(ny, 8)), args...);
  }

private:
  static void check(cl_int err)
  {
    clerror::throw_opencl_error(err);
  }

  static size_t round_up(int n, int m)
  {
    return (static_cast<size_t>(n) + m - 1) / m * m;
  }

  template <typename... Args>
  void enqueue(const std::string &name,
               const cl::NDRange &range,
               const Args &...args)
  {
    auto it = this->kernels.find(name);
    if (it == this->kernels.end())
    {
      cl_int     err = CL_SUCCESS;
      cl::Kernel k(clwrapper::KernelManager::program(), name.c_str(), &err);
      check(err);
      it = this->kernels.emplace(name, k).first;
    }

    cl_uint pos = 0;
    (check(it->second.setArg(pos++, args)), ...);
    check(this->queue.enqueueNDRangeKernel(it->second,
                                           cl::NullRange,
                                           range,
                                           cl::NullRange));
  }

  cl::Context                       context;
  cl::CommandQueue                  queue;
  std::map<std::string, cl::Kernel> kernels;
};

} // namespace hmap::gpu
