/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <holoinfer/holoinfer_buffer.hpp>

namespace holoscan {
namespace inference {

bool checked_element_count(std::span<const int64_t> dims, uint32_t element_bytes,
                           std::size_t& count) noexcept {
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  // Validate every extent first, so a zero extent cannot hide a later invalid one.
  bool has_zero_extent = false;
  for (const int64_t dim : dims) {
    if (dim < 0 || static_cast<std::uint64_t>(dim) > kMax) {
      return false;
    }
    has_zero_extent = has_zero_extent || dim == 0;
  }
  // A zero extent means the tensor needs no storage.
  if (has_zero_extent) {
    count = 0U;
    return true;
  }
  std::size_t elements = 1U;
  for (const int64_t dim : dims) {
    const auto extent = static_cast<std::size_t>(dim);
    if (elements > kMax / extent) {
      return false;
    }
    elements *= extent;
  }
  if (element_bytes != 0U && elements > kMax / element_bytes) {
    return false;
  }
  count = elements;
  return true;
}

uint32_t get_element_size(holoinfer_datatype element_type) noexcept {
  switch (element_type) {
    case holoinfer_datatype::h_Float32:
    case holoinfer_datatype::h_Int32:
      return 4;
    case holoinfer_datatype::h_Int64:
      return 8;
    case holoinfer_datatype::h_Int8:
    case holoinfer_datatype::h_UInt8:
    case holoinfer_datatype::h_Bool:
      return 1;
    case holoinfer_datatype::h_Float16:
      return 2;
    case holoinfer_datatype::h_Unsupported:
      HOLOSCAN_LOG_ERROR("Unsupported data type");
      return 0;
  }
  return 0;
}

InferStatus allocate_buffers(DataMap& buffers, std::vector<int64_t>& dims,
                             holoinfer_datatype datatype, const std::string& keyname,
                             bool allocate_cuda, int device_id) {
  size_t buffer_size = 0U;
  if (!checked_element_count(dims, get_element_size(datatype), buffer_size)) {
    InferStatus status = InferStatus(holoinfer_code::H_ERROR);
    status.set_message(fmt::format("Buffer size for {} is negative or overflows size_t", keyname));
    return status;
  }

  std::shared_ptr<DataBuffer> data_buffer;
  try {
    data_buffer = std::make_shared<DataBuffer>(datatype, device_id);
  } catch (std::exception& e) {
    InferStatus status = InferStatus(holoinfer_code::H_ERROR);
    status.set_message(
        fmt::format("Data buffer creation failed for {} with error {}", keyname, e.what()));
    return status;
  }
  data_buffer->host_buffer_->resize(buffer_size);
  if (allocate_cuda) {
    data_buffer->device_buffer_->resize(buffer_size);
  }
  buffers.insert({keyname, std::move(data_buffer)});
  return InferStatus();
}

bool DeviceAllocator::operator()(void** ptr, size_t size) const {
  return cudaMalloc(ptr, size) == cudaSuccess;
}

void DeviceFree::operator()(void* ptr) const {
  if (ptr != nullptr) {
    cudaFree(ptr);
  }
}

DataBuffer::DataBuffer(holoinfer_datatype data_type, int device_id) : data_type_(data_type) {
  try {
    device_buffer_ = std::make_shared<DeviceBuffer>(data_type_, device_id);
  } catch (std::exception& e) {
    throw std::runtime_error(
        fmt::format("Device buffer creation failed in DataBuffer constructor with {}", e.what()));
  }
  try {
    host_buffer_ = std::make_shared<HostBuffer>(data_type_);
  } catch (std::exception& e) {
    throw std::runtime_error(
        fmt::format("Host buffer creation failed in DataBuffer constructor with {}", e.what()));
  }
}

DeviceBuffer::DeviceBuffer(holoinfer_datatype type, int device_id)
    : Buffer(type, device_id), size_(0), capacity_(0), buffer_(nullptr) {}

DeviceBuffer::DeviceBuffer(size_t size, holoinfer_datatype type)
    : Buffer(type), size_(size), capacity_(size) {
  const size_t bytes = size_ * get_element_size(type);
  if (!allocator_(&buffer_, bytes)) {
    throw std::bad_alloc();
  }
}

void* DeviceBuffer::data() {
  return buffer_;
}

size_t DeviceBuffer::size() const {
  return size_;
}

size_t DeviceBuffer::get_bytes() const {
  return this->size() * get_element_size(type_);
}

void DeviceBuffer::resize(size_t number_of_elements) {
  size_ = number_of_elements;
  if (capacity_ < number_of_elements) {
    free_(buffer_);
    if (!allocator_(&buffer_, this->get_bytes())) {
      throw std::bad_alloc{};
    }
    capacity_ = number_of_elements;
  }
}

DeviceBuffer::~DeviceBuffer() {
  free_(buffer_);
}

void* HostBuffer::data() {
  return static_cast<void*>(buffer_.data());
}

size_t HostBuffer::size() const {
  return number_of_elements_;
}

size_t HostBuffer::get_bytes() const {
  return buffer_.size();
}

void HostBuffer::set_type(holoinfer_datatype in_type) {
  type_ = in_type;
  resize(size());
}

void HostBuffer::resize(size_t number_of_elements) {
  if (number_of_elements != number_of_elements_) {
    buffer_.clear();
    number_of_elements_ = number_of_elements;
    buffer_.resize(number_of_elements * get_element_size(type_));
  }
}

}  // namespace inference
}  // namespace holoscan
