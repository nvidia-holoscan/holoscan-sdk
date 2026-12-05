/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "buffer_pool/ref_count/shared_memory.hpp"

#include "buffer_pool/ref_count/windows_mapping_layout.hpp"
#include "platform/host_utils.hpp"

#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <aclapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#endif

namespace holomq {

#if defined(_WIN32)
namespace {

class NativeHandle {
 public:
  NativeHandle() noexcept = default;
  explicit NativeHandle(HANDLE handle) noexcept : handle_(handle) {}
  ~NativeHandle() { reset(); }
  NativeHandle(const NativeHandle&) = delete;
  NativeHandle& operator=(const NativeHandle&) = delete;

  void reset(HANDLE handle = nullptr) noexcept {
    if (handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE) {
      static_cast<void>(::CloseHandle(handle_));
    }
    handle_ = handle;
  }
  [[nodiscard]] HANDLE get() const noexcept { return handle_; }
  [[nodiscard]] explicit operator bool() const noexcept {
    return handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE;
  }

 private:
  HANDLE handle_{nullptr};
};

class NativeView {
 public:
  NativeView() noexcept = default;
  explicit NativeView(void* address) noexcept : address_(address) {}
  ~NativeView() { reset(); }
  NativeView(const NativeView&) = delete;
  NativeView& operator=(const NativeView&) = delete;

  void reset(void* address = nullptr) noexcept {
    if (address_ != nullptr) {
      static_cast<void>(::UnmapViewOfFile(address_));
    }
    address_ = address;
  }
  [[nodiscard]] void* get() const noexcept { return address_; }

 private:
  void* address_{nullptr};
};

[[nodiscard]] std::error_code native_error() noexcept {
  return {static_cast<int>(::GetLastError()), std::system_category()};
}

// No inherited access entries: another user's ability to enumerate a name must not grant access.
constexpr DWORD kMappingAccess = FILE_MAP_READ | FILE_MAP_WRITE | READ_CONTROL;
// CreateFileMapping also requests owner management access when looking up an existing name.
// The owner can already change its DACL; this grants no access to another principal or execution.
constexpr DWORD kMappingOwnerAccess = FILE_MAP_ALL_ACCESS;

class MappingSecurity {
 public:
  [[nodiscard]] bool initialize(std::error_code* error) {
    HANDLE token = nullptr;
    if (!::OpenThreadToken(::GetCurrentThread(), TOKEN_QUERY, TRUE, &token)) {
      if (::GetLastError() != ERROR_NO_TOKEN ||
          !::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token)) {
        *error = native_error();
        return false;
      }
    }
    const NativeHandle token_owner(token);
    DWORD bytes = 0U;
    static_cast<void>(::GetTokenInformation(token, TokenUser, nullptr, 0U, &bytes));
    if (::GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
      *error = native_error();
      return false;
    }
    user_.resize(bytes);
    if (!::GetTokenInformation(token, TokenUser, user_.data(), bytes, &bytes)) {
      *error = native_error();
      return false;
    }
    const DWORD acl_bytes = static_cast<DWORD>(sizeof(ACL) + sizeof(ACCESS_ALLOWED_ACE) -
                                               sizeof(DWORD) + ::GetLengthSid(user_sid()));
    acl_.resize(acl_bytes);
    auto* const acl = reinterpret_cast<ACL*>(acl_.data());
    if (!::InitializeAcl(acl, acl_bytes, ACL_REVISION) ||
        !::AddAccessAllowedAce(acl, ACL_REVISION, kMappingOwnerAccess, user_sid()) ||
        !::InitializeSecurityDescriptor(&descriptor_, SECURITY_DESCRIPTOR_REVISION) ||
        !::SetSecurityDescriptorOwner(&descriptor_, user_sid(), FALSE) ||
        !::SetSecurityDescriptorDacl(&descriptor_, TRUE, acl, FALSE) ||
        !::SetSecurityDescriptorControl(&descriptor_, SE_DACL_PROTECTED, SE_DACL_PROTECTED)) {
      *error = native_error();
      return false;
    }
    return true;
  }

  [[nodiscard]] SECURITY_ATTRIBUTES attributes() noexcept {
    return {sizeof(SECURITY_ATTRIBUTES), &descriptor_, FALSE};
  }
  [[nodiscard]] PSID user_sid() const noexcept {
    return reinterpret_cast<const TOKEN_USER*>(user_.data())->User.Sid;
  }

  [[nodiscard]] bool matches(HANDLE mapping, std::error_code* error) const noexcept {
    PSID owner = nullptr;
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    const DWORD status = ::GetSecurityInfo(mapping,
                                           SE_KERNEL_OBJECT,
                                           OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                                           &owner,
                                           nullptr,
                                           &dacl,
                                           nullptr,
                                           &descriptor);
    if (status != ERROR_SUCCESS) {
      *error = {static_cast<int>(status), std::system_category()};
      return false;
    }
    void* entry = nullptr;
    SECURITY_DESCRIPTOR_CONTROL control{};
    DWORD revision = 0U;
    bool valid = owner != nullptr && ::EqualSid(owner, user_sid()) && dacl != nullptr &&
                 dacl->AceCount == 1U &&
                 ::GetSecurityDescriptorControl(descriptor, &control, &revision) &&
                 (control & SE_DACL_PROTECTED) != 0U && ::GetAce(dacl, 0U, &entry);
    if (valid) {
      const auto* const ace = static_cast<const ACCESS_ALLOWED_ACE*>(entry);
      valid = ace->Header.AceType == ACCESS_ALLOWED_ACE_TYPE && ace->Header.AceFlags == 0U &&
              ace->Mask == kMappingOwnerAccess &&
              ::EqualSid(const_cast<DWORD*>(&ace->SidStart), user_sid());
    }
    static_cast<void>(::LocalFree(descriptor));
    if (!valid) {
      *error = std::make_error_code(std::errc::permission_denied);
    }
    return valid;
  }

 private:
  std::vector<std::byte> user_;
  std::vector<std::byte> acl_;
  SECURITY_DESCRIPTOR descriptor_{};
};

[[nodiscard]] std::optional<std::wstring> native_mapping_name(const std::string& name) {
  if (name.size() < 2U || name.size() > 240U || name.front() != '/') {
    return std::nullopt;
  }
  std::wstring native = L"Local\\holomq.";
  for (std::size_t index = 1U; index < name.size(); ++index) {
    const char ch = name[index];
    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
          ch == '_' || ch == '-' || ch == '.')) {
      return std::nullopt;
    }
    native.push_back(static_cast<wchar_t>(ch));
  }
  return native;
}

}  // namespace

struct SharedMemory::NativeState {
  NativeHandle handle;
  NativeView payload;
  std::size_t prefix_bytes{0U};
  std::size_t mapped_size{0U};
};

SharedMemory SharedMemory::create(std::string name, const std::size_t size) noexcept {
  SharedMemory result;
  result.name_ = std::move(name);
  try {
    const auto native_name = native_mapping_name(result.name_);
    SYSTEM_INFO system{};
    ::GetSystemInfo(&system);
    const std::size_t prefix = system.dwAllocationGranularity;
    if (!native_name.has_value() || size == 0U || prefix < sizeof(detail::WindowsMappingHeader) ||
        size > (std::numeric_limits<std::size_t>::max)() - prefix) {
      result.error_ = std::make_error_code(std::errc::invalid_argument);
      return result;
    }
    MappingSecurity security;
    if (!security.initialize(&result.error_)) {
      return result;
    }
    auto state = std::make_unique<NativeState>();
    auto attributes = security.attributes();
    const std::uint64_t allocation = static_cast<std::uint64_t>(prefix) + size;
    ::SetLastError(ERROR_SUCCESS);
    state->handle.reset(::CreateFileMappingW(INVALID_HANDLE_VALUE,
                                             &attributes,
                                             PAGE_READWRITE,
                                             static_cast<DWORD>(allocation >> 32U),
                                             static_cast<DWORD>(allocation & 0xFFFFFFFFULL),
                                             native_name->c_str()));
    const DWORD status = ::GetLastError();
    if (!state->handle || status == ERROR_ALREADY_EXISTS) {
      result.error_ = status == ERROR_ALREADY_EXISTS
                          ? std::make_error_code(std::errc::file_exists)
                          : std::error_code{static_cast<int>(status), std::system_category()};
      return result;
    }
    NativeView prefix_view(::MapViewOfFile(state->handle.get(), FILE_MAP_WRITE, 0U, 0U, prefix));
    if (prefix_view.get() == nullptr) {
      result.error_ = native_error();
      return result;
    }
    const detail::WindowsMappingHeader header{
        detail::kWindowsMappingMagic, detail::kWindowsMappingVersion, 0U, prefix, size};
    std::memcpy(prefix_view.get(), &header, sizeof(header));
    state->prefix_bytes = prefix;
    result.logical_size_ = size;
    result.native_ = std::move(state);
  } catch (const std::bad_alloc&) {
    result.error_ = std::make_error_code(std::errc::not_enough_memory);
  }
  return result;
}

SharedMemory SharedMemory::open(std::string name) noexcept {
  SharedMemory result;
  result.name_ = std::move(name);
  try {
    const auto native_name = native_mapping_name(result.name_);
    if (!native_name.has_value()) {
      result.error_ = std::make_error_code(std::errc::invalid_argument);
      return result;
    }
    MappingSecurity security;
    if (!security.initialize(&result.error_)) {
      return result;
    }
    auto state = std::make_unique<NativeState>();
    state->handle.reset(::OpenFileMappingW(kMappingAccess, FALSE, native_name->c_str()));
    if (!state->handle) {
      result.error_ = native_error();
      return result;
    }
    if (!security.matches(state->handle.get(), &result.error_)) {
      return result;
    }
    NativeView whole_view(::MapViewOfFile(state->handle.get(), FILE_MAP_READ, 0U, 0U, 0U));
    if (whole_view.get() == nullptr) {
      result.error_ = native_error();
      return result;
    }
    MEMORY_BASIC_INFORMATION region{};
    if (::VirtualQuery(whole_view.get(), &region, sizeof(region)) != sizeof(region)) {
      result.error_ = native_error();
      return result;
    }
    if (region.AllocationBase != whole_view.get() || region.BaseAddress != whole_view.get() ||
        region.State != MEM_COMMIT || region.Type != MEM_MAPPED ||
        region.RegionSize < sizeof(detail::WindowsMappingHeader)) {
      result.error_ = std::make_error_code(std::errc::protocol_error);
      return result;
    }
    detail::WindowsMappingHeader header{};
    std::memcpy(&header, whole_view.get(), sizeof(header));
    SYSTEM_INFO system{};
    ::GetSystemInfo(&system);
    const auto logical_size = detail::windows_mapping_logical_size(
        header, region.RegionSize, system.dwAllocationGranularity);
    if (!logical_size.has_value()) {
      result.error_ = std::make_error_code(std::errc::protocol_error);
      return result;
    }
    state->prefix_bytes = static_cast<std::size_t>(header.prefix_bytes);
    result.logical_size_ = logical_size.value();
    result.native_ = std::move(state);
  } catch (const std::bad_alloc&) {
    result.error_ = std::make_error_code(std::errc::not_enough_memory);
  }
  return result;
}

bool SharedMemory::map_and_seal(const std::size_t size) noexcept {
  if (!native_ || native_->payload.get() != nullptr || size == 0U || size > logical_size_) {
    error_ = std::make_error_code(std::errc::invalid_argument);
    return false;
  }
  const auto offset = static_cast<std::uint64_t>(native_->prefix_bytes);
  native_->payload.reset(::MapViewOfFile(native_->handle.get(),
                                         FILE_MAP_READ | FILE_MAP_WRITE,
                                         static_cast<DWORD>(offset >> 32U),
                                         static_cast<DWORD>(offset & 0xFFFFFFFFULL),
                                         size));
  if (native_->payload.get() == nullptr) {
    error_ = native_error();
    return false;
  }
  native_->mapped_size = size;
  error_.clear();
  return true;
}

SharedMemory::operator bool() const noexcept {
  return native_ && native_->handle;
}
bool SharedMemory::is_mapped() const noexcept {
  return native_ && native_->payload.get() != nullptr;
}
void* SharedMemory::mapped_base() const noexcept {
  return native_ ? native_->payload.get() : nullptr;
}
std::size_t SharedMemory::mapped_size() const noexcept {
  return native_ ? native_->mapped_size : 0U;
}

#else

SharedMemory::Mapping::Mapping(void* base, std::size_t size) noexcept : base_(base), size_(size) {}

SharedMemory::Mapping::Mapping(Mapping&& other) noexcept : Mapping() {
  std::swap(base_, other.base_);
  std::swap(size_, other.size_);
}

SharedMemory::Mapping& SharedMemory::Mapping::operator=(Mapping&& other) noexcept {
  std::swap(base_, other.base_);
  std::swap(size_, other.size_);
  return *this;
}

SharedMemory::Mapping::~Mapping() {
  if (base_ != nullptr && base_ != MAP_FAILED) {
    (void)::munmap(base_, size_);
  }
}

SharedMemory::Unlinker::Unlinker(std::string shm_name) noexcept : shm_name_(std::move(shm_name)) {}

SharedMemory::Unlinker::Unlinker(Unlinker&& other) noexcept : Unlinker() {
  std::swap(shm_name_, other.shm_name_);
}

SharedMemory::Unlinker& SharedMemory::Unlinker::operator=(Unlinker&& other) noexcept {
  std::swap(shm_name_, other.shm_name_);
  return *this;
}

void SharedMemory::Unlinker::reset() noexcept {
  shm_name_.clear();
}

SharedMemory::Unlinker::~Unlinker() {
  if (!shm_name_.empty()) {
    (void)::shm_unlink(shm_name_.c_str());
  }
}

bool SharedMemory::map(std::size_t size) noexcept {
  if (mapping_.has_value() || !fd_ || size == 0U) {
    return false;
  }

  void* const base = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_.get(), 0);
  if (base == MAP_FAILED) {
    return false;
  }

  mapping_.emplace(base, size);
  return true;
}

SharedMemory::SharedMemory(std::string name, bool create) noexcept : name_(std::move(name)) {
  if (create) {
    fd_ = ScopedFileDescriptor(
        ::shm_open(name_.c_str(), O_CREAT | O_RDWR | O_EXCL, static_cast<mode_t>(0600)));
    if (fd_) {
      unlinker_.emplace(name_);
    }
  } else {
    fd_ = ScopedFileDescriptor(::shm_open(name_.c_str(), O_RDWR, 0));
  }
}

SharedMemory SharedMemory::create(std::string name, const std::size_t size) noexcept {
  if (size == 0U) {
    SharedMemory empty;
    empty.error_ = std::make_error_code(std::errc::invalid_argument);
    return empty;
  }
  SharedMemory result(std::move(name), true);
  if (!result || !platform::truncate_file(result.fd_get(), size)) {
    result.error_ = {errno, std::generic_category()};
    result.fd_.reset();
    result.unlinker_.reset();
    return result;
  }
  result.logical_size_ = size;
  return result;
}

SharedMemory SharedMemory::open(std::string name) noexcept {
  SharedMemory result(std::move(name), false);
  std::uint64_t bytes = 0U;
  if (!result) {
    result.error_ = {errno, std::generic_category()};
    return result;
  }
  errno = 0;
  if (!platform::file_size(result.fd_get(), &bytes) ||
      bytes > (std::numeric_limits<std::size_t>::max)()) {
    result.error_ = {errno == 0 ? EINVAL : errno, std::generic_category()};
    result.fd_.reset();
    return result;
  }
  result.logical_size_ = bytes;
  return result;
}

bool SharedMemory::map_and_seal(const std::size_t size) noexcept {
  if (!fd_ || mapping_.has_value() || size == 0U || size > logical_size_) {
    error_ = std::make_error_code(std::errc::invalid_argument);
    return false;
  }
  if (!map(size)) {
    error_ = {errno, std::generic_category()};
    return false;
  }
  close_fd();
  error_.clear();
  return true;
}

SharedMemory::operator bool() const noexcept {
  return static_cast<bool>(fd_);
}
bool SharedMemory::is_mapped() const noexcept {
  return mapping_.has_value();
}
void* SharedMemory::mapped_base() const noexcept {
  return mapping_.has_value() ? mapping_->base() : nullptr;
}
std::size_t SharedMemory::mapped_size() const noexcept {
  return mapping_.has_value() ? mapping_->size() : 0U;
}

#endif

SharedMemory::SharedMemory() noexcept = default;
SharedMemory::~SharedMemory() = default;

SharedMemory::SharedMemory(SharedMemory&& other) noexcept : SharedMemory() {
  swap(*this, other);
}

SharedMemory& SharedMemory::operator=(SharedMemory&& other) noexcept {
  swap(*this, other);
  return *this;
}

bool SharedMemory::size_bytes(std::uint64_t* out_size) noexcept {
  if (out_size == nullptr || logical_size_ == 0U) {
    error_ = std::make_error_code(std::errc::invalid_argument);
    return false;
  }
  *out_size = logical_size_;
  return true;
}

}  // namespace holomq
