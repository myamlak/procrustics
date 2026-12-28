#pragma once

#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "procrustics/status.hpp"

namespace procrustics::detail {

inline void SetAllocationMessage(std::string& message) noexcept {
  try {
    message = "out of memory";
  } catch (...) {
    try {
      message.clear();
    } catch (...) {
    }
  }
}

template <typename Result>
Result AllocationFailure(std::string* message) noexcept {
  if constexpr (std::is_same_v<Result, Status>) {
    if (message != nullptr) {
      SetAllocationMessage(*message);
    }
    return Status::kAllocationFailure;
  } else {
    Result result;
    result.status = Status::kAllocationFailure;
    result.reason = Reason::kAllocationFailure;
    SetAllocationMessage(result.message);
    return result;
  }
}

template <typename Function>
auto GuardAllocation(std::string* message, Function&& function) -> decltype(function()) {
  using Result = std::remove_cvref_t<decltype(function())>;
  try {
    return function();
  } catch (const std::bad_alloc&) {
    return AllocationFailure<Result>(message);
  } catch (const std::length_error&) {
    return AllocationFailure<Result>(message);
  }
}

}  // namespace procrustics::detail
