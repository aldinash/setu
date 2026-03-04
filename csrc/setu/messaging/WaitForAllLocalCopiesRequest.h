//==============================================================================
// Copyright (c) 2025 Vajra Team; Georgia Institute of Technology; Microsoft
// Corporation.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//==============================================================================
#pragma once
//==============================================================================
#include "commons/StdCommon.h"
//==============================================================================
#include "commons/Types.h"
#include "commons/utils/Serialization.h"
#include "messaging/BaseRequest.h"
//==============================================================================
namespace setu::commons::messages {
//==============================================================================
using setu::commons::CopyOperationId;
using setu::commons::RequestId;
using setu::commons::utils::BinaryBuffer;
using setu::commons::utils::BinaryRange;
//==============================================================================

struct WaitForAllLocalCopiesRequest : public BaseRequest {
  /// @brief Constructs a request with auto-generated request ID.
  explicit WaitForAllLocalCopiesRequest(
      std::vector<CopyOperationId> copy_operation_ids_param)
      : BaseRequest(),
        copy_operation_ids(std::move(copy_operation_ids_param)) {
    ASSERT_VALID_ARGUMENTS(!copy_operation_ids.empty(),
                           "copy_operation_ids cannot be empty");
  }

  /// @brief Constructs a request with explicit request ID (for
  /// deserialization).
  WaitForAllLocalCopiesRequest(
      RequestId request_id_param,
      std::vector<CopyOperationId> copy_operation_ids_param)
      : BaseRequest(request_id_param),
        copy_operation_ids(std::move(copy_operation_ids_param)) {
    ASSERT_VALID_ARGUMENTS(!copy_operation_ids.empty(),
                           "copy_operation_ids cannot be empty");
  }

  [[nodiscard]] std::string ToString() const {
    return std::format(
        "WaitForAllLocalCopiesRequest(request_id={}, n_ops={})", request_id,
        copy_operation_ids.size());
  }

  void Serialize(BinaryBuffer& buffer) const;

  static WaitForAllLocalCopiesRequest Deserialize(const BinaryRange& range);

  const std::vector<CopyOperationId> copy_operation_ids;
};
using WaitForAllLocalCopiesRequestPtr =
    std::shared_ptr<WaitForAllLocalCopiesRequest>;

//==============================================================================
}  // namespace setu::commons::messages
//==============================================================================
