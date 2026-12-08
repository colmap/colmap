// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// clang-format off
// Include Protobuf before glog (colmap/util/logging.h): Protobuf >= 36
// transitively includes absl/log/log.h, which redefines glog's LOG_IF.
#include <google/protobuf/descriptor.h>
#include <google/protobuf/generated_enum_reflection.h>
// clang-format on

#include "colmap/util/logging.h"

#include <string>
#include <string_view>

namespace colmap {

// Converts a COLMAP enum to a Protobuf enum by matching `proto_prefix + name`,
// where `to_name(value)` returns the COLMAP enum's unqualified name.
template <typename ProtoEnum, typename CppEnum, typename ToNameFn>
ProtoEnum EnumToProto(const CppEnum value,
                      const std::string_view proto_prefix,
                      ToNameFn&& to_name) {
  const auto& name_storage = to_name(value);
  const std::string_view name(name_storage);
  THROW_CHECK(!name.empty())
      << "Invalid enum value: " << static_cast<int>(value);
  const google::protobuf::EnumDescriptor* desc =
      google::protobuf::GetEnumDescriptor<ProtoEnum>();
  const std::string_view enum_name(desc->name().data(), desc->name().size());
  const google::protobuf::EnumValueDescriptor* ev =
      desc->FindValueByName(std::string(proto_prefix) + std::string(name));
  THROW_CHECK(ev != nullptr)
      << "No proto " << enum_name << " value for " << name;
  return static_cast<ProtoEnum>(ev->number());
}

// Converts a Protobuf enum to a COLMAP enum by stripping `proto_prefix` from
// its proto name and passing the suffix to `from_name`.
template <typename CppEnum, typename ProtoEnum, typename FromNameFn>
CppEnum EnumFromProto(const ProtoEnum value,
                      const std::string_view proto_prefix,
                      FromNameFn&& from_name) {
  const google::protobuf::EnumDescriptor* desc =
      google::protobuf::GetEnumDescriptor<ProtoEnum>();
  const std::string_view enum_name(desc->name().data(), desc->name().size());
  const google::protobuf::EnumValueDescriptor* ev =
      desc->FindValueByNumber(static_cast<int>(value));
  THROW_CHECK(ev != nullptr)
      << "Unknown proto " << enum_name << " value: " << static_cast<int>(value);
  const auto raw_name = ev->name();
  const std::string_view full_name(raw_name.data(), raw_name.size());
  THROW_CHECK(full_name.size() > proto_prefix.size() &&
              full_name.substr(0, proto_prefix.size()) == proto_prefix)
      << "Unexpected proto " << enum_name << " value name: " << full_name;
  return from_name(full_name.substr(proto_prefix.size()));
}

}  // namespace colmap
