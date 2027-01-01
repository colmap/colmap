// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/file.h"
#include "colmap/util/logging.h"

#include <filesystem>
#include <string_view>

namespace colmap {

inline bool CheckDirExists(const std::filesystem::path& path,
                           std::string_view name) {
  if (!ExistsDir(path)) {
    LOG(ERROR) << "`" << name << "` is not a directory";
    return false;
  }
  return true;
}

inline bool CheckFileExists(const std::filesystem::path& path,
                            std::string_view name) {
  if (!ExistsFile(path)) {
    LOG(ERROR) << "`" << name << "` is not a file";
    return false;
  }
  return true;
}

}  // namespace colmap
