// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/scene/reconstruction.h"

#include <filesystem>
#include <iostream>

namespace colmap {

// Protobuf serialization for Reconstruction using three binary files:
//   - reconstruction.pb: monolithic message with format version, cameras,
//     rigs, and frames (including unposed frames).
//   - images.pb: length-delimited stream of Image messages (including
//     unregistered images).
//   - points3D.pb: length-delimited stream of Point3D messages.
//
// Read order: ReadReconstructionMetaProto -> ReadImagesProto ->
// ReadPoints3DProto.

void ReadReconstructionMetaProto(Reconstruction& reconstruction,
                                 std::istream& stream);
void ReadReconstructionMetaProto(Reconstruction& reconstruction,
                                 const std::filesystem::path& path);

void ReadImagesProto(Reconstruction& reconstruction,
                     std::istream& stream,
                     bool read_point3D_ids = true);
void ReadImagesProto(Reconstruction& reconstruction,
                     const std::filesystem::path& path,
                     bool read_point3D_ids = true);

void ReadPoints3DProto(Reconstruction& reconstruction, std::istream& stream);
void ReadPoints3DProto(Reconstruction& reconstruction,
                       const std::filesystem::path& path);

void WriteReconstructionMetaProto(const Reconstruction& reconstruction,
                                  std::ostream& stream);
void WriteReconstructionMetaProto(const Reconstruction& reconstruction,
                                  const std::filesystem::path& path);

void WriteImagesProto(const Reconstruction& reconstruction,
                      std::ostream& stream);
void WriteImagesProto(const Reconstruction& reconstruction,
                      const std::filesystem::path& path);

void WritePoints3DProto(const Reconstruction& reconstruction,
                        std::ostream& stream);
void WritePoints3DProto(const Reconstruction& reconstruction,
                        const std::filesystem::path& path);

}  // namespace colmap
