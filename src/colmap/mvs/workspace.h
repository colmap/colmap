// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/mvs/depth_map.h"
#include "colmap/mvs/model.h"
#include "colmap/mvs/normal_map.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/cache.h"
#include "colmap/util/types.h"

#include <filesystem>
#include <memory>
#include <mutex>

namespace colmap {
namespace mvs {

class Workspace {
 public:
  struct Options {
    // The maximum cache size in gigabytes.
    double cache_size = 32.0;

    // The number of threads to use when pre-loading workspace.
    int num_threads = -1;

    // Maximum image size in either dimension.
    int max_image_size = -1;

    // Whether to read image as RGB or gray scale.
    bool image_as_rgb = true;

    // Location and type of workspace.
    std::filesystem::path workspace_path;
    std::string workspace_format;
    std::string input_type;
    std::string stereo_folder = "stereo";
  };

  explicit Workspace(const Options& options);
  virtual ~Workspace() = default;

  // Do nothing when we use a cache. Data is loaded as needed.
  virtual void Load(const std::vector<std::string>& image_names);

  inline const Options& GetOptions() const { return options_; }

  inline const Model& GetModel() const { return model_; }

  // Release an eagerly loaded image after readers have joined and no later
  // traversal can reach it. Keep the model and paths available for Load.
  void ReleaseEagerImageInputs(int image_idx);

  // Borrowed references require the caller to prevent eviction, reload and
  // workspace destruction through the last access. Use leases for reads that
  // can overlap cache eviction.
  virtual const Bitmap& GetBitmap(int image_idx);
  virtual const DepthMap& GetDepthMap(int image_idx);
  virtual const NormalMap& GetNormalMap(int image_idx);

  virtual std::shared_ptr<const Bitmap> GetBitmapLease(int image_idx);
  virtual std::shared_ptr<const DepthMap> GetDepthMapLease(int image_idx);
  virtual std::shared_ptr<const NormalMap> GetNormalMapLease(int image_idx);

  // Get paths to bitmap, depth map, normal map and consistency graph.
  std::filesystem::path GetBitmapPath(int image_idx) const;
  std::filesystem::path GetDepthMapPath(int image_idx) const;
  std::filesystem::path GetNormalMapPath(int image_idx) const;

  // Return whether bitmap, depth map, normal map, and consistency graph exist.
  bool HasBitmap(int image_idx) const;
  bool HasDepthMap(int image_idx) const;
  bool HasNormalMap(int image_idx) const;

 protected:
  std::string GetFileName(int image_idx) const;

  Options options_;
  Model model_;

 private:
  std::filesystem::path depth_map_path_;
  std::filesystem::path normal_map_path_;
  std::vector<std::unique_ptr<Bitmap>> bitmaps_;
  std::vector<std::unique_ptr<DepthMap>> depth_maps_;
  std::vector<std::unique_ptr<NormalMap>> normal_maps_;
};

class CachedWorkspace : public Workspace {
 public:
  explicit CachedWorkspace(const Options& options);

  void Load(const std::vector<std::string>& image_names) override {}

  inline void ClearCache() {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    cache_.Clear();
  }

  const Bitmap& GetBitmap(int image_idx) override;
  const DepthMap& GetDepthMap(int image_idx) override;
  const NormalMap& GetNormalMap(int image_idx) override;

  // These handles retain their cached image even after eviction.
  std::shared_ptr<const Bitmap> GetBitmapLease(int image_idx) override;
  std::shared_ptr<const DepthMap> GetDepthMapLease(int image_idx) override;
  std::shared_ptr<const NormalMap> GetNormalMapLease(int image_idx) override;

 private:
  class CachedImage {
   public:
    CachedImage() = default;
    inline size_t NumBytes() const { return num_bytes; }
    size_t num_bytes = 0;
    std::mutex mutex;
    std::unique_ptr<Bitmap> bitmap;
    std::unique_ptr<DepthMap> depth_map;
    std::unique_ptr<NormalMap> normal_map;

   private:
    NON_COPYABLE(CachedImage)
  };

  std::shared_ptr<CachedImage> GetCachedImageWithBitmap(int image_idx);
  std::shared_ptr<CachedImage> GetCachedImageWithDepthMap(int image_idx);
  std::shared_ptr<CachedImage> GetCachedImageWithNormalMap(int image_idx);

  std::mutex cache_mutex_;
  MemoryConstrainedLRUCache<int, CachedImage> cache_;
};

// Import a PMVS workspace into the COLMAP workspace format. Only images in the
// provided option file name will be imported and used for reconstruction.
void ImportPMVSWorkspace(const Workspace& workspace,
                         const std::string& option_name);

}  // namespace mvs
}  // namespace colmap
