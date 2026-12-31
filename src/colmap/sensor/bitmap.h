// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace colmap {

// Templated bitmap color class.
template <typename T>
struct BitmapColor {
  BitmapColor();
  explicit BitmapColor(T gray);
  BitmapColor(T r, T g, T b);

  template <typename D>
  BitmapColor<D> Cast() const;

  bool operator==(const BitmapColor<T>& rhs) const;
  bool operator!=(const BitmapColor<T>& rhs) const;

  template <typename D>
  friend std::ostream& operator<<(std::ostream& output,
                                  const BitmapColor<D>& color);

  T r;
  T g;
  T b;
};

// Wrapper class around bitmaps.
class Bitmap {
 public:
  Bitmap();

  // Construct bitmap with given dimensions.
  Bitmap(int width, int height, bool as_rgb, bool linear_colorspace = false);

  Bitmap(const Bitmap& other);
  Bitmap(Bitmap&& other) noexcept;

  Bitmap& operator=(const Bitmap& other);
  Bitmap& operator=(Bitmap&& other) noexcept;

  // Dimensions of bitmap.
  inline int Width() const;
  inline int Height() const;
  inline int Channels() const;

  // Number of bits per pixel. This is 8 for grey and 24 for RGB images.
  inline int BitsPerPixel() const;

  // Number of bytes required to store image.
  inline size_t NumBytes() const;

  // Scan line size in bytes, also known as stride.
  inline int Pitch() const;

  // Check whether the image has no pixel data (i.e., NumBytes() == 0).
  inline bool IsEmpty() const;

  // Check whether image is grey- or colorscale.
  inline bool IsRGB() const;
  inline bool IsGrey() const;

  // Access raw image data array.
  inline std::vector<uint8_t>& RowMajorData();
  inline const std::vector<uint8_t>& RowMajorData() const;

  // Manipulate individual pixels. For grayscale images, only the red element
  // of the RGB color is used.
  inline std::optional<BitmapColor<uint8_t>> GetPixel(int x, int y) const;
  inline bool SetPixel(int x, int y, const BitmapColor<uint8_t>& color);

  // Fill entire bitmap with uniform color. For grayscale images, the first
  // element of the vector is used.
  void Fill(const BitmapColor<uint8_t>& color);

  // Interpolate color at given floating point position.
  inline std::optional<BitmapColor<uint8_t>> InterpolateNearestNeighbor(
      double x, double y) const;
  inline std::optional<BitmapColor<float>> InterpolateBilinear(double x,
                                                               double y) const;
  // Interpolate grayscale intensity and optional spatial derivatives
  // (dI/dx, dI/dy) in double precision for a single-channel bitmap.
  // Throws if the bitmap is not grayscale; returns std::nullopt if (x, y) lies
  // outside [0, width - 1] x [0, height - 1]. On the right/bottom boundary,
  // uses the inward cell derivative (or zero along a singleton axis).
  inline std::optional<double> InterpolateBilinearGrey(
      double x, double y, double* dx = nullptr, double* dy = nullptr) const;

  // Structured EXIF camera identity tags, each independently optional.
  // Focal lengths are only populated when finite and strictly positive.
  struct ExifCameraInfo {
    std::optional<std::string> make;
    std::optional<std::string> model;
    std::optional<float> focal_length_in_35mm;
    std::optional<float> focal_length;

    bool operator==(const ExifCameraInfo& other) const;
    bool operator!=(const ExifCameraInfo& other) const;
  };

  // Extract EXIF information from bitmap. Returns std::nullopt if no EXIF
  // information is embedded in the bitmap.
  std::optional<int> ExifOrientation() const;
  ExifCameraInfo GetExifCameraInfo() const;
  std::optional<std::string> ExifCameraModel() const;
  std::optional<double> ExifFocalLength() const;
  std::optional<double> ExifLatitude() const;
  std::optional<double> ExifLongitude() const;
  std::optional<double> ExifAltitude() const;

  // Read bitmap at given path and convert to grey- or colorscale. Defaults to
  // keeping the original colorspace (potentially non-linear) for image
  // processing. Failures return false and leave the bitmap unchanged.
  // Linearization assumes sRGB when the source colorspace is unspecified.
  // An unsupported conversion throws.
  bool Read(const std::filesystem::path& path,
            bool as_rgb = true,
            bool linearize_colorspace = false);

  // Read bitmap at given path, decoding at a reduced resolution when the file
  // format supports native exact-ratio scaled decoding (e.g., power-of-two JPEG
  // DCT scaling when both dimensions are divisible by the scale denominator)
  // and the decoded longer side remains >= max_image_size. Falls back to full-
  // resolution Read() when max_image_size <= 0, the image already fits within
  // max_image_size, or native scaled decoding is unavailable. When native
  // scaled decoding is used and `original_metadata` is non-null, it is
  // populated with the source image's full-resolution dimensions and metadata
  // (otherwise `original_metadata` is reset to empty). Follows the same
  // colorspace conversion, error-return, and exception semantics as Read().
  bool ReadScaled(const std::filesystem::path& path,
                  int max_image_size,
                  bool as_rgb = true,
                  bool linearize_colorspace = false,
                  Bitmap* original_metadata = nullptr);

  // Read only image dimensions and metadata (e.g., EXIF) from the file header
  // without decoding pixel data. On success, the pixel buffer is cleared
  // (IsEmpty() is true) while Width(), Height(), and metadata accessors remain
  // populated. Failures return false and leave the bitmap unchanged.
  bool ReadMetaData(const std::filesystem::path& path);

  // Write bitmap to file at given path. By default, linearized pixels are
  // converted back to the source colorspace. Disabling it writes linearized
  // pixels with linear colorspace metadata.
  bool Write(const std::filesystem::path& path,
             bool delinearize_colorspace = true) const;

  // Rescale image to the new dimensions.
  enum class RescaleFilter {
    kBilinear,
    kBox,
  };
  void Rescale(int new_width,
               int new_height,
               RescaleFilter filter = RescaleFilter::kBilinear);

  // Downscale the image in place so that neither dimension exceeds
  // `max_image_size`, preserving the aspect ratio. Images that already fit
  // within the bound are left unchanged. Returns the scale factor that was
  // applied (1 if no rescaling was necessary).
  double Thumbnail(int max_image_size,
                   RescaleFilter filter = RescaleFilter::kBilinear);

  // Rotate image by k * 90 degrees counter-clockwise.
  void Rot90(int k);

  // Crop image in place to the given rectangle, which must lie within the
  // image bounds. Cropping to the full image is a no-op.
  void Crop(int left, int top, int width, int height);

  // Clone the image to a new bitmap object.
  Bitmap Clone() const;
  Bitmap CloneAsGrey() const;
  Bitmap CloneAsRGB() const;

  // Set compression quality when writing to JPEG in the range [1, 100].
  // Lower values reduce quality and file size. By default, bitmaps are
  // written in superb (100) quality, if not otherwise specified.
  void SetJpegQuality(int quality);

  // Access metadata information (e.g., EXIF).
  void SetMetaData(const std::string_view& name,
                   const std::string_view& type,
                   const void* value);
  void SetMetaData(const std::string_view& name, const std::string_view& value);
  bool GetMetaData(const std::string_view& name,
                   const std::string_view& type,
                   void* value) const;
  std::optional<std::string> GetMetaData(const std::string_view& name) const;

  // Clone metadata from this bitmap object to another target bitmap object.
  void CloneMetadata(Bitmap* target) const;

  struct MetaData {
    virtual ~MetaData() = default;
  };

 private:
  // Replace the image dimensions and pixel data, updating the metadata
  // accordingly. The channel count is preserved.
  void SetImageData(int width, int height, std::vector<uint8_t>&& data);

  // Returns true if (x, y) is finite and inside [0, width_ - 1] x
  // [0, height_ - 1] (inclusive of the last pixel centers).
  inline bool IsValidBilinearCoord(double x, double y) const;

  int width_;
  int height_;
  int channels_;
  bool linear_colorspace_;
  std::vector<uint8_t> data_;
  std::unique_ptr<MetaData> meta_data_;
};

std::ostream& operator<<(std::ostream& stream, const Bitmap& bitmap);

// Jet colormap inspired by Matlab. Grayvalues are expected in the range [0, 1]
// and are converted to RGB values in the same range.
class JetColormap {
 public:
  static float Red(float gray);
  static float Green(float gray);
  static float Blue(float gray);
  static BitmapColor<uint8_t> ToBitmapColor(float gray);

 private:
  static float Interpolate(float val, float y0, float x0, float y1, float x1);
  static float Base(float val);
};

////////////////////////////////////////////////////////////////////////////////
// Implementation
////////////////////////////////////////////////////////////////////////////////

namespace internal {

template <typename T1, typename T2>
T2 BitmapColorCast(const T1 value) {
  return std::min(static_cast<T1>(std::numeric_limits<T2>::max()),
                  std::max(static_cast<T1>(std::numeric_limits<T2>::min()),
                           std::round(value)));
}

}  // namespace internal

template <typename T>
BitmapColor<T>::BitmapColor() : r(0), g(0), b(0) {}

template <typename T>
BitmapColor<T>::BitmapColor(const T gray) : r(gray), g(gray), b(gray) {}

template <typename T>
BitmapColor<T>::BitmapColor(const T r, const T g, const T b)
    : r(r), g(g), b(b) {}

template <typename T>
template <typename D>
BitmapColor<D> BitmapColor<T>::Cast() const {
  BitmapColor<D> color;
  color.r = internal::BitmapColorCast<T, D>(r);
  color.g = internal::BitmapColorCast<T, D>(g);
  color.b = internal::BitmapColorCast<T, D>(b);
  return color;
}

template <typename T>
bool BitmapColor<T>::operator==(const BitmapColor<T>& rhs) const {
  return r == rhs.r && g == rhs.g && b == rhs.b;
}

template <typename T>
bool BitmapColor<T>::operator!=(const BitmapColor<T>& rhs) const {
  return r != rhs.r || g != rhs.g || b != rhs.b;
}

template <typename T>
std::ostream& operator<<(std::ostream& stream, const BitmapColor<T>& color) {
  if (std::is_same<T, char>::value || std::is_same<T, unsigned char>::value) {
    stream << "RGB(" << static_cast<int>(color.r) << ", "
           << static_cast<int>(color.g) << ", " << static_cast<int>(color.b)
           << ")";
  } else {
    stream << "RGB(" << color.r << ", " << color.g << ", " << color.b << ")";
  }
  return stream;
}

int Bitmap::Width() const { return width_; }

int Bitmap::Height() const { return height_; }

int Bitmap::Channels() const { return channels_; }

size_t Bitmap::NumBytes() const { return data_.size(); }

int Bitmap::BitsPerPixel() const { return channels_ * 8; }

int Bitmap::Pitch() const { return width_ * channels_; }

bool Bitmap::IsEmpty() const { return NumBytes() == 0; }

bool Bitmap::IsRGB() const { return channels_ == 3; }

bool Bitmap::IsGrey() const { return channels_ == 1; }

std::vector<uint8_t>& Bitmap::RowMajorData() { return data_; }

const std::vector<uint8_t>& Bitmap::RowMajorData() const { return data_; }

std::optional<BitmapColor<uint8_t>> Bitmap::GetPixel(const int x,
                                                     const int y) const {
  if (x < 0 || x >= width_ || y < 0 || y >= height_) {
    return std::nullopt;
  }

  if (IsGrey()) {
    const uint8_t v = data_[y * width_ + x];
    return BitmapColor<uint8_t>(v, v, v);
  } else if (IsRGB()) {
    const uint8_t* pixel = &data_[(y * width_ + x) * channels_];
    return BitmapColor<uint8_t>(pixel[0], pixel[1], pixel[2]);
  }

  return std::nullopt;
}

bool Bitmap::SetPixel(const int x,
                      const int y,
                      const BitmapColor<uint8_t>& color) {
  if (x < 0 || x >= width_ || y < 0 || y >= height_) {
    return false;
  }

  if (IsGrey()) {
    data_[y * width_ + x] = color.r;
    return true;
  } else if (IsRGB()) {
    uint8_t* pixel = &data_[(y * width_ + x) * channels_];
    pixel[0] = color.r;
    pixel[1] = color.g;
    pixel[2] = color.b;
    return true;
  }

  return false;
}

std::optional<BitmapColor<uint8_t>> Bitmap::InterpolateNearestNeighbor(
    const double x, const double y) const {
  if (!(x > -0.5 && x < width_ - 0.5 && y > -0.5 && y < height_ - 0.5)) {
    return std::nullopt;
  }
  const int xx = static_cast<int>(std::round(x));
  const int yy = static_cast<int>(std::round(y));
  return GetPixel(xx, yy);
}

bool Bitmap::IsValidBilinearCoord(const double x, const double y) const {
  return width_ > 0 && height_ > 0 && x >= 0.0 &&
         x <= static_cast<double>(width_ - 1) && y >= 0.0 &&
         y <= static_cast<double>(height_ - 1);
}

std::optional<double> Bitmap::InterpolateBilinearGrey(const double x,
                                                      const double y,
                                                      double* dx,
                                                      double* dy) const {
  THROW_CHECK(IsGrey());
  const auto eval_cell = [&](const int x0,
                             const int y0,
                             const size_t x_step,
                             const size_t y_step) {
    const double fx = x - static_cast<double>(x0);
    const double fy = y - static_cast<double>(y0);
    const uint8_t* line0 = &data_[static_cast<size_t>(y0) * width_ + x0];
    const uint8_t* line1 = line0 + y_step;
    const double i00 = static_cast<double>(line0[0]);
    const double i01 = static_cast<double>(line0[x_step]);
    const double i10 = static_cast<double>(line1[0]);
    const double i11 = static_cast<double>(line1[x_step]);
    const double v0 = i00 + fx * (i01 - i00);
    const double v1 = i10 + fx * (i11 - i10);
    if (dx != nullptr) {
      *dx = (1.0 - fy) * (i01 - i00) + fy * (i11 - i10);
    }
    if (dy != nullptr) {
      *dy = v1 - v0;
    }
    return v0 + fy * (v1 - v0);
  };

  if (x >= 0.0 && x < static_cast<double>(width_ - 1) && y >= 0.0 &&
      y < static_cast<double>(height_ - 1)) {
    return eval_cell(static_cast<int>(x),
                     static_cast<int>(y),
                     1,
                     static_cast<size_t>(width_));
  }
  if (!IsValidBilinearCoord(x, y)) {
    return std::nullopt;
  }
  const int x0 = std::max(0, std::min(static_cast<int>(x), width_ - 2));
  const int y0 = std::max(0, std::min(static_cast<int>(y), height_ - 2));
  return eval_cell(x0,
                   y0,
                   width_ > 1 ? 1 : 0,
                   height_ > 1 ? static_cast<size_t>(width_) : 0);
}

std::optional<BitmapColor<float>> Bitmap::InterpolateBilinear(
    const double x, const double y) const {
  if (IsGrey()) {
    if (const std::optional<double> val = InterpolateBilinearGrey(x, y)) {
      return BitmapColor<float>(static_cast<float>(*val));
    }
    return std::nullopt;
  }

  const auto eval_cell = [&](const int x0,
                             const int y0,
                             const size_t x_step,
                             const size_t y_step) {
    const double dx = x - x0;
    const double dy = y - y0;
    const double dx_1 = 1 - dx;
    const double dy_1 = 1 - dy;
    const size_t pitch = static_cast<size_t>(width_) * channels_;
    const uint8_t* line0 = &data_[static_cast<size_t>(y0) * pitch];
    const uint8_t* line1 = line0 + y_step;
    const uint8_t* p00 = &line0[3 * static_cast<size_t>(x0)];
    const uint8_t* p01 = p00 + x_step;
    const uint8_t* p10 = &line1[3 * static_cast<size_t>(x0)];
    const uint8_t* p11 = p10 + x_step;
    const double v0_r = dx_1 * p00[0] + dx * p01[0];
    const double v0_g = dx_1 * p00[1] + dx * p01[1];
    const double v0_b = dx_1 * p00[2] + dx * p01[2];
    const double v1_r = dx_1 * p10[0] + dx * p11[0];
    const double v1_g = dx_1 * p10[1] + dx * p11[1];
    const double v1_b = dx_1 * p10[2] + dx * p11[2];
    return BitmapColor<float>(dy_1 * v0_r + dy * v1_r,
                              dy_1 * v0_g + dy * v1_g,
                              dy_1 * v0_b + dy * v1_b);
  };

  if (x >= 0.0 && x < static_cast<double>(width_ - 1) && y >= 0.0 &&
      y < static_cast<double>(height_ - 1)) {
    THROW_CHECK(IsRGB());
    return eval_cell(static_cast<int>(x),
                     static_cast<int>(y),
                     3,
                     static_cast<size_t>(width_) * channels_);
  }
  if (!IsValidBilinearCoord(x, y)) {
    return std::nullopt;
  }
  THROW_CHECK(IsRGB());
  const int x0 = std::max(0, std::min(static_cast<int>(x), width_ - 2));
  const int y0 = std::max(0, std::min(static_cast<int>(y), height_ - 2));
  return eval_cell(x0,
                   y0,
                   width_ > 1 ? 3 : 0,
                   height_ > 1 ? static_cast<size_t>(width_) * channels_ : 0);
}

}  // namespace colmap
