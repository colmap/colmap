// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sensor/bitmap.h"

#include "colmap/sensor/database.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/oiio_utils.h"

#include <algorithm>
#include <cstring>

#include <OpenImageIO/color.h>
#include <OpenImageIO/imagebufalgo.h>
#include <OpenImageIO/imageio.h>

namespace colmap {
namespace {

struct OIIOMetaData : public Bitmap::MetaData {
  OIIOMetaData() = default;

  OIIO::ImageSpec image_spec;

  static OIIOMetaData* Upcast(Bitmap::MetaData* meta_data) {
    return THROW_CHECK_NOTNULL(dynamic_cast<OIIOMetaData*>(meta_data));
  }

  static std::unique_ptr<MetaData> Clone(
      const std::unique_ptr<Bitmap::MetaData>& meta_data) {
    auto cloned = std::make_unique<OIIOMetaData>();
    *cloned = *Upcast(meta_data.get());
    return cloned;
  }
};

// For backwards compatibility with older OIIO versions without implicit
// conversion from std::string_view.
OIIO::string_view OIIOFromStdStringView(std::string_view value) {
  return {value.data(), value.size()};
}

// OIIO's IPTC IIM encoder reads the "IPTC:*" attributes plus the TIFF/EXIF
// synonyms from its IIM tag table (Software, Artist, Copyright, and
// ImageDescription, see the `iimtag` table in OIIO's
// src/libOpenImageIO/iptc.cpp). OIIO 2.x aborts on empty string values in
// `encode_iptc_iim_one_tag` (see colmap/colmap#4599), so detect these
// attributes here in order to omit them from written files. "Keywords" is
// included as a defensive alias for the repeatable IPTC:Keywords field. Empty
// strings carry no information, so omitting them is lossless.
bool IsIptcMetadata(const OIIO::ParamValue& attribute) {
  if (attribute.type().basetype != OIIO::TypeDesc::STRING) {
    return false;
  }

  const std::string_view name(attribute.name().c_str());
  return name.substr(0, 5) == "IPTC:" || name == "Keywords" ||
         name == "Software" || name == "Artist" || name == "Copyright" ||
         name == "ImageDescription";
}

// Check all values, as repeatable IPTC fields (e.g. Keywords) may hold
// multiple strings and OIIO encodes each of them.
bool HasEmptyIptcString(const OIIO::ParamValue& attribute) {
  if (!IsIptcMetadata(attribute)) {
    return false;
  }
  for (int i = 0; i < attribute.nvalues(); ++i) {
    if (attribute.get_string_indexed(i).empty()) {
      return true;
    }
  }
  return false;
}

// Convert a filesystem path to a UTF-8 std::string. On Windows,
// path.string() returns a locale-dependent narrow string, which mangles
// non-ASCII characters before they reach OIIO. path.u8string() always yields
// UTF-8 bytes, but its return type changes from std::string in C++17 to
// std::u8string in C++20; the reinterpret_cast keeps this portable.
std::string PathToUtf8(const std::filesystem::path& path) {
  const auto u8 = path.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::vector<uint8_t> ConvertColorSpace(const uint8_t* src_data,
                                       int width,
                                       int height,
                                       int channels,
                                       const std::string_view& from,
                                       const std::string_view& to) {
  EnsureOpenImageIOInitialized();
  const OIIO::ImageSpec image_spec(
      width, height, channels, OIIO::TypeDesc::UINT8);
  const int pitch = width * channels;
  const OIIO::ImageBuf src(image_spec, const_cast<uint8_t*>(src_data));
  std::vector<uint8_t> tgt_data(height * pitch);
  OIIO::ImageBuf tgt(image_spec, tgt_data.data());
  THROW_CHECK(OIIO::ImageBufAlgo::colorconvert(
      tgt, src, OIIOFromStdStringView(from), OIIOFromStdStringView(to)))
      << tgt.geterror();
  return tgt_data;
}

void SetImageSpecColorSpace(OIIO::ImageSpec& image_spec,
                            const OIIO::string_view& colorspace) {
  EnsureOpenImageIOInitialized();
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3, 0, 0)
  image_spec.set_colorspace(colorspace);
#else
  // Extract logic from 3.0.0 version for backwards compatibility.
  const OIIO::string_view oldspace =
      image_spec.get_string_attribute("oiio:ColorSpace");
  if (oldspace.size() && colorspace.size() && oldspace == colorspace) {
    return;
  }

  if (colorspace.empty()) {
    image_spec.erase_attribute("oiio:ColorSpace");
  } else {
    image_spec.attribute("oiio:ColorSpace", colorspace);
  }

  if (colorspace != "sRGB") {
    image_spec.erase_attribute("Exif:ColorSpace");
  }

  image_spec.erase_attribute("tiff:ColorSpace");
  image_spec.erase_attribute("tiff:PhotometricInterpretation");
  image_spec.erase_attribute("oiio:Gamma");
#endif
}

bool IsEquivalentColorSpace(const std::string_view& colorspace1,
                            const std::string_view& colorspace2) {
  EnsureOpenImageIOInitialized();
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3, 0, 0)
  return OIIO::equivalent_colorspace(colorspace1, colorspace2);
#else
  // Poor (wo)man's version of available functionality in recent OIIO versions.
  auto is_linear_srgb = [](const std::string_view& colorspace) {
    return colorspace == "linear" || colorspace == "lin_srgb" ||
           colorspace == "lin_rec709P";
  };
  if (is_linear_srgb(colorspace1) && is_linear_srgb(colorspace2)) {
    return true;
  } else {
    return colorspace1 == colorspace2;
  }
#endif
}

}  // namespace

Bitmap::Bitmap()
    : width_(0), height_(0), channels_(0), linear_colorspace_(false) {
  EnsureOpenImageIOInitialized();
}

Bitmap::Bitmap(const int width,
               const int height,
               const bool as_rgb,
               const bool linear_colorspace) {
  EnsureOpenImageIOInitialized();
  width_ = width;
  height_ = height;
  channels_ = as_rgb ? 3 : 1;
  linear_colorspace_ = linear_colorspace;
  data_.resize(width_ * height_ * channels_);
  auto meta_data = std::make_unique<OIIOMetaData>();
  meta_data->image_spec =
      OIIO::ImageSpec(width_, height_, channels_, OIIO::TypeDesc::UINT8);
  SetImageSpecColorSpace(meta_data->image_spec,
                         linear_colorspace ? "linear" : "sRGB");
  meta_data_ = std::move(meta_data);
}

Bitmap::Bitmap(const Bitmap& other) {
  width_ = other.width_;
  height_ = other.height_;
  channels_ = other.channels_;
  linear_colorspace_ = other.linear_colorspace_;
  data_ = other.data_;
  if (other.meta_data_ != nullptr) {
    meta_data_ = OIIOMetaData::Clone(other.meta_data_);
  }
}

Bitmap::Bitmap(Bitmap&& other) noexcept {
  width_ = other.width_;
  height_ = other.height_;
  channels_ = other.channels_;
  linear_colorspace_ = other.linear_colorspace_;
  data_ = std::move(other.data_);
  meta_data_ = std::move(other.meta_data_);
  other.width_ = 0;
  other.height_ = 0;
  other.channels_ = 0;
}

Bitmap& Bitmap::operator=(const Bitmap& other) {
  width_ = other.width_;
  height_ = other.height_;
  channels_ = other.channels_;
  linear_colorspace_ = other.linear_colorspace_;
  data_ = other.data_;
  if (other.meta_data_ == nullptr) {
    meta_data_ = nullptr;
  } else {
    meta_data_ = OIIOMetaData::Clone(other.meta_data_);
  }
  return *this;
}

Bitmap& Bitmap::operator=(Bitmap&& other) noexcept {
  if (this != &other) {
    width_ = other.width_;
    height_ = other.height_;
    channels_ = other.channels_;
    linear_colorspace_ = other.linear_colorspace_;
    data_ = std::move(other.data_);
    meta_data_ = std::move(other.meta_data_);
    other.width_ = 0;
    other.height_ = 0;
    other.channels_ = 0;
  }
  return *this;
}

void Bitmap::Fill(const BitmapColor<uint8_t>& color) {
  if (IsGrey()) {
    std::fill(data_.begin(), data_.end(), color.r);
  } else {
    THROW_CHECK(IsRGB());
    THROW_CHECK_EQ(data_.size() % 3, 0);
    size_t i = 0;
    while (i < data_.size()) {
      data_[i++] = color.r;
      data_[i++] = color.g;
      data_[i++] = color.b;
    }
  }
}

std::optional<int> Bitmap::ExifOrientation() const {
  int orientation = 0;
  if (GetMetaData("Orientation", "int", &orientation)) {
    return orientation;
  }
  return std::nullopt;
}

bool Bitmap::ExifCameraInfo::operator==(const ExifCameraInfo& other) const {
  return make == other.make && model == other.model &&
         focal_length_in_35mm == other.focal_length_in_35mm &&
         focal_length == other.focal_length;
}

bool Bitmap::ExifCameraInfo::operator!=(const ExifCameraInfo& other) const {
  return !(*this == other);
}

Bitmap::ExifCameraInfo Bitmap::GetExifCameraInfo() const {
  ExifCameraInfo info;
  info.make = GetMetaData("Make");
  info.model = GetMetaData("Model");
  float focal_length_35mm = 0.f;
  if (GetMetaData("Exif:FocalLengthIn35mmFilm", "float", &focal_length_35mm) &&
      std::isfinite(focal_length_35mm) && focal_length_35mm > 0.f) {
    info.focal_length_in_35mm = focal_length_35mm;
  }
  float focal_length = 0.f;
  if (GetMetaData("Exif:FocalLength", "float", &focal_length) &&
      std::isfinite(focal_length) && focal_length > 0.f) {
    info.focal_length = focal_length;
  }
  return info;
}

std::optional<std::string> Bitmap::ExifCameraModel() const {
  const ExifCameraInfo info = GetExifCameraInfo();
  if (!info.make.has_value() || !info.model.has_value()) {
    return std::nullopt;
  }
  const std::optional<float> focal_length =
      info.focal_length_in_35mm.has_value() ? info.focal_length_in_35mm
                                            : info.focal_length;
  if (!focal_length.has_value()) {
    return std::nullopt;
  }
  return StringPrintf("%s-%s-%.6f-%dx%d",
                      info.make->c_str(),
                      info.model->c_str(),
                      static_cast<double>(*focal_length),
                      width_,
                      height_);
}

std::optional<double> Bitmap::ExifFocalLength() const {
  const double max_size = std::max(width_, height_);

  float focal_length_35mm = 0;
  if (GetMetaData("Exif:FocalLengthIn35mmFilm", "float", &focal_length_35mm)) {
    if (focal_length_35mm > 0) {
      // Based on https://en.wikipedia.org/wiki/35_mm_equivalent_focal_length
      // According to CIPA guidelines, 35 mm equivalent focal length is to be
      // calculated like this:
      // "focal length in 35 mm camera" =
      //   (Diagonal distance of image area in the 35 mm camera (43.27 mm) /
      //    Diagonal distance of image area on the image sensor of the DSC)
      //    * focal length of the lens of the DSC.
      const double diagonal = std::hypot(width_, height_);
      return focal_length_35mm / 43.27 * diagonal;
    }
  }

  float focal_length_mm = 0.f;
  if (GetMetaData("Exif:FocalLength", "float", &focal_length_mm)) {
    float focal_x_res = 0.f;
    int focal_x_res_unit = 0;
    if (GetMetaData("Exif:FocalPlaneXResolution", "float", &focal_x_res) &&
        GetMetaData(
            "Exif:FocalPlaneResolutionUnit", "int", &focal_x_res_unit)) {
      if (focal_length_mm > 0 && focal_x_res_unit > 1 &&
          focal_x_res_unit <= 5) {
        double pixels_per_mm = 0;
        switch (focal_x_res_unit) {
          case 2:  // inches
            pixels_per_mm = focal_x_res / 25.4;
            break;
          case 3:  // cm
            pixels_per_mm = focal_x_res / 10.0;
            break;
          case 4:  // mm
            pixels_per_mm = focal_x_res * 1.0;
            break;
          case 5:  // um
            pixels_per_mm = focal_x_res * 1000.0;
            break;
          default:
            LOG(FATAL) << "Unexpected FocalPlaneXResolution value";
        }
        return focal_length_mm * pixels_per_mm;
      }
    }

    // Lookup sensor width in database.
    const std::optional<std::string> make_str = GetMetaData("Make");
    const std::optional<std::string> model_str = GetMetaData("Model");
    if (make_str.has_value() && model_str.has_value()) {
      CameraDatabase database;
      double sensor_width_mm;
      if (database.QuerySensorWidth(*make_str, *model_str, &sensor_width_mm)) {
        return focal_length_mm / sensor_width_mm * max_size;
      }
    }
  }

  return std::nullopt;
}

std::optional<double> Bitmap::ExifLatitude() const {
  const std::optional<std::string> latitude_ref =
      GetMetaData("GPS:LatitudeRef");
  double sign = 1.0;
  if (latitude_ref.has_value()) {
    if (*latitude_ref == "N" || *latitude_ref == "n") {
      sign = 1.0;
    } else if (*latitude_ref == "S" || *latitude_ref == "s") {
      sign = -1.0;
    }
  }
  float deg_min_sec[3] = {0.0};
  if (GetMetaData("GPS:Latitude", "point", &deg_min_sec)) {
    double latitude =
        deg_min_sec[0] + deg_min_sec[1] / 60.0 + deg_min_sec[2] / 3600.0;
    if (latitude > 0 && sign < 0) {
      latitude *= sign;
    }
    return latitude;
  }
  return std::nullopt;
}

std::optional<double> Bitmap::ExifLongitude() const {
  const std::optional<std::string> longitude_ref =
      GetMetaData("GPS:LongitudeRef");
  double sign = 1.0;
  if (longitude_ref.has_value()) {
    if (*longitude_ref == "W" || *longitude_ref == "w") {
      sign = -1.0;
    } else if (*longitude_ref == "E" || *longitude_ref == "e") {
      sign = 1.0;
    }
  }
  float deg_min_sec[3] = {0.0};
  if (GetMetaData("GPS:Longitude", "point", &deg_min_sec)) {
    double longitude =
        deg_min_sec[0] + deg_min_sec[1] / 60.0 + deg_min_sec[2] / 3600.0;
    if (longitude > 0 && sign < 0) {
      longitude *= sign;
    }
    return longitude;
  }
  return std::nullopt;
}

std::optional<double> Bitmap::ExifAltitude() const {
  const std::optional<std::string> altitude_ref =
      GetMetaData("GPS:AltitudeRef");
  double sign = 1.0;
  if (altitude_ref.has_value()) {
    if (*altitude_ref == "0") {
      sign = 1.0;
    } else if (*altitude_ref == "1") {
      sign = -1.0;
    }
  }
  float altitude_float = 0.f;
  if (GetMetaData("GPS:Altitude", "float", &altitude_float)) {
    double altitude = altitude_float;
    if (altitude > 0 && sign < 0) {
      altitude *= sign;
    }
    return altitude;
  }
  return std::nullopt;
}

bool Bitmap::Read(const std::filesystem::path& path,
                  const bool as_rgb,
                  const bool linearize_colorspace) {
  if (!ExistsFile(path)) {
    VLOG(3) << "Failed to read bitmap, because file does not exist";
    return false;
  }

  OIIO::ImageSpec config;
  config["oiio:reorient"] = 0;
  // Preserve color values when reading formats with unassociated alpha. Alpha
  // is discarded below, so automatic premultiplication would darken pixels.
  config["oiio:UnassociatedAlpha"] = 1;

  const auto input = OIIO::ImageInput::open(PathToUtf8(path), &config);
  if (!input) {
    // Always retrieve the error to clear OIIO's pending error state.
    const std::string error = OIIO::geterror();
    VLOG(3) << "Failed to read bitmap: " << error;
    return false;
  }

  const OIIO::ImageSpec& image_spec = input->spec();
  const int file_channels = image_spec.nchannels;
  // Handle images with alpha channel by dropping alpha:
  // - 4 channels (RGBA) -> 3 channels (RGB)
  // - 2 channels (grayscale + alpha) -> 1 channel (grayscale)
  int channels = 0;
  if (file_channels == 4) {
    channels = 3;
  } else if (file_channels == 2) {
    channels = 1;
  } else if (file_channels == 1 || file_channels == 3) {
    channels = file_channels;
  } else {
    VLOG(3) << "Unsupported number of channels: " << file_channels;
    return false;
  }

  // Decode into locals so that failures leave the bitmap unchanged.
  std::vector<uint8_t> data(static_cast<size_t>(image_spec.width) *
                            image_spec.height * channels);
  // Note that OIIO supports reading a subset of channels.
  const bool read_success =
      input->read_image(0, 0, 0, channels, OIIO::TypeDesc::UINT8, data.data());
  if (!read_success) {
    VLOG(3) << "Could not read pixels from " << path
            << ", error = " << input->geterror();
  }

  // Capture metadata added during decoding before close invalidates the spec.
  auto meta_data = std::make_unique<OIIOMetaData>();
  meta_data->image_spec = image_spec;
  meta_data->image_spec.nchannels = channels;

  const bool close_success = input->close();
  if (!close_success) {
    VLOG(3) << "Error closing " << path << ", error = " << input->geterror();
  }
  if (!read_success || !close_success) {
    return false;
  }

  width_ = meta_data->image_spec.width;
  height_ = meta_data->image_spec.height;
  channels_ = channels;
  linear_colorspace_ = false;
  data_ = std::move(data);
  meta_data_ = std::move(meta_data);

  if (linearize_colorspace) {
    const std::string colorspace =
        GetMetaData("oiio:ColorSpace").value_or("sRGB");
    if (!IsEquivalentColorSpace(colorspace, "linear")) {
      data_ = ConvertColorSpace(
          data_.data(), width_, height_, channels_, colorspace, "linear");
    }
  }
  linear_colorspace_ = linearize_colorspace;

  if (as_rgb && channels_ != 3) {
    *this = CloneAsRGB();
  } else if (!as_rgb && channels_ != 1) {
    *this = CloneAsGrey();
  }

  return true;
}

bool Bitmap::ReadMetaData(const std::filesystem::path& path) {
  if (!ExistsFile(path)) {
    VLOG(3) << "Failed to read bitmap metadata, because file does not exist";
    return false;
  }

  OIIO::ImageSpec config;
  config["oiio:reorient"] = 0;

  const auto input = OIIO::ImageInput::open(PathToUtf8(path), &config);
  if (!input) {
    // Always retrieve the error to clear OIIO's pending error state.
    const std::string error = OIIO::geterror();
    VLOG(3) << "Failed to read bitmap metadata: " << error;
    return false;
  }

  auto meta_data = std::make_unique<OIIOMetaData>();
  meta_data->image_spec = input->spec();

  const bool close_success = input->close();
  if (!close_success) {
    VLOG(3) << "Error closing " << path << ", error = " << input->geterror();
    return false;
  }

  width_ = meta_data->image_spec.width;
  height_ = meta_data->image_spec.height;
  channels_ = 0;
  linear_colorspace_ = false;
  data_ = {};
  meta_data_ = std::move(meta_data);
  return true;
}

bool Bitmap::Write(const std::filesystem::path& path,
                   const bool delinearize_colorspace) const {
  THROW_CHECK(!IsEmpty());
  const std::string utf8_path = PathToUtf8(path);
  const auto output = OIIO::ImageOutput::create(utf8_path);
  if (!output) {
    std::cerr << "Could not create an ImageOutput for " << path
              << ", error = " << OIIO::geterror() << "\n";
    return false;
  }

  // Create a copy of the metadata to avoid modifying the original.
  OIIOMetaData meta_data = *OIIOMetaData::Upcast(meta_data_.get());

  const uint8_t* output_data_ptr = data_.data();
  std::vector<uint8_t> maybe_linearized_output_data;
  if (delinearize_colorspace && linear_colorspace_) {
    std::optional<std::string> colorspace = GetMetaData("oiio:ColorSpace");
    if (!colorspace.has_value()) {
      // Assume sRGB color space if not specified.
      colorspace = "sRGB";
      SetImageSpecColorSpace(meta_data.image_spec,
                             OIIOFromStdStringView(*colorspace));
    }

    maybe_linearized_output_data = ConvertColorSpace(
        data_.data(), width_, height_, channels_, "linear", *colorspace);
    output_data_ptr = maybe_linearized_output_data.data();
  } else if (linear_colorspace_) {
    // Tag linear pixels; meta_data_ keeps the source colorspace for
    // delinearized writes.
    SetImageSpecColorSpace(meta_data.image_spec, "linear");
  }

  // OIIO writers that encode IPTC metadata (e.g. JPEG, or TIFF with
  // tiff:write_iptc) abort on empty fields in OIIO 2.x. Filter the copied spec
  // for all formats, as empty IPTC strings carry no information anyway, while
  // preserving populated metadata.
  auto& attributes = meta_data.image_spec.extra_attribs;
  attributes.erase(
      std::remove_if(attributes.begin(), attributes.end(), HasEmptyIptcString),
      attributes.end());

  if (HasFileExtension(path, ".jpg") || HasFileExtension(path, ".jpeg")) {
    if (!GetMetaData("Compression").has_value()) {
      // Save JPEG in superb quality by default to reduce compression artifacts.
      meta_data.image_spec["Compression"] = "jpeg:100";
    }
  }

  if (!output->open(utf8_path, meta_data.image_spec)) {
    VLOG(3) << "Could not open " << path << ", error = " << output->geterror()
            << "\n";
    return false;
  }

  if (!output->write_image(OIIO::TypeDesc::UINT8, output_data_ptr)) {
    VLOG(3) << "Could not write pixels to " << path
            << ", error = " << output->geterror() << "\n";
    return false;
  }

  if (!output->close()) {
    VLOG(3) << "Error closing " << path << ", error = " << output->geterror()
            << "\n";
    return false;
  }

  return true;
}

void Bitmap::SetImageData(int width, int height, std::vector<uint8_t>&& data) {
  width_ = width;
  height_ = height;
  data_ = std::move(data);
  auto* meta_data = OIIOMetaData::Upcast(meta_data_.get());
  meta_data->image_spec.width = width;
  meta_data->image_spec.height = height;
}

void Bitmap::Rescale(const int new_width,
                     const int new_height,
                     RescaleFilter filter) {
  THROW_CHECK(!IsEmpty());
  const OIIO::ImageBuf buf(
      OIIO::ImageSpec(width_, height_, channels_, OIIO::TypeDesc::UINT8),
      data_.data());
  std::vector<uint8_t> new_data(new_width * new_height * channels_);
  OIIO::ImageBuf new_buf(
      OIIO::ImageSpec(new_width, new_height, channels_, OIIO::TypeDesc::UINT8),
      new_data.data());
  switch (filter) {
    case RescaleFilter::kBilinear:
      // Unlike resample(), resize() applies antialiasing when downsampling.
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3, 0, 0)
      THROW_CHECK(OIIO::ImageBufAlgo::resize(
          new_buf, buf, {{"filtername", "triangle"}}));
#else
      THROW_CHECK(OIIO::ImageBufAlgo::resize(
          new_buf, buf, /*filtername=*/"triangle", /*filterwidth=*/0.0f));
#endif
      break;
    case RescaleFilter::kBox:
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3, 0, 0)
      THROW_CHECK(
          OIIO::ImageBufAlgo::resize(new_buf, buf, {{"filtername", "box"}}));
#else
      THROW_CHECK(OIIO::ImageBufAlgo::resize(
          new_buf, buf, /*filtername=*/"box", /*filterwidth=*/0.0f));
#endif
      break;
  }

  SetImageData(new_width, new_height, std::move(new_data));
}

double Bitmap::Thumbnail(const int max_image_size, RescaleFilter filter) {
  THROW_CHECK(!IsEmpty());
  THROW_CHECK_GT(max_image_size, 0);
  if (width_ <= max_image_size && height_ <= max_image_size) {
    return 1.0;
  }
  // Fit the down-sampled version exactly into the max dimensions.
  const double scale =
      static_cast<double>(max_image_size) / std::max(width_, height_);
  Rescale(std::max(1, static_cast<int>(std::round(width_ * scale))),
          std::max(1, static_cast<int>(std::round(height_ * scale))),
          filter);
  return scale;
}

void Bitmap::Rot90(int k) {
  if (width_ == 0 && height_ == 0) {
    return;
  }
  THROW_CHECK(!IsEmpty());
  k = k % 4;
  if (k < 0) {
    k += 4;
  }
  if (k == 0) {
    return;
  }

  const OIIO::ImageBuf buf(
      OIIO::ImageSpec(width_, height_, channels_, OIIO::TypeDesc::UINT8),
      data_.data());

  const bool swap_dims = (k == 1 || k == 3);
  const int new_width = swap_dims ? height_ : width_;
  const int new_height = swap_dims ? width_ : height_;

  std::vector<uint8_t> new_data(new_width * new_height * channels_);
  OIIO::ImageBuf new_buf(
      OIIO::ImageSpec(new_width, new_height, channels_, OIIO::TypeDesc::UINT8),
      new_data.data());

  // OIIO rotates clockwise, we rotte counter-clockwise.
  if (k == 1) {  // 90 CCW = 270 CW
    THROW_CHECK(OIIO::ImageBufAlgo::rotate270(new_buf, buf));
  } else if (k == 2) {  // 180 CCW = 180 CW
    THROW_CHECK(OIIO::ImageBufAlgo::rotate180(new_buf, buf));
  } else if (k == 3) {  // 270 CCW = 90 CW
    THROW_CHECK(OIIO::ImageBufAlgo::rotate90(new_buf, buf));
  }

  SetImageData(new_width, new_height, std::move(new_data));
}

void Bitmap::Crop(const int left,
                  const int top,
                  const int width,
                  const int height) {
  THROW_CHECK(!IsEmpty());
  THROW_CHECK_GE(left, 0);
  THROW_CHECK_GE(top, 0);
  THROW_CHECK_GT(width, 0);
  THROW_CHECK_GT(height, 0);
  THROW_CHECK_LE(left, width_);
  THROW_CHECK_LE(top, height_);
  THROW_CHECK_LE(width, width_ - left);
  THROW_CHECK_LE(height, height_ - top);
  if (left == 0 && top == 0 && width == width_ && height == height_) {
    return;
  }

  std::vector<uint8_t> cropped(width * height * channels_);
  const int src_pitch = Pitch();
  const int dst_pitch = width * channels_;
  for (int y = 0; y < height; ++y) {
    std::memcpy(cropped.data() + y * dst_pitch,
                data_.data() + (top + y) * src_pitch + left * channels_,
                dst_pitch);
  }

  SetImageData(width, height, std::move(cropped));
}

Bitmap Bitmap::Clone() const { return *this; }

Bitmap Bitmap::CloneAsGrey() const {
  if (IsGrey()) {
    return Clone();
  } else {
    THROW_CHECK_EQ(channels_, 3);
    Bitmap cloned;
    cloned.width_ = width_;
    cloned.height_ = height_;
    cloned.channels_ = 1;
    cloned.linear_colorspace_ = linear_colorspace_;
    cloned.data_.resize(width_ * height_);
    for (size_t i = 0; i < cloned.data_.size(); ++i) {
      // The weighted sum is non-negative, so adding 0.5 before truncating is
      // equivalent to std::round and allows the loop to be vectorized.
      // NOLINTNEXTLINE(bugprone-incorrect-roundings)
      cloned.data_[i] = static_cast<uint8_t>(.2126f * data_[3 * i + 0] +
                                             .7152f * data_[3 * i + 1] +
                                             .0722f * data_[3 * i + 2] + .5f);
    }
    CloneMetadata(&cloned);
    return cloned;
  }
}

Bitmap Bitmap::CloneAsRGB() const {
  if (IsRGB()) {
    return Clone();
  } else {
    THROW_CHECK_EQ(channels_, 1);
    Bitmap cloned;
    cloned.width_ = width_;
    cloned.height_ = height_;
    cloned.channels_ = 3;
    cloned.linear_colorspace_ = linear_colorspace_;
    cloned.data_.resize(width_ * height_ * 3);
    for (size_t i = 0; i < data_.size(); ++i) {
      cloned.data_[3 * i + 0] = data_[i];
      cloned.data_[3 * i + 1] = data_[i];
      cloned.data_[3 * i + 2] = data_[i];
    }
    CloneMetadata(&cloned);
    return cloned;
  }
}

void Bitmap::SetJpegQuality(int quality) {
  THROW_CHECK_GT(quality, 0);
  THROW_CHECK_LE(quality, 100);
  SetMetaData("Compression", "jpeg:" + std::to_string(quality));
}

void Bitmap::SetMetaData(const std::string_view& name,
                         const std::string_view& type,
                         const void* value) {
  THROW_CHECK_NE(type, "string");
  auto* meta_data = OIIOMetaData::Upcast(meta_data_.get());
  OIIO::TypeDesc type_desc;
  type_desc.fromstring(OIIOFromStdStringView(type));
  THROW_CHECK_NE(type_desc, OIIO::TypeDesc::UNKNOWN);
  meta_data->image_spec.attribute(
      OIIOFromStdStringView(name), type_desc, value);
}

void Bitmap::SetMetaData(const std::string_view& name,
                         const std::string_view& value) {
  auto* meta_data = OIIOMetaData::Upcast(meta_data_.get());
  meta_data->image_spec.attribute(OIIOFromStdStringView(name),
                                  OIIOFromStdStringView(value));
}

bool Bitmap::GetMetaData(const std::string_view& name,
                         const std::string_view& type,
                         void* value) const {
  THROW_CHECK_NE(type, "string");
  auto* meta_data = OIIOMetaData::Upcast(meta_data_.get());
  OIIO::TypeDesc type_desc;
  type_desc.fromstring(OIIOFromStdStringView(type));
  THROW_CHECK_NE(type_desc, OIIO::TypeDesc::UNKNOWN);
  return meta_data->image_spec.getattribute(
      OIIOFromStdStringView(name), type_desc, value);
}

std::optional<std::string> Bitmap::GetMetaData(
    const std::string_view& name) const {
  auto* meta_data = OIIOMetaData::Upcast(meta_data_.get());
  OIIO::ustring ustring_value;
  if (meta_data->image_spec.getattribute(
          OIIOFromStdStringView(name), OIIO::TypeString, &ustring_value)) {
    return std::string(ustring_value.data(), ustring_value.size());
  }
  return std::nullopt;
}

void Bitmap::CloneMetadata(Bitmap* target) const {
  THROW_CHECK_NOTNULL(target);
  target->meta_data_ = OIIOMetaData::Clone(meta_data_);
  auto* target_meta_data = OIIOMetaData::Upcast(target->meta_data_.get());
  target_meta_data->image_spec.width = target->Width();
  target_meta_data->image_spec.height = target->Height();
  if (target_meta_data->image_spec.nchannels != target->Channels()) {
    target_meta_data->image_spec.nchannels = target->Channels();
    target_meta_data->image_spec.default_channel_names();
    target_meta_data->image_spec.channelformats.clear();
  }
}

std::ostream& operator<<(std::ostream& stream, const Bitmap& bitmap) {
  stream << "Bitmap(width=" << bitmap.Width() << ", height=" << bitmap.Height()
         << ", channels=" << bitmap.Channels() << ")";
  return stream;
}

float JetColormap::Red(const float gray) { return Base(gray - 0.25f); }

float JetColormap::Green(const float gray) { return Base(gray); }

float JetColormap::Blue(const float gray) { return Base(gray + 0.25f); }

BitmapColor<uint8_t> JetColormap::ToBitmapColor(const float gray) {
  return BitmapColor<float>(
             255 * Red(gray), 255 * Green(gray), 255 * Blue(gray))
      .Cast<uint8_t>();
}

float JetColormap::Base(const float val) {
  // NOLINTNEXTLINE(bugprone-branch-clone)
  if (val <= 0.125f) {
    return 0.0f;
  } else if (val <= 0.375f) {
    return Interpolate(2.0f * val - 1.0f, 0.0f, -0.75f, 1.0f, -0.25f);
  } else if (val <= 0.625f) {
    return 1.0f;
  } else if (val <= 0.87f) {
    return Interpolate(2.0f * val - 1.0f, 1.0f, 0.25f, 0.0f, 0.75f);
  } else {
    return 0.0f;
  }
}

float JetColormap::Interpolate(const float val,
                               const float y0,
                               const float x0,
                               const float y1,
                               const float x1) {
  return (val - x0) * (y1 - y0) / (x1 - x0) + y0;
}

}  // namespace colmap
