// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/util/ply.h"

#include "colmap/util/eigen_alignment.h"
#include "colmap/util/endian.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/string.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>

#include <Eigen/Core>

namespace colmap {
namespace {

constexpr size_t kMaxPlyVertices = 1llu << 32;
constexpr size_t kMaxPlyFaces = 1llu << 32;

template <typename T>
T ReadFromBuffer(const char* buffer, size_t offset) {
  T value;
  std::memcpy(&value, buffer + offset, sizeof(T));
  return value;
}

// Byte size of a PLY scalar property type (e.g. "float", "int", "uchar").
// Shared by header stride computation, bounds validation, and binary decoding
// so that all of them agree on every type's width. Terminates on unknown
// types; callers must only pass validated header types.
size_t PlyScalarTypeSize(const std::string& type) {
  if (type == "float" || type == "float32" || type == "int" ||
      type == "int32" || type == "uint" || type == "uint32") {
    return sizeof(uint32_t);
  } else if (type == "double" || type == "float64") {
    return sizeof(double);
  } else if (type == "short" || type == "int16" || type == "ushort" ||
             type == "uint16") {
    return sizeof(uint16_t);
  } else if (type == "char" || type == "int8" || type == "uchar" ||
             type == "uint8") {
    return sizeof(uint8_t);
  }
  LOG(FATAL_THROW) << "Invalid PLY scalar data type: " << type;
  return 0;
}

// Whether a PLY scalar property type is a floating-point type.
bool IsPlyFloatType(const std::string& type) {
  return type == "float" || type == "float32" || type == "double" ||
         type == "float64";
}

struct PlyFaceProperty {
  std::string count_type;  // Empty for a scalar.
  std::string value_type;
  size_t count_bytes = 0;
  size_t value_bytes = 0;
};

}  // namespace

std::vector<PlyPoint> ReadPly(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);

  std::vector<PlyPoint> points;

  std::string line;

  // The index of the property for ASCII PLY files.
  int X_index = -1;
  int Y_index = -1;
  int Z_index = -1;
  int NX_index = -1;
  int NY_index = -1;
  int NZ_index = -1;
  int R_index = -1;
  int G_index = -1;
  int B_index = -1;

  // The position in number of bytes of the property for binary PLY files.
  int X_byte_pos = -1;
  int Y_byte_pos = -1;
  int Z_byte_pos = -1;
  int NX_byte_pos = -1;
  int NY_byte_pos = -1;
  int NZ_byte_pos = -1;
  int R_byte_pos = -1;
  int G_byte_pos = -1;
  int B_byte_pos = -1;

  // Flag to use double precision in binary PLY files
  bool X_double = false;
  bool Y_double = false;
  bool Z_double = false;
  bool NX_double = false;
  bool NY_double = false;
  bool NZ_double = false;

  bool in_vertex_section = false;
  bool is_binary = false;
  bool is_little_endian = false;
  size_t num_bytes_per_line = 0;
  size_t num_vertices = 0;

  int index = 0;
  while (std::getline(file, line)) {
    StringTrim(&line);

    if (line.empty()) {
      continue;
    }

    if (line == "end_header") {
      break;
    }

    const std::vector<std::string> line_elems = StringSplit(line, " \t");

    if (line_elems.size() == 3 && line_elems[0] == "format" &&
        line_elems[2] == "1.0") {
      if (line_elems[1] == "ascii") {
        is_binary = false;
      } else if (line_elems[1] == "binary_little_endian") {
        is_binary = true;
        is_little_endian = true;
      } else if (line_elems[1] == "binary_big_endian") {
        is_binary = true;
        is_little_endian = false;
      }
    }

    if (line_elems.size() >= 3 && line_elems[0] == "element") {
      in_vertex_section = false;
      if (line_elems[1] == "vertex") {
        num_vertices = std::stoll(line_elems[2]);
        in_vertex_section = true;
      } else if (std::stoll(line_elems[2]) > 0) {
        LOG(WARNING) << "Only vertex elements supported; ignoring "
                     << line_elems[1];
      }
    }

    if (!in_vertex_section) {
      continue;
    }

    // Show diffuse, ambient, specular colors as regular colors.

    if (line_elems.size() >= 3 && line_elems[0] == "property") {
      const std::string& dtype = line_elems[1];
      const std::string& pname = line_elems[2];
      const bool is_float = IsPlyFloatType(dtype);
      THROW_CHECK(is_float || dtype == "uchar")
          << "PLY import only supports float, double, and uchar data types";

      if (is_float && pname == "x") {
        X_index = index;
        X_byte_pos = num_bytes_per_line;
        X_double = (dtype == "double" || dtype == "float64");
      } else if (is_float && pname == "y") {
        Y_index = index;
        Y_byte_pos = num_bytes_per_line;
        Y_double = (dtype == "double" || dtype == "float64");
      } else if (is_float && pname == "z") {
        Z_index = index;
        Z_byte_pos = num_bytes_per_line;
        Z_double = (dtype == "double" || dtype == "float64");
      } else if (is_float && pname == "nx") {
        NX_index = index;
        NX_byte_pos = num_bytes_per_line;
        NX_double = (dtype == "double" || dtype == "float64");
      } else if (is_float && pname == "ny") {
        NY_index = index;
        NY_byte_pos = num_bytes_per_line;
        NY_double = (dtype == "double" || dtype == "float64");
      } else if (is_float && pname == "nz") {
        NZ_index = index;
        NZ_byte_pos = num_bytes_per_line;
        NZ_double = (dtype == "double" || dtype == "float64");
      } else if (dtype == "uchar" &&
                 (pname == "r" || pname == "red" || pname == "diffuse_red" ||
                  pname == "ambient_red" || pname == "specular_red")) {
        R_index = index;
        R_byte_pos = num_bytes_per_line;
      } else if (dtype == "uchar" &&
                 (pname == "g" || pname == "green" ||
                  pname == "diffuse_green" || pname == "ambient_green" ||
                  pname == "specular_green")) {
        G_index = index;
        G_byte_pos = num_bytes_per_line;
      } else if (dtype == "uchar" &&
                 (pname == "b" || pname == "blue" || pname == "diffuse_blue" ||
                  pname == "ambient_blue" || pname == "specular_blue")) {
        B_index = index;
        B_byte_pos = num_bytes_per_line;
      }

      index += 1;
      if (line_elems[1] == "float" || line_elems[1] == "float32") {
        num_bytes_per_line += 4;
      } else if (line_elems[1] == "double" || line_elems[1] == "float64") {
        num_bytes_per_line += 8;
      } else if (line_elems[1] == "uchar") {
        num_bytes_per_line += 1;
      } else {
        LOG(FATAL_THROW) << "Invalid data type: " << line_elems[1];
      }
    }
  }

  const bool is_normal_missing =
      (NX_index == -1) || (NY_index == -1) || (NZ_index == -1);
  const bool is_rgb_missing =
      (R_index == -1) || (G_index == -1) || (B_index == -1);

  THROW_CHECK(X_index != -1 && Y_index != -1 && Z_index != -1)
      << "Invalid PLY file format: x, y, z properties missing";

  // Validate byte positions against buffer size to prevent out-of-bounds reads
  // from crafted PLY headers.
  if (is_binary && num_bytes_per_line > 0) {
    auto CheckBytePos = [&](int byte_pos, size_t type_size, const char* name) {
      if (byte_pos >= 0) {
        THROW_CHECK_LE(static_cast<size_t>(byte_pos) + type_size,
                       num_bytes_per_line)
            << "PLY property " << name
            << " byte position exceeds line buffer size";
      }
    };
    CheckBytePos(X_byte_pos, X_double ? sizeof(double) : sizeof(float), "x");
    CheckBytePos(Y_byte_pos, Y_double ? sizeof(double) : sizeof(float), "y");
    CheckBytePos(Z_byte_pos, Z_double ? sizeof(double) : sizeof(float), "z");
    CheckBytePos(NX_byte_pos, NX_double ? sizeof(double) : sizeof(float), "nx");
    CheckBytePos(NY_byte_pos, NY_double ? sizeof(double) : sizeof(float), "ny");
    CheckBytePos(NZ_byte_pos, NZ_double ? sizeof(double) : sizeof(float), "nz");
    CheckBytePos(R_byte_pos, sizeof(uint8_t), "r");
    CheckBytePos(G_byte_pos, sizeof(uint8_t), "g");
    CheckBytePos(B_byte_pos, sizeof(uint8_t), "b");
  }

  // Sanity-check num_vertices to prevent unbounded memory allocation from
  // a crafted PLY header.
  THROW_CHECK_LE(num_vertices, kMaxPlyVertices)
      << "PLY file declares too many vertices";

  points.reserve(num_vertices);

  if (is_binary) {
    auto ReadCoord = [&](const char* buf, bool is_double, size_t byte_pos) {
      if (is_double) {
        const auto val = ReadFromBuffer<double>(buf, byte_pos);
        return static_cast<float>(is_little_endian ? LittleEndianToNative(val)
                                                   : BigEndianToNative(val));
      } else {
        const auto val = ReadFromBuffer<float>(buf, byte_pos);
        return is_little_endian ? LittleEndianToNative(val)
                                : BigEndianToNative(val);
      }
    };

    std::vector<char> buffer(num_bytes_per_line);
    for (size_t i = 0; i < num_vertices; ++i) {
      file.read(buffer.data(), num_bytes_per_line);
      THROW_CHECK(file.good()) << "Unexpected end of PLY file at vertex " << i;

      PlyPoint point;

      point.x = ReadCoord(buffer.data(), X_double, X_byte_pos);
      point.y = ReadCoord(buffer.data(), Y_double, Y_byte_pos);
      point.z = ReadCoord(buffer.data(), Z_double, Z_byte_pos);

      if (!is_normal_missing) {
        point.nx = ReadCoord(buffer.data(), NX_double, NX_byte_pos);
        point.ny = ReadCoord(buffer.data(), NY_double, NY_byte_pos);
        point.nz = ReadCoord(buffer.data(), NZ_double, NZ_byte_pos);
      }

      if (!is_rgb_missing) {
        point.r = ReadFromBuffer<uint8_t>(buffer.data(), R_byte_pos);
        point.g = ReadFromBuffer<uint8_t>(buffer.data(), G_byte_pos);
        point.b = ReadFromBuffer<uint8_t>(buffer.data(), B_byte_pos);
      }

      points.push_back(point);
    }
  } else {
    for (size_t i = 0; i < num_vertices; ++i) {
      THROW_CHECK(std::getline(file, line))
          << "Unexpected end of PLY file at vertex " << i;
      StringTrim(&line);
      std::stringstream line_stream(line);

      std::string item;
      std::vector<std::string> items;
      while (line_stream >> item) {
        items.push_back(item);
      }

      PlyPoint point;

      point.x = StringToDouble(items.at(X_index));
      point.y = StringToDouble(items.at(Y_index));
      point.z = StringToDouble(items.at(Z_index));

      if (!is_normal_missing) {
        point.nx = StringToDouble(items.at(NX_index));
        point.ny = StringToDouble(items.at(NY_index));
        point.nz = StringToDouble(items.at(NZ_index));
      }

      if (!is_rgb_missing) {
        point.r = std::stoi(items.at(R_index));
        point.g = std::stoi(items.at(G_index));
        point.b = std::stoi(items.at(B_index));
      }

      points.push_back(point);
    }
  }

  return points;
}

void WriteTextPlyPoints(const std::filesystem::path& path,
                        const std::vector<PlyPoint>& points,
                        const bool write_normal,
                        const bool write_rgb) {
  std::ofstream file(path);
  THROW_CHECK_FILE_OPEN(file, path);
  SetFullPrecTextStream(file);

  file << "ply\n";
  file << "format ascii 1.0\n";
  file << "element vertex " << points.size() << '\n';

  file << "property float x\n";
  file << "property float y\n";
  file << "property float z\n";

  if (write_normal) {
    file << "property float nx\n";
    file << "property float ny\n";
    file << "property float nz\n";
  }

  if (write_rgb) {
    file << "property uchar red\n";
    file << "property uchar green\n";
    file << "property uchar blue\n";
  }

  file << "end_header\n";

  for (const auto& point : points) {
    file << point.x << " " << point.y << " " << point.z;

    if (write_normal) {
      file << " " << point.nx << " " << point.ny << " " << point.nz;
    }

    if (write_rgb) {
      file << " " << static_cast<int>(point.r) << " "
           << static_cast<int>(point.g) << " " << static_cast<int>(point.b);
    }

    file << '\n';
  }

  file.close();
}

void WriteBinaryPlyPoints(const std::filesystem::path& path,
                          const std::vector<PlyPoint>& points,
                          const bool write_normal,
                          const bool write_rgb) {
  std::fstream text_file(path, std::ios::out);
  THROW_CHECK_FILE_OPEN(text_file, path);
  SetFullPrecTextStream(text_file);

  text_file << "ply\n";
  text_file << "format binary_little_endian 1.0\n";
  text_file << "element vertex " << points.size() << '\n';

  text_file << "property float x\n";
  text_file << "property float y\n";
  text_file << "property float z\n";

  if (write_normal) {
    text_file << "property float nx\n";
    text_file << "property float ny\n";
    text_file << "property float nz\n";
  }

  if (write_rgb) {
    text_file << "property uchar red\n";
    text_file << "property uchar green\n";
    text_file << "property uchar blue\n";
  }

  text_file << "end_header\n";
  text_file.close();

  std::fstream binary_file(path,
                           std::ios::out | std::ios::binary | std::ios::app);
  THROW_CHECK_FILE_OPEN(binary_file, path);

  for (const auto& point : points) {
    WriteBinaryLittleEndian<float>(&binary_file, point.x);
    WriteBinaryLittleEndian<float>(&binary_file, point.y);
    WriteBinaryLittleEndian<float>(&binary_file, point.z);

    if (write_normal) {
      WriteBinaryLittleEndian<float>(&binary_file, point.nx);
      WriteBinaryLittleEndian<float>(&binary_file, point.ny);
      WriteBinaryLittleEndian<float>(&binary_file, point.nz);
    }

    if (write_rgb) {
      WriteBinaryLittleEndian<uint8_t>(&binary_file, point.r);
      WriteBinaryLittleEndian<uint8_t>(&binary_file, point.g);
      WriteBinaryLittleEndian<uint8_t>(&binary_file, point.b);
    }
  }

  binary_file.close();
}

PlyTexturedMesh ReadPlyMesh(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);

  PlyTexturedMesh result;

  std::string line;

  bool is_binary = false;
  bool is_little_endian = false;
  size_t num_vertices = 0;
  size_t num_faces = 0;

  bool in_vertex_section = false;
  bool in_face_section = false;
  std::vector<PlyFaceProperty> face_properties;
  std::optional<size_t> index_list;
  std::optional<size_t> texcoord_list;
  bool has_named_index_list = false;
  size_t num_bytes_per_vertex = 0;
  int num_vertex_props = 0;

  // Vertex property indices (for ASCII) and byte positions (for binary).
  int X_index = -1, Y_index = -1, Z_index = -1;
  int R_index = -1, G_index = -1, B_index = -1;
  int X_byte_pos = -1, Y_byte_pos = -1, Z_byte_pos = -1;
  int R_byte_pos = -1, G_byte_pos = -1, B_byte_pos = -1;
  std::string X_type;
  std::string Y_type;
  std::string Z_type;
  std::string R_type;
  std::string G_type;
  std::string B_type;

  while (std::getline(file, line)) {
    StringTrim(&line);

    if (line.empty()) {
      continue;
    }

    if (line == "end_header") {
      break;
    }

    const std::vector<std::string> line_elems = StringSplit(line, " \t");

    if (line_elems.size() == 3 && line_elems[0] == "format" &&
        line_elems[2] == "1.0") {
      if (line_elems[1] == "ascii") {
        is_binary = false;
      } else if (line_elems[1] == "binary_little_endian") {
        is_binary = true;
        is_little_endian = true;
      } else if (line_elems[1] == "binary_big_endian") {
        is_binary = true;
        is_little_endian = false;
      }
    }

    if (line.size() >= 19 && line.substr(0, 19) == "comment TextureFile") {
      const std::vector<std::string> elems = StringSplit(line, " ");
      if (elems.size() >= 3) {
        result.texture_file = elems[2];
      }
    }

    if (line_elems.size() >= 3 && line_elems[0] == "element") {
      in_vertex_section = false;
      in_face_section = false;
      if (line_elems[1] == "vertex") {
        num_vertices = std::stoll(line_elems[2]);
        in_vertex_section = true;
      } else if (line_elems[1] == "face") {
        num_faces = std::stoll(line_elems[2]);
        in_face_section = true;
      }
    }

    if (in_face_section && line_elems.size() >= 3 &&
        line_elems[0] == "property") {
      if (line_elems[1] != "list") {
        face_properties.push_back({"", line_elems[1]});
      } else if (line_elems.size() >= 5) {
        const size_t index = face_properties.size();
        face_properties.push_back({line_elems[2], line_elems[3]});
        const std::string& name = line_elems[4];
        if (name == "texcoord") {
          texcoord_list = texcoord_list.value_or(index);
        } else {
          // Prefer the first standard name over the positional fallback.
          const bool is_named =
              name == "vertex_indices" || name == "vertex_index";
          if (!index_list || (is_named && !has_named_index_list)) {
            index_list = index;
            has_named_index_list = is_named;
          }
        }
      }
    }

    if (in_vertex_section && line_elems.size() >= 3 &&
        line_elems[0] == "property") {
      const std::string& dtype = line_elems[1];
      const std::string& pname = line_elems[2];

      if (pname == "x") {
        X_index = num_vertex_props;
        X_byte_pos = num_bytes_per_vertex;
        X_type = dtype;
      } else if (pname == "y") {
        Y_index = num_vertex_props;
        Y_byte_pos = num_bytes_per_vertex;
        Y_type = dtype;
      } else if (pname == "z") {
        Z_index = num_vertex_props;
        Z_byte_pos = num_bytes_per_vertex;
        Z_type = dtype;
      } else if (pname == "red" || pname == "r" || pname == "diffuse_red") {
        R_index = num_vertex_props;
        R_byte_pos = num_bytes_per_vertex;
        R_type = dtype;
      } else if (pname == "green" || pname == "g" || pname == "diffuse_green") {
        G_index = num_vertex_props;
        G_byte_pos = num_bytes_per_vertex;
        G_type = dtype;
      } else if (pname == "blue" || pname == "b" || pname == "diffuse_blue") {
        B_index = num_vertex_props;
        B_byte_pos = num_bytes_per_vertex;
        B_type = dtype;
      }

      num_vertex_props += 1;
      num_bytes_per_vertex += PlyScalarTypeSize(dtype);
    }
  }

  THROW_CHECK(X_index != -1 && Y_index != -1 && Z_index != -1)
      << "Invalid PLY mesh format: x, y, z properties missing";

  const bool has_colors = (R_index != -1) && (G_index != -1) && (B_index != -1);

  // Validate byte positions against buffer size for binary PLY mesh files.
  // The size lookup happens inside the check, so absent properties (which
  // have no declared type) are skipped without evaluating a lookup.
  if (is_binary && num_bytes_per_vertex > 0) {
    auto CheckBytePos = [&](int byte_pos,
                            const std::string& type,
                            const char* name) {
      if (byte_pos >= 0) {
        THROW_CHECK_LE(static_cast<size_t>(byte_pos) + PlyScalarTypeSize(type),
                       num_bytes_per_vertex)
            << "PLY mesh property " << name
            << " byte position exceeds vertex buffer size";
      }
    };
    CheckBytePos(X_byte_pos, X_type, "x");
    CheckBytePos(Y_byte_pos, Y_type, "y");
    CheckBytePos(Z_byte_pos, Z_type, "z");
    if (has_colors) {
      CheckBytePos(R_byte_pos, R_type, "r");
      CheckBytePos(G_byte_pos, G_type, "g");
      CheckBytePos(B_byte_pos, B_type, "b");
    }
  }

  // Sanity-check counts to prevent unbounded memory allocation.
  THROW_CHECK_LE(num_vertices, kMaxPlyVertices)
      << "PLY mesh declares too many vertices";
  THROW_CHECK_LE(num_faces, kMaxPlyFaces) << "PLY mesh declares too many faces";

  const size_t index_property = index_list.value_or(face_properties.size());
  const size_t uv_property = texcoord_list.value_or(face_properties.size());
  THROW_CHECK(num_faces == 0 || index_property < face_properties.size())
      << "Missing PLY face vertex index list";

  result.mesh.vertices.reserve(num_vertices);
  result.mesh.faces.reserve(num_faces);
  if (texcoord_list) {
    result.face_uvs.reserve(num_faces * 6);
  }

  if (is_binary) {
    auto ReadScalar = [&](const char* buf,
                          const size_t byte_pos,
                          const std::string& type) {
      auto ReadTyped = [&](auto type_tag) {
        using T = decltype(type_tag);
        const auto val = ReadFromBuffer<T>(buf, byte_pos);
        return static_cast<float>(is_little_endian ? LittleEndianToNative(val)
                                                   : BigEndianToNative(val));
      };

      if (type == "float" || type == "float32") {
        return ReadTyped(float{});
      } else if (type == "double" || type == "float64") {
        return ReadTyped(double{});
      } else if (type == "char" || type == "int8") {
        return ReadTyped(int8_t{});
      } else if (type == "uchar" || type == "uint8") {
        return ReadTyped(uint8_t{});
      } else if (type == "short" || type == "int16") {
        return ReadTyped(int16_t{});
      } else if (type == "ushort" || type == "uint16") {
        return ReadTyped(uint16_t{});
      } else if (type == "int" || type == "int32") {
        return ReadTyped(int32_t{});
      } else if (type == "uint" || type == "uint32") {
        return ReadTyped(uint32_t{});
      }
      LOG(FATAL_THROW) << "Invalid PLY vertex data type: " << type;
      return 0.0f;
    };

    // Decode a color channel from its declared scalar type. Integer channels
    // are clamped to the 8-bit range; float/double channels use the standard
    // 0-1 range and are scaled to 8-bit (truncating fractional values).
    auto ReadColor =
        [&](const char* buf, size_t byte_pos, const std::string& type) {
          const float value = ReadScalar(buf, byte_pos, type);
          const float scaled = IsPlyFloatType(type) ? value * 255.0f : value;
          return static_cast<uint8_t>(std::clamp(scaled, 0.0f, 255.0f));
        };

    auto ReadInt =
        [&](const char* buf, size_t num_bytes, bool is_unsigned) -> int64_t {
      auto ReadTyped = [&](auto type_tag) {
        using T = decltype(type_tag);
        const auto val = ReadFromBuffer<T>(buf, 0);
        return static_cast<int64_t>(is_little_endian ? LittleEndianToNative(val)
                                                     : BigEndianToNative(val));
      };
      if (num_bytes == 4) {
        return is_unsigned ? ReadTyped(uint32_t{}) : ReadTyped(int32_t{});
      } else if (num_bytes == 2) {
        return is_unsigned ? ReadTyped(uint16_t{}) : ReadTyped(int16_t{});
      } else {
        return is_unsigned ? ReadTyped(uint8_t{}) : ReadTyped(int8_t{});
      }
    };

    // Read binary vertex data
    std::vector<char> buffer(num_bytes_per_vertex);
    for (size_t i = 0; i < num_vertices; ++i) {
      file.read(buffer.data(), num_bytes_per_vertex);
      THROW_CHECK(file.good()) << "Unexpected end of PLY file at vertex " << i;

      const float x = ReadScalar(buffer.data(), X_byte_pos, X_type);
      const float y = ReadScalar(buffer.data(), Y_byte_pos, Y_type);
      const float z = ReadScalar(buffer.data(), Z_byte_pos, Z_type);

      if (has_colors) {
        const uint8_t r = ReadColor(buffer.data(), R_byte_pos, R_type);
        const uint8_t g = ReadColor(buffer.data(), G_byte_pos, G_type);
        const uint8_t b = ReadColor(buffer.data(), B_byte_pos, B_type);
        result.mesh.vertices.emplace_back(x, y, z, r, g, b);
      } else {
        result.mesh.vertices.emplace_back(x, y, z);
      }
    }

    if (num_faces > 0) {
      for (size_t p = 0; p < face_properties.size(); ++p) {
        auto& property = face_properties[p];
        if (!property.count_type.empty()) {
          THROW_CHECK(!IsPlyFloatType(property.count_type))
              << "Unsupported PLY face list count type: "
              << property.count_type;
          property.count_bytes = PlyScalarTypeSize(property.count_type);
        }
        THROW_CHECK(p != index_property || !IsPlyFloatType(property.value_type))
            << "Unsupported PLY face index type: " << property.value_type;
        property.value_bytes = PlyScalarTypeSize(property.value_type);
      }
    }

    char face_buffer[sizeof(double)];
    for (size_t i = 0; i < num_faces; ++i) {
      for (size_t p = 0; p < face_properties.size(); ++p) {
        const auto& property = face_properties[p];
        const bool is_texcoord = p == uv_property;
        int64_t count = 1;
        if (property.count_bytes != 0) {
          THROW_CHECK(file.read(face_buffer, property.count_bytes))
              << (is_texcoord ? "Missing texture coordinate count at face "
                              : "Unexpected end of PLY file at face ")
              << i;
          count = ReadInt(face_buffer,
                          property.count_bytes,
                          property.count_type.front() == 'u');
        }

        if (p == index_property) {
          THROW_CHECK_EQ(count, 3) << "Only triangular faces are supported";
          int64_t indices[3];
          for (int j = 0; j < 3; ++j) {
            THROW_CHECK(file.read(face_buffer, property.value_bytes))
                << "Unexpected end of PLY file at face " << i << " index " << j;
            indices[j] = ReadInt(face_buffer,
                                 property.value_bytes,
                                 property.value_type.front() == 'u');
            THROW_CHECK_GE(indices[j], 0)
                << "Negative face vertex index at face " << i;
            THROW_CHECK_LT(static_cast<uint64_t>(indices[j]), num_vertices)
                << "Face vertex index out of bounds at face " << i;
          }
          result.mesh.faces.emplace_back(indices[0], indices[1], indices[2]);
        } else if (is_texcoord) {
          THROW_CHECK_EQ(count, 6)
              << "Expected 6 texture coordinates per triangular face";
          for (int j = 0; j < 6; ++j) {
            THROW_CHECK(file.read(face_buffer, property.value_bytes))
                << "Unexpected end of texture coordinates at face " << i;
            result.face_uvs.push_back(
                ReadScalar(face_buffer, 0, property.value_type));
          }
        } else {
          THROW_CHECK_GE(count, 0) << "Negative list count at face " << i;
          const auto bytes =
              count * static_cast<std::streamsize>(property.value_bytes);
          file.ignore(bytes);
          THROW_CHECK_EQ(file.gcount(), bytes)
              << "Unexpected end of PLY file at face " << i;
        }
      }
    }
  } else {
    // Parse an ASCII color channel from its declared scalar type. Integer
    // channels keep the historical parsing; float/double channels use the
    // standard 0-1 range and are scaled to 8-bit, matching the binary path.
    auto ParseAsciiColor = [](const std::string& item,
                              const std::string& type) {
      if (IsPlyFloatType(type)) {
        const float value = StringToDouble(item);
        return static_cast<uint8_t>(std::clamp(value * 255.0f, 0.0f, 255.0f));
      }
      return static_cast<uint8_t>(std::stoi(item));
    };

    // Read ASCII vertex data
    for (size_t i = 0; i < num_vertices; ++i) {
      std::getline(file, line);
      StringTrim(&line);
      std::stringstream line_stream(line);

      std::string item;
      std::vector<std::string> items;
      while (line_stream >> item) {
        items.push_back(item);
      }

      const float x = StringToDouble(items.at(X_index));
      const float y = StringToDouble(items.at(Y_index));
      const float z = StringToDouble(items.at(Z_index));

      if (has_colors) {
        const uint8_t r = ParseAsciiColor(items.at(R_index), R_type);
        const uint8_t g = ParseAsciiColor(items.at(G_index), G_type);
        const uint8_t b = ParseAsciiColor(items.at(B_index), B_type);
        result.mesh.vertices.emplace_back(x, y, z, r, g, b);
      } else {
        result.mesh.vertices.emplace_back(x, y, z);
      }
    }

    // Each line frames a face, so trailing unneeded fields can stay unread.
    const size_t last_property =
        std::max(index_property, texcoord_list.value_or(0));
    for (size_t i = 0; i < num_faces; ++i) {
      std::getline(file, line);
      StringTrim(&line);
      std::stringstream line_stream(line);
      SetFullPrecTextStream(line_stream);

      for (size_t p = 0; p <= last_property; ++p) {
        int64_t count = 1;
        if (!face_properties[p].count_type.empty()) {
          THROW_CHECK(line_stream >> count);
        }

        if (p == index_property) {
          THROW_CHECK_EQ(count, 3) << "Only triangular faces are supported";
          int indices[3];
          for (int& index : indices) {
            THROW_CHECK(line_stream >> index);
            THROW_CHECK_GE(index, 0)
                << "Negative face vertex index at face " << i;
            THROW_CHECK_LT(static_cast<size_t>(index), num_vertices)
                << "Face vertex index out of bounds at face " << i;
          }
          result.mesh.faces.emplace_back(indices[0], indices[1], indices[2]);
        } else if (p == uv_property) {
          THROW_CHECK_EQ(count, 6)
              << "Expected 6 texture coordinates per triangular face";
          for (int j = 0; j < 6; ++j) {
            float uv;
            THROW_CHECK(line_stream >> uv);
            result.face_uvs.push_back(uv);
          }
        } else {
          THROW_CHECK_GE(count, 0) << "Negative list count at face " << i;
          std::string value;
          for (int64_t j = 0; j < count; ++j) {
            THROW_CHECK(line_stream >> value);
          }
        }
      }
    }
  }

  return result;
}

void WriteTextPlyMesh(const std::filesystem::path& path,
                      const PlyTexturedMesh& mesh) {
  std::fstream file(path, std::ios::out);
  THROW_CHECK_FILE_OPEN(file, path);
  SetFullPrecTextStream(file);

  const bool has_texcoords = !mesh.face_uvs.empty();
  if (has_texcoords) {
    THROW_CHECK_EQ(mesh.face_uvs.size(), mesh.mesh.faces.size() * 6)
        << "Expected 6 UV coordinates per face";
  }

  file << "ply\n";
  file << "format ascii 1.0\n";
  if (!mesh.texture_file.empty()) {
    file << "comment TextureFile " << mesh.texture_file << '\n';
  }
  file << "element vertex " << mesh.mesh.vertices.size() << '\n';
  file << "property float x\n";
  file << "property float y\n";
  file << "property float z\n";
  file << "element face " << mesh.mesh.faces.size() << '\n';
  if (has_texcoords) {
    file << "property list uchar int vertex_indices\n";
    file << "property list uchar float texcoord\n";
  } else {
    file << "property list uchar int vertex_index\n";
  }
  file << "end_header\n";

  for (const auto& vertex : mesh.mesh.vertices) {
    file << vertex.x << " " << vertex.y << " " << vertex.z << '\n';
  }

  for (size_t i = 0; i < mesh.mesh.faces.size(); ++i) {
    const auto& face = mesh.mesh.faces[i];
    file << "3 " << face.vertex_idx1 << " " << face.vertex_idx2 << " "
         << face.vertex_idx3;
    if (has_texcoords) {
      file << " 6";
      for (int j = 0; j < 6; ++j) {
        file << " " << mesh.face_uvs[i * 6 + j];
      }
    }
    file << '\n';
  }
}

void WriteBinaryPlyMesh(const std::filesystem::path& path,
                        const PlyTexturedMesh& mesh) {
  std::fstream text_file(path, std::ios::out);
  THROW_CHECK_FILE_OPEN(text_file, path);
  SetFullPrecTextStream(text_file);

  const bool has_texcoords = !mesh.face_uvs.empty();
  if (has_texcoords) {
    THROW_CHECK_EQ(mesh.face_uvs.size(), mesh.mesh.faces.size() * 6)
        << "Expected 6 UV coordinates per face";
  }

  text_file << "ply\n";
  text_file << "format binary_little_endian 1.0\n";
  if (!mesh.texture_file.empty()) {
    text_file << "comment TextureFile " << mesh.texture_file << '\n';
  }
  text_file << "element vertex " << mesh.mesh.vertices.size() << '\n';
  text_file << "property float x\n";
  text_file << "property float y\n";
  text_file << "property float z\n";
  text_file << "element face " << mesh.mesh.faces.size() << '\n';
  if (has_texcoords) {
    text_file << "property list uchar int vertex_indices\n";
    text_file << "property list uchar float texcoord\n";
  } else {
    text_file << "property list uchar int vertex_index\n";
  }
  text_file << "end_header\n";
  text_file.close();

  std::fstream binary_file(path,
                           std::ios::out | std::ios::binary | std::ios::app);
  THROW_CHECK_FILE_OPEN(binary_file, path);

  for (const auto& vertex : mesh.mesh.vertices) {
    WriteBinaryLittleEndian<float>(&binary_file, vertex.x);
    WriteBinaryLittleEndian<float>(&binary_file, vertex.y);
    WriteBinaryLittleEndian<float>(&binary_file, vertex.z);
  }

  for (size_t i = 0; i < mesh.mesh.faces.size(); ++i) {
    const auto& face = mesh.mesh.faces[i];
    THROW_CHECK_LT(face.vertex_idx1, mesh.mesh.vertices.size());
    THROW_CHECK_LT(face.vertex_idx2, mesh.mesh.vertices.size());
    THROW_CHECK_LT(face.vertex_idx3, mesh.mesh.vertices.size());
    const uint8_t kNumVertices = 3;
    WriteBinaryLittleEndian<uint8_t>(&binary_file, kNumVertices);
    WriteBinaryLittleEndian<int>(&binary_file, face.vertex_idx1);
    WriteBinaryLittleEndian<int>(&binary_file, face.vertex_idx2);
    WriteBinaryLittleEndian<int>(&binary_file, face.vertex_idx3);

    if (has_texcoords) {
      const uint8_t kNumTexcoords = 6;
      WriteBinaryLittleEndian<uint8_t>(&binary_file, kNumTexcoords);
      for (int j = 0; j < 6; ++j) {
        WriteBinaryLittleEndian<float>(&binary_file, mesh.face_uvs[i * 6 + j]);
      }
    }
  }

  binary_file.close();
}

bool HasPlyMeshFaces(const std::filesystem::path& path) {
  std::ifstream file(path);
  THROW_CHECK_FILE_OPEN(file, path);

  std::string line;
  while (std::getline(file, line)) {
    StringTrim(&line);

    if (line == "end_header") {
      break;
    }

    const std::vector<std::string> line_elems = StringSplit(line, " \t");
    if (line_elems.size() >= 3 && line_elems[0] == "element" &&
        line_elems[1] == "face") {
      try {
        if (std::stoll(line_elems[2]) > 0) {
          return true;
        }
      } catch (const std::exception& e) {
        LOG(WARNING) << "Malformed face element line in PLY header: "
                     << e.what();
      }
    }
  }

  return false;
}

}  // namespace colmap
