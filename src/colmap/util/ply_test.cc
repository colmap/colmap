// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/util/ply.h"

#include "colmap/util/endian.h"
#include "colmap/util/testing.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

// Write a binary PLY mesh with the given vertex properties (e.g. "short x")
// and triangular faces. The payload callback receives a Write function that
// encodes one scalar in the file's endianness; it must write exactly
// num_vertices vertices. Pass explicitly typed values (e.g. int16_t(-300))
// so that scalars get the intended width. Optional face_uvs contains six
// texture coordinates per face.
template <typename WritePayload, typename FaceIndex = int32_t>
std::filesystem::path WriteBinaryPlyMesh(
    const std::string& file_name,
    const std::string& format,
    size_t num_vertices,
    const std::vector<std::string>& properties,
    WritePayload&& write_payload,
    const std::vector<std::array<FaceIndex, 3>>& faces = {},
    const std::string& face_index_type = "int",
    const std::vector<float>& face_uvs = {}) {
  const auto test_file = CreateTestDir() / file_name;
  {
    std::ofstream text_file(test_file);
    text_file << "ply\n";
    text_file << "format " << format << " 1.0\n";
    text_file << "element vertex " << num_vertices << "\n";
    for (const auto& property : properties) {
      text_file << "property " << property << "\n";
    }
    text_file << "element face " << faces.size() << "\n";
    text_file << "property list uchar " << face_index_type << " vertex_index\n";
    if (!face_uvs.empty()) {
      text_file << "property list uchar float texcoord\n";
    }
    text_file << "end_header\n";
    text_file.close();

    std::ofstream binary_file(test_file,
                              std::ios::out | std::ios::binary | std::ios::app);
    const bool little_endian = (format == "binary_little_endian");
    const auto Write = [&](auto value) {
      const auto converted = little_endian ? NativeToLittleEndian(value)
                                           : NativeToBigEndian(value);
      binary_file.write(reinterpret_cast<const char*>(&converted),
                        sizeof(converted));
    };
    write_payload(Write);
    for (size_t i = 0; i < faces.size(); ++i) {
      Write(uint8_t(3));
      for (const FaceIndex idx : faces[i]) {
        Write(idx);
      }
      if (!face_uvs.empty()) {
        Write(uint8_t(6));
        for (size_t j = 0; j < 6; ++j) {
          Write(face_uvs.at(6 * i + j));
        }
      }
    }
  }
  return test_file;
}

// Write positions and arbitrary face records for the layout tests.
template <typename WriteFaces>
std::filesystem::path WriteBinaryFaceLayoutMesh(const char* name,
                                                const bool little_endian,
                                                const PlyTexturedMesh& mesh,
                                                const char* face_properties,
                                                WriteFaces write_faces) {
  const auto path = CreateTestDir() / name;
  std::ofstream file(path, std::ios::binary);
  file
      << "ply\nformat "
      << (little_endian ? "binary_little_endian" : "binary_big_endian")
      << " 1.0\nelement vertex " << mesh.mesh.vertices.size()
      << "\nproperty float x\nproperty float y\nproperty float z\nelement face "
      << mesh.mesh.faces.size() << "\n"
      << face_properties << "end_header\n";
  const auto write = [&](const auto value) {
    const auto encoded =
        little_endian ? NativeToLittleEndian(value) : NativeToBigEndian(value);
    file.write(reinterpret_cast<const char*>(&encoded), sizeof(encoded));
  };
  for (const auto& vertex : mesh.mesh.vertices) {
    write(vertex.x);
    write(vertex.y);
    write(vertex.z);
  }
  write_faces(write);
  return path;
}

// Write an ASCII PLY mesh with the given vertex properties, vertex lines,
// and face lines.
std::filesystem::path WriteTextPlyMesh(
    const std::string& file_name,
    const std::vector<std::string>& properties,
    const std::vector<std::string>& vertex_lines,
    const std::vector<std::string>& face_lines = {},
    const std::vector<std::string>& face_properties = {
        "list uchar int vertex_index"}) {
  const auto test_file = CreateTestDir() / file_name;
  std::ofstream file(test_file);
  file << "ply\n";
  file << "format ascii 1.0\n";
  file << "element vertex " << vertex_lines.size() << "\n";
  for (const auto& property : properties) {
    file << "property " << property << "\n";
  }
  file << "element face " << face_lines.size() << "\n";
  for (const auto& property : face_properties) {
    file << "property " << property << "\n";
  }
  file << "end_header\n";
  for (const auto& vertex_line : vertex_lines) {
    file << vertex_line << "\n";
  }
  for (const auto& face_line : face_lines) {
    file << face_line << "\n";
  }
  return test_file;
}

// Check a mesh vertex or point position.
template <typename Vertex>
void ExpectPositionEq(const Vertex& vertex, float x, float y, float z) {
  EXPECT_EQ(vertex.x, x);
  EXPECT_EQ(vertex.y, y);
  EXPECT_EQ(vertex.z, z);
}

// Check a point normal.
void ExpectNormalEq(const PlyPoint& point, float nx, float ny, float nz) {
  EXPECT_EQ(point.nx, nx);
  EXPECT_EQ(point.ny, ny);
  EXPECT_EQ(point.nz, nz);
}

// Check a mesh vertex or point color.
template <typename Vertex>
void ExpectColorEq(const Vertex& vertex, int r, int g, int b) {
  EXPECT_EQ(vertex.r, r);
  EXPECT_EQ(vertex.g, g);
  EXPECT_EQ(vertex.b, b);
}

TEST(PlyPoint, DefaultConstructor) {
  PlyPoint point;
  ExpectPositionEq(point, 0.0f, 0.0f, 0.0f);
  ExpectNormalEq(point, 0.0f, 0.0f, 0.0f);
  ExpectColorEq(point, 0, 0, 0);
}

TEST(PlyMeshVertex, DefaultConstructor) {
  PlyMeshVertex vertex;
  ExpectPositionEq(vertex, 0.0f, 0.0f, 0.0f);
  ExpectColorEq(vertex, 200, 200, 200);
}

TEST(PlyMeshVertex, ParameterizedConstructor) {
  PlyMeshVertex vertex(1.5f, 2.5f, 3.5f);
  ExpectPositionEq(vertex, 1.5f, 2.5f, 3.5f);
  ExpectColorEq(vertex, 200, 200, 200);
}

TEST(PlyMeshVertex, ColorConstructor) {
  PlyMeshVertex vertex(1.0f, 2.0f, 3.0f, 10, 20, 30);
  ExpectPositionEq(vertex, 1.0f, 2.0f, 3.0f);
  ExpectColorEq(vertex, 10, 20, 30);
}

TEST(PlyMeshFace, DefaultConstructor) {
  PlyMeshFace face;
  EXPECT_EQ(face.vertex_idx1, 0);
  EXPECT_EQ(face.vertex_idx2, 0);
  EXPECT_EQ(face.vertex_idx3, 0);
}

TEST(PlyMeshFace, ParameterizedConstructor) {
  PlyMeshFace face(10, 20, 30);
  EXPECT_EQ(face.vertex_idx1, 10);
  EXPECT_EQ(face.vertex_idx2, 20);
  EXPECT_EQ(face.vertex_idx3, 30);
}

TEST(Ply, RoundTripTextPlyPointsFullData) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "test.ply";

  std::vector<PlyPoint> original_points;

  // Create test points with full data
  for (int i = 0; i < 3; ++i) {
    PlyPoint p;
    p.x = i * 1.0f;
    p.y = i * 2.0f;
    p.z = i * 3.0f;
    p.nx = i * 0.1f;
    p.ny = i * 0.2f;
    p.nz = i * 0.3f;
    p.r = i * 10;
    p.g = i * 20;
    p.b = i * 30;
    original_points.push_back(p);
  }

  WriteTextPlyPoints(test_file, original_points, true, true);

  std::vector<PlyPoint> loaded_points = ReadPly(test_file);

  ASSERT_EQ(loaded_points.size(), original_points.size());

  for (size_t i = 0; i < original_points.size(); ++i) {
    ExpectPositionEq(loaded_points[i],
                     original_points[i].x,
                     original_points[i].y,
                     original_points[i].z);
    ExpectNormalEq(loaded_points[i],
                   original_points[i].nx,
                   original_points[i].ny,
                   original_points[i].nz);
    ExpectColorEq(loaded_points[i],
                  original_points[i].r,
                  original_points[i].g,
                  original_points[i].b);
  }
}

TEST(Ply, RoundTripTextPlyPointsXYZOnly) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "test.ply";

  std::vector<PlyPoint> original_points;

  PlyPoint p;
  p.x = 1.5f;
  p.y = 2.5f;
  p.z = 3.5f;
  p.nx = 0.15f;
  p.ny = 0.25f;
  p.nz = 0.35f;
  p.r = 15;
  p.g = 25;
  p.b = 35;
  original_points.push_back(p);

  WriteTextPlyPoints(test_file, original_points, false, false);

  std::vector<PlyPoint> loaded_points = ReadPly(test_file);

  ASSERT_EQ(loaded_points.size(), 1);
  ExpectPositionEq(loaded_points[0], 1.5f, 2.5f, 3.5f);
  // Normals and colors should be default (0)
  ExpectNormalEq(loaded_points[0], 0.0f, 0.0f, 0.0f);
  ExpectColorEq(loaded_points[0], 0, 0, 0);
}

TEST(Ply, RoundTripBinaryPlyPointsFullData) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "test.ply";

  std::vector<PlyPoint> original_points;

  // Create test points
  for (int i = 0; i < 5; ++i) {
    PlyPoint p;
    p.x = i * 1.5f;
    p.y = i * 2.5f;
    p.z = i * 3.5f;
    p.nx = i * 0.15f;
    p.ny = i * 0.25f;
    p.nz = i * 0.35f;
    p.r = i * 15;
    p.g = i * 25;
    p.b = i * 35;
    original_points.push_back(p);
  }

  WriteBinaryPlyPoints(test_file, original_points, true, true);

  std::vector<PlyPoint> loaded_points = ReadPly(test_file);

  ASSERT_EQ(loaded_points.size(), original_points.size());

  for (size_t i = 0; i < original_points.size(); ++i) {
    ExpectPositionEq(loaded_points[i],
                     original_points[i].x,
                     original_points[i].y,
                     original_points[i].z);
    ExpectNormalEq(loaded_points[i],
                   original_points[i].nx,
                   original_points[i].ny,
                   original_points[i].nz);
    ExpectColorEq(loaded_points[i],
                  original_points[i].r,
                  original_points[i].g,
                  original_points[i].b);
  }
}

TEST(Ply, RoundTripBinaryPlyPointsXYZOnly) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "test.ply";

  std::vector<PlyPoint> original_points;

  PlyPoint p;
  p.x = 10.5f;
  p.y = 20.5f;
  p.z = 30.5f;
  p.nx = 0.15f;
  p.ny = 0.25f;
  p.nz = 0.35f;
  p.r = 15;
  p.g = 25;
  p.b = 35;
  original_points.push_back(p);

  WriteBinaryPlyPoints(test_file, original_points, false, false);

  std::vector<PlyPoint> loaded_points = ReadPly(test_file);

  ASSERT_EQ(loaded_points.size(), 1);
  ExpectPositionEq(loaded_points[0], 10.5f, 20.5f, 30.5f);
  // Normals and colors should be default (0)
  ExpectNormalEq(loaded_points[0], 0.0f, 0.0f, 0.0f);
  ExpectColorEq(loaded_points[0], 0, 0, 0);
}

TEST(Ply, ReadMeshVerticesAsPoints) {
  const auto test_dir = CreateTestDir();
  PlyMesh mesh;
  mesh.vertices.emplace_back(0.0f, 0.0f, 0.0f);
  mesh.vertices.emplace_back(1.0f, 0.0f, 0.0f);
  mesh.vertices.emplace_back(0.0f, 1.0f, 0.0f);
  mesh.faces.emplace_back(0, 1, 2);

  for (const bool binary : {false, true}) {
    SCOPED_TRACE(binary);
    const auto test_file = test_dir / (binary ? "binary.ply" : "text.ply");
    if (binary) {
      WriteBinaryPlyMesh(test_file, PlyTexturedMesh{mesh});
    } else {
      WriteTextPlyMesh(test_file, PlyTexturedMesh{mesh});
    }
    const auto points = ReadPly(test_file);
    ASSERT_EQ(points.size(), mesh.vertices.size());
    for (size_t i = 0; i < mesh.vertices.size(); ++i) {
      ExpectPositionEq(points[i],
                       mesh.vertices[i].x,
                       mesh.vertices[i].y,
                       mesh.vertices[i].z);
    }
  }
}

TEST(Ply, ReadHeaderWithTabsAndRepeatedSpaces) {
  const auto path = CreateTestDir() / "whitespace.ply";
  {
    std::ofstream file(path);
    file << "ply\nformat  ascii\t1.0\nelement\tvertex 3\n"
         << "property\tfloat  x\nproperty float\ty\nproperty  float z\n"
         << "property\tuchar\tred\nproperty uchar green\nproperty uchar blue\n"
         << "element\tface 1\nproperty list  uchar int vertex_indices\n"
         << "end_header\n"
         << "0 0 0 10 20 30\n1 0 0 10 20 30\n0 1 0 10 20 30\n3 0 1 2\n";
  }
  const auto points = ReadPly(path);
  ASSERT_EQ(points.size(), 3);
  ExpectPositionEq(points[1], 1, 0, 0);
  ExpectColorEq(points[1], 10, 20, 30);
  EXPECT_TRUE(HasPlyMeshFaces(path));
  const auto mesh = ReadPlyMesh(path).mesh;
  ASSERT_EQ(mesh.vertices.size(), 3);
  ExpectPositionEq(mesh.vertices[1], 1, 0, 0);
  ExpectColorEq(mesh.vertices[1], 10, 20, 30);
  ASSERT_EQ(mesh.faces.size(), 1);
}

TEST(Ply, ReadTextZeroVerticesIgnoresFollowingElements) {
  const auto test_file = CreateTestDir() / "empty.ply";
  std::ofstream file(test_file);
  file << "ply\nformat ascii 1.0\nelement vertex 0\n"
          "property float x\nproperty float y\nproperty float z\n"
          "element color 1\nproperty uchar red\nproperty uchar green\n"
          "property uchar blue\nend_header\n1 2 3\n";
  file.close();
  EXPECT_TRUE(ReadPly(test_file).empty());
}

TEST(Ply, ReadTextTruncatedVertices) {
  const auto test_file = CreateTestDir() / "truncated.ply";
  std::ofstream file(test_file);
  file << "ply\nformat ascii 1.0\nelement vertex 2\n"
          "property float x\nproperty float y\nproperty float z\n"
          "end_header\n1 2 3\n";
  file.close();
  EXPECT_THROW(ReadPly(test_file), std::invalid_argument);
}

TEST(Ply, RoundTripTextPlyMesh) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "mesh.ply";

  PlyMesh original_mesh;
  original_mesh.vertices.emplace_back(0.0f, 0.0f, 0.0f);
  original_mesh.vertices.emplace_back(1.0f, 0.0f, 0.0f);
  original_mesh.vertices.emplace_back(0.0f, 1.0f, 0.0f);
  original_mesh.vertices.emplace_back(1.0f, 1.0f, 1.0f);

  original_mesh.faces.emplace_back(0, 1, 2);
  original_mesh.faces.emplace_back(1, 3, 2);

  WriteTextPlyMesh(test_file, PlyTexturedMesh{original_mesh});

  PlyMesh loaded_mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(loaded_mesh.vertices.size(), original_mesh.vertices.size());
  ASSERT_EQ(loaded_mesh.faces.size(), original_mesh.faces.size());

  for (size_t i = 0; i < original_mesh.vertices.size(); ++i) {
    ExpectPositionEq(loaded_mesh.vertices[i],
                     original_mesh.vertices[i].x,
                     original_mesh.vertices[i].y,
                     original_mesh.vertices[i].z);
    // No colors in file, should get defaults.
    ExpectColorEq(loaded_mesh.vertices[i], 200, 200, 200);
  }

  for (size_t i = 0; i < original_mesh.faces.size(); ++i) {
    EXPECT_EQ(loaded_mesh.faces[i].vertex_idx1,
              original_mesh.faces[i].vertex_idx1);
    EXPECT_EQ(loaded_mesh.faces[i].vertex_idx2,
              original_mesh.faces[i].vertex_idx2);
    EXPECT_EQ(loaded_mesh.faces[i].vertex_idx3,
              original_mesh.faces[i].vertex_idx3);
  }
}

TEST(Ply, RoundTripBinaryPlyMesh) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "mesh.ply";

  PlyMesh original_mesh;
  original_mesh.vertices.emplace_back(0.0f, 0.0f, 0.0f);
  original_mesh.vertices.emplace_back(1.0f, 0.0f, 0.0f);
  original_mesh.vertices.emplace_back(0.0f, 1.0f, 0.0f);
  original_mesh.vertices.emplace_back(1.0f, 1.0f, 1.0f);

  original_mesh.faces.emplace_back(0, 1, 2);
  original_mesh.faces.emplace_back(1, 3, 2);

  WriteBinaryPlyMesh(test_file, PlyTexturedMesh{original_mesh});

  PlyMesh loaded_mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(loaded_mesh.vertices.size(), original_mesh.vertices.size());
  ASSERT_EQ(loaded_mesh.faces.size(), original_mesh.faces.size());

  for (size_t i = 0; i < original_mesh.vertices.size(); ++i) {
    ExpectPositionEq(loaded_mesh.vertices[i],
                     original_mesh.vertices[i].x,
                     original_mesh.vertices[i].y,
                     original_mesh.vertices[i].z);
    // No colors in file, should get defaults.
    ExpectColorEq(loaded_mesh.vertices[i], 200, 200, 200);
  }

  for (size_t i = 0; i < original_mesh.faces.size(); ++i) {
    EXPECT_EQ(loaded_mesh.faces[i].vertex_idx1,
              original_mesh.faces[i].vertex_idx1);
    EXPECT_EQ(loaded_mesh.faces[i].vertex_idx2,
              original_mesh.faces[i].vertex_idx2);
    EXPECT_EQ(loaded_mesh.faces[i].vertex_idx3,
              original_mesh.faces[i].vertex_idx3);
  }
}

PlyTexturedMesh CreateTestTexturedMesh() {
  PlyTexturedMesh textured_mesh;
  textured_mesh.texture_file = "texture.png";

  textured_mesh.mesh.vertices.emplace_back(0.0f, 0.0f, 0.0f);
  textured_mesh.mesh.vertices.emplace_back(1.0f, 0.0f, 0.0f);
  textured_mesh.mesh.vertices.emplace_back(0.0f, 1.0f, 0.0f);
  textured_mesh.mesh.vertices.emplace_back(1.0f, 1.0f, 1.0f);

  textured_mesh.mesh.faces.emplace_back(0, 1, 2);
  textured_mesh.mesh.faces.emplace_back(1, 3, 2);

  // 6 UV floats per face (u1,v1, u2,v2, u3,v3)
  // Face 0
  textured_mesh.face_uvs.push_back(0.0f);
  textured_mesh.face_uvs.push_back(0.0f);
  textured_mesh.face_uvs.push_back(1.0f);
  textured_mesh.face_uvs.push_back(0.0f);
  textured_mesh.face_uvs.push_back(0.0f);
  textured_mesh.face_uvs.push_back(1.0f);
  // Face 1
  textured_mesh.face_uvs.push_back(0.5f);
  textured_mesh.face_uvs.push_back(0.5f);
  textured_mesh.face_uvs.push_back(1.0f);
  textured_mesh.face_uvs.push_back(1.0f);
  textured_mesh.face_uvs.push_back(0.25f);
  textured_mesh.face_uvs.push_back(0.75f);

  return textured_mesh;
}

void VerifyTexturedMesh(const PlyTexturedMesh& loaded,
                        const PlyTexturedMesh& original) {
  EXPECT_EQ(loaded.texture_file, original.texture_file);

  ASSERT_EQ(loaded.mesh.vertices.size(), original.mesh.vertices.size());
  ASSERT_EQ(loaded.mesh.faces.size(), original.mesh.faces.size());
  ASSERT_EQ(loaded.face_uvs.size(), original.face_uvs.size());

  for (size_t i = 0; i < original.mesh.vertices.size(); ++i) {
    ExpectPositionEq(loaded.mesh.vertices[i],
                     original.mesh.vertices[i].x,
                     original.mesh.vertices[i].y,
                     original.mesh.vertices[i].z);
  }

  for (size_t i = 0; i < original.mesh.faces.size(); ++i) {
    EXPECT_EQ(loaded.mesh.faces[i].vertex_idx1,
              original.mesh.faces[i].vertex_idx1);
    EXPECT_EQ(loaded.mesh.faces[i].vertex_idx2,
              original.mesh.faces[i].vertex_idx2);
    EXPECT_EQ(loaded.mesh.faces[i].vertex_idx3,
              original.mesh.faces[i].vertex_idx3);
  }

  for (size_t i = 0; i < original.face_uvs.size(); ++i) {
    EXPECT_EQ(loaded.face_uvs[i], original.face_uvs[i]);
  }
}

TEST(Ply, RoundTripTextTexturedPlyMesh) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "textured_mesh.ply";

  PlyTexturedMesh original = CreateTestTexturedMesh();
  WriteTextPlyMesh(test_file, original);
  PlyTexturedMesh loaded = ReadPlyMesh(test_file);
  VerifyTexturedMesh(loaded, original);
}

TEST(Ply, RoundTripBinaryTexturedPlyMesh) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "textured_mesh.ply";

  PlyTexturedMesh original = CreateTestTexturedMesh();
  WriteBinaryPlyMesh(test_file, original);
  PlyTexturedMesh loaded = ReadPlyMesh(test_file);
  VerifyTexturedMesh(loaded, original);
}

TEST(Ply, RejectTruncatedBinaryTextureCoordinates) {
  PlyTexturedMesh original = CreateTestTexturedMesh();
  original.texture_file.clear();
  constexpr size_t kFaceIndexBytes = sizeof(uint8_t) + 3 * sizeof(int32_t);
  constexpr size_t kFaceTexcoordBytes = sizeof(uint8_t) + 6 * sizeof(float);
  constexpr size_t kFaceBytes = kFaceIndexBytes + kFaceTexcoordBytes;

  for (const std::string format :
       {"binary_little_endian", "binary_big_endian"}) {
    SCOPED_TRACE(format);
    const auto path = WriteBinaryPlyMesh(
        "truncated.ply",
        format,
        original.mesh.vertices.size(),
        {"float x", "float y", "float z"},
        [&](const auto& Write) {
          for (const auto& vertex : original.mesh.vertices) {
            Write(vertex.x);
            Write(vertex.y);
            Write(vertex.z);
          }
        },
        {{0, 1, 2}, {1, 3, 2}},
        "int",
        original.face_uvs);
    VerifyTexturedMesh(ReadPlyMesh(path), original);

    std::ifstream input(path, std::ios::binary);
    const std::vector<char> bytes(std::istreambuf_iterator<char>{input}, {});
    input.close();
    ASSERT_GE(bytes.size(), original.mesh.faces.size() * kFaceBytes);

    for (size_t face = 0; face < original.mesh.faces.size(); ++face) {
      SCOPED_TRACE(face);
      const size_t uv_offset =
          bytes.size() - (original.mesh.faces.size() - face) * kFaceBytes +
          kFaceIndexBytes;
      // Keep zero through 24 bytes: omit the count, or truncate any UV float.
      for (size_t length = 0; length < kFaceTexcoordBytes; ++length) {
        SCOPED_TRACE(length);
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), uv_offset + length);
        output.close();
        ASSERT_TRUE(output.good());

        const std::string expected_message =
            (length == 0 ? "Missing texture coordinate count at face "
                         : "Unexpected end of texture coordinates at face ") +
            std::to_string(face);
        try {
          ReadPlyMesh(path);
          FAIL() << "Expected rejection of truncated texture coordinates";
        } catch (const std::invalid_argument& error) {
          EXPECT_NE(std::string(error.what()).find(expected_message),
                    std::string::npos);
        }
      }
    }
  }
}

TEST(Ply, ReadBinaryPlyMeshWithExtraFaceProperties) {
  PlyTexturedMesh original = CreateTestTexturedMesh();
  original.texture_file.clear();
  original.face_uvs.clear();
  const auto path = WriteBinaryFaceLayoutMesh(
      "extra_faces.ply",
      /*little_endian=*/true,
      original,
      "property list uchar int vertex_indices\n"
      "property list uchar int neighbor_indices\n"
      "property uchar material_index\n",
      [&](const auto& Write) {
        for (size_t i = 0; i < original.mesh.faces.size(); ++i) {
          const auto& face = original.mesh.faces[i];
          Write(uint8_t(3));
          Write(static_cast<int32_t>(face.vertex_idx1));
          Write(static_cast<int32_t>(face.vertex_idx2));
          Write(static_cast<int32_t>(face.vertex_idx3));
          Write(uint8_t(i == 0 ? 3 : 2));
          Write(int32_t(0));
          Write(int32_t(i == 0 ? 2 : 1));
          if (i == 0) {
            Write(int32_t(3));
          }
          Write(uint8_t(i == 0 ? 7 : 2));
        }
      });
  VerifyTexturedMesh(ReadPlyMesh(path), original);
}

TEST(Ply, ReadTextPlyMeshPrefersFirstNamedFaceIndexList) {
  const auto path = WriteTextPlyMesh("ordered_faces.ply",
                                     {"float x", "float y", "float z"},
                                     {"0 0 0", "1 0 0", "0 1 0", "1 1 0"},
                                     {"3 0 2 3 3 0 1 2 3 1 2 3 7"},
                                     {"list uchar int neighbor_indices",
                                      "list uchar int vertex_indices",
                                      "list uchar int vertex_index",
                                      "uchar material_index"});

  const auto mesh = ReadPlyMesh(path).mesh;
  ASSERT_EQ(mesh.faces.size(), 1);
  EXPECT_EQ(mesh.faces[0].vertex_idx1, 0);
  EXPECT_EQ(mesh.faces[0].vertex_idx2, 1);
  EXPECT_EQ(mesh.faces[0].vertex_idx3, 2);
}

TEST(Ply, ReadBinaryPlyMeshWithTexcoordsBeforeCustomFaceIndices) {
  PlyTexturedMesh original = CreateTestTexturedMesh();
  original.texture_file.clear();
  const auto path = WriteBinaryFaceLayoutMesh(
      "ordered_uvs.ply",
      /*little_endian=*/false,
      original,
      "property list ushort double texcoord\n"
      "property list uchar int corners\n",
      [&](const auto& Write) {
        for (size_t i = 0; i < original.mesh.faces.size(); ++i) {
          Write(uint16_t(6));
          for (size_t j = 0; j < 6; ++j) {
            Write(static_cast<double>(original.face_uvs[6 * i + j]));
          }
          const auto& face = original.mesh.faces[i];
          Write(uint8_t(3));
          Write(static_cast<int32_t>(face.vertex_idx1));
          Write(static_cast<int32_t>(face.vertex_idx2));
          Write(static_cast<int32_t>(face.vertex_idx3));
        }
      });
  VerifyTexturedMesh(ReadPlyMesh(path), original);
}

TEST(Ply, ReadTextPlyMeshWithZeroFacesAndNoIndexList) {
  const auto path = WriteTextPlyMesh("zero_faces.ply",
                                     {"float x", "float y", "float z"},
                                     {"0 0 0"},
                                     {},
                                     {"uchar material_index"});
  const auto mesh = ReadPlyMesh(path).mesh;
  EXPECT_EQ(mesh.vertices.size(), 1);
  EXPECT_TRUE(mesh.faces.empty());
}

TEST(Ply, ReadPlyMeshWithoutTexcoords) {
  const auto test_dir = CreateTestDir();
  const auto test_file = test_dir / "mesh.ply";

  // Write a plain mesh (no texcoords) and read it with ReadPlyMesh.
  PlyMesh plain_mesh;
  plain_mesh.vertices.emplace_back(0.0f, 0.0f, 0.0f);
  plain_mesh.vertices.emplace_back(1.0f, 0.0f, 0.0f);
  plain_mesh.vertices.emplace_back(0.0f, 1.0f, 0.0f);
  plain_mesh.faces.emplace_back(0, 1, 2);

  WriteTextPlyMesh(test_file, PlyTexturedMesh{plain_mesh});
  PlyTexturedMesh loaded = ReadPlyMesh(test_file);

  ASSERT_EQ(loaded.mesh.vertices.size(), 3);
  ASSERT_EQ(loaded.mesh.faces.size(), 1);
  EXPECT_TRUE(loaded.face_uvs.empty());
  EXPECT_TRUE(loaded.texture_file.empty());
}

TEST(Ply, ReadTextPlyMeshWithVertexColors) {
  const auto test_file =
      WriteTextPlyMesh("mesh_colors.ply",
                       {"float x",
                        "float y",
                        "float z",
                        "uchar red",
                        "uchar green",
                        "uchar blue"},
                       {"0 0 0 255 0 0", "1 0 0 0 255 0", "0 1 0 0 0 255"},
                       {"3 0 1 2"});

  PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 3);
  ASSERT_EQ(mesh.faces.size(), 1);

  ExpectColorEq(mesh.vertices[0], 255, 0, 0);
  ExpectColorEq(mesh.vertices[1], 0, 255, 0);
  ExpectColorEq(mesh.vertices[2], 0, 0, 255);

  EXPECT_EQ(mesh.faces[0].vertex_idx1, 0);
  EXPECT_EQ(mesh.faces[0].vertex_idx2, 1);
  EXPECT_EQ(mesh.faces[0].vertex_idx3, 2);
}

TEST(Ply, ReadBinaryPlyMeshWithVertexColors) {
  const auto test_file = WriteBinaryPlyMesh("mesh_colors_bin.ply",
                                            "binary_little_endian",
                                            3,
                                            {"float x",
                                             "float y",
                                             "float z",
                                             "uchar red",
                                             "uchar green",
                                             "uchar blue"},
                                            [](const auto& Write) {
                                              Write(1.0f);
                                              Write(2.0f);
                                              Write(3.0f);
                                              Write(uint8_t(100));
                                              Write(uint8_t(150));
                                              Write(uint8_t(200));
                                              Write(4.0f);
                                              Write(5.0f);
                                              Write(6.0f);
                                              Write(uint8_t(10));
                                              Write(uint8_t(20));
                                              Write(uint8_t(30));
                                              Write(7.0f);
                                              Write(8.0f);
                                              Write(9.0f);
                                              Write(uint8_t(50));
                                              Write(uint8_t(60));
                                              Write(uint8_t(70));
                                            },
                                            {{0, 1, 2}});

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 3);
  ASSERT_EQ(mesh.faces.size(), 1);

  ExpectPositionEq(mesh.vertices[0], 1.0f, 2.0f, 3.0f);
  ExpectColorEq(mesh.vertices[0], 100, 150, 200);

  ExpectPositionEq(mesh.vertices[1], 4.0f, 5.0f, 6.0f);
  ExpectColorEq(mesh.vertices[1], 10, 20, 30);

  ExpectPositionEq(mesh.vertices[2], 7.0f, 8.0f, 9.0f);
  ExpectColorEq(mesh.vertices[2], 50, 60, 70);
}

TEST(Ply, ReadTextPlyMeshWithExtraProperties) {
  // Normals should be skipped.
  const auto test_file = WriteTextPlyMesh("mesh_extra.ply",
                                          {"float x",
                                           "float y",
                                           "float z",
                                           "float nx",
                                           "float ny",
                                           "float nz",
                                           "uchar red",
                                           "uchar green",
                                           "uchar blue"},
                                          {"1 2 3 0.1 0.2 0.3 255 128 64",
                                           "4 5 6 0.4 0.5 0.6 32 64 96",
                                           "7 8 9 0.7 0.8 0.9 10 20 30"},
                                          {"3 0 1 2"});

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 3);

  // Positions should be read correctly.
  ExpectPositionEq(mesh.vertices[0], 1.0f, 2.0f, 3.0f);
  ExpectPositionEq(mesh.vertices[1], 4.0f, 5.0f, 6.0f);
  ExpectPositionEq(mesh.vertices[2], 7.0f, 8.0f, 9.0f);

  // Colors should be read correctly despite extra normal properties.
  ExpectColorEq(mesh.vertices[0], 255, 128, 64);
  ExpectColorEq(mesh.vertices[1], 32, 64, 96);
  ExpectColorEq(mesh.vertices[2], 10, 20, 30);
}

TEST(Ply, ReadBinaryPlyMeshWithExtraProperties) {
  const auto test_file = WriteBinaryPlyMesh("mesh_extra_bin.ply",
                                            "binary_little_endian",
                                            3,
                                            {"float x",
                                             "float y",
                                             "float z",
                                             "float nx",
                                             "float ny",
                                             "float nz",
                                             "uchar red",
                                             "uchar green",
                                             "uchar blue"},
                                            [](const auto& Write) {
                                              Write(1.0f);
                                              Write(2.0f);
                                              Write(3.0f);
                                              Write(0.1f);
                                              Write(0.2f);
                                              Write(0.3f);
                                              Write(uint8_t(255));
                                              Write(uint8_t(128));
                                              Write(uint8_t(64));
                                              Write(4.0f);
                                              Write(5.0f);
                                              Write(6.0f);
                                              Write(0.4f);
                                              Write(0.5f);
                                              Write(0.6f);
                                              Write(uint8_t(32));
                                              Write(uint8_t(64));
                                              Write(uint8_t(96));
                                              Write(7.0f);
                                              Write(8.0f);
                                              Write(9.0f);
                                              Write(0.7f);
                                              Write(0.8f);
                                              Write(0.9f);
                                              Write(uint8_t(10));
                                              Write(uint8_t(20));
                                              Write(uint8_t(30));
                                            },
                                            {{0, 1, 2}});

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 3);

  ExpectPositionEq(mesh.vertices[0], 1.0f, 2.0f, 3.0f);
  ExpectColorEq(mesh.vertices[0], 255, 128, 64);

  ExpectPositionEq(mesh.vertices[1], 4.0f, 5.0f, 6.0f);
  ExpectColorEq(mesh.vertices[1], 32, 64, 96);

  ExpectPositionEq(mesh.vertices[2], 7.0f, 8.0f, 9.0f);
  ExpectColorEq(mesh.vertices[2], 10, 20, 30);
}

TEST(Ply, ReadBinaryPlyMeshWithIntegerCoordinates) {
  const auto test_file = WriteBinaryPlyMesh("mesh_integer_coords.ply",
                                            "binary_little_endian",
                                            2,
                                            {"short x", "ushort y", "int z"},
                                            [](const auto& Write) {
                                              Write(int16_t(-2));
                                              Write(uint16_t(400));
                                              Write(int32_t(100000));
                                              Write(int16_t(30000));
                                              Write(uint16_t(50000));
                                              Write(int32_t(-500000));
                                            });

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 2);
  ExpectPositionEq(mesh.vertices[0], -2.0f, 400.0f, 100000.0f);
  ExpectPositionEq(mesh.vertices[1], 30000.0f, 50000.0f, -500000.0f);
}

TEST(Ply, ReadBinaryPlyMeshWithDoubleCoordinates) {
  const auto test_file =
      WriteBinaryPlyMesh("mesh_double_coords.ply",
                         "binary_little_endian",
                         2,
                         {"double x", "double y", "double z"},
                         [](const auto& Write) {
                           Write(1.5);
                           Write(-2.25);
                           Write(100000.0);
                           Write(-0.5);
                           Write(0.0);
                           Write(-30000.0);
                         });

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 2);
  ExpectPositionEq(mesh.vertices[0], 1.5f, -2.25f, 100000.0f);
  ExpectPositionEq(mesh.vertices[1], -0.5f, 0.0f, -30000.0f);
}

TEST(Ply, ReadBinaryPlyMeshWith8And32BitCoordinates) {
  const auto test_file = WriteBinaryPlyMesh("mesh_small_coords.ply",
                                            "binary_little_endian",
                                            2,
                                            {"char x", "uchar y", "uint z"},
                                            [](const auto& Write) {
                                              Write(int8_t(-100));
                                              Write(uint8_t(0));
                                              Write(uint32_t(12345678));
                                              Write(int8_t(100));
                                              Write(uint8_t(255));
                                              Write(uint32_t(100));
                                            });

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 2);
  ExpectPositionEq(mesh.vertices[0], -100.0f, 0.0f, 12345678.0f);
  ExpectPositionEq(mesh.vertices[1], 100.0f, 255.0f, 100.0f);
}

TEST(Ply, ReadBinaryPlyMeshWithBigEndianIntegerCoordinates) {
  const auto test_file = WriteBinaryPlyMesh("mesh_big_endian_coords.ply",
                                            "binary_big_endian",
                                            2,
                                            {"short x", "int y", "float z"},
                                            [](const auto& Write) {
                                              Write(int16_t(-300));
                                              Write(int32_t(-500000));
                                              Write(1.5f);
                                              Write(int16_t(30000));
                                              Write(int32_t(500000));
                                              Write(-2.5f);
                                            });

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 2);
  ExpectPositionEq(mesh.vertices[0], -300.0f, -500000.0f, 1.5f);
  ExpectPositionEq(mesh.vertices[1], 30000.0f, 500000.0f, -2.5f);
}

TEST(Ply, ReadBinaryPlyMeshWithMixedColorTypes) {
  const auto test_file = WriteBinaryPlyMesh("mesh_mixed_colors.ply",
                                            "binary_little_endian",
                                            2,
                                            {"float x",
                                             "float y",
                                             "float z",
                                             "uchar red",
                                             "ushort green",
                                             "float blue"},
                                            [](const auto& Write) {
                                              Write(1.0f);
                                              Write(2.0f);
                                              Write(3.0f);
                                              Write(uint8_t(200));
                                              Write(uint16_t(100));
                                              Write(1.0f);
                                              Write(4.0f);
                                              Write(5.0f);
                                              Write(6.0f);
                                              Write(uint8_t(10));
                                              Write(uint16_t(300));
                                              Write(0.5f);
                                            });

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 2);
  // Out-of-range integer channels clamp to 255; 0-1 float channels scale.
  ExpectColorEq(mesh.vertices[0], 200, 100, 255);
  ExpectColorEq(mesh.vertices[1], 10, 255, 127);
}

TEST(Ply, ReadBinaryPlyMeshUshortFaceIndices) {
  // Index 32768 does not fit into a signed 16-bit integer.
  static constexpr size_t kNumVertices = 40001;
  const std::vector<std::array<uint16_t, 3>> faces = {{0, 32768, 40000}};
  const auto path = WriteBinaryPlyMesh(
      "mesh_ushort_indices.ply",
      "binary_little_endian",
      kNumVertices,
      {"float x", "float y", "float z"},
      [](const auto& Write) {
        for (size_t i = 0; i < kNumVertices; ++i) {
          Write(0.0f);
          Write(0.0f);
          Write(0.0f);
        }
      },
      faces,
      "ushort");

  const auto mesh = ReadPlyMesh(path).mesh;
  ASSERT_EQ(mesh.vertices.size(), kNumVertices);
  ASSERT_EQ(mesh.faces.size(), 1);
  EXPECT_EQ(mesh.faces[0].vertex_idx1, 0);
  EXPECT_EQ(mesh.faces[0].vertex_idx2, 32768);
  EXPECT_EQ(mesh.faces[0].vertex_idx3, 40000);
}

TEST(Ply, ReadTextPlyMeshWithFloatColors) {
  const auto test_file =
      WriteTextPlyMesh("mesh_float_colors.ply",
                       {"float x",
                        "float y",
                        "float z",
                        "float red",
                        "float green",
                        "float blue"},
                       {"0 0 0 1.0 0.5 0.0", "1 0 0 0.0 1.0 0.25"});

  const PlyMesh mesh = ReadPlyMesh(test_file).mesh;

  ASSERT_EQ(mesh.vertices.size(), 2);
  ExpectColorEq(mesh.vertices[0], 255, 127, 0);
  ExpectColorEq(mesh.vertices[1], 0, 255, 63);
}

TEST(Ply, HasPlyMeshFacesWithMesh) {
  const auto test_file = CreateTestDir() / "mesh.ply";

  PlyMesh mesh;
  mesh.vertices.emplace_back(0.0f, 0.0f, 0.0f);
  mesh.vertices.emplace_back(1.0f, 0.0f, 0.0f);
  mesh.vertices.emplace_back(0.0f, 1.0f, 0.0f);
  mesh.faces.emplace_back(0, 1, 2);

  WriteTextPlyMesh(test_file, PlyTexturedMesh{mesh});
  EXPECT_TRUE(HasPlyMeshFaces(test_file));
}

TEST(Ply, HasPlyMeshFacesWithPointCloud) {
  const auto test_file = CreateTestDir() / "points.ply";

  std::vector<PlyPoint> points;
  points.emplace_back();

  WriteTextPlyPoints(test_file, points, false, false);
  EXPECT_FALSE(HasPlyMeshFaces(test_file));
}

TEST(Ply, HasPlyMeshFacesWithZeroFaces) {
  const auto test_file = CreateTestDir() / "mesh_no_faces.ply";

  PlyMesh mesh;
  WriteTextPlyMesh(test_file, PlyTexturedMesh{mesh});

  EXPECT_FALSE(HasPlyMeshFaces(test_file));
}

}  // namespace
}  // namespace colmap
