// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/qt_utils.h"

#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <QDir>
#include <QString>
#include <filesystem>
#include <string>

#include <gtest/gtest.h>

namespace colmap {
namespace {

// The names are UTF-16 escapes to be independent of the source and execution
// character sets. No single Windows code page can represent all of them, so at
// least one of them fails if a path is converted via the active code page.
class PathConversionTest : public ::testing::TestWithParam<std::u16string> {};

TEST_P(PathConversionTest, RoundTrip) {
  const QString str = QString::fromStdU16String(u"parent/" + GetParam());
  const std::filesystem::path path = QStringToPath(str);
  EXPECT_EQ(path.u16string(), str.toStdU16String());
  EXPECT_EQ(PathToQString(path), str);
}

TEST_P(PathConversionTest, RefersToSameDirectory) {
  const std::filesystem::path test_dir = CreateTestDir();
  const std::filesystem::path path =
      test_dir / std::filesystem::path(GetParam());

  // A directory created through Qt must exist for the filesystem library.
  ASSERT_TRUE(QDir(PathToQString(test_dir))
                  .mkdir(QString::fromStdU16String(GetParam())));
  EXPECT_TRUE(ExistsDir(path));
  EXPECT_TRUE(ExistsDir(QStringToPath(PathToQString(path))));
}

INSTANTIATE_TEST_SUITE_P(
    QtUtils,
    PathConversionTest,
    ::testing::Values(u"ascii with spaces",
                      u"tri\u00E9s",                // Latin
                      u"\u8CC7\u6599\u593E",        // Chinese
                      u"\u0434\u0430\u043D\u043D",  // Cyrillic
                      u"\U0001F4F7"));              // Surrogate pair

TEST(PathConversion, Empty) {
  EXPECT_TRUE(QStringToPath(QString()).empty());
  EXPECT_TRUE(PathToQString(std::filesystem::path()).isEmpty());
}

}  // namespace
}  // namespace colmap
