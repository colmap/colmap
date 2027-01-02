// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/options_widget.h"

#include "colmap/controllers/global_pipeline.h"
#include "colmap/controllers/incremental_pipeline.h"
#include "colmap/controllers/option_manager.h"
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/ui/bundle_adjustment_widget.h"
#include "colmap/ui/reconstruction_options_widget.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

// Widgets need an application. The offscreen platform needs no display.
void EnsureApplication() {
  static int argc = 1;
  static char name[] = "options_widget_test";
  static char* argv[] = {name, nullptr};
  static const QApplication* app = [] {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    return new QApplication(argc, argv);
  }();
  (void)app;
}

// The number of visible rows with this label. A row stays "not hidden" while
// the window it belongs to is closed.
int NumVisibleRows(const QWidget& widget, const QString& label_text) {
  int num_visible = 0;
  int num_rows = 0;
  for (const QLabel* label : widget.findChildren<QLabel*>()) {
    if (label->text() == label_text) {
      ++num_rows;
      num_visible += label->isHidden() ? 0 : 1;
    }
  }
  EXPECT_GT(num_rows, 0) << label_text.toStdString();
  return num_visible;
}

void ReadAllOptions(QWidget& widget) {
  // OptionsWidget is no Q_OBJECT, so findChildren cannot tell it apart.
  for (QWidget* child : widget.findChildren<QWidget*>()) {
    if (auto* options_widget = dynamic_cast<OptionsWidget*>(child)) {
      options_widget->ReadOptions();
    }
  }
}

// The options of a backend are visible while a combo box has it selected, also
// if the combo box lacks a backend in between.
TEST(OptionsWidget, ShowOptionsWithBackend) {
  EnsureApplication();
  const std::vector<BundleAdjustmentBackend> backends = {
      BundleAdjustmentBackend::CERES, BundleAdjustmentBackend::ARAEL};
  BundleAdjustmentBackend local_backend = BundleAdjustmentBackend::CERES;
  BundleAdjustmentBackend global_backend = BundleAdjustmentBackend::CERES;
  int option = 0;
  int other_option = 0;

  OptionsWidget widget(nullptr);
  QComboBox* local_combo = widget.AddOptionEnum(
      &local_backend, "local", backends, BundleAdjustmentBackendToString);
  QComboBox* global_combo = widget.AddOptionEnum(
      &global_backend, "global", backends, BundleAdjustmentBackendToString);
  widget.AddOptionInt(&option, "option");
  widget.AddOptionInt(&other_option, "other_option");
  widget.ShowOptionsWithBackend(
      BundleAdjustmentBackend::ARAEL, {local_combo, global_combo}, {&option});
  EXPECT_EQ(NumVisibleRows(widget, "option"), 0);

  // The user selects a backend.
  global_combo->setCurrentIndex(1);
  EXPECT_EQ(NumVisibleRows(widget, "option"), 1);
  local_combo->setCurrentIndex(1);
  EXPECT_EQ(NumVisibleRows(widget, "option"), 1);
  global_combo->setCurrentIndex(0);
  EXPECT_EQ(NumVisibleRows(widget, "option"), 1);
  local_combo->setCurrentIndex(0);
  EXPECT_EQ(NumVisibleRows(widget, "option"), 0);

  // A project is loaded.
  global_backend = BundleAdjustmentBackend::ARAEL;
  widget.ReadOptions();
  EXPECT_EQ(NumVisibleRows(widget, "option"), 1);
  global_backend = BundleAdjustmentBackend::CERES;
  widget.ReadOptions();
  EXPECT_EQ(NumVisibleRows(widget, "option"), 0);
  EXPECT_EQ(NumVisibleRows(widget, "other_option"), 1);
}

TEST(OptionsWidget, BundleAdjustmentWidgetBackendOptions) {
  EnsureApplication();
  OptionManager options;
  BundleAdjustmentWidget widget(nullptr, &options);
  const auto is_visible = [&](const BundleAdjustmentBackend backend,
                              const QString& label_text) {
    options.bundle_adjustment->backend = backend;
    widget.ReadOptions();
    return NumVisibleRows(widget, label_text) == 1;
  };
#ifdef CASPAR_ENABLED
  const QString caspar_label = "caspar_gpu_index (-1 = auto)";
  EXPECT_FALSE(is_visible(BundleAdjustmentBackend::CERES, caspar_label));
  EXPECT_TRUE(is_visible(BundleAdjustmentBackend::CASPAR, caspar_label));
#endif
  if (IsAraelAvailable()) {
#ifdef CASPAR_ENABLED
    EXPECT_FALSE(is_visible(BundleAdjustmentBackend::ARAEL, caspar_label));
    EXPECT_FALSE(is_visible(BundleAdjustmentBackend::CASPAR, "arael_gpu"));
#endif
    EXPECT_FALSE(is_visible(BundleAdjustmentBackend::CERES, "arael_gpu"));
    EXPECT_TRUE(is_visible(BundleAdjustmentBackend::ARAEL, "arael_gpu"));
  }
}

TEST(OptionsWidget, ReconstructionOptionsWidgetAraelOptions) {
  if (!IsAraelAvailable()) {
    GTEST_SKIP() << "this build has no arael backend (ARAEL_ENABLED)";
  }
  EnsureApplication();
  OptionManager options;
  MapperType mapper_type = MapperType::INCREMENTAL;
  ReconstructionOptionsWidget widget(nullptr, &options, &mapper_type, nullptr);
  EXPECT_EQ(NumVisibleRows(widget, "arael_gpu"), 0);

  // The incremental and the hierarchical mapper have a page each.
  options.mapper->ba_global_backend = BundleAdjustmentBackend::ARAEL;
  ReadAllOptions(widget);
  EXPECT_EQ(NumVisibleRows(widget, "arael_gpu"), 2);

  options.mapper->ba_global_backend = BundleAdjustmentBackend::CERES;
  options.mapper->ba_local_backend = BundleAdjustmentBackend::ARAEL;
  ReadAllOptions(widget);
  EXPECT_EQ(NumVisibleRows(widget, "arael_gpu"), 2);

  options.mapper->ba_local_backend = BundleAdjustmentBackend::CERES;
  ReadAllOptions(widget);
  EXPECT_EQ(NumVisibleRows(widget, "arael_gpu"), 0);

  // The global mapper has one page and one backend.
  EXPECT_EQ(NumVisibleRows(widget, "backend"), 1);
  options.global_mapper->mapper.bundle_adjustment.backend =
      BundleAdjustmentBackend::ARAEL;
  ReadAllOptions(widget);
  EXPECT_EQ(NumVisibleRows(widget, "arael_gpu"), 1);
}

}  // namespace
}  // namespace colmap
