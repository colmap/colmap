// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/hash_containers.h"

#include <QtCore>
#include <QtWidgets>
#include <filesystem>
#include <functional>
#include <string_view>

namespace colmap {

enum class BundleAdjustmentBackend;
struct AraelBundleAdjustmentOptions;

class OptionsWidget : public QWidget {
 public:
  explicit OptionsWidget(QWidget* parent);

  void AddOptionRow(const std::string& label_text,
                    QWidget* widget,
                    void* option);
  void AddWidgetRow(const std::string& label_text, QWidget* widget);
  void AddLayoutRow(const std::string& label_text, QLayout* layout);

  QSpinBox* AddOptionInt(int* option,
                         const std::string& label_text,
                         int min = 0,
                         int max = static_cast<int>(1e7));
  // Like AddOptionInt, but for options whose "unlimited" sentinel
  // (std::numeric_limits<int>::max()) is shown and edited as -1, displayed as
  // "unlimited". A plain QSpinBox capped at INT_MAX overflows when stepped, so
  // the editable range is capped below INT_MAX.
  QSpinBox* AddOptionIntUnlimited(int* option,
                                  const std::string& label_text,
                                  int max = static_cast<int>(2e9));
  QDoubleSpinBox* AddOptionDouble(double* option,
                                  const std::string& label_text,
                                  double min = 0,
                                  double max = 1e7,
                                  double step = 0.01,
                                  int decimals = 2);
  QDoubleSpinBox* AddOptionDoubleLog(double* option,
                                     const std::string& label_text,
                                     double min = 0,
                                     double max = 1e7,
                                     double step = 0.01,
                                     int decimals = 2);
  QCheckBox* AddOptionBool(bool* option, const std::string& label_text);
  // Adds a combo box for an enum whose values are contiguous starting at 0.
  template <typename EnumType, typename StringsContainer>
  QComboBox* AddOptionEnum(EnumType* option,
                           const std::string& label_text,
                           const StringsContainer& names) {
    QComboBox* combo = new QComboBox(this);
    for (const std::string_view name : names) {
      combo->addItem(QString::fromUtf8(name.data(), name.size()));
    }
    combo->setCurrentIndex(static_cast<int>(*option));
    AddOptionRow(label_text, combo, option);
    options_enum_.emplace_back(
        [combo, option]() {
          combo->setCurrentIndex(static_cast<int>(*option));
        },
        [combo, option]() {
          *option = static_cast<EnumType>(combo->currentIndex());
        });
    return combo;
  }
  // Adds a combo box for some of an enum's values. An option set to a value
  // that is not among them is left as it is unless the user picks one.
  template <typename EnumType>
  QComboBox* AddOptionEnum(EnumType* option,
                           const std::string& label_text,
                           const std::vector<EnumType>& values,
                           std::string_view (*to_string)(EnumType)) {
    QComboBox* combo = new QComboBox(this);
    for (const EnumType value : values) {
      const std::string_view name = to_string(value);
      combo->addItem(QString::fromUtf8(name.data(), name.size()),
                     static_cast<int>(value));
    }
    const auto read = [combo, option]() {
      combo->setCurrentIndex(combo->findData(static_cast<int>(*option)));
    };
    read();
    AddOptionRow(label_text, combo, option);
    options_enum_.emplace_back(read, [combo, option]() {
      if (combo->currentIndex() >= 0) {
        *option = static_cast<EnumType>(combo->currentData().toInt());
      }
    });
    return combo;
  }
  // Adds a combo box for the bundle adjustment backends of this build, or
  // returns nullptr if Ceres is the only one.
  QComboBox* AddOptionBundleAdjustmentBackend(BundleAdjustmentBackend* option,
                                              const std::string& label_text);
  // Adds the GPU options of the arael backend: the runtime, among those with
  // a GPU in this machine, and the index.
  void AddOptionAraelGpu(AraelBundleAdjustmentOptions* options);
  // Shows the rows of `options` only while one of the combo boxes, which
  // AddOptionBundleAdjustmentBackend added, has `backend` selected.
  void ShowOptionsWithBackend(BundleAdjustmentBackend backend,
                              const std::vector<QComboBox*>& backend_combos,
                              const std::vector<void*>& options);
  QLineEdit* AddOptionText(std::string* option, const std::string& label_text);
  QLineEdit* AddOptionFilePath(std::filesystem::path* option,
                               const std::string& label_text);
  QLineEdit* AddOptionDirPath(std::filesystem::path* option,
                              const std::string& label_text);

  void AddSpacer();
  void AddSection(const std::string& title);

  void ReadOptions();
  void WriteOptions();

 protected:
  void showEvent(QShowEvent* event);
  void closeEvent(QCloseEvent* event);
  void hideEvent(QHideEvent* event);

  void ShowOption(void* option);
  void HideOption(void* option);

  void ShowWidget(QWidget* option);
  void HideWidget(QWidget* option);

  void ShowLayout(QLayout* option);
  void HideLayout(QLayout* option);

  QGridLayout* grid_layout_;

  NodeHashMap<void*, std::pair<QLabel*, QWidget*>> option_rows_;
  NodeHashMap<QWidget*, std::pair<QLabel*, QWidget*>> widget_rows_;
  NodeHashMap<QLayout*, std::pair<QLabel*, QWidget*>> layout_rows_;

  std::vector<std::pair<QSpinBox*, int*>> options_int_;
  std::vector<std::pair<QSpinBox*, int*>> options_int_unlimited_;
  std::vector<std::pair<QDoubleSpinBox*, double*>> options_double_;
  std::vector<std::pair<QDoubleSpinBox*, double*>> options_double_log_;
  std::vector<std::pair<QCheckBox*, bool*>> options_bool_;
  std::vector<std::pair<std::function<void()>, std::function<void()>>>
      options_enum_;
  std::vector<std::pair<QLineEdit*, std::string*>> options_text_;
  std::vector<std::pair<QLineEdit*, std::filesystem::path*>> options_path_;

 private:
  QLabel* CreateRowLabel(const std::string& label_text);
  QLineEdit* AddOptionPath(std::filesystem::path* option,
                           const std::string& label_text,
                           bool directory);

  template <typename Key>
  static void SetRowVisible(
      NodeHashMap<Key, std::pair<QLabel*, QWidget*>>& rows,
      const Key& key,
      bool visible) {
    auto& row = rows.at(key);
    row.first->setVisible(visible);
    row.second->setVisible(visible);
  }
};

}  // namespace colmap
