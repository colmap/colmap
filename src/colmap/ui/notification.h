// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <QString>

namespace colmap {

// Notify the user about a finished GUI task. Does nothing outside macOS app
// bundles, or when notification permission has not been granted.
#ifdef __APPLE__
void NotifyTaskFinished(const QString& message);
#else
inline void NotifyTaskFinished(const QString&) {}
#endif

}  // namespace colmap
