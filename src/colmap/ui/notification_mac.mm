// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/notification.h"
#include "colmap/util/logging.h"

// Some SDK versions emit deprecation warnings from their own Carbon headers.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#import <Foundation/Foundation.h>
#import <UserNotifications/UserNotifications.h>
#pragma clang diagnostic pop

@interface COLMAPNotificationDelegate : NSObject <UNUserNotificationCenterDelegate>
@end

@implementation COLMAPNotificationDelegate
- (void)userNotificationCenter:(UNUserNotificationCenter*)center
       willPresentNotification:(UNNotification*)notification
         withCompletionHandler:(void (^)(UNNotificationPresentationOptions))completionHandler {
  if (@available(macOS 11.0, *)) {
    completionHandler(UNNotificationPresentationOptionBanner |
                      UNNotificationPresentationOptionList);
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    completionHandler(UNNotificationPresentationOptionAlert);
#pragma clang diagnostic pop
  }
}
@end

namespace colmap {

void NotifyTaskFinished(const QString& message) {
  @autoreleasepool {
    NSBundle* bundle = [NSBundle mainBundle];
    if (![[bundle.bundlePath pathExtension] isEqualToString:@"app"] ||
        bundle.bundleIdentifier.length == 0) {
      return;
    }

    NSString* body = [NSString stringWithUTF8String:message.toUtf8().constData()];
    UNUserNotificationCenter* center = [UNUserNotificationCenter currentNotificationCenter];
    // The delegate property is weak. Keep it alive for the process lifetime so
    // notifications are also presented while COLMAP is in the foreground.
    static COLMAPNotificationDelegate* delegate = [[COLMAPNotificationDelegate alloc] init];
    center.delegate = delegate;
    [center requestAuthorizationWithOptions:UNAuthorizationOptionAlert
                          completionHandler:^(BOOL granted, NSError* error) {
                            if (error != nil) {
                              LOG(WARNING) << "Notification authorization failed: "
                                           << error.localizedDescription.UTF8String;
                              return;
                            }
                            if (!granted) {
                              return;
                            }
                            UNMutableNotificationContent* content =
                                [[UNMutableNotificationContent alloc] init];
                            content.title = @"COLMAP";
                            content.body = body;
                            UNNotificationRequest* request =
                                [UNNotificationRequest requestWithIdentifier:NSUUID.UUID.UUIDString
                                                                     content:content
                                                                     trigger:nil];
                            [center addNotificationRequest:request
                                     withCompletionHandler:^(NSError* delivery_error) {
                                       if (delivery_error != nil) {
                                         LOG(WARNING)
                                             << "Could not send notification: "
                                             << delivery_error.localizedDescription.UTF8String;
                                       }
                                     }];
                          }];
  }
}

}  // namespace colmap
