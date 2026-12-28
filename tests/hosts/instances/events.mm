// Exercise only the test application's own event queue, without moving the system pointer or activating the app.
#import <AppKit/AppKit.h>
#import <IOKit/hidsystem/IOLLEvent.h>
#include "vg_native.h"
#include <initializer_list>

extern "C" int32_t vg_ext_events(vg_context*, int32_t frame) {
  @autoreleasepool {
    for (NSWindow* window in NSApp.windows) {
      if (![window.title isEqualToString:@"VG"]) continue;
      auto resize = [&](int width, int height) {
        [window setContentSize:[window.contentView convertSizeFromBacking:NSMakeSize(width, height)]];
      };
      if (frame == 0) {
        resize(600, 300);
        [window makeKeyWindow];
        printf("focused=%d\n", int(window.keyWindow));
        for (int flags : {NX_DEVICELSHIFTKEYMASK | int(NSEventModifierFlagShift), 0}) {
          NSEvent* event = [NSEvent keyEventWithType:NSEventTypeFlagsChanged location:NSZeroPoint
              modifierFlags:flags timestamp:0 windowNumber:window.windowNumber context:nil
              characters:@"" charactersIgnoringModifiers:@"" isARepeat:NO keyCode:56];
          [NSApp postEvent:event atStart:NO];
        }
      } else if (frame == 1) {
        resize(300, 600);
        [window resignKeyWindow];
      } else if (frame == 2) {
        [window makeKeyWindow];
      } else {
        [NSApp postEvent:[NSEvent keyEventWithType:NSEventTypeKeyDown location:NSZeroPoint modifierFlags:0
            timestamp:0 windowNumber:window.windowNumber context:nil characters:@"\033"
            charactersIgnoringModifiers:@"\033" isARepeat:NO keyCode:53] atStart:NO];
      }
      return 0;
    }
    return 1;
  }
}
