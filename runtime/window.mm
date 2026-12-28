#include "window_mac.hpp"
#include "backend.hpp"
#include <cmath>
#import <AppKit/AppKit.h>
#import <IOKit/hidsystem/IOLLEvent.h>
#import <QuartzCore/CAMetalLayer.h>

// macOS hardware key code to the virtual keys used by lib/input.vg, including the keypad and F1-F12.
static constexpr unsigned char keys[128] = {
  'A','S','D','F','H','G','Z','X', 'C','V',0,'B','Q','W','E','R',
  'Y','T','1','2','3','4','6','5', 0xbb,'9','7',0xbd,'8','0',0xdd,'O',
  'U',0xdb,'I','P',0x0d,'L','J',0xde, 'K',0xba,0xdc,0xbc,0xbf,'N','M',0xbe,
  9,0x20,0xc0,8,0,0x1b,0x5c,0x5b, 0xa0,0x14,0xa4,0xa2,0xa1,0xa5,0xa3,0,
  0,0x6e,0,0x6a,0,0x6b,0,0x0c, 0,0,0,0x6f,0x0d,0,0x6d,0,
  0,0xbb,0x60,0x61,0x62,0x63,0x64,0x65, 0x66,0x67,0,0x68,0x69,0,0,0,
  0x74,0x75,0x76,0x72,0x77,0x78,0,0x7a, 0,0,0,0,0,0x79,0,0x7b,
  0,0,0x2d,0x24,0x21,0x2e,0x73,0x23, 0x71,0x22,0x70,0x25,0x27,0x28,0x26,0
};

// Read both sides independently. Key-up events may have gone to another application.
static void modifiers(std::array<bool, 256>& down, NSEventModifierFlags flags) {
  down[0xa0] = flags & NX_DEVICELSHIFTKEYMASK;
  down[0xa1] = flags & NX_DEVICERSHIFTKEYMASK;
  down[0xa2] = flags & NX_DEVICELCTLKEYMASK;
  down[0xa3] = flags & NX_DEVICERCTLKEYMASK;
  down[0xa4] = flags & NX_DEVICELALTKEYMASK;
  down[0xa5] = flags & NX_DEVICERALTKEYMASK;
  down[0x5b] = flags & NX_DEVICELCMDKEYMASK;
  down[0x5c] = flags & NX_DEVICERCMDKEYMASK;
  down[0x14] = flags & NSEventModifierFlagCapsLock;
}

struct MacWindow::State {
  NSWindow* window;
  CAMetalLayer* layer;
  std::array<bool, 256> down{}, pressed{};

  void updateSize() const {
    NSView* view = window.contentView;
    layer.contentsScale = window.backingScaleFactor;
    layer.drawableSize = [view convertSizeToBacking:view.bounds.size];
  }

  void record(NSEvent* event) {
    if (event.window != window) return;
    unsigned key = 0;
    bool held = true;
    switch (event.type) {
    case NSEventTypeKeyDown:
    case NSEventTypeKeyUp:
    case NSEventTypeFlagsChanged:
      if (event.keyCode >= std::size(keys)) return;
      key = keys[event.keyCode];
      if (event.type == NSEventTypeFlagsChanged) {
        modifiers(down, event.modifierFlags);
        held = down[key];
      } else held = event.type == NSEventTypeKeyDown;
      break;
    case NSEventTypeLeftMouseDown: key = 1; break;
    case NSEventTypeRightMouseDown: key = 2; break;
    case NSEventTypeOtherMouseDown: key = 4; break;
    default: return;
    }
    if (key) {
      down[key] = held;
      pressed[key] |= held;
    }
  }
};

MacWindow::MacWindow() = default;

MacWindow::~MacWindow() {
  @autoreleasepool {
    if (state) [state->window close];
    state.reset();
  }
}

void* MacWindow::open(int width, int height) {
  @autoreleasepool {
    if (![NSThread isMainThread]) throw std::runtime_error("Open a macOS window on the main thread");
    if (!NSApp) {
      NSApplication* app = [NSApplication sharedApplication];
      [app setActivationPolicy:NSApplicationActivationPolicyRegular];
      [app finishLaunching];
    }
    if (!NSScreen.mainScreen) throw std::runtime_error("Cannot open a macOS display. Use --headless.");
    state = std::make_unique<State>();
    auto style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable |
                 NSWindowStyleMaskResizable;
    NSWindow* window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, width, height)
        styleMask:style backing:NSBackingStoreBuffered defer:NO];
    state->window = window;
    window.releasedWhenClosed = NO;
    window.title = @"VG";
    NSView* view = window.contentView;
    [window setContentSize:[view convertSizeFromBacking:NSMakeSize(width, height)]];
    [window center];
    state->layer = [CAMetalLayer layer];
    view.layer = state->layer;
    view.wantsLayer = YES;
    [window makeKeyAndOrderFront:nil];
    state->updateSize();
    return (__bridge void*)state->layer;
  }
}

bool MacWindow::poll() {
  @autoreleasepool {
    state->pressed = {};
    NSWindow* window = state->window;
    while (window.visible || window.miniaturized) {
      NSDate* until = window.miniaturized ? NSDate.distantFuture : NSDate.distantPast;
      NSEvent* event = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:until
                                            inMode:NSDefaultRunLoopMode dequeue:YES];
      if (!event) {
        [NSApp updateWindows];
        state->updateSize();
        return true;
      }
      state->record(event);
      if (event.window == window && event.type == NSEventTypeKeyDown &&
          (event.keyCode == 53 || ((event.modifierFlags & NSEventModifierFlagCommand) &&
                                   (event.keyCode == 12 || event.keyCode == 13)))) return false;
      [NSApp sendEvent:event];
      if (!window.keyWindow) state->down = state->pressed = {};
    }
    return false;
  }
}

void MacWindow::snapshot(vg::Input& input) const {
  @autoreleasepool {
    input.down = {};
    input.x = input.y = -1;
    NSWindow* window = state->window;
    if (!window.keyWindow) return;
    auto& down = input.down;
    down = state->down;
    modifiers(down, NSEvent.modifierFlags);
    auto buttons = NSEvent.pressedMouseButtons;
    for (int key : {1, 2, 4}) down[key] = buttons & key;
    for (size_t i = 0; i < down.size(); ++i) down[i] |= state->pressed[i];
    for (int i : {0, 1, 2}) down[0x10 + i] = down[0xa0 + 2 * i] || down[0xa1 + 2 * i];
    NSView* view = window.contentView;
    NSPoint point = [view convertPoint:window.mouseLocationOutsideOfEventStream fromView:nil];
    point = [view convertPointToBacking:point];
    input.x = int(std::floor(point.x));
    input.y = int(state->layer.drawableSize.height) - 1 - int(std::floor(point.y));
  }
}
