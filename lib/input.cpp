#include "native.hpp"
#include "vg_native.h"

extern "C" {
int32_t vg_lib_keyDown(vg_context* c, int32_t code, int32_t* result) {
  *result = size_t(code) < c->input->down.size() && c->input->down[code];
  return 0;
}
int32_t vg_lib_mouseDown(vg_context* c, int32_t button, int32_t* result) {
  *result = (button == 1 || button == 2) && c->input->down[button];
  return 0;
}
int32_t vg_lib_mouseX(vg_context* c, int32_t* result) {
  *result = c->input->x;
  return 0;
}
int32_t vg_lib_mouseY(vg_context* c, int32_t* result) {
  *result = c->input->y;
  return 0;
}
int32_t vg_lib_windowWidth(vg_context* c, int32_t* result) {
  *result = c->input->width;
  return 0;
}
int32_t vg_lib_windowHeight(vg_context* c, int32_t* result) {
  *result = c->input->height;
  return 0;
}
}
