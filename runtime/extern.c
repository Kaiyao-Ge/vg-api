// Compiled into the library of the user's extern cpu functions. The launcher fills in the pointer.
#include "vg_native.h"
int32_t (*vg_report)(vg_context*, const char*);
int32_t vg_error(vg_context* ctx, const char* detail) { return vg_report(ctx, detail); }
