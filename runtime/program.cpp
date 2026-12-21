#include "frames.hpp"

void runProgram(Frames& frames) {
  if (frames.next())
    for (size_t i = 0; i < frames.batchCount; ++i)
      frames.launch(i, 0, {}, {}, "<static>");
}
