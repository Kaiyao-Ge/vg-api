#pragma once
// The plan, shaders and data of a Vulkan program.
#include <map>

#include "compile.hpp"
#include "layout.hpp"

namespace vg {
bool graphics(const Program& program);
bool interactive(const Program& program);

// The loop runs over complete arrays, which must have equal lengths.
bool complete(Node loop);
struct LaunchSize {
  std::vector<std::pair<string_view, bool>> limits = {};  // Arrays that must hold it. True asks for a fixed length.
  std::optional<int64_t> most = {};
};
LaunchSize launchSize(const Program& program, const Batch& batch, Node loop);
// The images a batch writes.
std::vector<Node> drawnTargets(const Batch& batch);
// Extents read by these loops or by the helpers they call.
Table<Node> hiddenAxes(const Program& program, Nodes loops);
std::vector<string_view> usedMeshes(const Program& program);
// Arrays that hold dispatch packets.
Set<> controlArrays(const Program& program);

struct Entry {
  int at, size;
  Type type;
};
// Where a launch finds its values: globals, then the scalar parameters and hidden axes of its entry, then a ticket.
struct Launches {
  Layouts types;
  Table<Entry> globals = {};
  Table<Table<Node>> hidden = {};
  Table<Table<Entry>> entries = {};
  std::vector<std::optional<int>> tickets = {};
  int size = 0;

  explicit Launches(const Program& program);
};

// The plan, shaders, meshes and first values that the runtime loads. The program learns the files of its meshes.
void assets(Program& program, const Launches& layout, const Options& options,
            std::map<std::string, std::string>& files);
}
