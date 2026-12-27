// Runs the programs of the tests. Most need less time than it takes to open the device, so the device stays open.
#include <map>
#include <memory>
#include <system_error>
#include "../../runtime/app/launcher.hpp"
#include "serve.hpp"

struct Device;
std::shared_ptr<Device> openDevice(const vg::Options&);
void execute(Device&, const std::filesystem::path&, const vg::Options&, const std::function<void(Frames&)>&);

int main() {
  // Not static: some drivers cannot close a device any more when the static objects are destroyed.
  std::map<std::pair<vg::Mode, std::string>, std::shared_ptr<Device>> devices;
  return serve([&](const std::vector<std::string>& arguments) {
    try {
      launch(arguments, [&](const auto& module, const vg::Options& options, const auto& program) {
        auto& device = devices[{options.mode, options.device}];
        if (!device) device = openDevice(options);
        execute(*device, module, options, program);
      });
      return 0;
    } catch (const std::exception& e) {
      if (dynamic_cast<const std::system_error*>(&e)) devices.clear();  // Vulkan may have lost the device.
      std::cerr << e.what() << '\n';
      return 1;
    }
  });
}
