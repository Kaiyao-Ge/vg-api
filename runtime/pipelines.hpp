#pragma once
// Create shaders, pipelines and descriptor layouts from the files of the module. Launch fills the descriptor sets.
#include "plan.hpp"

inline vk::UniqueShaderModule shader(vk::Device dev, const std::filesystem::path& path) {
  const auto code = readWords(path);
  if (code.size() < 5)
    throw std::runtime_error("Cannot read " + path.string());
  return dev.createShaderModuleUnique({.codeSize = code.size() * 4, .pCode = code.data()});
}

inline vk::UniquePipeline graphics(vk::Device dev, vk::PipelineLayout layout, const std::filesystem::path& module,
                                   const std::string& id, const Loop& loop, const std::vector<vk::Format>& formats,
                                   Samples samples) {
  auto vs = shader(dev, module / (id + ".vert.spv"));
  vk::UniqueShaderModule fs;
  if (loop.kind != "depth")
    fs = shader(dev, module / (id + ".frag.spv"));
  vk::PipelineShaderStageCreateInfo stages[] = {
      {.stage = Shader::eVertex, .module = *vs, .pName = "main"},
      {.stage = Shader::eFragment, .module = fs.get(), .pName = "main"}};
  // The vertex shader indexes the same storage array as the compute shader.
  vk::PipelineVertexInputStateCreateInfo inputs{};
  vk::PipelineInputAssemblyStateCreateInfo assembly{.topology =
                                                        vk::PrimitiveTopology::eTriangleList};
  vk::PipelineViewportStateCreateInfo viewport{.viewportCount = 1, .scissorCount = 1};
  vk::PipelineRasterizationStateCreateInfo raster{
      .cullMode = loop.cull, .frontFace = vk::FrontFace::eCounterClockwise, .lineWidth = 1.0f};
  vk::PipelineMultisampleStateCreateInfo msaa{.rasterizationSamples = samples};
  vk::PipelineDepthStencilStateCreateInfo depth{
      .depthTestEnable = !loop.depth.empty(),
      .depthWriteEnable = !loop.depth.empty() && !loop.tested,
      .depthCompareOp = loop.kind == "load" ? vk::CompareOp::eAlways : vk::CompareOp::eLess};
  // Colors are premultiplied. Adding light keeps the alpha of the target.
  using Factor = vk::BlendFactor;
  const bool over = loop.kind == "over";
  vk::PipelineColorBlendAttachmentState output{
      .blendEnable = over || loop.kind == "add",
      .srcColorBlendFactor = Factor::eOne,
      .dstColorBlendFactor = over ? Factor::eOneMinusSrcAlpha : Factor::eOne,
      .srcAlphaBlendFactor = over ? Factor::eOne : Factor::eZero,
      .dstAlphaBlendFactor = over ? Factor::eOneMinusSrcAlpha : Factor::eOne,
      .colorWriteMask = vk::ColorComponentFlags(15)};
  std::vector outputs(formats.size(), output);
  vk::PipelineColorBlendStateCreateInfo blend{.attachmentCount = uint32_t(formats.size()),
                                              .pAttachments = outputs.data()};
  vk::DynamicState states[] = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamic{.dynamicStateCount = 2, .pDynamicStates = states};
  vk::PipelineRenderingCreateInfo rendering{
      .colorAttachmentCount = uint32_t(formats.size()),
      .pColorAttachmentFormats = formats.data(),
      .depthAttachmentFormat = loop.depth.empty() ? vk::Format::eUndefined : depthFormat};
  vk::GraphicsPipelineCreateInfo info{.pNext = &rendering,
                                      .stageCount = fs ? 2u : 1u,
                                      .pStages = stages,
                                      .pVertexInputState = &inputs,
                                      .pInputAssemblyState = &assembly,
                                      .pViewportState = &viewport,
                                      .pRasterizationState = &raster,
                                      .pMultisampleState = &msaa,
                                      .pDepthStencilState = &depth,
                                      .pColorBlendState = &blend,
                                      .pDynamicState = &dynamic,
                                      .layout = layout};
  return dev.createGraphicsPipelineUnique({}, info).value;
}

// The pipelines and what they share: a layout, descriptors, fixed samplers and the block of globals.
struct Pipelines {
  using Type = vk::DescriptorType;
  const std::filesystem::path& module;
  vk::Device dev;
  // Shaders read globals of more than 128 bytes from a buffer. See PUSH_BYTES in compiler/layout.hpp.
  uint32_t globalBytes;
  bool buffered;
  uint32_t arrayBase, storageSlots;
  vk::UniqueDescriptorSetLayout descriptors;
  std::array<vk::UniqueSampler, 3> samplers;
  vk::UniqueDescriptorSetLayout samplerLayout;
  vk::UniqueDescriptorPool pool;
  vk::DescriptorSet samplerSet;
  vk::PushConstantRange range;
  vk::UniquePipelineLayout layout;
  size_t computeCount = 0;
  // Every job slot has its own copy of the globals. The slot can be reused when its job is complete.
  uint32_t blockBytes = 0;
  Buffer blocks;
  std::byte* blockData = nullptr;
  std::map<size_t, Loop> loads;  // For each smooth batch, the draw that fills its samples.

  Pipelines(const std::filesystem::path& module, Device& device, Plan& plan, bool report)
      : module(module), dev(device.dev), globalBytes(uint32_t(plan.globals.size() * 4)), buffered(globalBytes > 128) {
    const auto& limits = device.limits;
    const auto& core = device.core;
    auto& loops = plan.loops;
    const auto maxReads = plan.maxReads, storageImages = plan.storageImages;
    if (plan.workgroupSize > limits.maxComputeWorkGroupSize[0] ||
        plan.workgroupSize > limits.maxComputeWorkGroupInvocations)
      throw std::runtime_error("VG workgroup size exceeds device limits");
    if (storageImages && !(core.shaderStorageImageReadWithoutFormat && core.shaderStorageImageWriteWithoutFormat))
      throw std::runtime_error("Writing images requires storage images without a format");
    const auto setCount = GpuQueue::capacity * std::max(1u, uint32_t(loops.size()));
    arrayBase = std::any_of(loops.begin(), loops.end(), [](const Loop& l) { return l.kind != "kernel"; });
    storageSlots = std::max(arrayBase + plan.arraySlots, 1u);
    if (maxReads > limits.maxPerStageDescriptorSampledImages)
      throw std::runtime_error("Too many images sampled in one loop");
    if (storageImages > limits.maxPerStageDescriptorStorageImages)
      throw std::runtime_error("Too many images written in one loop");
    const auto everywhere = Shader::eCompute | Shader::eVertex | Shader::eFragment;
    std::vector<vk::DescriptorSetLayoutBinding> bindings{
        {0, Type::eStorageBuffer, 1, Shader::eCompute | Shader::eVertex}};
    vk::DescriptorSetLayoutCreateFlags layoutFlags;
    vk::DescriptorPoolCreateFlags poolFlags;
    // The dynamic buffer in set 1 shares the per-stage limit, but has its own descriptor-set limit.
    if (storageSlots + buffered > limits.maxPerStageDescriptorStorageBuffers ||
        storageSlots > limits.maxDescriptorSetStorageBuffers) {
      // Vulkan permits larger tables in update-after-bind pools, even when every write precedes the bind.
      vk::PhysicalDeviceDescriptorIndexingProperties indexing{};
      vk::PhysicalDeviceProperties2 properties{.pNext = &indexing};
      device.gpu.getProperties2(&properties);
      const auto perStage = std::max(limits.maxPerStageDescriptorStorageBuffers,
                                     indexing.maxPerStageDescriptorUpdateAfterBindStorageBuffers);
      const auto perSet = std::max(limits.maxDescriptorSetStorageBuffers, indexing.maxDescriptorSetUpdateAfterBindStorageBuffers);
      if (storageSlots + buffered > perStage || storageSlots > perSet ||
          uint64_t(setCount) * (storageSlots + maxReads + storageImages) + samplers.size() + buffered >
              indexing.maxUpdateAfterBindDescriptorsInAllPools)
        throw std::runtime_error("Too many Array arguments for one GPU function");
      layoutFlags |= vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool;
      poolFlags |= vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind;
    }
    for (uint32_t i = 1; i < storageSlots; ++i)
      bindings.push_back({i, Type::eStorageBuffer, 1, everywhere});
    for (uint32_t i = 0; i < maxReads; ++i)
      bindings.push_back({storageSlots + i, Type::eSampledImage, 1, everywhere});
    for (uint32_t i = 0; i < storageImages; ++i)
      bindings.push_back({storageSlots + maxReads + i, Type::eStorageImage, 1, Shader::eCompute});
    descriptors = dev.createDescriptorSetLayoutUnique(
        {.flags = layoutFlags, .bindingCount = uint32_t(bindings.size()), .pBindings = bindings.data()});
    // Set 1 holds one fixed sampler for each of sample, tile and depth images, then a large block of globals.
    // See SAMPLERS in compiler/spirv.cpp.
    auto newSampler = [&](vk::Filter filter, vk::SamplerAddressMode edge) {
      return dev.createSamplerUnique({.magFilter = filter,
                                      .minFilter = filter,
                                      .mipmapMode = vk::SamplerMipmapMode::eLinear,
                                      .addressModeU = edge,
                                      .addressModeV = edge,
                                      .maxLod = VK_LOD_CLAMP_NONE});
    };
    const auto clamp = vk::SamplerAddressMode::eClampToEdge;
    samplers = {newSampler(vk::Filter::eLinear, clamp),
                newSampler(vk::Filter::eLinear, vk::SamplerAddressMode::eRepeat),
                newSampler(vk::Filter::eNearest, clamp)};
    std::vector<vk::DescriptorSetLayoutBinding> fixed;
    for (const auto& s : samplers)
      fixed.push_back({uint32_t(fixed.size()), Type::eSampler, 1, everywhere, &*s});
    if (buffered)
      fixed.push_back({uint32_t(fixed.size()), Type::eStorageBufferDynamic, 1, everywhere});
    samplerLayout = dev.createDescriptorSetLayoutUnique(
        {.bindingCount = uint32_t(fixed.size()), .pBindings = fixed.data()});
    const vk::DescriptorSetLayout setLayouts[] = {*descriptors, *samplerLayout};
    std::vector<vk::DescriptorPoolSize> sizes{{Type::eStorageBuffer, setCount * storageSlots},
                                              {Type::eSampler, uint32_t(std::size(samplers))}};
    if (buffered)
      sizes.push_back({Type::eStorageBufferDynamic, 1});
    if (maxReads)
      sizes.push_back({Type::eSampledImage, setCount * maxReads});
    if (storageImages)
      sizes.push_back({Type::eStorageImage, setCount * storageImages});
    pool = dev.createDescriptorPoolUnique(
        {.flags = poolFlags, .maxSets = setCount + 1, .poolSizeCount = uint32_t(sizes.size()), .pPoolSizes = sizes.data()});
    samplerSet = newSet(*samplerLayout);
    range = vk::PushConstantRange{everywhere, 0, globalBytes};
    layout = dev.createPipelineLayoutUnique({.setLayoutCount = 2,
                                             .pSetLayouts = setLayouts,
                                             .pushConstantRangeCount = plan.globals.empty() || buffered ? 0u : 1u,
                                             .pPushConstantRanges = &range});
    const auto align = uint32_t(limits.minStorageBufferOffsetAlignment);
    blockBytes = (globalBytes + align - 1) / align * align;
    if (buffered) {
      blocks = device.buffer(size_t(blockBytes) * GpuQueue::capacity, vk::BufferUsageFlagBits::eStorageBuffer);
      blockData = static_cast<std::byte*>(dev.mapMemory(*blocks.memory, 0, VK_WHOLE_SIZE));
      bindStorage(samplerSet, uint32_t(std::size(samplers)), blocks, blockBytes, Type::eStorageBufferDynamic);
    }
    for (size_t i = 0; i < loops.size(); ++i) {
      auto& loop = loops[i];
      auto id = std::to_string(i);
      if (report)
        std::cerr << i << " " << loop.kind << " " << loop.source << '\n';
      if ((loop.kind == "compute" || loop.kind == "kernel") && loop.kernel == i) {
        auto kernel = shader(dev, module / (id + ".comp.spv"));
        vk::ComputePipelineCreateInfo cs{
            .stage = {.stage = Shader::eCompute, .module = *kernel, .pName = "main"},
            .layout = *layout};
        loop.pipelines[{}] = std::move(dev.createComputePipelineUnique({}, cs).value);
        ++computeCount;
      }
    }
  }

  vk::DescriptorSet newSet(vk::DescriptorSetLayout kind) const {
    return dev.allocateDescriptorSets({.descriptorPool = *pool, .descriptorSetCount = 1, .pSetLayouts = &kind})[0];
  }
  void bindStorage(vk::DescriptorSet set, uint32_t slot, const Buffer& buffer,
                   vk::DeviceSize bytes = VK_WHOLE_SIZE, Type type = Type::eStorageBuffer) const {
    vk::DescriptorBufferInfo storage{*buffer.buffer, 0, bytes};
    vk::WriteDescriptorSet write{.dstSet = set,
                                 .dstBinding = slot,
                                 .descriptorCount = 1,
                                 .descriptorType = type,
                                 .pBufferInfo = &storage};
    dev.updateDescriptorSets(write, {});
  }

  vk::Pipeline draw(Loop& op, const std::string& id, const std::vector<vk::Format>& formats, Samples rate) const {
    auto& pipeline = op.pipelines[{formats, rate}];
    if (!pipeline)
      pipeline = graphics(dev, *layout, module, id, op, formats, rate);
    return *pipeline;
  }
};
