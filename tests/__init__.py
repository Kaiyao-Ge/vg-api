"""VG compiler and Vulkan integration tests."""
import os

os.environ.setdefault("VG_VALIDATE", "1")  # Check every shader with spirv-val.
