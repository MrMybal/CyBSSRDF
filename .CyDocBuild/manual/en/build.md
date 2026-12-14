---
id: build
title: Build the library and tools
description: Set up CyNNL, select a CMake preset and locate the resulting executables.
section: Getting started
parent: overview
order: 1
revision: 1
---

## Get the sources {#source}

Use CMake 3.23 or newer, Ninja, a C compiler and a C++20 compiler. On Windows, open an x64 developer shell for Visual Studio. In a new parent directory, put the two repositories side by side. These commands select the CyNNL 0.4.0 revision used by the project.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyBSSRDF.git
cd CyBSSRDF
```

If CyNNL already lives elsewhere, append `-DCYNNL_DIR=/path/to/CyNNL` to the configure command. Without a source tree, CMake looks for a CyNNL 0.4 package. Use the source checkout for the Vulkan instructions below.

## Build for CPU {#cpu}

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Run `./build/cpu-release/cybssrdf-bake --help` to list the training options. The CPU build needs neither Vulkan nor a shader compiler. For symbols and assertions, configure and build `cpu-debug`, then run `ctest --test-dir build/cpu-debug --output-on-failure`.

## Build for Vulkan {#gpu}

Use a Vulkan 1.3 or 1.4 driver and Slang. CyNNL can resolve `slangc` from PATH or fetch its pinned compiler on supported platforms. For a local compiler, add `-DCYNNL_SLANGC_PATH=/path/to/slangc` at configuration time.

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

The default Vulkan build embeds the compiled programs. To ship separate files, see [external SPIR-V](doc:vulkan#external). Run the [baker](doc:bake#gpu) or [benchmark](doc:compare#run) from the CyBSSRDF root.

## Link a host application {#link}

For a CPU application that already defines the target `renderer`, place the library under `external/CyBSSRDF` and CyNNL under `external/CyNNL`. Set the Vulkan option before adding the library.

```cmake
set(CYBSSRDF_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyBSSRDF)
target_link_libraries(renderer PRIVATE cybssrdf::core)
```

Link `cybssrdf::bake` to train in-process. Enable Vulkan and link `cybssrdf::vk` for GPU evaluation. When included as a subproject, the CLI, benchmarks and tests default to off.
