# Build the PELM Jetson Image

Follow these steps to build the Docker image required by PELM on a Jetson.

## Tested host

- NVIDIA Jetson AGX Orin Developer Kit
- JetPack 6.2.1 / Jetson Linux R36.4.4
- Ubuntu 22.04.5, aarch64
- Docker 28.3.2
- NVIDIA Container Toolkit 1.16.2

NVIDIA's [JetPack 6.2.1 page](https://developer.nvidia.com/embedded/jetpack-sdk-621)
maps this release to Jetson Linux 36.4.4. This build uses the
[Jetson Containers repository](https://github.com/dusty-nv/jetson-containers/tree/3f99bd9d791393820ba7091a71fb109eb1c0965a);
follow the [system setup guide for that commit](https://github.com/dusty-nv/jetson-containers/blob/3f99bd9d791393820ba7091a71fb109eb1c0965a/docs/setup.md)
first if Docker/NVIDIA runtime support is not already configured.

## Build

Use Jetson Containers commit `3f99bd9d791393820ba7091a71fb109eb1c0965a`
because it works with the software versions listed above. The package server
formerly named `pypi.jetson-ai-lab.dev` is no longer resolvable, so select
`jetson-ai-lab.io` explicitly.

Run these commands from the parent directory that contains `PELM`, so
the new `jetson-containers/` checkout is its sibling:

```bash
git clone https://github.com/dusty-nv/jetson-containers.git
cd jetson-containers
git checkout 3f99bd9d791393820ba7091a71fb109eb1c0965a
sudo bash install.sh

export PELM_PACKAGE_DIR="$(realpath ../PELM/docker/pelm_torch)"
export PELM_IMAGE_NAME="pelm_torch"

# Clear build cache only. These commands do not remove tagged images.
docker builder prune --all --force
docker buildx prune --all --force

INDEX_HOST=jetson-ai-lab.io \
LSB_RELEASE=22.04 \
CUDA_VERSION=12.6 \
CUDNN_VERSION=9.3 \
PYTHON_VERSION=3.10 \
PYTORCH_VERSION=2.8 \
NUMPY_VERSION_MAJOR=1 \
./jetson-containers build \
  --package-dirs="$PELM_PACKAGE_DIR" \
  --name="$PELM_IMAGE_NAME" \
  --build-flags="--no-cache" \
  --skip-tests=all \
  pelm_torch
```

The custom package definition is
`PELM/docker/pelm_torch/Dockerfile`. In addition to the application
requirements, it installs fixed versions of NumPy 1.26.4, ONNX 1.18.0, and
CMake 3.31.6 because newer releases do not work with this build.

Jetson Containers appends the platform/version tag to the chosen name. With the
versions above, use this variable when following the main README:

```bash
export PELM_IMAGE="${PELM_IMAGE_NAME}:r36.4.tegra-aarch64-cp310-cu126-22.04"
```

See the matching [Jetson Containers build documentation](https://github.com/dusty-nv/jetson-containers/blob/3f99bd9d791393820ba7091a71fb109eb1c0965a/docs/build.md)
for package graphs, version overrides, custom `--package-dirs`, and cache
invalidation details.
