# How to build COLMAP using Docker

## Requirements

- Host machine with at least one NVIDIA GPU/CUDA support and installed drivers
  (to support dense reconstruction).
- Docker (for CUDA support 19.03+).

## Quick Start

1. Check that Docker >=19.03 installed on your host machine:

    ```bash
    docker --version
    ```

2. Ensure the NVIDIA driver and NVIDIA Container Toolkit are installed and
   configured on your host machine:

    For Ubuntu host machines: `./setup-ubuntu.sh`
    For CentOS host machines: `./setup-centos.sh`

    The Ubuntu script offers a preflight check and toolkit installation mode.
    Use preflight on remote machines without admin privileges; it checks the
    host driver against the CUDA version selected by `build.sh` before testing
    GPU access.

3. Run the *run* script, using the *full local path* to your preferred local
   working directory (a folder with your input files/images, etc.):

    ```bash
    ./run.sh /path/where/your/working/folder/is
    ```

    This will put you in a directory (inside the Docker container) mounted to
    the local path you specified. Now you can run COLMAP binaries on your own
    inputs like this:

    ```bash
    colmap automatic_reconstructor --image_path ./images --workspace_path .
    ```

    Alternatively, you can run the *run-gui* script, which will start the graphical user interface of COLMAP:

    ```bash
    ./run-gui.sh /path/where/your/working/folder/is
    ```

## Build from Scratch

After completing steps 1-2, you can build the Docker image from scratch using
the **Dockerfile**. Run `./build.sh` to select the CUDA version and GPU
architecture for the host platform.

```bash
./build.sh
./run.sh /path/where/your/working/folder/is
```

## Building for ARM64

On an ARM64 host you can also run `./build.sh` from this directory. The
script uses CUDA 13.0.3 and builds for compute capability 12.1
(`121-real`), producing the local image `colmap:arm64`. (This was tested on a NVIDIA DGX Spark, if your machine needs other versions modify the script)

Run the ARM64 image with a workspace directory mounted into the container as you would in an x86_64:

```bash
./run.sh /path/where/your/working/folder/is
```
