# How to build and run COLMAP using Docker

## Requirements

- Docker installed on your host machine.
- For GPU/CUDA acceleration (required for dense reconstruction): an NVIDIA GPU
  with drivers and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  installed on the host.

## Quick Start

1. Verify Docker is installed on your host machine:

    ```bash
    docker --version
    ```

2. If you have an NVIDIA GPU, install the NVIDIA driver and the
   [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
   on your host machine.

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

After completing steps 1-2, you can build the Docker image from scratch using the **Dockerfile**:

```bash
./build.sh
./run.sh /path/where/your/working/folder/is
```

To target a different CUDA version or GPU architecture, override `NVIDIA_CUDA_VERSION`
or `CUDA_ARCHITECTURES` with `--build-arg` (for example,
`docker build .. -f Dockerfile -t colmap:latest --build-arg CUDA_ARCHITECTURES=89`).
Note that the runtime stage installs Ubuntu 24.04 package names, so changing
`UBUNTU_VERSION` requires updating the runtime stage's `apt-get install` list as well.
