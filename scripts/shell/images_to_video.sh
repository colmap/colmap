#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause

# Produce a video from frames written by the COLMAP movie grabber tool.

ffmpeg -framerate 30 -i frame%06d.png -c:v libx264 -pix_fmt yuv420p out.mp4
