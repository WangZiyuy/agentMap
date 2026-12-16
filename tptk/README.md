# TPTK utilities for TopoMapAgent

This directory contains a subset of Sijie Ruan's Trajectory Preprocessing Toolkit (TPTK).
The original code is distributed under the [MIT License](LICENSE), copyright 2019 Sijie Ruan.

| Module | Functionality |
| --- | --- |
| [common/grid.py](common/grid.py) | Spatial grids and cell indexing |
| [common/mbr.py](common/mbr.py) | Minimum bounding rectangles |
| [common/road_network.py](common/road_network.py) | Road graphs and shapefile I/O |
| [common/spatial_func.py](common/spatial_func.py) | Geographic points, distances, bearings and projections |

Use the [project setup instructions](../README.md) and [dependencies](../requirements.txt).
These modules are imported as a library. The standalone TPTK preprocessing pipeline is not included.

## References

The upstream project lists these publications:

*Sijie Ruan, Ruiyuan Li, Jie Bao, Tianfu He, Yu Zheng. "CloudTP: A Cloud-based Flexible Trajectory Preprocessing Framework". ICDE 2018.*

*Sijie Ruan, Cheng Long, Jie Bao, Chunyang Li, Zisheng Yu, Ruiyuan Li, Yuxuan Liang, Tianfu He, Yu Zheng. "Learning to Generate Maps from Trajectories". AAAI 2020.*
