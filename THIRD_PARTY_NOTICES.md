# Third-party notices

## Ultralytics

This project uses Ultralytics 8.3.185 under the GNU Affero General Public License, version 3. See [LICENSE](LICENSE) and [the upstream licensing page](https://www.ultralytics.com/license). The upstream package and pretrained weights are separate dependencies. The following files adapt upstream software for this study.

| File | Upstream component and modification |
| --- | --- |
| `configs/yolo11s-P2.yaml` | YOLO11 architecture with an additional high-resolution prediction branch |
| `training/initialization.py` | Training entry point and model loading, with early seeding and compatible Detect tensors transferred across layer indices |
| `training/loading.py` | BaseDataset loader, transform lifecycle and DataLoader seed handling |
| `training/mosaic_selection.py` | Four-image Mosaic, label concatenation and RandomPerspective with candidate scoring |
| `training/mosaic_all8.py` | Same transform hooks with all-object scoring |
| `training/select_mosaic.py`, `training/kim_scale_mosaic.py` | Training-time adaptations of the Mosaic pipeline |
| `evaluation/export_predictions.py` | Detection validator extended for per-image records |
| `diagnostics/assignment_probe.py`, `diagnostics/geometry_replay.py` | Instrumentation of assignment, transforms and geometry |

The original Ultralytics code retains its upstream authorship. The adaptations in this release were prepared in December 2026.

## Figure style

The unmodified file `visualization/nature_style.py` carries the following notice.

SPDX-FileCopyrightText: 2026 Churui Huang  
SPDX-License-Identifier: MIT

MIT License

Copyright (c) 2026 Churui Huang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Datasets and fonts

VisDrone-DET and SeaDronesSee-OD v2 images and dataset annotation files are not distributed here. Obtain them from their providers and follow the respective terms, including those for derived figures. The software license does not grant rights to those datasets or to Arial. The figure scripts use a locally installed copy of the font.
