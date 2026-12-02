# Third-party notices

The tracking and tracklet-merging code is adapted from [STCS](https://github.com/tctco/STCS/tree/9ac32d0cfa433cf553210e587f9a7655f8d7ee17) under the GNU Affero General Public License v3. The portable package removes service dependencies and includes compatibility and seed-assignment fixes.

OSNet is based on [Kaiyang Zhou's Torchreid implementation](https://github.com/KaiyangZhou/deep-person-reid), licensed under the MIT terms in `LICENSE-OSNet`. The backbone in this package is adapted from the [STCS MMPretrain fork](https://github.com/tctco/mmpretrain/tree/4c8ca2e4995b3b098d64413abd99a0b66b47f66f) for plain PyTorch. MMPretrain and the RTMDet implementation in [MMDetection](https://github.com/open-mmlab/mmdetection/tree/v3.3.0) are covered by `LICENSE-OpenMMLab`. The detector model export traces MMDetection's published tensor-head architecture; this package implements its inference postprocessing.

The model assets are derived from or copied from the [original STCS supplementary materials](https://github.com/tctco/STCS/releases/tag/v0.0.1). See the package README for model provenance.
