# random-noise-pretraining-fa
Independent reproduction of NeurIPS 2024 paper on random noise pretraining with feedback alignment

复现NeurIPS 2024论文《Pretraining with Random Noise for Fast and Robust Learning without Weight Transport》

[![arXiv](https://img.shields.io/badge/arXiv-2405.16731-b31b1b.svg)](https://arxiv.org/abs/2405.16731)
[![NeurIPS](https://img.shields.io/badge/NeurIPS-2024-8B5A2B)](https://proceedings.neurips.cc/paper_files/paper/2024)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

这个仓库是论文《Pretraining with Random Noise for Fast and Robust Learning without Weight Transport》（NeurIPS 2024）的PyTorch 复现实现。

我基于反馈对齐（Feedback Alignment, FA）算法，复现了其中的核心思想——“用随机噪声对网络进行预热，然后再用真实数据微调”，并验证了论文中提到的权重对齐加速收敛和预正则化（低秩偏置）提升泛化性两大核心结论。

论文信息
标题：Pretraining with Random Noise for Fast and Robust Learning without Weight Transport
作者：Jeonghwan Cheon, Sang Wan Lee, Se-Bum Paik
机构：韩国科学技术院（KAIST）
会议：Advances in Neural Information Processing Systems 37 (NeurIPS 2024), 13748-13768
链接：
[arXiv原文](https://arxiv.org/pdf/2405.16731)
[官方仓库](https://github.com/cogilab/Random)

核心思想
在让网络学真实数据（比如MNIST）之前，先给它喂一堆“白噪音图片+随机乱标签”，利用反馈对齐算法把前向权重提前“拧”到与随机反馈对齐。这样一来，后续正式学习时，网络不用再花时间对齐，直接就能飞速学习，甚至能达到反向传播（BP）的效果。
此外，这种预热还起到了“预正则化”的作用，让网络倾向于学到低秩的简单解，从而泛化能力更强。

环境配置
确保你安装了以下Python包：
Python >= 3.8
PyTorch >= 1.10.0
Torchvision
Numpy
Matplotlib
scikit-learn  

复现结果
我成功复现了论文的关键结论，下面是跑出来的详细日志数据。
1. 收敛速度与准确率
相比于不加预热的纯FA，加了随机噪声预热的网络收敛明显更快，最终准确率也更高。
纯FA（无预热）：训练100轮→最终测试准确率96.52%，收敛速度慢（基准线）。
随机噪声预热+FA：预热10轮+微调100轮→最终测试准确率 96.73%，收敛速度显著更快。
结论：预热后的FA在前期准确率飙升极快，最终准确率也超过了无预热版本，与论文中“预热让FA逼近BP”的结论一致。
2. 权重对齐效果（核心机制验证）
反馈对齐的核心在于前向权重能否与随机反馈权重方向对齐（夹角越小越好，初始随机约90°）。
随机初始化（未训练）：夹角≈87.64°
纯数据训练后：夹角缩小至66.02°（缩小了21.62°）
仅噪声预热后（10轮）：夹角缩小至79.80°（缩小了7.84°）
预热+微调后（20轮）：夹角缩小至63.78°（总共缩小了23.86°，所有条件中最小）
结论：虽然纯数据训练也能慢慢对齐，但预热提前把权重拽到了正确的方向。做完预热再接微调，对齐角度达到了最小的63.78°，误差信号传递最精准，所以学得最快。
3. 预正则化效果（Gram矩阵有效秩）
论文指出，预热能保持特征空间的高有效秩（防止特征坍缩），从而提升泛化性。
随机初始化：Gram矩阵有效秩=16.45
纯数据训练后：有效秩暴跌至4.86（降低了11.59，特征严重坍缩，容易过拟合）
预热+数据训练后：有效秩保持在13.25（仅降低3.20，特征依然丰富）
结论：纯数据训练会让Gram矩阵的有效秩从16.45暴跌到4.86（特征高度冗余，容易过拟合）。而经过随机噪声预热后，有效秩依然保持在13.25。这表明预热确实起到了“预正则化”的作用，让网络学到的表示更简单、更鲁棒，泛化能力自然更强。

致谢
本代码是对KAIST Cogilab官方工作的忠实复现，感谢作者们带来的精彩研究。
