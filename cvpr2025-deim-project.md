# 2025/2026-SOTA目标检测模型项目(2026、2027发论文必备项目)

鉴于目前YOLO系列模型反映的拒稿率越来越高且YOLO模型确实非常泛滥，无论是不是计算机专业、是不是小白都基本可以快速上手YOLO模型，导致计算机专业和有期刊级别要求的小伙伴日益难受，简单来说就是YOLO在学术界的红利已经基本吃透，目前开始越来越多人转CVPR2024-RTDETR，而且目前研究生毕业一年比一年难，不像以前随便结合点深度学习就可以毕业，就像越来越多人反馈，导师已经明确禁止不能用YOLO，再加上这么多年来YOLO对学术的灌水已经让审稿人出现视觉疲劳，带上了”有色”眼镜看待YOLO，所以结合以上众多原因，因此我们需要一个有一定上手难度且是顶会的模型来支撑我们后续的大小论文的工作。

### 1. 这个项目包含什么模型？

这个项目的源代码来自：[DEIM](https://github.com/ShihuaHuang95/DEIM)  
其内部可以跑以下模型(以下模型支持目标检测，DFine、DEIM支持实例分割，RTDETRV2、DFine、DEIM支持旋转目标检测，均不支持姿态检测)：
1. CVPR2025-DEIM
2. ICLR2025-DFine
3. RTDETRV2
4. DEIMV2
5. H2-DETR(2026.12最新发布的DETR系列SOTA)
6. 基于DFine/DEIM的图图多模态，图图图多模态，图文多模态，图图文多模态，图图图文多模态(支持目标检测、实例分割、旋转目标检测)
7. 基于H2-DETR的图图多模态(支持目标检测)

选择这个课程，这些模型都可以改进，不限于DEIM，这些都是顶会的模型，不要说2025，就算是2026、2027都不落后！还有一个重点就是像CVPR2024-RTDETR，最小的模型也有50GFLOPs，但是现在的DEIM和DFine都有像YOLO一样的Nano大小版本的模型，变相降低了训练成本和设备要求！(建议最低12G显存的显卡起步)

### 2. 这个项目会以什么形式开展？

1. 本项目支持简单学习和深入学习的方式，我们为不同需求的人群针对性制作了两版教程，其中一版是针对一些不想深入学习代码的同学(偏向傻瓜式操作)，使其可以在1～2天内可以上手改进实验，基本不涉及改代码，都是改改配置文件就可以完成模型上的改进。另外一版是针对一些想深入学习代码的同学，这类同学愿意花时间去深入学习，视频/文档教程非常充足。
2. 这个项目会**不定时(直播时间到时候会群里进行通知，没有硬性规定多久一次，不方便看的会有录播)**有**直播**，详细直播内容请看第三大点。
3. 这个项目会持续更新创新点，如果创新点是来源于现有的模型，还会提供对应的论文来源和模块说明（假设像FasterNet中的FasterBlock，会提供好对应的py文件），用户可以根据从本课程学习到的缝合模块（代指第一点）去定制或者创新自己的网络。
4. 附带答疑群，答疑群主要答疑的内容是实验、代码操作、代码报错等相关问题(经过YOLO、RTDETR大量的经验，我没法保证每一个问题都能回复到大家，只能保证遇到过的问题会给大家提供建议和方向，当然群内的一些高频问题，我也会收集起来挑出部分出视频或者直播给大家进行解答)。
5. 本项目会包含模型剪枝和模型蒸馏，不需要再额外购入，所以性价比真的非常高，YOLO改进剪枝蒸馏三件套也要200多了。

PS:
1. 20250614版本更新后，本项目的dfine、cvpr2025-deimv1、H2-DETR(2026.12最新发布的DETR系列SOTA)已经支持Ultralytics同款的配置文件形式，大大降低上手难度！[B站介绍链接](https://www.bilibili.com/video/BV1Q4MHzXEdd/)
2. 20260530版本更新后，本项目有一个Easy版本的UserGuide-Easy.md，适合部分不想花太多时间去学代码的同学，1～2天内就可以上手跑改进实验。
3. 202612版本更新后，模型训练速度得到一定的提升，并且占用的显存还大幅降低。

注：以下数据使用 VisDrone2019 数据集进行测试，该数据集为密集目标数据集，如果数据集为稀疏目标，则显存占用更低；测试时开启了动态 AMP 策略。

| 模型名字 | batchsize | 最大占用显存(GiB) |
| :--- | :---: | :---: |
| dfine-n | 4 | 2.09 |
| dfine-n | 8 | 2.94 |
| dfine-n | 16 | 4.51 |
| dfine-s | 4 | 4.07 |
| dfine-s | 8 | 6.70 |
| dfine-s | 16 | 11.54 |
| deim-n | 4 | 2.14 |
| deim-n | 8 | 2.97 |
| deim-n | 16 | 4.67 |
| deim-s | 4 | 4.09 |
| deim-s | 8 | 6.68 |
| deim-s | 16 | 11.62 |
| h2-detr-s | 4 | 3.27 |
| h2-detr-s | 8 | 5.08 |
| h2-detr-s | 16 | 9.11 |

### 3. 直播/课程内容

1. 解答群内一些高频疑问，比如很多人都会遇到的报错、或者注意点。
2. 教大家如何去做二次创新(PS:这个不是口头给大家说怎么二次创新，而是从代码的层面带大家去实践二次创新。可能这里会有同学问，那自研创新呢？你会自研模块的前提是必须要懂如何二次创新，首先这是一个过程，然后我有很多自研模块是突然有的想法或者看论文看到某些结构与之前看到的论文联合后有新的想法，所以也很难描述我为什么就想到这个结构，大多数情况下，只需要会有一定复杂度的二次创新就足够，当然自研模块有机会我也会去讲)
3. 给大家从浅到深解说一些我认为比较经典的模块，提高自己能创新新模块的能力和基础，因为很多模块都是相通的，本质没有变，只是模块上的组合体替换。(有不少人私聊我说，能不能出些你是如何结合一些现有的模块去创新的，虽然现在B站上也有不少讲创新点的，但是他们的感觉就是从头到尾读一篇代码，我看了几次之后觉得我把代码扔给GPT给我打上注释的感觉是一样的，看的时候感觉哦哦哦这样，看完后就不知所然)

### 4. 价格

1. 本项目价格为348，没有时效限制。
2. 虚拟项目一经售出不退不换，需要入手前考虑清楚，如果你是初次入手我的项目，怕我不靠谱，可以先考虑入手个YOLO或者RTDETR看下。

### 5. 项目使用问题

1. 购买本项目的使用者都会得到一个独一无二的用于解压7z的密码，到时候用于解压对应的压缩包，此密码自己妥善保管，请勿告诉他人。
2. 本项目的视频和直播回放统一都是加密视频，每个购买者都可以得到一个激活码，激活码在每个人专属的7z压缩文件内。

### 6. 项目更新公告

- 20250330

    1. 初版项目发布.

- 20250413

    1. 新增多个改进模块并新增模块简介，位置在engine/extre_module/module_images内。
    2. 新增训练和测试阶段的进度条显示。
    3. 优化tensorboard中的精度名称显示。
    4. 优化输出，把重要信息换颜色显示。
    5. 新增plot_train_batch_freq参数，用于控制间隔多少epoch保存第一个batch中的数据增强后的图像，默认为12。
    6. 新增保存当前参数信息，会自动保存到output_dir中的args.json文件内。
    7. 优化output_dir保存逻辑，当判断output_dir路径存在的时候，会自动在后缀加1，避免覆盖原先代码。

- 20250419

    1. 新增verbose_type参数，用于控制使用默认还是进度条输出，默认为官方默认输出形式。
    2. 新增thop计算模型计算量方式，避免calflops对于部分算子出现不支持报错的操作。
    3. 完善每个模块的py文件，增加输出计算量和参数量等数值，方便用户后续调试。
    4. 给DataLoader中添加pin_memory参数为True，可以在训练时候如果是数据加载成为瓶颈，可以提高速度。
    5. 修复用户反馈的已知问题。
    6. 新增多个改进模块。

- 20250429

    1. 修复engine/extre_module/custom_nn/attention/SEAM.py模块，应该是MutilSEAM。
    2. 新增一些进阶课程的视频。
    3. 新增多个改进模块。
    4. 修复用户反馈的已知问题。
    5. 修复续训时候会新增一个保存路径的问题。
    6. 修复多卡训练Stage2的时候会出现部分进程找不到权重文件的问题。

- 20250514

    1. 新增一些进阶课程的视频。
    2. 新增多个改进模块。
    3. 修复用户反馈的已知问题。

- 20250526

    1. 新增一些进阶课程的视频。
    2. 新增多个改进模块。
    3. 新增cache_ram参数，详细可以看userguide。
    4. 修复在torch2.7.0下出现的NotImplementedError问题。

- 20250609

    1. 修复新增了cache_ram功能后训练COCO数据集精度不正常的问题。
    2. 修复在训练COCO数据集中数据增强的绘制BUG。
    3. 新增多个改进模块。
    4. 新增一些进阶课程的视频。
    5. 修复用户反馈的已知问题。

- 20250614

    1. 新增Ultralytics的配置文件方式，大大降低改进难度。
    2. 新增一些<Ultralytics的配置文件方式>进阶课程的视频。
    3. 新增多个改进模块。

- 20250617

    1. 修复配置文件中层序号有误的问题。

- 20250619

    1. 修复配置文件中层序号有误的问题。
    2. 新增多个改进模块。
    3. 新增一些<Ultralytics的配置文件方式>进阶课程的视频。

- 20250625

    1. 修复best_stg2保存异常的问题。
    2. 新增YOLOV13中的HyperACE模块。
    3. 新增多个关于<Ultralytics的配置文件方式>进阶课程的视频。

- 20250705

    1. 新增多个改进模块。
    2. 新增多个关于<Ultralytics的配置文件方式>进阶课程的视频。
    3. 新增20250704基础疑问解答直播回放链接。

- 20250714

    1. 新增多个改进模块。
    2. 新增多个关于<Ultralytics的配置文件方式>进阶课程的视频。
    3. 新增小目标检测网络架构专题一群课题直播回放。

- 20250726

    1. 新增在test-only的状态下输出每个类别的'mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l'。
    2. 新增多个改进模块。
    3. 修复用户反馈的已知问题。
    4. 新增一个JSON格式数据集脚本。(输出类别数和类别id、输出每个类别的实例数量)

- 20250817

    1. 新增支持蒸馏学习，蒸馏学习支持断点续训使用方法跟正常训练一样。
    2. 蒸馏学习支持特征蒸馏、逻辑蒸馏、特征+逻辑蒸馏 这三种方式。
    3. 无论是Ultralytics配置文件方式、还是原始的代码方式都支持相互蒸馏。
    4. 蒸馏学习支持控制epoch，例如只有前50epoch进行蒸馏学习，后50epoch关闭蒸馏学习。
    5. 更多细节请看关于<知识蒸馏教学视频>的进阶课程。
    6. 支持输出YOLO指标(Precision、Recall、F1-Score、mAP50、mAP75、mAP50-95)，详细请看userguide。
    7. 新增多个改进模块。
    8. 新增小目标检测网络架构专题二链接。

- 20250823

    1. 修复YOLO指标在一些图片没真实标签的时候报错的bug。
    2. 开放逻辑蒸馏，在项目内有对应的课程。
    3. 新增多个改进模块。
    4. 新增<知识蒸馏教学视频>的进阶课程。

- 20250907

    1. 新增多个改进模块。
    2. 修复蒸馏学习中教师信息输出错误的问题。

- 20250921

    1. 新增导出脚本(export.py)，支持导出onnx、tensorrt模型。
    2. 重构大部分输出，增加输出对应的时间、文件、函数、行数，以便用户快速定位。
    3. 新增20250910直播回放链接。
    4. 修复一些已知BUG。
    5. 完善onnx、tensorrt模型推理脚本。
    6. 支持在train.py test-only状态下中使用onnx、tensorrt模型进行验证。
    7. 新增<模型导出>相关教程视频。
    8. 新增多个改进模块。
    9. 支持DINOV3(ConvNext、ViT)作为主干进行微调。<教程在百度云创新课题的第五点>

- 20251012

    1. 移植DEIMV2到本项目，暂只支持原始的代码修改方式。
    2. 更新UserGuide。
    3. 新增<DEIMV2说明视频>。
    4. 修复一些已知问题。

- 20251025

    1. 新增DQ-DETR的模块。
    2. 新增多个改进模块。
    3. 新增<DQ-DETR改进点>的相关教程视频。
    4. 修复一些已知问题。

- 20251102

    1. 新增<DQ-DETR改进点>的相关教程视频。
    2. 修复一些已知问题。

- 20251115

    1. 新增以DensityMap为主导的创新课程[DFINE with Density-aware Query Selection]。
    2. 修复一些已知问题。

- 20251207

    1. 新增在test-only状态下，yolo-metrice支持保存混淆矩阵。
    2. 新增DFine、DEIM实例分割的实现，使用相关请看进阶教程实例分割部分。
    3. 更新dataset/coco_analyzer.py脚本，支持输出数据集中更多的内容，以便分析数据集的特点。
    4. 新增tools/visualization/tp_fp_fn_analysis.py脚本，用于分析检测结果中的tp、fp、fn。
    5. 新增多个改进模块。
    6. 修复一些已知问题。
    7. 新增<TGRS2025-HighFrequencyDirectionInjection创新思想课程>。
    8. 新增基于ByteTrack的目标跟踪，教程请看进阶教程内的<目标跟踪ByteTrack的使用教程>。

- 20251213

    1. 参考CVPR2022-MaskDINO重构实例分割检测头代码。
    2. 修复在ram_cache状态下实例分割数据集部分存在的BUG。
    3. 重新录制实例分割部分的进阶视频。

- 20251224

    1. 新增多个改进模块。
    2. 修复实例分割部分已知的问题。
    3. 新增以DensityMap为主导的实例分割检测头内容[DFINESeg with Density-aware Query Selection]。
    4. 新增[DFINESeg with Density-aware Query Selection]的使用视频教程。
    5. 更新实例分割实现讲解。

- 20251226

    1. 修复一些已知问题。
    2. 新增基于COCO-Tiny指标，并支持输出每类COCO-Tiny指标，详细请看UserGuide.md中的<项目内yml一些额外参数说明>。

- 20260109

    1. 修复一些已知问题。
    2. 新增<ES-MoE>动态路由网络模块。
    3. 更新视频链接。

- 20260128

    1. 修复一些已知问题。
    2. 新增多个改进模块。
    3. 新增<ES-MoE>动态路由网络教程视频。
    4. 新增<TPAMI2025 YOLO-MS>的MSBlock和GQL的教程视频。

- 20260224

    1. 修复一些已知问题。
    2. 新增多个改进模块。
    3. compile_module的编译模块支持50系显卡。
    4. 为了兼容50系用户，新版的环境统一修改成torch2.8.0，旧版本的用户不影响。

- 20260310

    1. 新增diou, ciou, eiou, siou, shapeiou, piou, piou2。
    2. 支持TIMM中的主干进行训练。
    3. DINOV3版本支持Ultralytics版本训练。
    4. 新增AAAI2026-SPJFB模块。
    5. 新增TGRS2025-GLSS2D模块。
    6. 新增TIP2025-CAFM模块。
    7. 新增TIP2025-DWM_MSA模块。
    8. 新增DynamicERF模块。
    9. 新增如何使用其他IOU的操作视频。
    10. 新增TIMM主干的操作视频。
    11. yolo_metrice参数从默认为False改为True，代表训练过程中YOLO和COCO指标都会一并输出。

- 20260323

    1. 新增CVPR2026-DEGConv模块。
    2. 新增CVPR2026-BinaryAttention模块。
    3. 新增CVPR2026-TransMixer模块。
    4. 新增CVPR2025-wca模块。
    5. 新增自研模块-DAF模块。
    6. 新增自研模块-CIDAF模块。
    7. 新增自研模块-WDAF模块。
    8. 新增自研模块-EdgeLAWDS模块。
    9. 新增自研模块-FreqLAWDS模块。
    10. 新增自研模块-RouterLAWDS模块。
    11. 新增自研模块-FasterCGABlock模块。
    12. 新增自研模块-ADHOGSA模块。
    13. 训练过程中新增数据集标签文件与实际设置的num_classes是否匹配的判定。
    14. 新增RGB+Depth的多模态配置文件和视频教程。

- 20260331
    
    1. 新增CVPR2026-sparse_state_space模块。
    2. 新增CVPR2026-sparse_mamba_block模块。
    3. 新增CVPR2026-MSInit模块。
    4. 新增CVPR2026-PFG模块。
    5. 新增TGRS2026-CGTA模块。
    6. 新增TGRS2026-LCGA模块。
    7. 新增CVPR2026-SFSFusion模块。
    8. 新增CVPR2026-LFP模块。
    9. 新增CVPR2026-FAAFusion模块。
    10. 新增CVPR2026-Does YOLO Really Need to See Every Training Image in Every Epoch?的实现方法，此方法主要用于筛选简单和困难的样本，大部分情况下可以无损加速训练，详细教程可以看docs/AFSS_YML_扩展示例说明.md
    11. pycocoeval库修复numpy版本限制的问题。
    12. featuremap.py生成特征图的时候会多生成一个sum.png，此图为每层的通道求和后的特征图。

- 20260413

    1. 新增自研模块-FSCGD模块。
    2. 新增自研模块-ADIE模块。
    3. 新增自研模块-AMSI模块。
    4. 新增自研模块-CMSI模块。
    5. 新增自研模块-CSIE模块。
    6. 新增自研模块-DPFGA模块。
    7. 新增自研模块-FMSI模块。
    8. 新增自研模块-HOIE模块。
    9. 新增自研模块-HPFGA模块。
    10. 新增PR2026-HAFFormer模块。
    11. 新增AAAI2026-CirculantAttention模块。
    12. 新增TGRS2025-DSEBlock模块。
    13. 新增TGRS2025-LaSEA模块。
    14. 新增CVPR2026-SFEB模块。

- 20260425

    1. 新增自研模块-FSDA模块。
    2. 新增自研模块-ODALStem模块。
    3. 新增TIP2026-FourierSR模块。
    4. 新增自研模块-MCCG模块。
    5. 新增自研模块-DSRG模块。
    6. 新增CVPR2026-AFFN模块。
    7. 新增CVPR2026-WDAM模块。
    8. 新增自研模块-LowFrequencyFeatureFusion模块。
    9. 新增自研模块-DPAS模块。
    10. 新增自研模块-WGFS模块。
    11. 新增自研模块-MSCRM模块。
    12. 新增自研模块-DCGRM模块。
    13. 新增CVPR2026-FrequencyCM模块。
    14. 新增PR2026-A3FPN。
    15. 修复一些已知问题。

- 20260515
    
    1. 新增图像-文本多模态检测（Semantic-Aware Closed-Vocab Detection）。目前支持CVPR2024-MobileClip、TMLR2025-MobileClip2、ICLR2025-TIPS、CVPR2026-TIPSv2作为文本编码器，支持对文本特征做特征适配，支持把文本特征融合到fpn内做信息交互。新增的图文多模态可以使用Ultralytics-Yaml来进行搭建，大大降低使用难度。
    2. 支持 图像-图像(示例是深度图，但不限制于深度图，只要是单通道的数据，都可以转换成适用的格式)-文本 三模态检测。
    3. 对 show_yml_param.py 进行重构，使其输出参数的时候更易懂，脚本已经移植到 tools/utils 内。
    4. 新增 tools/utils/compare_yml.py，用于对比两个yml的参数差异。
    5. 对configs里面的内容进行整理，把关于Ultralytics配置文件部分的cfg、cfg-improve、yaml部分进行合并到configs/ultralytics-yaml内。
    6. 对UserGuide.md进行分拆，把更新日志和模块列表单独出来一个文件UpdateLog.md,ModuleList.md。
    7. 增加训练开始的时候学习率的输出细节。
    8. 增加图图多模态推理脚本 tools/inference/mutilmodality/torch_inf.py。
    9. 优化图图多模态的归一化部分，如果另外一个模态的值已经是0-1，则跳过归一化部分，如果大于1，则会按0-255进行归一化。
    10. 优化图图多模态的npy、npz格式读取。
    11. pycocoeval增加了verytiny指标，如需使用需要重新安装pycocoeval，并且看UserGuide.md中的额外参数说明<using_vtiny_metrice>。
    12. 新增TGRS2026-CKConv模块。
    13. 新增AAAI2026-RFGM模块。
    14. 新增AAAI2026-PatchMamba模块。
    15. 新AAAI2026-GradMamba模块。
    16. 新增论文精度课程ESWA2026-ETO-DFGR。
    17. 修复一些已知BUG。

- 20260530
    
    1. 新增use-amp-fallback-fp32参数，开启这个参数会使用amp进行训练，但是如果检测到有nan，当前epoch会回退到fp32训练，然后下个epoch还是amp进行训练，其是一个根据训练过程的信息动态调节amp训练还是fp32训练。针对于训练DINOV3为主干的DFine，训练可以加速百分之13，显存节约百分之30。具体使用可以看UserGuide中的**普通训练命令**部分说明。
    2. 新增UserGuide-Easy版本，专门针对不想花太多时间慢慢学的同学定制，大大降低学习时长。
    3. 新增train_auto.py，详细可以看UserGuide.md的<普通训练命令>部分说明。
    4. tools/benchmark/get_info.py 支持直接指定除了带OV部分的Ultralytics-YOLO的Yaml配置文件。
    5. 优化实例分割后处理部分耗时。
    6. 新增雷达图和雷达图的绘制说明，docs/RadarMap_雷达图绘制说明.md。
    7. 新增CVPR2026-IRA模块。
    8. 新增TGRS2026-GLCDM模块。
    9. 新增ICIP2026-SDTA模块。
    10. 新增自研模块-MSAFFN模块。
    11. 新增自研模块-GLSFFN模块。
    12. 修复一些已知BUG。

- 20260625
  
    1. 新增 docs/plot_coco_eval_bbox_使用教程.md，这个仅建议用于看ap曲线走势使用，不建议放到论文中。
    2. 新增DFINE/DEIM实例分割部分的图文多模态，图图文多模态系列。
    3. 针对实例分割任务，HungarianMatcher 现在支持在一对一匹配时把 mask 质量也考虑进去。可以理解为模型分配正样本时不再只看类别和边界框，还可以参考预测 mask 和真实 mask 的匹配程度。具体说明见 docs/matcher_seg_assignment.md。
    4. 针对目标检测/实例分割的图图多模态相关的配置文件，新增可以支持导入hgnetv2预训练权重的yaml，具体可以看configs/mutilmodality/yaml内带hgnetv2的配置文件。
    5. 新增基于RTDETRV2、ICLR2025-DFine、CVPR2025-DEIM的旋转目标检测，并且支持图图多模态、图图文多模态。(可以提供UAVROB，CoDrone、DroneVehicle<此数据集原生支持图图多模态>，有需要私聊我)
    6. 优化在 --use-amp-fallback-fp32 状态下出现NAN的处理逻辑。
    7. 图图多模态部分另外一个模态的数据也支持是图片格式，但仅支持是单通道，详细教程请看<图图多模态使用教程二>的视频教程。
    8. 更新pycocoeval库，使其支持YOLO-OBB指标计算。
    9. 新增 docs/OBBDEIM_流程与公式说明.md，针对OBB部分实现可以看此文档。
    10. 更新featuremap.py和heatmap.py，支持实例分割、旋转目标检测、图图多模态、图文多模态系列，详细可以看 docs/heatmap_使用说明.md 和 docs/featuremap_使用说明.md。
    11. 新增TMAPI2025-LPRM模块。
    12. 新增TCSVT2026-MAFusion模块。
    13. 新增ECCV2026-PKINetV2Block模块。
    14. 新增自研模块-BCIM模块。
    15. 新增自研模块-DGCM模块。
    16. 新增自研模块-EFCM模块。
    17. 新增深度学习常见对比实验问题QA视频讲解。
    18. 新增深度学习常见泛化实验问题QA视频讲解。
    19. 新增深度学习常见基础模型、改进模型实验问题QA视频讲解。
    20. 新增深度学习常见数据集问题QA视频讲解。
    21. 新增深度学习常见消融实验问题QA视频讲解。
    22. 修复一些已知BUG。

- 20260721
    
    1. 修复 tools/inference/mutilmodality/torch_inf.py 脚本，使其支持实例分割、旋转目标检测的推理任务，详细使用说明请看 docs/mutilmodality_torch_inf_使用说明.md。
    2. 修复 export.py 使其支持 实例分割、旋转目标检测 和 其多模态任务，并同步调试 train.py 中 test-only 状态下的验证任务。
    3. 优化训练过程中的输出信息，支持输出GPU利用率和显存使用状态。
    4. 增加可选 swanlab 的显示，详细请看B站 swanlab 的教程。
    5. 新增ICML2026-PolyMLP模块。
    6. 新增ICML2026-PolyConv模块。
    7. 新增CVPR2026F-SAA模块。
    8. 新增ECCV2026-FSDCDETR论文精讲。

- 20260814
  
    1. 新增自研模块-FEUCB模块。
    2. 新增自研模块-DOGEUCB模块。
    3. 新增WACV2025-RTDETRv3，配置文件在 configs/rtdetrv3。
    4. 新增ICCV2025-ATR-UMOD多模态旋转目标检测数据集，具体在configs/mutilmodality/BaiDuYunPan.txt自取。
    5. 参考WACV2025-RTDETRV3中的训练策略并在DFine/DEIM中实现，支持所有任务(目标检测，实例分割，旋转目标检测，图图多模态，图文多模态，图图文多模态...)，详细说明可以看 docs/RTDETRV3-训练策略流程.md，介绍可以看B站 WACV2025-RTDETRV3的解读。
    6. 新增 RTDETRV3-训练策略教程 讲解视频。

- 20260901
    
    1. 新增模型剪枝算法，具体文字教程请看 docs/compress_pruning_使用教程.md，视频教程请看 模型剪枝教程。
    2. 新增视频 模型剪枝后做知识蒸馏的使用教程。
    3. 新增视频 论文可优化方向分析系列一。
    4. 新增自研模块-FAKConv模块。
    5. 新增TGRS2026-EDDConv模块。
    6. 新增TGRS2026-CFDM模块。
    7. 新增TGRS2026-WFAM模块。
    8. 新增ICML2026-AMCM模块。
    9. 新增TGRS2026-MSAM模块。

- 20260916

    1. 修复test-only下参数量异常的bug。
    2. 修复用于反馈的剪枝bug。
    3. 新增TGRS2026-MSAD模块。
    4. 新增TCSVT2026-ACE模块。
    5. 新增CVPR2026-WaveletDownsample模块。
    6. 新增CVPR2026-SpatialEnhancedAttention模块。
    7. 新增CVPR2026-WACGA模块。
    8. 新增自研-DTPGC模块。
    9. 新增自研-GAMSDG模块。
    10. 新增自研-SCPGA模块。

- 20260924
    
    1. 新增基于gradio开发的可视化界面，支持目标检测、实例分割、旋转目标检测任务，并支持单模态、图图多模态、图文多模态、图图文多模态任务识别。
    2. 新增text-encoder(SigLIP2和PE-Core)。
    3. 新增论文视频-实验设计的7个亮点。

- 20261012

    1. compress.py 新增 剪枝后绘制 剪枝前后-计算量/参数量 的对比图。
    2. train.py AMP 自动优先使用 BF16，不支持时回退 FP16，并输出实际混合精度。
    3. 修复 configs/segment/dqsdfine_hgnetv2_s_seg.yml 忘记添加 densitycount 的bug。
    4. 适配Density-aware Query Selection检测头到OBB部分，详细文档在 docs/DQS-OBB_方法差异与论文写作说明.md。
    5. 新增WACV2026-SimConv模块。
    6. 新增ECCV2026-SCAGate模块。

- 20261022

    1. 新增基于CVPR2026-VLM4RSDet论文中的利用VLM对目标检测进行辅助训练监督的任务，在我们项目中，支持使用vlm对单模态、图图多模态、图文多模态、图图文多模态(目标检测、实例分割、旋转目标检测)等任务进行辅助监督训练。
    2. 新增<利用VLM对目标检测进行辅助训练监督的任务>的视频教程。
    3. 新增图图图三模态、图图图文四模态配置文件，具体可以参考 configs_easy 中带 3modality 的配置文件，并且提供两个三模态的数据集,具体请看configs/mutilmodality/BaiDuYunPan.txt。
    4. 新增<图图图/图图图文多模态使用教程三>的视频教程。

- 20261101
    
    1. 新增早停设置，详细可以看 docs/early_stop_使用说明.md。
    2. 图图多模态部分新增RGB法线模态的生成教程，并演示生成depth、rgb-normal模态做图图图三模态训练的视频教程。
    3. 更新UserGuide中的训练建议。
    4. 新增TGRS2026-CDBR模块。
    5. 新增自研模块-WHFF模块。
    6. 新增自研模块-EPSConv模块。
    7. 新增自研模块-ODSConv模块。
    8. 新增自研模块-HPKAB模块。
    9. 新增自研模块-SDLKB模块。
    10. 热力图、特征图、多模态推理脚本支持三图模态。
    11. 新增视频-深度学习改进实验思路指南(推荐刚入门小白看看)。

- 20261119
    
    1. 新增Mr.DETR++的decoder，示例配置文件在configs_easy/dfine-mrdetrpp.yml、configs/ultralytics-yaml/cfg-improve/decoder/dfine-s-mrdetrpp.yaml，使用说明在docs/MrDETRPP_使用说明.md。
    2. 修复部分模块在amp下会报错的bug。
    3. 图图多模态部分新增early、mid、mid-p2、mid-p3、mid-p3p4、late的模型yaml配置文件，详细可以看 configs/mutilmodality/yaml-other-version。

- 20261130

    1. 新增图图多模态自研模块-EMRWF模块。
    2. 新增图图多模态自研模块-SGDWF模块。
    3. 新增自研模块-FDACE模块。
    4. 新增自研模块-SPCA模块。
    5. 新增自研金字塔-PMRSG。
    6. 新增图图多模态自研模块-EMRWF、SGDWF模块使用说明视频。

- 20261218

    1. 优化HungarianMatcher匹配耗时与显存：代价矩阵改为按图像内padding计算（[bs, num_queries, max_gt]），避免跨图像的无效代价计算，稠密数据集（如VisDrone）下匹配提速约3倍、匹配峰值显存178MB降至31.5MB，匹配结果与旧实现完全一致（参考ultralytics #26150）。
    2. 优化DFL/FGL损失计算：常规路径复用一次log_softmax，低精度autocast路径保留cross_entropy，涉及engine/deim/deim_criterion.py、engine/obbdeim/criterion.py、engine/MrDETR/criterion.py（参考ultralytics #25329）。
    3. 优化AdamW/Adam优化器：fp16+GradScaler混合精度训练时默认开启fused实现（found_inf留在device上不回读host，step段提速约16%），FP32/BF16路径经端到端实测fused无收益保持foreach不变（参考ultralytics #26180）。
    4. 优化o2m_c的TaskAlignedAssigner与O2MCLoss：移除conflicts.any()/fg.any()/foreground.any()的显式主机同步分支，空索引由后续张量操作处理（参考ultralytics #26180）。
    5. 优化DataLoader的worker数：小数据集按batch数封顶num_workers，单batch默认退回主进程加载，显式依赖多进程时保留一个worker（参考ultralytics #25031）。
    6. 移除 P3 融合分支，将 D-FINE n 的 HS-FPN 解码器调整为使用 P4/P5 两级特征。
    7. 补充 PMRSG 的 n、m 尺寸示例，并统一模块说明与结构图引用。
    8. 新增 H2-DETR 目标检测模型（包含 HierarchicalHybridViTAdapter 主干、H2DETREncoder 编码器与 H2DETRTransformer 解码器），配置文件在 configs/h2detr 目录下（提供 S/M/L/X 配置），并同步适配推理脚本（tools/inference/detect/torch_inf.py）、Gradio 可视化界面（app/inferencer.py）、ONNX 导出（tools/deployment/export_onnx.py）与计算量统计脚本（tools/benchmark/get_info.py）。
    9. 新增批量 GPU 线性分配匹配器（engine/deim/lsap.py，基于 torch_linear_assignment._triton），HungarianMatcher 支持 lap_backend 参数（auto/gpu/scipy，默认 auto 自动优先使用 GPU 批量求解，不可用时自动回退 SciPy），并与按图像内 padding 代价矩阵计算结合，同时优化 DEIMCriterion 匹配索引计算以减少 CPU-GPU 同步并补充空目标保护。
    10. 优化去噪训练（Denoising）与损失计算：去噪训练新增 GT 数量上限与随机抽样机制，避免密集标注场景下 DN query 过度膨胀导致显存暴涨；同时将 DEIM 与 Mr.DETR++ 损失中的 IoU/GIoU 统一为对齐计算（bbox_iou_aligned_xyxy）并兼容空匹配。在 VisDrone2019-DET（configs_easy/deim.yml，batch_size=16，BF16 AMP）实测中，配合 GPU LAP 匹配器，训练速度提升约 1.38×（单 epoch 耗时减少约 27.5%），峰值显存由约 20.3 GB 降至约 8.55 GB（下降约 58%）。
    11. 新增统一的模型计算量（FLOPs）统计后端，默认使用 PyTorch 官方 FlopCounterMode（支持 SDPA 算子计数与分模块明细），同时兼容 calflops 与 thop；可在 configs/runtime.yml 中通过 flops_backend 配置，tools/benchmark/get_info.py（支持 --backend 覆盖）与模型剪枝流程均已同步接入。
    12. 更新模型剪枝教程 docs/compress_pruning_使用教程.md，补充“剪枝”与“剪枝后微调”分开执行的完整流程说明（包括 prune_model 参数用法、注意事项与常见问题）。
    13. H2-DETR 接入 Ultralytics-YAML（DEIM_MG）框架：在 engine/h2detr 与 engine/extre_module/tasks.py 中新增并注册 HierarchicalStem、H2C2f、H2ViTStage、H2RepNCSPELAN4 及 HierarchicalHybridViTAdapter / H2DETRTransformer；在 configs/ultralytics-yaml-h2-detr 下新增 S/M/L/X 运行与基础模型配置（h2detr_{s,m,l,x}_mg.yml、cfg/）以及覆盖 attention、backbone、csp-block、downsample、featurefusion、featurepreprocess、neck、stem、transformer、upsample 共 10 大类的改进模块示例配置（cfg-improve/）；同时新增权重转换脚本 tools/transform_weight/transform_h2vit.py（支持将官方 H2ViT 权重转换为 DEIM_MG 格式的 *_MG.pth）及 weight/h2vits 下载说明。
    14. 新增 H2-DETR 图图多模态目标检测配置（configs/mutilmodality-h2-detr）：提供 S/M/L/X 多模态运行配置（h2detr_{s,m,l,x}_mm_runtime_only.yml）与标准双模态/三模态 YAML（yaml/，包含带 H2ViT 预训练主干与全展开两套模板）；在 yaml-other-version/ 下提供 early、mid-p3、mid-p3p4、mid、late 共 5 类多模态融合结构变体（附 README.md 说明）；并在 image-fusion-yaml/emrwf+sgdwf/ 下补充结合自研融合模块 EMRWF/SGDWF 的 H2-DETR 多模态示例配置。
    15. 优化预训练权重加载保护与部署幂等性：DEIM_MG 与 OVDEIM_MG 新增 skip_backbone_pretrained 参数，在断点续训/微调（train.py）、推理脚本（tools/inference/detect/torch_inf.py）、Gradio 界面（app/inferencer.py）及 ONNX 导出（tools/deployment/export_onnx.py）中自动跳过 H2ViT/MG 预训练主干加载；同时修复 engine/deim/hybrid_encoder.py 中 ConvNormLayer_fuse.convert_to_deploy() 重复调用报错的问题，使其具备幂等性。
    16. 在 configs_easy 目录下新增 H2-DETR 单文件开箱即用配置：h2-detr.yml（单模态）、h2-detr-mm.yml（双模态）与 h2-detr-3modality.yml（三模态），默认启用 H2ViT 预训练主干、ImageNet Normalize、H2-DETR 分层学习率与 74 epoch 调度、lap_backend: auto 与 use_amp: false；同时在 requirements.txt 中补充 GPU 批量线性分配依赖 torch-linear-assignment>=0.1.0。
    17. 修复一些已知多卡训练问题。

- 20261230

    1. 新增AAAI2027-RAGCBlock模块。
    2. 新增AAAI2027-RAGCOperator模块。
    3. 新增TPAMI2026-MASS模块。
    4. 新增arXiv2026-CGFF模块。
    5. 新增arXiv2026-ContextGuidedLoGStem模块。
    6. 新增arXiv2026-HPRB模块。
    7. 修复一些模块无法在FP16/BF16下正常训练的问题。
    8. 新增自研模块-CMRGB模块。
    9. 新增自研模块-FCSAB模块。
    10. 新增自研模块-FDRGB模块。
    11. 新增LOOP-DINO-ConvNextV2 Backbone。预训练权重在群公告自取。
    12. 优化图文开放词汇（OV）文本采样与增强对齐：`RandomLoadTexts` 支持随机打乱有效文本槽位，`LookupTextFeats` 输出 `text_mask`；修复单/多模态 MixUp 与 CopyBlend 下样本文本顺序不一致导致的标签语义错位问题。
    13. 新增语义对比去噪（`SemanticDenoisingEmbed`）并适配全系 OV 解码器动态类别数，同时去噪阶段支持 `valid_class_mask`，避免标签噪声采样到空白填充槽。
    14. 全链路打通 OV 有效文本掩码 `text_mask`：在模型、解码器、`ClassEmbed`、文本引导融合模块及分类损失中屏蔽空白填充槽位，避免训练梯度 NaN 并支持动态类别维度计算。
    15. 优化 OV 对比头（`lang_scale`/`lang_bias`）与 `text_adapter` 归一化/偏置参数的零权重衰减保护，并同步更新 OV 配置文件的优化器分组。
    16. 修复加载旧版 DEIM_MG 模型权重或剪枝权重的一些bug。
    17. 优化 DataLoader 多进程加载，修复 DDP `warp_loader` 重建 DataLoader 时丢失 `persistent_workers`、`prefetch_factor` 等参数的问题。
    18. 默认限制 CPU 线程库与 OpenCV 线程数，减少多 worker 训练时的线程争抢。
    19. 新增 `channels_last`（NHWC）训练支持，通过 `--channels-last` 开启，自动跳过不兼容模块，默认关闭。
    20. 优化训练与评估循环：合并非有限值检测、批量回传 loss 与预测结果以减少 CPU-GPU 同步；修复 `AdamW` 加载断点后 AMP scaling 状态不同步的问题。
    21. 优化模型前向：缓存 anchors 与位置编码、减少重复内存拷贝，并加速 IoU、mask 转框与 COCO 标签映射计算。
    22. 优化 COCO 多边形转 mask 与分割 RLE 编码速度。
    23. 优化视频推理：支持异步写视频、BGR 原地绘制与 `inference_mode`，减少图像格式转换开销。
    24. 导出新增 `--trt-opt-level` 参数设置 TensorRT 优化等级，未安装 `onnxslim` 时自动回退到纯 ONNX 简化。
    25. 优化启动与导入速度：扩展模块改为按需延迟加载，延后导入 `calflops`、`timm` 等可选依赖，GPU Hungarian 扩展延后编译。

### 7. 目前已有的模块

- engine/extre_module/custom_nn/attention 

    1. engine/extre_module/custom_nn/attention/SEAM.py
    2. CVPR2021|engine/extre_module/custom_nn/attention/ca.py
    3. ICASSP2023|engine/extre_module/custom_nn/attention/ema.py
    4. ICML2021|engine/extre_module/custom_nn/attention/simam.py
    5. ICCV2023|engine/extre_module/custom_nn/attention/lsk.py
    6. WACV2024|engine/extre_module/custom_nn/attention/DeformableLKA.py
    7. engine/extre_module/custom_nn/attention/mlca.py
    8. BIBM2024|engine/extre_module/custom_nn/attention/FSA.py
    9. AAAI2025|engine/extre_module/custom_nn/attention/CDFA.py
    10. TGRS2025|engine/extre_module/custom_nn/attention/MCA.py
    11. CVPR2025|engine/extre_module/custom_nn/attention/CASAB.py 
    12. NN2025|engine/extre_module/custom_nn/attention/KSFA.py
    13. TPAMI2025|engine/extre_module/custom_nn/attention/GQL.py
    14. TGRS2025|engine/extre_module/custom_nn/attention/ACA.py
    15. TGRS2025|engine/extre_module/custom_nn/attention/DHPF.py
    16. TGRS2025|engine/extre_module/custom_nn/attention/ACAB.py
    17. 自研模块|engine/extre_module/custom_nn/attention/FSDA.py

- engine/extre_module/custom_nn/block

    1. engine/extre_module/custom_nn/block/RepHMS.py
    2. 自研模块|engine/extre_module/custom_nn/block/rgcspelan.py
    3. TPAMI2025|engine/extre_module/custom_nn/block/MANet.py
    4. 自研模块｜engine/extre_module/custom_nn/block/CBIMS.py

- engine/extre_module/custom_nn/conv_module

    1. CVPR2021|engine/extre_module/custom_nn/conv_module/dbb.py
    2. IEEETIP2024|engine/extre_module/custom_nn/conv_module/deconv.py
    3. ICCV2023|engine/extre_module/custom_nn/conv_module/dynamic_snake_conv.py
    4. CVPR2023|engine/extre_module/custom_nn/conv_module/pconv.py
    5. AAAI2025|engine/extre_module/custom_nn/conv_module/psconv.py
    6. CVPR2025|engine/extre_module/custom_nn/conv_module/ShiftwiseConv.py
    7. engine/extre_module/custom_nn/conv_module/wdbb.py
    8. engine/extre_module/custom_nn/conv_module/deepdbb.py
    9. ECCV2024|engine/extre_module/custom_nn/conv_module/wtconv2d.py
    10. CVPR2023|engine/extre_module/custom_nn/conv_module/ScConv.py
    11. engine/extre_module/custom_nn/conv_module/dcnv2.py
    12. CVPR2024|engine/extre_module/custom_nn/conv_module/DilatedReparamConv.py
    13. engine/extre_module/custom_nn/conv_module/gConv.py
    14. CVPR2024|engine/extre_module/custom_nn/conv_module/IDWC.py
    15. engine/extre_module/custom_nn/conv_module/DSA.py
    16. CVPR2025|engine/extre_module/custom_nn/conv_module/FDConv.py
    17. CVPR2023|engine/extre_module/custom_nn/conv_module/dcnv3.py
    18. CVPR2024|engine/extre_module/custom_nn/conv_module/dcnv4.py
    19. CVPR2024|engine/extre_module/custom_nn/conv_module/DynamicConv.py
    20. CVPR2024|engine/extre_module/custom_nn/conv_module/FADC.py
    21. CVPR2023|engine/extre_module/custom_nn/conv_module/SMPConv.py
    22. MIA2025|engine/extre_module/custom_nn/conv_module/FourierConv.py
    23. CVPR2024|engine/extre_module/custom_nn/conv_module/SFSConv.py
    24. ICCV2025|engine/extre_module/custom_nn/conv_module/MBRConv.py
    25. ICCV2025|engine/extre_module/custom_nn/conv_module/ConvAttn.py
    26. ICCV2025|engine/extre_module/custom_nn/conv_module/Converse2D.py
    27. CVPR2025|engine/extre_module/custom_nn/conv_module/gcconv.py
    28. ACCV2024|engine/extre_module/custom_nn/conv_module/RMBC.py
    29. CVPR2026|engine/extre_module/custom_nn/conv_module/DEGConv.py
    30. TGRS2026|engine/extre_module/custom_nn/conv_module/CKConv.py
    31. 自研模块｜engine/extre_module/custom_nn/conv_module/AGIDWC.py
    32. 自研模块｜engine/extre_module/custom_nn/conv_module/MSIDWC.py
    33. ICML2026|engine/extre_module/custom_nn/conv_module/PolyConv.py
    34. 自研模块｜engine/extre_module/custom_nn/conv_module/FAKConv.py
    35. TGRS2026|engine/extre_module/custom_nn/conv_module/EDDConv.py
    36. WACV2026|engine/extre_module/custom_nn/conv_module/SimConv.py
    37. 自研模块｜engine/extre_module/custom_nn/conv_module/EPSConv.py
    38. 自研模块｜engine/extre_module/custom_nn/conv_module/ODSConv.py
    39. AAAI2027|engine/extre_module/custom_nn/conv_module/RAGCOperator.py

- engine/extre_module/custom_nn/upsample

    1. CVPR2024|engine/extre_module/custom_nn/upsample/eucb.py
    2. CVPR2024|engine/extre_module/custom_nn/upsample/eucb_sc.py
    3. engine/extre_module/custom_nn/upsample/WaveletUnPool.py
    4. ICCV2019|engine/extre_module/custom_nn/upsample/CARAFE.py
    5. ICCV2023|engine/extre_module/custom_nn/upsample/DySample.py
    6. ICCV2025|engine/extre_module/custom_nn/upsample/Converse2D_Up.py
    7. CVPR2025|engine/extre_module/custom_nn/upsample/DSUB.py
    8. 自研模块｜engine/extre_module/custom_nn/upsample/FEUCB.py
    9. 自研模块｜engine/extre_module/custom_nn/upsample/DOGEUCB.py

- engine/extre_module/custom_nn/downsample

    1. IEEETIP2020|engine/extre_module/custom_nn/downsample/gcnet.py
    2. 自研模块|engine/extre_module/custom_nn/downsample/lawds.py 
    3. engine/extre_module/custom_nn/downsample/WaveletPool.py
    4. engine/extre_module/custom_nn/downsample/ADown.py
    5. engine/extre_module/custom_nn/downsample/YOLOV7Down.py
    6. engine/extre_module/custom_nn/downsample/SPDConv.py
    7. engine/extre_module/custom_nn/downsample/HWD.py
    8. engine/extre_module/custom_nn/downsample/DRFD.py
    9. TGRS2025|engine/extre_module/custom_nn/conv_module/FSConv.py
    10. 自研模块|engine/extre_module/custom_nn/downsample/FSCGD.py
    11. TGRS2026|engine/extre_module/custom_nn/downsample/MSAD.py
    12. CVPR2026|engine/extre_module/custom_nn/downsample/WaveletDownsample.py

- engine/extre_module/custom_nn/stem

    1. engine/extre_module/custom_nn/stem/SRFD.py
    2. engine/extre_module/custom_nn/stem/LoG.py
    3. ICCV2023|engine/extre_module/custom_nn/stem/RepStem.py
    4. 自研模块｜engine/extre_module/custom_nn/stem/ODALStem.py
    5. 自研模块｜engine/extre_module/custom_nn/stem/DPAS.py
    6. 自研模块｜engine/extre_module/custom_nn/stem/WGFS.py
    7. arXiv2026|engine/extre_module/custom_nn/stem/ContextGuidedLoGStem.py

- engine/extre_module/custom_nn/featurefusion

    1. 自研模块|engine/extre_module/custom_nn/featurefusion/cgfm.py
    2. BMVC2024|engine/extre_module/custom_nn/featurefusion/msga.py
    3. CVPR2024|engine/extre_module/custom_nn/featurefusion/mfm.py
    4. IEEETIP2023|engine/extre_module/custom_nn/featurefusion/CSFCN.py
    5. BIBM2024|engine/extre_module/custom_nn/featurefusion/mpca.py
    6. ACMMM2024|engine/extre_module/custom_nn/featurefusion/wfu.py
    7. CVPR2025|engine/extre_module/custom_nn/featurefusion/GDSAFusion.py
    8. engine/extre_module/custom_nn/featurefusion/PST.py
    9. TGRS2025|engine/extre_module/custom_nn/featurefusion/MSAM.py
    10. INFFUS2025|engine/extre_module/custom_nn/featurefusion/DPCF.py
    11. CVRP2025|engine/extre_module/custom_nn/featurefusion/LCA.py
    12. TGRS2025|engine/extre_module/custom_nn/featurefusion/HFFE.py
    13. TGRS2025|engine/extre_module/custom_nn/featurefusion/MFPM.py
    14. TGRS2025|engine/extre_module/custom_nn/featurefusion/ERM.py
    15. TIP2025|engine/extre_module/custom_nn/featurefusion/CAFM.py
    16. 自研模块｜engine/extre_module/custom_nn/featurefusion/DAF.py
    17. CVPR2026|engine/extre_module/custom_nn/featurefusion/SFSFusion.py
    18. CVPR2026｜engine/extre_module/custom_nn/featurefusion/FAAFusion.py
    19. PR2026|engine/extre_module/custom_nn/featurefusion/HAFFormer.py
    20. 自研模块｜engine/extre_module/custom_nn/featurefusion/LowFrequencyFeatureFusion.py
    21. 自研模块｜engine/extre_module/custom_nn/featurefusion/DCGRM.py
    22. 自研模块｜engine/extre_module/custom_nn/featurefusion/MSCRM.py
    23. TPAMI2025|engine/extre_module/custom_nn/featurefusion/LPRM.py
    24. TCSVT2026|engine/extre_module/custom_nn/featurefusion/MAFusion.py
    25. TGRS2026|engine/extre_module/custom_nn/featurefusion/CFDM.py
    26. TGRS2026|engine/extre_module/custom_nn/featurefusion/WFAM.py
    27. ECCV2026|engine/extre_module/custom_nn/featurefusion/SCAGate.py
    28. 自研模块｜engine/extre_module/custom_nn/featurefusion/WHFF.py
    29. arXiv2026|engine/extre_module/custom_nn/featurefusion/CGFF.py

- engine/extre_module/custom_nn/module

    1. AAAI2025|engine/extre_module/custom_nn/module/APBottleneck.py
    2. CVPR2025|engine/extre_module/custom_nn/module/efficientVIM.py
    3. CVPR2023|engine/extre_module/custom_nn/module/fasterblock.py
    4. CVPR2024|engine/extre_module/custom_nn/module/starblock.py
    5. engine/extre_module/custom_nn/module/DWR.py
    6. CVPR2024|engine/extre_module/custom_nn/module/UniRepLKBlock.py
    7. CVPR2025|engine/extre_module/custom_nn/module/mambaout.py
    8. AAAI2024|engine/extre_module/custom_nn/module/DynamicFilter.py
    9. engine/extre_module/custom_nn/module/StripBlock.py
    10. TGRS2024|engine/extre_module/custom_nn/module/elgca.py
    11. CVPR2024|engine/extre_module/custom_nn/module/LEGM.py
    12. ICCV2023|engine/extre_module/custom_nn/module/iRMB.py
    13. TPAMI2025|engine/extre_module/custom_nn/module/MSBlock.py
    14. ICLR2024|engine/extre_module/custom_nn/module/FATBlock.py
    15. CVPR2024|engine/extre_module/custom_nn/module/MSCB.py
    16. engine/extre_module/custom_nn/module/LEGBlock.py
    17. engine/extre_module/custom_nn/module/GLSA.py
    18. CVPR2025|engine/extre_module/custom_nn/module/RCB.py
    19. ECCV2024|engine/extre_module/custom_nn/module/JDPM.py
    20. CVPR2025|engine/extre_module/custom_nn/module/vHeat.py
    21. CVPR2025|engine/extre_module/custom_nn/module/EBlock.py
    22. CVPR2025|engine/extre_module/custom_nn/module/DBlock.py
    23. ECCV2024|engine/extre_module/custom_nn/module/FMB.py
    24. CVPR2024|engine/extre_module/custom_nn/module/IDWB.py
    25. ECCV2022|engine/extre_module/custom_nn/module/LFE.py
    26. AAAI2025|engine/extre_module/custom_nn/module/FCM.py
    27. CVPR2024|engine/extre_module/custom_nn/module/RepViTBlock.py
    28. CVPR2024|engine/extre_module/custom_nn/module/PKIModule.py
    29. CVPR2024|engine/extre_module/custom_nn/module/camixer.py
    30. ICCV2025|engine/extre_module/custom_nn/module/ESC.py
    31. CVPR2025|engine/extre_module/custom_nn/module/nnWNet.py
    32. TGRS2025|engine/extre_module/custom_nn/module/ARF.py
    33. AAAI2024|engine/extre_module/custom_nn/module/CFBlock.py
    34. IJCV2024|engine/extre_module/custom_nn/module/FMA.py
    35. engine/extre_module/custom_nn/module/LWGA.py
    36. TGRS2025|engine/extre_module/custom_nn/module/CSSC.py
    37. TGRS2025|engine/extre_module/custom_nn/module/CNCM.py
    38. ICCV2025|engine/extre_module/custom_nn/module/HFRB.py
    39. ICIP2025|engine/extre_module/custom_nn/module/EVA.py
    40. CVPR2025|engine/extre_module/custom_nn/module/IEL.py
    41. MICCAI2023|engine/extre_module/custom_nn/module/MFEBlock.py
    42. AAAI2026|engine/extre_module/custom_nn/module/PartialNetBlock.py
    43. TGRS2025|engine/extre_module/custom_nn/module/DRG.py
    44. engine/extre_module/custom_nn/module/Wave2D.py
    45. TGRS2025|engine/extre_module/custom_nn/module/GLGM.py
    46. TGRS2025|engine/extre_module/custom_nn/module/MAC.py
    47. AAAI2026|engine/extre_module/custom_nn/module/SPJFB.py
    48. 自研模块｜engine/extre_module/custom_nn/module/FasterCGABlock.py
    49. CVPR2026|engine/extre_module/custom_nn/module/sparse_mamba_block.py
    50. CVPR2026|engine/extre_module/custom_nn/module/MSInit.py
    51. CVPR2026|engine/extre_module/custom_nn/module/PFG.py
    52. CVPR2026|engine/extre_module/custom_nn/module/LFP.py
    53. 自研模块|engine/extre_module/custom_nn/module/AMSI.py
    54. 自研模块|engine/extre_module/custom_nn/module/CMSI.py
    55. 自研模块|engine/extre_module/custom_nn/module/FMSI.py
    56. 自研模块|engine/extre_module/custom_nn/module/HPFGA.py
    57. 自研模块|engine/extre_module/custom_nn/module/DPFGA.py
    58. 自研模块|engine/extre_module/custom_nn/module/HOIE.py
    59. 自研模块|engine/extre_module/custom_nn/module/ADIE.py
    60. 自研模块|engine/extre_module/custom_nn/module/CSIE.py
    61. TGRS2025|engine/extre_module/custom_nn/module/DSEBlock.py
    62. TGRS2025|engine/extre_module/custom_nn/module/LaSEA.py
    63. CVPR2026|engine/extre_module/custom_nn/module/SFEB.py
    64. TIP2026|engine/extre_module/custom_nn/module/FourierSR.py
    65. CVPR2026｜engine/extre_module/custom_nn/module/FrequencyCM.py
    66. AAAI2026|engine/extre_module/custom_nn/module/RFGM.py
    67. CVPR2026｜engine/extre_module/custom_nn/module/IRA.py
    68. TGRS2026|engine/extre_module/custom_nn/module/DMSSP.py
    69. ECCV2026｜engine/extre_module/custom_nn/module/PKIBlockV2.py
    70. 自研模块｜engine/extre_module/custom_nn/module/BCIM.py
    71. 自研模块｜engine/extre_module/custom_nn/module/DGCM.py
    72. 自研模块｜engine/extre_module/custom_nn/module/EFCM.py
    73. ICML2026|engine/extre_module/custom_nn/module/AMCM.py
    74. TGRS2026|engine/extre_module/custom_nn/module/CDBR.py
    75. 自研模块｜engine/extre_module/custom_nn/module/HPKAB.py
    76. 自研模块｜engine/extre_module/custom_nn/module/SDLKB.py
    77. arXiv2026|engine/extre_module/custom_nn/module/HPRB.py(包含HPRB、WASM、MDPFASE)
    78. AAAI2027|engine/extre_module/custom_nn/module/RAGCBlock.py
    79. 自研模块|engine/extre_module/custom_nn/module/CMRGB.py
    80. 自研模块|engine/extre_module/custom_nn/module/FCSAB.py
    81. 自研模块|engine/extre_module/custom_nn/module/FDRGB.py

- engine/extre_module/custom_nn/neck

    1. 自研模块|engine/extre_module/custom_nn/neck/FDPN.py(里面有三个自研模块FocusFeature、DynamicFrequencyFocusFeature、AlignmentGuidedFocusFeature)

- engine/extre_module/custom_nn/neck_module

    1. TPAMI2025|engine/extre_module/custom_nn/neck_module/HyperCompute.py
    2. engine/extre_module/custom_nn/neck_module/HyperACE.py
    3. engine/extre_module/custom_nn/neck_module/GoldYOLO.py
    4. AAAI2025|engine/extre_module/custom_nn/neck_module/HS_FPN.py
    5. engine/extre_module/custom_nn/neck_module/ASF.py
    6. engine/extre_module/custom_nn/neck_module/CTrans.py
    7. PR2026|engine/extre_module/custom_nn/neck_module/A3FPN.py

- engine/extre_module/custom_nn/norm

    1. ICML2024|engine/extre_module/custom_nn/transformer/repbn.py
    2. CVPR2025|engine/extre_module/custom_nn/transformer/dyt.py
    3. engine/extre_module/custom_nn/norm/derf.py

- engine/extre_module/custom_nn/transformer

    1. ICLR2025|engine/extre_module/custom_nn/transformer/PolaLinearAttention.py
    2. CVPR2023|engine/extre_module/custom_nn/transformer/biformer.py
    3. CVPR2023|engine/extre_module/custom_nn/transformer/CascadedGroupAttention.py
    4. CVPR2022|engine/extre_module/custom_nn/transformer/DAttention.py
    5. ICLR2022|engine/extre_module/custom_nn/transformer/DPBAttention.py
    6. CVPR2024|engine/extre_module/custom_nn/transformer/AdaptiveSparseSA.py
    7. engine/extre_module/custom_nn/transformer/GSA.py
    8. engine/extre_module/custom_nn/transformer/RSA.py
    9. ECCV2024|engine/extre_module/custom_nn/transformer/FSSA.py
    10. AAAI2025|engine/extre_module/custom_nn/transformer/DilatedGCSA.py
    11. AAAI2025|engine/extre_module/custom_nn/transformer/DilatedMWSA.py
    12. CVPR2024|engine/extre_module/custom_nn/transformer/SHSA.py
    13. IJCAI2024|engine/extre_module/custom_nn/transformer/CTA.py
    14. IJCAI2024|engine/extre_module/custom_nn/transformer/SFA.py
    15. engine/extre_module/custom_nn/transformer/MSLA.py
    16. ACMMM2025|engine/extre_module/custom_nn/transformer/CPIA_SA.py
    17. NN2025|engine/extre_module/custom_nn/transformer/TokenSelectAttention.py
    18. CVPR2025|engine/extre_module/custom_nn/transformer/TAB.py
    19. TPAMI2025|engine/extre_module/custom_nn/transformer/LRSA.py
    20. ICCV2025|engine/extre_module/custom_nn/transformer/MALA.py
    21. ICML2023|engine/extre_module/custom_nn/transformer/MUA.py
    22. ACMMM2025|engine/extre_module/custom_nn/transformer/EGSA.py
    23. ACMMM2025|engine/extre_module/custom_nn/transformer/SWSA.py
    24. AAAI2026|engine/extre_module/custom_nn/transformer/DHOGSA.py
    25. NeurIPS2025|engine/extre_module/custom_nn/transformer/CBSA.py
    26. TGRS2025|engine/extre_module/custom_nn/transformer/DPWA.py
    27. TIP2025|engine/extre_module/custom_nn/transformer/DWM_MSA.py
    28. CVPR2026|engine/extre_module/custom_nn/transformer/BinaryAttention.py
    29. CVPR2025|engine/extre_module/custom_nn/transformer/wca.py
    30. 自研模块|engine/extre_module/custom_nn/transformer/ADHOGSA.py
    31. AAAI2026|engine/extre_module/custom_nn/transformer/CirculantAttention.py
    32. CVPR2026|engine/extre_module/custom_nn/transformer/WDAM.py
    33. TGRS2026｜engine/extre_module/custom_nn/transformer/GLCDM.py
    34. ICIP2026|engine/extre_module/custom_nn/transformer/SDTA.py
    35. CVPR2026F|engine/extre_module/custom_nn/transformer/SAA.py
    36. TGRS2026|engine/extre_module/custom_nn/transformer/MSAM.py
    37. TCSVT2026|engine/extre_module/custom_nn/transformer/ACE.py
    38. CVPR2026|engine/extre_module/custom_nn/transformer/SpatialEnhancedAttention.py
    39. CVPR2026|engine/extre_module/custom_nn/transformer/WACGA.py
    40. 自研模块｜engine/extre_module/custom_nn/transformer/FDACE.py
    41. 自研模块｜engine/extre_module/custom_nn/transformer/SPCA.py

- engine/extre_module/custom_nn/mlp

    1. CVPR2024|engine/extre_module/custom_nn/mlp/ConvolutionalGLU.py
    2. IJCAI2024|engine/extre_module/custom_nn/mlp/DFFN.py
    3. ICLR2024|engine/extre_module/custom_nn/mlp/FMFFN.py
    4. CVPR2024|engine/extre_module/custom_nn/mlp/FRFN.py
    5. ECCV2024|engine/extre_module/custom_nn/mlp/EFFN.py 
    6. WACV2025|engine/extre_module/custom_nn/mlp/SEFN.py
    7. ICLR2025|engine/extre_module/custom_nn/mlp/KAN.py
    8. CVPR2025|engine/extre_module/custom_nn/mlp/EDFFN.py
    9. ICVJ2024|engine/extre_module/custom_nn/mlp/DML.py
    10. AAAI2026|engine/extre_module/custom_nn/mlp/DIFF.py
    11. 自研模块|engine/extre_module/custom_nn/mlp/MCCG.py
    12. 自研模块|engine/extre_module/custom_nn/mlp/DSRG.py
    13. CVPR2026｜engine/extre_module/custom_nn/mlp/AFFN.py
    14. 自研模块｜engine/extre_module/custom_nn/mlp/MSAFFN.py
    15. 自研模块｜engine/extre_module/custom_nn/mlp/GLSFFN.py
    16. ICML2026|engine/extre_module/custom_nn/mlp/PolyMLP.py

- engine/extre_module/custom_nn/mamba

    1. AAAI2025|engine/extre_module/custom_nn/mamba/SS2D.py
    2. CVPR2025|engine/extre_module/custom_nn/mamba/ASSM.py
    3. CVPR2025|engine/extre_module/custom_nn/mamba/SAVSS.py
    4. CVPR2025|engine/extre_module/custom_nn/mamba/MobileMamba/mobilemamba.py
    5. CVPR2025|engine/extre_module/custom_nn/mamba/MaIR.py
    6. TGRS2025|engine/extre_module/custom_nn/mamba/GLVSS.py
    7. ICCV2025|engine/extre_module/custom_nn/mamba/VSSD.py
    8. ICCV2025|engine/extre_module/custom_nn/mamba/TinyViM.py
    9. INFFUS2025|engine/extre_module/custom_nn/mamba/CSI.py
    10. TIP2025|engine/extre_module/custom_nn/mamba/SFMB.py
    11. TGRS2025|engine/extre_module/custom_nn/mamba/GLSS.py
    12. TGRS2025|engine/extre_module/custom_nn/mamba/GLSS2D.py
    13. CVPR2026|engine/extre_module/custom_nn/mamba/TransMixer.py
    14. CVPR2026|engine/extre_module/custom_nn/mamba/sparse_state_space.py
    15. AAAI2026|engine/extre_module/custom_nn/mamba/GradMamba.py
    16. AAAI2026|engine/extre_module/custom_nn/mamba/PatchMamba.py
    17. TPAMI2026|engine/extre_module/custom_nn/mamba/MASS.py

- engine/extre_module/custom_nn/moe

    1. engine/extre_module/custom_nn/moe/moe_module.py

- engine/extre_module/custom_nn/featurepreprocess

    1. TGRS2025|engine/extre_module/custom_nn/featurepreprocess/FAENet.py

- engine/extre_module/custom_nn/image_fusion

    1. 自研模块|engine/extre_module/custom_nn/image_fusion/EMRWF.py
    2. 自研模块｜engine/extre_module/custom_nn/image_fusion/SGDWF.py

- engine/extre_module/custom_nn/text_fusion

    1. 自研模块|engine/extre_module/custom_nn/text_fusion/DTPGC.py
    2. 自研模块|engine/extre_module/custom_nn/text_fusion/GAMSDG.py
    3. 自研模块|engine/extre_module/custom_nn/text_fusion/SCPGA.py

- engine/extre_module/custom_nn/image_fusion

    1. 自研模块｜engine/extre_module/custom_nn/image_fusion/EMRWF.py
    2. 自研模块｜engine/extre_module/custom_nn/image_fusion/SGDWF.py

- iou
    
    - GIoU：https://arxiv.org/abs/1902.09630
    - DIoU / CIoU：https://arxiv.org/abs/1911.08287
    - EIoU (Focal and Efficient IoU)：https://arxiv.org/abs/2101.08158
    - SIoU：https://arxiv.org/abs/2205.12740
    - Shape-IoU：https://arxiv.org/abs/2312.17663
    - PIoU / PIoU2 (Powerful-IoU)：https://www.sciencedirect.com/science/article/abs/pii/S0893608023006640

- 积木模块,示例教程engine/extre_module/custom_nn/module/example.py

    1. YOLOV5|C3
    2. YOLOV8|C2f
    3. YOLO11|C3k2
    4. TPAMI2025|MANet
    5. TPAMI2024|MetaFormer_Block
    6. TPAMI2024+CVPR2025|MetaFormer_Mona
    7. TPAMI2024+CVPR2025+WACV2025|MetaFormer_SEFN
    8. TPAMI2024+CVPR2025+WACV2025|MetaFormer_Mona_SEFN

- 创新课程代码<标识着是那个课程中的代码，详细可以去看对应的课程视频>

    1. 顶会中的Partial创新思想课程|engine/extre_module/innovate/CVPR2020_GhostConv.py
    2. 顶会中的Partial创新思想课程|engine/extre_module/innovate/CVPR2023_PartialConv.py
    3. CVPR2025-MobileMamba中的Long-Range WTB-Mamba二次创新|engine/extre_module/innovate/CVPR2025_MobileMamba.py
    4. TGRS2025-HighFrequencyDirectionInjection创新思想课程|engine/extre_module/innovate/TGRS2025_HFDI.py

### 8. 课程合计

-------------------------------------------- 基础疑问直播回放和一些功能性文件的使用教程 <这部分没有观看顺序> --------------------------------------------

其中基础疑问解答系列的视频可以在群文件中的群在线文档查看这期讲了什么问题。
1. 20250402基础疑问解答直播回放
2. 20250416基础疑问解答直播回放
3. featuremap脚本使用教程
4. heatmap脚本使用教程
5. tools/inference/torch_inf.py教程
6. 20250513基础疑问解答直播回放
7. 20250618基础疑问解答直播回放
8. 20250704基础疑问解答直播回放
9. 20250910基础疑问解答直播回放
10. DEIMV2移植代码说明
11. tp_fp_fn_analysis脚本使用教程
12. 目标跟踪ByteTrack的使用教程

-------------------------------------------- 创新课题 --------------------------------------------

1. 小目标检测网络架构专题一群课题直播回放
2. 小目标检测网络架构专题二
3. 顶会中的Partial创新思想课程
4. CVPR2025-MobileMamba中的Long-Range WTB-Mamba二次创新直播回放
5. 自监督最强巨兽DINOV3在DEIM、DFine中的配置文件说明和注意点
6. DQ-DETR的创新系列一｜如何在自己的yml上使用DQ-DETR的思想
7. DQ-DETR的创新系列二｜如何拆解Dynamic-Query和Counting-Guided Feature Enhancement
8. DQ-DETR的创新系列三｜DQDFineTransformer计算量太大了？怎么去分析？怎么去降？怎么去创新？
9. DQ-DETR的创新系列四｜CGFE是什么？怎么去创新？
10. DQS-DETR的创新系列一｜如何在自己的yml上使用DQS
11. DQS-DETR的创新系列二｜DQS流程讲解
12. TGRS2025-HighFrequencyDirectionInjection创新思想课程
13. ES-MoE动态路由网络教程
14. YOLO-MS中的MSBlock与GQL教程
15. RTDETRV3-训练策略教程
16. 利用VLM对目标检测进行辅助训练监督的任务

-------------------------------------------- 基础教程补充版 (这部分建议理解完基础课程全部再看) --------------------------------------------

1. 如何快速得知每个改进模块的输入输出格式相关信息
2. 这个项目内的通道数是怎么传递的？特别是backbone与encoder部分，对后续的改进很重要！
3. 主干进阶改进方案一-给每个stage设定不同的参数
4. 主干进阶改进方案二-给每个stage使用不同的改进结构
5. 改进模型后参数量和计算量变得非常大怎么办？为什么会这样？怎么解决？
6. 如何使用其他的IOU-Loss
7. UserGuide-Easy.md版本使用教程

-------------------------------------------- 特殊配置文件-进阶教程(这部分必须要看完理解完基础课程全部才能看，不然百分百不看懂) <这部分没有观看顺序> --------------------------------------------

1. engine/extre_module/custom_nn/featurefusion/mpca.py
2. 如何使用engine/extre_module/custom_nn/transformer改进HybridEncoder中的Transformer
3. engine/extre_module/custom_nn/module.py的搭积木神器(万物皆可融)教程-上集
3. engine/extre_module/custom_nn/module.py的搭积木神器(万物皆可融)教程-中集
4. engine/extre_module/custom_nn/module.py的搭积木神器(万物皆可融)教程-下集
5. engine/extre_module/custom_nn/mlp/SEFN.py
6. engine/extre_module/custom_nn/neck/FDPN.py
7. engine/extre_module/custom_nn/module/LWGA.py

-------------------------------------------- Ultralytics配置文件版本教程 <即使你使用配置文件方式去跑也建议B站的基础视频和项目内的其他视频都看一下，对后面做二次创新时候的代码有帮助> --------------------------------------------

1. 原始配置文件讲解
2. 怎么使用预训练权重
3. Ultralytics配置文件版本的热力图和特征图脚本使用教程
4. 注册模块示例教程一
5. 注册模块示例教程二(Conv、attention部分)
6. 注册模块示例教程三(module、block部分)
7. 注册模块示例教程四(搭积木神器(万物皆可融)部分)
8. 注册模块示例教程五(HyperACE)
9. 注册模块示例教程六(featurefusion部分)
10. 自研模块FDPN在配置文件中的实现讲解
11. YOLO13中的HyperACE在DEIM中的应用
12. 注册模块示例教程七(transformer部分)
13. 注册模块示例教程八(GOLD-YOLO)
14. GOLO-YOLO在DEIM中的应用(包含怎么对其二次创新)
15. HS-FPN怎么融合到DEIM？
16. 怎么用module、block中的模块去改进主干网络？
17. 从0搭建一个yaml！以CVPR2025-nnWNet为例.
18. 如何使用项目内的conv_module和attention部分去改进CSP里面的残差块.
19. TIMM、DINOV3在Ultralytics中如何使用

-------------------------------------------- 知识蒸馏 --------------------------------------------

1. 知识蒸馏原理讲解
2. 知识蒸馏使用教程
3. 逻辑蒸馏的讲解1-DETR检测头大白话讲解
4. 逻辑蒸馏的讲解2-逻辑蒸馏的讲解
5. 一些关于蒸馏的注意点(蒸馏实验前必看)
6. 蒸馏中出现教师模型和配置文件一直显示不匹配的问题解决思路

-------------------------------------------- 模型导出(onnx,tensorrt-engine) --------------------------------------------

1. 模型导出教程(onnx,tensorrt-engine)
2. onnx,engine版本模型推理教程
3. onnx,engine版本模型精度测试教程

-------------------------------------------- 实例分割 --------------------------------------------

1. 实例分割训练使用教程一
2. 实例分割训练使用教程二-Ultralytics配置文件版本教程
3. 实例分割实现讲解
4. 实例分割训练、测试过程可视化
5. DQS-DETR在实例分割中的应用

-------------------------------------------- 旋转目标检测 --------------------------------------------

1. 旋转目标检测使用教程一

-------------------------------------------- DFine/DEIM 图图多模态教程 --------------------------------------------

1. 图图多模态使用教程一
2. 图图多模态使用教程二
3. 图图图/图图图文多模态使用教程三
4. 如何使用一个库生成深度模态、RGB法线模态，并使用三模态进行训练？
5. 图图多模态自研模块-EMRWF、SGDWF模块使用说明

-------------------------------------------- DFine/DEIM 图文/图图文多模态教程 --------------------------------------------

1. 图文多模态的使用教程一

-------------------------------------------- 论文解读系列 --------------------------------------------

1. 论文精读｜ESWA2026-ETO-DFGR
2. 深度学习常见对比实验问题QA
3. 深度学习常见泛化实验问题QA
4. 深度学习常见基础模型、改进模型实验问题QA
5. 深度学习常见数据集问题QA
6. 深度学习常见消融实验问题QA
7. 论文精读｜ECCV2026-FSDCDETR
8. 论文可优化方向分析系列一
9. 实验设计的7个亮点