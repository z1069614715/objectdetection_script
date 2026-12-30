# YOLO-Master项目详细说明

##### 本项目包含标准版和众多DLC，标准版和DLC是分开售卖，不是差价关系，而且DLC需要依赖标准版才能跑。

##### 这个YOLO-Master跟我现在用的yolo有什么区别呢？

从实验和论文论述这两个主要方向来看，YOLO-Master能给大家带来全新角度。例如在模块挑选上：可能我这个方向大家都会用全局特征提取模块来做特征提取，但是全局特征模块这么多？只能一个一个跑，但是对于YOLO-Master中，我们开发了一个混合专家模式，可以只是自定义专家类型，比如我一共有8个专家，我可以设置2个A模块，2个B模块，以此类推，然后让模型在训练的时候自适应选择这个数据集该用什么？从写论文的角度来看，这个也是全新的思路，特别是做泛化实验，结构由数据投票 → 每换一个数据集，就得到一次差异化结果，大概思路是这样，我也会同步去构思这些新思路，到时候会更新到项目内的视频中。而且我们单模态版本就配备对训练后的模型做专家剪枝，这个也同样适合后面的多模态，都是通用的。

### YOLO-Master-标准版项目内容说明

##### 模块列表(这些模块均已在代码中注册好，只需要修改yaml可以直接实验)

- ultralytics/nn/extra_modules/attention(配置文件在ultralytics/cfg/models/master/v0_10/improve/attention)

    1. ultralytics/nn/extra_modules/attention/MultiSEAM.py
    2. CVPR2021|ultralytics/nn/extra_modules/attention/ca.py
    3. ICASSP2023|ultralytics/nn/extra_modules/attention/ema.py
    4. ICML2021|ultralytics/nn/extra_modules/attention/simam.py
    5. ICCV2023|ultralytics/nn/extra_modules/attention/lsk.py
    6. WACV2024|ultralytics/nn/extra_modules/attention/DeformableLKA.py
    7. ultralytics/nn/extra_modules/attention/mlca.py
    8. BIBM2024|ultralytics/nn/extra_modules/attention/FSA.py
    9. AAAI2025|ultralytics/nn/extra_modules/attention/CDFA.py
    10. TGRS2025|ultralytics/nn/extra_modules/attention/MCA.py
    11. CVPR2025|ultralytics/nn/extra_modules/attention/CASAB.py 
    12. NN2025|ultralytics/nn/extra_modules/attention/KSFA.py
    13. TGRS2025|ultralytics/nn/extra_modules/attention/ACA.py
    14. TGRS2025|ultralytics/nn/extra_modules/attention/DHPF.py
    15. TGRS2025|ultralytics/nn/extra_modules/attention/ACAB.py
    16. 自研模块|ultralytics/nn/extra_modules/attention/FSDA.py

- ultralytics/nn/extra_modules/conv_module(此部分内容教程可以看GuideVideo-Project.md中的改进模块-使用教程的第一节)

    1. CVPR2021|ultralytics/nn/extra_modules/conv_module/dbb.py
    2. TIP2024|ultralytics/nn/extra_modules/conv_module/deconv.py
    3. ICCV2023|ultralytics/nn/extra_modules/conv_module/dynamic_snake_conv.py
    4. CVPR2023|ultralytics/nn/extra_modules/conv_module/pconv.py
    5. AAAI2025|ultralytics/nn/extra_modules/conv_module/psconv.py
    6. CVPR2025|ultralytics/nn/extra_modules/conv_module/ShiftwiseConv.py
    7. ultralytics/nn/extra_modules/conv_module/wdbb.py
    8. ultralytics/nn/extra_modules/conv_module/deepdbb.py
    9. ECCV2024|ultralytics/nn/extra_modules/conv_module/wtconv2d.py
    10. CVPR2023|ultralytics/nn/extra_modules/conv_module/ScConv.py
    11. ultralytics/nn/extra_modules/conv_module/dcnv2.py
    12. CVPR2024|ultralytics/nn/extra_modules/conv_module/DilatedReparamConv.py
    13. ultralytics/nn/extra_modules/conv_module/gConv.py
    14. CVPR2024|ultralytics/nn/extra_modules/conv_module/IDWC.py
    15. ultralytics/nn/extra_modules/conv_module/DSA.py
    16. CVPR2025|ultralytics/nn/extra_modules/conv_module/FDConv.py
    17. CVPR2023|ultralytics/nn/extra_modules/conv_module/dcnv3.py
    18. CVPR2024|ultralytics/nn/extra_modules/conv_module/dcnv4.py
    19. CVPR2024|ultralytics/nn/extra_modules/conv_module/DynamicConv.py
    20. CVPR2024|ultralytics/nn/extra_modules/conv_module/FADC.py
    21. CVPR2023|ultralytics/nn/extra_modules/conv_module/SMPConv.py
    22. MIA2025|ultralytics/nn/extra_modules/conv_module/FourierConv.py
    23. CVPR2024|ultralytics/nn/extra_modules/conv_module/SFSConv.py
    24. ICCV2025|ultralytics/nn/extra_modules/conv_module/ConvAttn.py
    25. ICCV2025|ultralytics/nn/extra_modules/conv_module/Converse2D.py
    26. CVPR2025|ultralytics/nn/extra_modules/conv_module/gcconv.py
    27. ACCV2024|ultralytics/nn/extra_modules/conv_module/RMBC.py
    28. CVPR2026|ultralytics/nn/extra_modules/conv_module/DEGConv.py
    29. TGRS2026|ultralytics/nn/extra_modules/conv_module/CKConv.py
    30. 自研模块|ultralytics/nn/extra_modules/conv_module/AGIDWC.py
    31. 自研模块|ultralytics/nn/extra_modules/conv_module/MSIDWC.py
    32. ICML2026|ultralytics/nn/extra_modules/conv_module/PolyConv.py
    33. 自研模块|ultralytics/nn/extra_modules/conv_module/FAKConv.py
    34. TGRS2026|ultralytics/nn/extra_modules/conv_module/EDDConv.py
    35. WACV2026|ultralytics/nn/extra_modules/conv_module/SimConv.py
    36. 自研模块|ultralytics/nn/extra_modules/conv_module/EPSConv.py
    37. 自研模块|ultralytics/nn/extra_modules/conv_module/ODSConv.py
    38. AAAI2027|ultralytics/nn/extra_modules/conv_module/RAGCOperator.py

- ultralytics/nn/extra_modules/stem(配置文件在ultralytics/cfg/models/master/v0_10/improve/stem)

    1. ultralytics/nn/extra_modules/stem/SRFD.py
    2. ultralytics/nn/extra_modules/stem/LoG.py
    3. ICCV2023|ultralytics/nn/extra_modules/stem/RepStem.py
    4. 自研模块|ultralytics/nn/extra_modules/stem/ODALStem.py
    5. 自研模块|ultralytics/nn/extra_modules/stem/DPAS.py
    6. 自研模块|ultralytics/nn/extra_modules/stem/WGFS.py
    7. arXiv2026|ultralytics/nn/extra_modules/stem/ContextGuidedLoGStem.py

- ultralytics/nn/extra_modules/upsample(配置文件在ultralytics/cfg/models/master/v0_10/improve/upsample)

    1. CVPR2024|ultralytics/nn/extra_modules/upsample/eucb.py
    2. CVPR2024|ultralytics/nn/extra_modules/upsample/eucb_sc.py
    3. ultralytics/nn/extra_modules/upsample/WaveletUnPool.py
    4. ICCV2019|ultralytics/nn/extra_modules/upsample/CARAFE.py
    5. ICCV2023|ultralytics/nn/extra_modules/upsample/DySample.py
    6. ICCV2025|ultralytics/nn/extra_modules/upsample/Converse2D_Up.py
    7. CVPR2025|ultralytics/nn/extra_modules/upsample/DSUB.py
    8. 自研模块|ultralytics/nn/extra_modules/upsample/FEUCB.py
    9. 自研模块|ultralytics/nn/extra_modules/upsample/DOGEUCB.py

- ultralytics/nn/extra_modules/downsample(配置文件在ultralytics/cfg/models/master/v0_10/improve/downsample)

    1. TIP2020|ultralytics/nn/extra_modules/downsample/gcnet.py
    2. 自研模块|ultralytics/nn/extra_modules/downsample/lawds.py 
    3. ultralytics/nn/extra_modules/downsample/WaveletPool.py
    4. ultralytics/nn/extra_modules/downsample/ADown.py
    5. ultralytics/nn/extra_modules/downsample/YOLOV7Down.py
    6. ultralytics/nn/extra_modules/downsample/SPDConv.py
    7. ultralytics/nn/extra_modules/downsample/HWD.py
    8. ultralytics/nn/extra_modules/downsample/DRFD.py
    9. TGRS2025|ultralytics/nn/extra_modules/downsample/FSConv.py
    10. 自研模块|ultralytics/nn/extra_modules/downsample/EdgeLAWDS.py
    11. 自研模块|ultralytics/nn/extra_modules/downsample/FreqLAWDS.py
    12. 自研模块|ultralytics/nn/extra_modules/downsample/RouterLAWDS.py
    13. 自研模块|ultralytics/nn/extra_modules/downsample/FSCGD.py
    14. TGRS2026|ultralytics/nn/extra_modules/downsample/DMSSP.py
    15. TGRS2026|ultralytics/nn/extra_modules/downsample/MSAD.py
    16. CVPR2026|ultralytics/nn/extra_modules/downsample/WaveletDownsample.py

- ultralytics/nn/extra_modules/module(此部分内容教程可以看GuideVideo-Project.md中的改进模块-使用教程的第一和三节)

    1. AAAI2025|ultralytics/nn/extra_modules/module/APBottleneck.py
    2. CVPR2025|ultralytics/nn/extra_modules/module/efficientVIM.py
    3. CVPR2023|ultralytics/nn/extra_modules/module/fasterblock.py
    4. CVPR2024|ultralytics/nn/extra_modules/module/starblock.py
    5. ultralytics/nn/extra_modules/module/DWR.py
    6. CVPR2024|ultralytics/nn/extra_modules/module/UniRepLKBlock.py
    7. CVPR2025|ultralytics/nn/extra_modules/module/mambaout.py
    8. AAAI2024|ultralytics/nn/extra_modules/module/DynamicFilter.py
    9. ultralytics/nn/extra_modules/module/StripBlock.py
    10. TGRS2024|ultralytics/nn/extra_modules/module/elgca.py
    11. CVPR2024|ultralytics/nn/extra_modules/module/LEGM.py
    12. ICCV2023|ultralytics/nn/extra_modules/module/iRMB.py
    13. TPAMI2025|ultralytics/nn/extra_modules/module/MSBlock.py
    14. ICLR2024|ultralytics/nn/extra_modules/module/FATBlock.py
    15. CVPR2024|ultralytics/nn/extra_modules/module/MSCB.py
    16. ultralytics/nn/extra_modules/module/LEGBlock.py
    17. ultralytics/nn/extra_modules/module/GLSA.py
    18. CVPR2025|ultralytics/nn/extra_modules/module/RCB.py
    19. ECCV2024|ultralytics/nn/extra_modules/module/JDPM.py
    20. CVPR2025|ultralytics/nn/extra_modules/module/vHeat.py
    21. CVPR2025|ultralytics/nn/extra_modules/module/EBlock.py
    22. CVPR2025|ultralytics/nn/extra_modules/module/DBlock.py
    23. ECCV2024|ultralytics/nn/extra_modules/module/FMB.py
    24. CVPR2024|ultralytics/nn/extra_modules/module/IDWB.py
    25. ECCV2022|ultralytics/nn/extra_modules/module/LFE.py
    26. AAAI2025|ultralytics/nn/extra_modules/module/FCM.py
    27. CVPR2024|ultralytics/nn/extra_modules/module/RepViTBlock.py
    28. CVPR2024|ultralytics/nn/extra_modules/module/PKIBlock.py
    29. CVPR2024|ultralytics/nn/extra_modules/module/camixer.py
    30. ICCV2025|ultralytics/nn/extra_modules/module/ESC.py
    31. TGRS2025|ultralytics/nn/extra_modules/module/ARF.py
    32. AAAI2024|ultralytics/nn/extra_modules/module/CFBlock.py
    33. IJCV2024|ultralytics/nn/extra_modules/module/FMA.py
    34. ultralytics/nn/extra_modules/module/LWGA.py
    35. TGRS2025|ultralytics/nn/extra_modules/module/CSSC.py
    36. TGRS2025|ultralytics/nn/extra_modules/module/CNCM.py
    37. ICCV2025|ultralytics/nn/extra_modules/module/HFRB.py
    38. ICIP2025|ultralytics/nn/extra_modules/module/EVA.py
    39. CVPR2025|ultralytics/nn/extra_modules/module/IEL.py
    40. MICCAI2023|ultralytics/nn/extra_modules/module/MFEBlock.py
    41. AAAI2026|ultralytics/nn/extra_modules/module/PartialNetBlock.py
    42. TGRS2025|ultralytics/nn/extra_modules/module/DRG.py
    43. ultralytics/nn/extra_modules/module/Wave2D.py
    44. TGRS2025|ultralytics/nn/extra_modules/module/GLGM.py
    45. TGRS2025|ultralytics/nn/extra_modules/module/MAC.py
    46. AAAI2026|ultralytics/nn/extra_modules/module/SPJFB.py
    47. 自研模块|ultralytics/nn/extra_modules/module/FasterCGABlock.py
    48. CVPR2026|ultralytics/nn/extra_modules/module/sparse_mamba_block.py
    49. CVPR2026|ultralytics/nn/extra_modules/module/MSInit.py
    50. CVPR2026|ultralytics/nn/extra_modules/module/PFG.py
    51. CVPR2026|ultralytics/nn/extra_modules/module/LFP.py
    52. 自研模块|ultralytics/nn/extra_modules/module/AMSI.py
    53. 自研模块|ultralytics/nn/extra_modules/module/CMSI.py
    54. 自研模块|ultralytics/nn/extra_modules/module/FMSI.py
    55. 自研模块|ultralytics/nn/extra_modules/module/HPFGA.py
    56. 自研模块|ultralytics/nn/extra_modules/module/DPFGA.py
    57. 自研模块|ultralytics/nn/extra_modules/module/HOIE.py
    58. 自研模块|ultralytics/nn/extra_modules/module/ADIE.py
    59. TGRS2025|ultralytics/nn/extra_modules/module/DSEBlock.py
    60. TGRS2025|ultralytics/nn/extra_modules/module/LaSEA.py
    61. CVPR2026|ultralytics/nn/extra_modules/module/SFEB.py
    62. TIP2026|ultralytics/nn/extra_modules/module/FourierSR.py
    63. CVPR2026|ultralytics/nn/extra_modules/module/FrequencyCM.py
    64. AAAI2026|ultralytics/nn/extra_modules/module/RFGM.py
    65. CVPR2026|ultralytics/nn/extra_modules/module/IRA.py
    66. ECCV2026|ultralytics/nn/extra_modules/module/PKIBlockV2.py
    67. 自研模块|ultralytics/nn/extra_modules/module/BCIM.py
    68. 自研模块|ultralytics/nn/extra_modules/module/DGCM.py
    69. 自研模块|ultralytics/nn/extra_modules/module/EFCM.py
    70. ICML2026|ultralytics/nn/extra_modules/module/AMCM.py
    71. TGRS2026|ultralytics/nn/extra_modules/module/CDBR.py
    72. 自研模块|ultralytics/nn/extra_modules/module/HPKAB.py
    73. 自研模块|ultralytics/nn/extra_modules/module/SDLKB.py
    74. arXiv2026|ultralytics/nn/extra_modules/module/HPRB.py
    75. AAAI2027|ultralytics/nn/extra_modules/module/RAGCBlock.py
    76. 自研模块|ultralytics/nn/extra_modules/module/CMRGB.py
    77. 自研模块|ultralytics/nn/extra_modules/module/FCSAB.py
    78. 自研模块|ultralytics/nn/extra_modules/module/FDRGB.py

- ultralytics/nn/extra_modules/block (此部分内容教程可以看GuideVideo-Project.md中的改进模块-使用教程的第一、第三和第六节)
    
    1. ultralytics/nn/extra_modules/block/CSPBlock.py
    2. TPAMI2025|ultralytics/nn/extra_modules/block/MANet.py
    3. TPAMI2024|ultralytics/nn/extra_modules/block/MetaFormer.py
    4. ultralytics/nn/extra_modules/block/RepHMS.py
    5. 自研模块|ultralytics/nn/extra_modules/block/CBIMS.py

- ultralytics/nn/extra_modules/transformer(此部分内容教程可以看GuideVideo-Project.md中的改进模块-使用教程的第一和三节)

    1. ICLR2025|ultralytics/nn/extra_modules/transformer/PolaLinearAttention.py
    2. CVPR2023|ultralytics/nn/extra_modules/transformer/biformer.py
    3. CVPR2023|ultralytics/nn/extra_modules/transformer/CascadedGroupAttention.py
    4. CVPR2022|ultralytics/nn/extra_modules/transformer/DAttention.py
    5. ICLR2022|ultralytics/nn/extra_modules/transformer/DPBAttention.py
    6. CVPR2024|ultralytics/nn/extra_modules/transformer/AdaptiveSparseSA.py
    7. ultralytics/nn/extra_modules/transformer/GSA.py
    8. ultralytics/nn/extra_modules/transformer/RSA.py
    9. ECCV2024|ultralytics/nn/extra_modules/transformer/FSSA.py
    10. AAAI2025|ultralytics/nn/extra_modules/transformer/DilatedGCSA.py
    11. AAAI2025|ultralytics/nn/extra_modules/transformer/DilatedMWSA.py
    12. CVPR2024|ultralytics/nn/extra_modules/transformer/SHSA.py
    13. IJCAI2024|ultralytics/nn/extra_modules/transformer/CTA.py
    14. IJCAI2024|ultralytics/nn/extra_modules/transformer/SFA.py
    15. ultralytics/nn/extra_modules/transformer/MSLA.py
    16. ACMMM2025|ultralytics/nn/extra_modules/transformer/CPIA_SA.py
    17. NN2025|ultralytics/nn/extra_modules/transformer/TokenSelectAttention.py
    18. CVPR2025|ultralytics/nn/extra_modules/transformer/TAB.py
    19. TPAMI2025|ultralytics/nn/extra_modules/transformer/LRSA.py
    20. ICCV2025|ultralytics/nn/extra_modules/transformer/MALA.py
    21. ICML2023|ultralytics/nn/extra_modules/transformer/MUA.py
    22. ACMMM2025|ultralytics/nn/extra_modules/transformer/EGSA.py
    23. ACMMM2025|ultralytics/nn/extra_modules/transformer/SWSA.py
    24. AAAI2026|ultralytics/nn/extra_modules/transformer/DHOGSA.py
    25. NeurIPS2025|ultralytics/nn/extra_modules/transformer/CBSA.py
    26. TGRS2025|ultralytics/nn/extra_modules/transformer/DPWA.py
    27. TIP2025|ultralytics/nn/extra_modules/transformer/DWM_MSA.py
    28. CVPR2026|ultralytics/nn/extra_modules/transformer/BinaryAttention.py
    29. CVPR2025|ultralytics/nn/extra_modules/transformer/wca.py
    30. TGRS2026|ultralytics/nn/extra_modules/transformer/CGTA.py
    31. TGRS2026|ultralytics/nn/extra_modules/transformer/LCGA.py
    32. AAAI2026|ultralytics/nn/extra_modules/transformer/CirculantAttention.py
    33. CVPR2026|ultralytics/nn/extra_modules/transformer/WDAM.py
    34. TGRS2026|ultralytics/nn/extra_modules/transformer/GLCDM.py
    35. ICIP2026|ultralytics/nn/extra_modules/transformer/SDTA.py
    36. CVPR2026F|ultralytics/nn/extra_modules/transformer/SAA.py
    37. TGRS2026|ultralytics/nn/extra_modules/transformer/MSAM.py
    38. TCSVT2026|ultralytics/nn/extra_modules/transformer/ACE.py
    39. CVPR2026|ultralytics/nn/extra_modules/transformer/SpatialEnhancedAttention.py
    40. CVPR2026|ultralytics/nn/extra_modules/transformer/WACGA.py
    41. 自研模块|ultralytics/nn/extra_modules/transformer/FDACE.py
    42. 自研模块|ultralytics/nn/extra_modules/transformer/SPCA.py

- ultralytics/nn/extra_modules/mamba(此部分内容教程可以看GuideVideo-Project.md中的改进模块-使用教程的第一课和第三课)

    1. AAAI2025|ultralytics/nn/extra_modules/mamba/SS2D.py
    2. CVPR2025|ultralytics/nn/extra_modules/mamba/ASSM.py
    3. CVPR2025|ultralytics/nn/extra_modules/mamba/SAVSS.py
    4. CVPR2025|ultralytics/nn/extra_modules/mamba/MobileMamba/mobilemamba.py
    5. CVPR2025|ultralytics/nn/extra_modules/mamba/MaIR.py
    6. TGRS2025|ultralytics/nn/extra_modules/mamba/GLVSS.py
    7. ICCV2025|ultralytics/nn/extra_modules/mamba/VSSD.py
    8. ICCV2025|ultralytics/nn/extra_modules/mamba/TinyViM.py
    9. INFFUS2025|ultralytics/nn/extra_modules/mamba/CSI.py
    10. TIP2025|ultralytics/nn/extra_modules/mamba/SFMB.py
    11. TGRS2025|ultralytics/nn/extra_modules/mamba/GLSS.py
    12. TGRS2025|ultralytics/nn/extra_modules/mamba/GLSS2D.py
    13. CVPR2026|ultralytics/nn/extra_modules/mamba/TransMixer.py
    14. CVPR2026|ultralytics/nn/extra_modules/mamba/sparse_state_space.py
    15. AAAI2026|ultralytics/nn/extra_modules/mamba/GradMamba.py
    16. AAAI2026|ultralytics/nn/extra_modules/mamba/PatchMamba.py
    17. TPAMI2026|ultralytics/nn/extra_modules/mamba/MASS.py

- ultralytics/nn/extra_modules/mlp(此部分内容教程可以看GuideVideo-Project.md中的改进模块-使用教程的第三课)

    1. CVPR2024|ultralytics/nn/extra_modules/mlp/ConvolutionalGLU.py
    2. IJCAI2024|ultralytics/nn/extra_modules/mlp/DFFN.py
    3. ICLR2024|ultralytics/nn/extra_modules/mlp/FMFFN.py
    4. CVPR2024|ultralytics/nn/extra_modules/mlp/FRFN.py
    5. ECCV2024|ultralytics/nn/extra_modules/mlp/EFFN.py 
    6. WACV2025|ultralytics/nn/extra_modules/mlp/SEFN.py
    7. ICLR2025|ultralytics/nn/extra_modules/mlp/KAN.py
    8. CVPR2025|ultralytics/nn/extra_modules/mlp/EDFFN.py
    9. ICVJ2024|ultralytics/nn/extra_modules/mlp/DML.py
    10. AAAI2026|ultralytics/nn/extra_modules/mlp/DIFF.py
    11. 自研模块|ultralytics/nn/extra_modules/mlp/MCCG.py
    12. 自研模块|ultralytics/nn/extra_modules/mlp/DSRG.py
    13. CVPR2026|ultralytics/nn/extra_modules/mlp/AFFN.py
    14. 自研模块|ultralytics/nn/extra_modules/mlp/MSAFFN.py
    15. 自研模块|ultralytics/nn/extra_modules/mlp/GLSFFN.py
    16. ICML2026|ultralytics/nn/extra_modules/mlp/PolyMLP.py

- ultralytics/nn/extra_modules/neck(配置文件在ultralytics/cfg/models/master/v0_10/improve/neck)

    1. ultralytics/nn/extra_modules/neck/ASF.py
    2. ultralytics/nn/extra_modules/neck/BiFPN.py
    3. AAAI2022|ultralytics/nn/extra_modules/neck/CTrans.py
    4. ultralytics/nn/extra_modules/neck/EfficientRepBiPAN.py
    5. ultralytics/nn/extra_modules/neck/GFPN.py
    6. ultralytics/nn/extra_modules/neck/HSFPN.py
    7. AAAI2025|ultralytics/nn/extra_modules/neck/HS_FPN.py
    8. TPAMI2025|ultralytics/nn/extra_modules/neck/HyperComputeModule.py
    9. ultralytics/nn/extra_modules/neck/SlimNeck.py
    10. ultralytics/nn/extra_modules/neck/GoldYOLO.py
    11. ultralytics/nn/extra_modules/neck/EMBSFPN.py
    12. ultralytics/nn/extra_modules/neck/FDPN.py((里面有三个自研模块FocusFeature、DynamicFrequencyFocusFeature、AlignmentGuidedFocusFeature))
    13. PR2026|ultralytics/nn/extra_modules/neck/A3FPN.py

- ultralytics/nn/extra_modules/featurefusion(配置文件在ultralytics/cfg/models/master/v0_10/improve/featurefusion)

    1. 自研模块|ultralytics/nn/extra_modules/featurefusion/cgfm.py
    2. BMVC2024|ultralytics/nn/extra_modules/featurefusion/msga.py
    3. CVPR2024|ultralytics/nn/extra_modules/featurefusion/mfm.py
    4. TIP2023|ultralytics/nn/extra_modules/featurefusion/CSFCN.py
    5. BIBM2024|ultralytics/nn/extra_modules/featurefusion/mpca.py
    6. ACMMM2024|ultralytics/nn/extra_modules/featurefusion/wfu.py
    7. CVPR2025|ultralytics/nn/extra_modules/featurefusion/GDSAFusion.py
    8. ultralytics/nn/extra_modules/featurefusion/PST.py
    9. TGRS2025|ultralytics/nn/extra_modules/featurefusion/MSAM.py
    10. INFFUS2025|ultralytics/nn/extra_modules/featurefusion/DPCF.py
    11. CVRP2025|ultralytics/nn/extra_modules/featurefusion/LCA.py
    12. TGRS2025|ultralytics/nn/extra_modules/featurefusion/HFFE.py
    13. TGRS2025|ultralytics/nn/extra_modules/featurefusion/MFPM.py
    14. TGRS2025|ultralytics/nn/extra_modules/featurefusion/ERM.py
    15. TIP2025|ultralytics/nn/extra_modules/featurefusion/CAFM.py
    16. TIP2024|ultralytics/nn/extra_modules/featurefusion/CGAFusion.py
    17. IF2023|ultralytics/nn/extra_modules/featurefusion/PSFM.py
    18. IF2023|ultralytics/nn/extra_modules/featurefusion/SDFM.py
    19. 自研模块|ultralytics/nn/extra_modules/featurefusion/DAF.py
    20. 自研模块|ultralytics/nn/extra_modules/featurefusion/CIDAF.py
    21. 自研模块|ultralytics/nn/extra_modules/featurefusion/WDAF.py
    22. CVPR2026|ultralytics/nn/extra_modules/featurefusion/SFSFusion.py
    23. CVPR2026|ultralytics/nn/extra_modules/featurefusion/FAAFusion.py
    24. PR2026|ultralytics/nn/extra_modules/featurefusion/HAFFormer.py
    25. 自研模块|ultralytics/nn/extra_modules/featurefusion/LowFrequencyFeatureFusion.py
    26. 自研模块|ultralytics/nn/extra_modules/featurefusion/DCGRM.py
    27. 自研模块|ultralytics/nn/extra_modules/featurefusion/MSCRM.py
    28. TPAMI2025|ultralytics/nn/extra_modules/featurefusion/LPRM.py
    29. TCSVT2026|ultralytics/nn/extra_modules/featurefusion/MAFusion.py
    30. TGRS2026|ultralytics/nn/extra_modules/featurefusion/CFDM.py
    31. TGRS2026|ultralytics/nn/extra_modules/featurefusion/WFAM.py
    32. ECCV2026|ultralytics/nn/extra_modules/featurefusion/SCAGate.py
    33. 自研模块|ultralytics/nn/extra_modules/featurefusion/WHFF.py
    34. arXiv2026|ultralytics/nn/extra_modules/featurefusion/CGFF.py

- ultralytics/nn/extra_modules/norm(此部分内容教程可以看GuideVideo-Project.md中的改进模块-使用教程的第三节)

    1. ICML2024|ultralytics/nn/extra_modules/norm/repbn.py
    2. CVPR2025|ultralytics/nn/extra_modules/norm/dyt.py
    3. ultralytics/nn/extra_modules/norm/derf.py

- ultralytics/nn/extra_modules/featurepreprocess(配置文件在ultralytics/cfg/models/master/v0_10/improve/featurepreprocess)

    1. TGRS2025|ultralytics/nn/extra_modules/featurepreprocess/FAENet.py

- ultralytics/nn/extra_modules/head(配置文件在ultralytics/cfg/models/master/v0_10/improve/head)

    1. ultralytics/nn/extra_modules/head/LSPCD.py
    2. ultralytics/nn/extra_modules/head/LQE.py
    3. ultralytics/nn/extra_modules/head/LSQE.py
    4. ultralytics/nn/extra_modules/head/DyHead.py(需要安装好mmcv)
    5. ultralytics/nn/extra_modules/head/LSCRPEDHead.py
    6. ultralytics/nn/extra_modules/head/MAGE.py

##### Loss 列表

###### 默认配置（兼容）

- cls_loss=bce
- iou_loss=ciou
- iou_aux=none

- cls_loss（分类损失）

    1. bce
    2. slide
    3. ema_slide
    4. focal
    5. varifocal
    6. qualityfocal

- iou_loss（IoU主损失）

    1. 基础形式：
       iou、giou、diou、ciou、eiou、siou、shapeiou、piou、piou2
    2. Inner形式：
       inner_<base>（例如：inner_diou、inner_ciou、inner_siou）
    3. Focaler形式：
       focaler_<base>（例如：focaler_diou、focaler_ciou、focaler_siou）
    4. MPDIoU家族：
       mpdiou、inner_mpdiou、focaler_mpdiou
    5. WiseIoU家族：
       wiseiou（等价wiseiou_wiou）
       wiseiou_<variant>
       wiseiou_inner_<variant>
       wiseiou_focaler_<variant>
    6. wise <variant> 可选值：
       iou、wiou、giou、diou、ciou、eiou、siou、shapeiou、piou、piou2、mpdiou

- iou_aux（IoU辅助损失）

    1. none
    2. gcd
    3. nwd

##### 更新说明

- 20261018

    1. 初版项目发布。
    2. 新增使用教程、模块改进使用教程视频。
    3. 项目新增280个模块。

- 20261101
    
    1. 新增三个逐空间路由模块，详细可以看新增视频-空间路由MoE(SpatialDepthMoE、SpatialKernelMoE、SpatialDilationMoE)讲解视频。
    2. 新增analyze_moe_routing.py脚本，用于分析空间路由，详细可以看新增视频-空间路由MoE(SpatialDepthMoE、SpatialKernelMoE、SpatialDilationMoE)讲解视频。
    3. 新增docs/skills/spatial-routing-analysis，用于使用ai结合分析脚本和数据集情况来做论文论点分析，详细可以看新增视频-空间路由MoE(SpatialDepthMoE、SpatialKernelMoE、SpatialDilationMoE)讲解视频。
    4. 新增视频-深度学习改进实验思路指南(推荐刚入门小白看看)。
    5. 补全训练脚本中的 baseline_monitor 参数。

- 20261116

    1. 新增 auto-ai-improve-exp(ai帮你做实验) 和 merge-model-yamls(ai帮你整合yaml) skills，详细可以看 docs/skills/skills-readme.md。
    2. 修复数个模块在amp训练下会失败的bug。
    3. 新增TGRS2026-CDBR模块。
    4. 新增自研模块-WHFF模块。
    5. 新增自研模块-EPSConv模块。
    6. 新增自研模块-ODSConv模块。
    7. 新增自研模块-HPKAB模块。
    8. 新增自研模块-SDLKB模块。
    9. 新增WACV2026-SimConv模块。
    10. 新增ECCV2026-SCAGate模块。

- 20261130

    1. 新增 compare-det-results(给两个权重和数据集，自动帮你找效果差异大的图) skills，详细可以看 docs/skills/skills-readme.md。
    2. 优化 spatial-routing-analysis skills。
    3. 保留固定小波、边缘滤波器及其他模块声明的冻结参数，防止训练初始化重新打开梯度。
    4. 新增LSQE检测头，其是LSPCD与LQE的结合版本。
    5. 新增自研模块-LSCRPED，把原LSPCD检测头从“**静态部分卷积的轻量共享头**”升级为“**通道组路由、层级感知、可稀疏调度的轻量专家共享头**”。
    6. 新增自研模块-FDACE模块。
    7. 新增自研模块-SPCA模块。
    8. 新增支持yolov8、yolo11、yolo12作为baseline，然后再在其基础上加MoE和其他改进，不一定需要在YOLO-Master为baseline，但最终需要跟YOLO-Master对比一下。
    9. 新增视频-如果以yolov8、yolo11、yolo12作为baseline，我们的改进实验应该如何做？

- 20261207
    
    1. 新增 DINOv3 ConvNeXt 骨干，提供 YOLO-Master、YOLOv8、YOLO11 和 YOLO12 四份检测配置。支持冻结骨干、全量微调。使用说明可以看 docs/dinov3_backbone_usage.md。
    2. 优化 自动批大小和显存不足恢复。AutoBatch 根据实际可用显存估算批大小。训练首轮显存不足时，会缩小批大小并重建训练与验证加载器。任务对齐分配器会先尝试在 GPU 上逐图处理，再回退到 CPU。
    3. 新增可选的 CUDA channels_last 训练，默认关闭。同时优化 EMA、MuSGD 和检测、分割、姿态、旋转框任务的损失计算。
    4. 优化数据加载。加载器根据 CPU 配额和本机训练进程数限制 worker，并降低验证阶段的预取量。

- 20261222

    1. 新增语义分割（Semantic Segmentation）模型配置，包含 YOLO-Master v0.10 标准版、lite 版，以及 YOLOv8、YOLO11、YOLO12 三个 baseline 对照配置。
    2. 优化实例分割与语义分割的训练、推理和验证速度。实例分割损失改为整批前景 anchor 统一解析并分批计算，双线性 resize、语义标签查表转换和大类别数下的 argmax 均有加速；修复单类语义分割类别权重计算错误、验证集同名掩码保存互相覆盖的问题。
    3. 新增语义分割新手使用指南 docs/semantic_segmentation_usage.md，UserGuide.md 同步补充 semantic 任务的最佳模型评选指标与模型 YAML 命名说明。
    4. 新增 SAM 3.1 支持：支持加载 SAM 3.1 权重；SAM3 语义分割模型新增 mask_threshold 参数，可自定义掩码二值化阈值（默认 0.0）。
    5. 新增 MAGE 检测训练机制（Detect_MAGE 检测头 + Rank CA-Lite 损失）及配套工具：训练时利用离线 SAM 3.1 实例掩码提供辅助监督（结合 SAM 置信度门控、动态 Mask Soft-IoU 标签分配与掩码安全的分类排序损失），推理和导出时辅助分支不执行，输出与普通 Detect 完全一致、不增加推理开销。无需分割多边形标注，直接用根目录 generate_mage_sam_masks.py 按普通 YOLO 标签生成与标签逐行对齐的 npz 掩码，配合现成的 yolo-master-MAGE.yaml 配置即可训练；数据目录、数据集 YAML（mage_aux / sam_masks_dir）及损失超参数修改说明见 docs/mage_usage.md。
    7. 新增 docs/head_module_explain/MAGE_检测头.md。
    8. 优化 auto-ai-improve-exp skill：候选排除规则改为严格按目录排除 attention、timm 和 loss 相关配置（transformer 目录下的模块不受名称或内部机制限制，可正常作为 MoE 专家参与组合）；收敛判定的尾部区间明确为 min(10, epochs×0.1)，从头重训累计最多 2 次，仍不收敛则停止并向用户汇报等待决策，避免无限重训。
    9. val.py支持语义分割的验证，优化val.py中的Model-Size计算方式，其输出Model-Size会是纯模型权重的fp16存储大小。

- 20261230

    1. 新增 analyze-model-gains skill（双权重底层提升归因诊断，支持标准版及图图/图文 DLC 的 detect 权重）：给定 baseline 与 improved 权重及数据集 data.yaml，通过全排名与工作点双口径穿透整体mAP，拆解定位精度、TIDE 6 类错误、FP/FN 细类、尺度/位置/遮挡与逐 GT 救回/回退等底层变化，自动输出 12 张出版级科研汇总图（PNG + 矢量 PDF）、按 9 条实证链分类的可视化对比图库（含局部放大与paper_callout）及中文深度诊断报告 report.md，详细用法见 docs/skills/skills-readme.md。
    2. 优化 auto-ai-improve-exp skill：候选排除规则改为严格按目录排除 attention、timm 和 loss 相关配置（transformer 目录下的模块不受名称或内部机制限制，可正常作为 MoE 专家参与组合）；收敛判定的尾部区间明确为 min(10, epochs×0.1)，从头重训累计最多 2 次，仍不收敛则停止并向用户汇报等待决策，避免无限重训。
    3. 新增AAAI2027-RAGCBlock模块。
    4. 新增AAAI2027-RAGCOperator模块。
    5. 新增TPAMI2026-MASS模块。
    6. 新增arXiv2026-CGFF模块。
    7. 新增arXiv2026-ContextGuidedLoGStem模块。
    8. 新增arXiv2026-HPRB模块。
    9. 新增自研模块-CMRGB模块。
    10. 新增自研模块-FCSAB模块。
    11. 新增自研模块-FDRGB模块。
    12. 修复一些模块无法在FP16/BF16下正常训练的问题。
    13. 优化训练、数据增强与优化器：channels_last 默认改为自动模式（非 Windows 的 NVIDIA CUDA AMP 训练及 FP16 推理自动开启，Windows、ROCm 和纯 FP32 训练默认关闭，仍可手动设 True/False）；缓存检测/旋转框损失的 anchor 并加速标签分配，改进 MixUp、翻转、格式转换与 CopyPaste 速度并修复透视变换产生异常翻转大框的问题；MuSGD 正交化引入 CUDA Graph 缓存与批量参数更新，针对 MoE 等活跃参数频繁变化的场景限制重捕获条件与次数，避免每步重复捕获图。
    14. 优化启动、推理、验证与导出速度：模型公共类和联网检测改为按需懒加载；NMS 支持 CUDA 整批合并处理并按候选框数量按需调用 torchvision；预处理在 GPU 上完成颜色转换与归一化，视频编码改为后台线程处理；检测/分割/姿态/旋转框验证改为按批分组与一次性设备拷贝、RLE 编码向量化，并优化 DOTA 结果写入和修复非切片图像合并报错；ONNX 导出干跑减为单图单次，改用内置 simplify_onnx 替代 onnxslim（onnx 要求 >=1.13.0）。
    15. 减少第三方依赖并加固张量兼容性：目标跟踪内置线性分配替代 lap，不再自动安装 lap；结果导出、benchmark 与曲线绘制不再依赖 polars（注意 to_df() 与 benchmark() 现返回内置表格对象，如需完整 polars API 可用 polars.DataFrame(...) 包装，并移除已弃用的 tojson()）；将核心模块、改进模块及各 DLC 中大量 .view() 替换为 .reshape()，避免非连续张量（含 NHWC 内存格式）下的形状转换报错。

### YOLO-Master-图文多模态base内容说明

##### 模块列表(这些模块均已在代码中注册好，只需要修改yaml可以直接实验)

- ultralytics/dlc/image_text_base/nn/text_fusion

    1. 自研模块｜ultralytics/dlc/image_text_base/nn/text_fusion/DTPGC.py
    2. 自研模块｜ultralytics/dlc/image_text_base/nn/text_fusion/GAMSDG.py
    3. 自研模块｜ultralytics/dlc/image_text_base/nn/text_fusion/SCPGA.py

##### 更新说明

- 20261018

    1. 初版项目发布。
    2. 新增使用教程、模块改进使用教程、图文多模态实验/论文论述思路视频。
    3. 项目新增3个图文融合自研模块。

- 20261223

    1. 适配标准版中的MAGE检测头。

### YOLO-Master-图文多模态pro内容说明

图文Pro部分则在特征融合和判别机制上做了全方位升级：

1. **看图微调语义**(普通做法里类别词编码完就是固定不变的，而pro会先让文本结合当前这张图的画面内容做一次自适应微调，遇到不同场景自动调整语义侧重。)
2. **多尺度通道级特征强化**(在特征送进头部前，不只关注空间上「看哪里」，还会对大中小多尺度特征逐通道做动态放大与抑制，主动凸显区分相似目标的关键细节、压制背景干扰。)
3. **目标感知与细粒度分类解耦**(把「有没有目标」和「属于哪一类」拆开独立判断，避免复杂背景下定位和细分类互相牵制，再配合可学习的文本语义校准，框得更准、分得更细。)
4. **每批次动态类别抽样训练**(训练时每批自动保留当前图里的真实类别，再随机搭配其他类别做对比学习，类别多的时候训起来更轻快，分类边界也练得更扎实。)

这一整套改进串下来，再配合项目自带的可视化分析工具，追求极致的创新要求的话，图文Pro会更加适合你！

##### 更新说明

- 20261223

    1. 适配标准版中的MAGE检测头。

### YOLO-Master-图图多模态base内容说明

##### 更新说明

- 20261108

    1. 新增 早/中/晚融合 + mid-p2/p3/p3p4 baseline 配置文件选择。
    2. 新增 深度模态、RGB法线模态、红外模态生成内容。
    3. 新增 YOLO-Master 图图Base-DLC 使用教程一。

- 20261207
    
    1. 新增两个自研模块(EMRWF、SGDWF)，说明在 image_image_base/docs/wavelet_fusion_p3_p5.md。

- 20261222

    1. 适配标准版中的MAGE检测头。

### YOLO-Master-图图多模态pro内容说明

##### 更新说明

- 20261108
    
    1. 新增 fusion-routing-analysis skill(用于分析模态专家逐空间路由的skill)、unimodal-to-mmpro-lora skill(用于根据单模态配置文件转换为lora微调的配置文件skill)。
    2. 新增 图图多模态LoRA部分大论文思路讲解。
    3. 新增 YOLO-Master 图图Pro-DLC 使用教程一。
    4. 新增 模态专家逐空间路由(MMProSpatialFusion) 模块。

- 20261222

    1. 适配标准版中的MAGE检测头。