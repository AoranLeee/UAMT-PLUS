# Uncertainty-aware Self-ensembling Model for Semi-supervised 3D Left Atrium Segmentation
by [Lequan Yu](http://yulequan.github.io), [Shujun Wang](https://emmaw8.github.io/), [Xiaomeng Li](https://xmengli999.github.io/), [Chi-Wing Fu](http://www.cse.cuhk.edu.hk/~cwfu/), [Pheng-Ann Heng](http://www.cse.cuhk.edu.hk/~pheng/). 

### News 
重要的内容在最后，请看到最后。
We add our processed h5 data for LA segmentation. Please consider citing the summary paper when you use the data.

### Introduction

This repository is for our MICCAI 2019 paper '[Uncertainty-aware Self-ensembling Model for Semi-supervised 3D Left Atrium Segmentation](https://arxiv.org/abs/1907.07034)'. 


### Installation
This repository is based on PyTorch 0.4.1.

### Usage

1. Clone the repository:

   ```shell
   git clone https://github.com/yulequan/UA-MT.git
   cd UA-MT
   ```
2. Put the data in `data/2018LA_Seg_TrainingSet`.
   
3. Train the model:
 
   ```shell
   cd code
   python train_LA_meanteacher_certainty_unlabel.py --gpu 0
   ```

### Citation

If UA-MT is useful for your research, please consider citing:

    @inproceedings{yu2018pu,
         title={Uncertainty-aware Self-ensembling Model for Semi-supervised 3D Left Atrium Segmentation},
         author={Yu, Lequan and Wang, Shujun and Li, Xiaomeng and Fu, Chi-Wing and Heng, Pheng-Ann},
         booktitle = {MICCAI},
         year = {2019} }

If you use the LA segmentation data, please also consider citing:

      @article{xiong2020global,
         title={A Global Benchmark of Algorithms for Segmenting Late Gadolinium-Enhanced Cardiac Magnetic Resonance Imaging},
         author={Xiong, Zhaohan and Xia, Qing and Hu, Zhiqiang and Huang, Ning and Vesal, Sulaiman and Ravikumar, Nishant and Maier, Andreas and Li, Caizi and Tong,          Qianqian and Si, Weixin and others},
         journal={Medical Image Analysis},
         year={2020} }

### Note for data

We provided the processed h5 data in the `data` folder. You can refer the code in `code/dataloaders/la_heart_processing.py` to process your own data.


### Questions

Please contact 'ylqzd2011@gmail.com'


开始训练指令：
cd code
python train_LA_meanteacher_certainty.py --consistency_type uac --uncertainty_type uac （选择uac方式）

查看tensorboard：
tensorboard --logdir=./model/UAMT/log/

ACDC和Brats19是我找来的数据集，在这个实验中还没用上，都是h5格式的，有需要可以直接使用
本实验使用的是LA数据集，在data中

依赖安装：
配置文件可以使用freeze.yml或者requirements.txt

注意：
我github连在了code上了，而不是整个UAMT-PLUS上，我也不知道我当时脑子抽了为什么这么搞。所以很崩溃。
如果你不需要之前的记录的话，可以删掉.git文件，然后在UAMT-PLUS文件夹下连git仓库
code放在https://gitee.com/aoran-lee/uamtp.git下，可以随时自取（但是只包含code文件夹下的内容）