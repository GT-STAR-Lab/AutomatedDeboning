<h1 align="center">
	Towards Automated Chicken Deboning via Learning-based Dynamically-Adaptive 6-DoF Multi-Material Cutting
</h1>
<h4 align="center">
    ICRA 2026
</h4>
<p align="center">
    <a href="https://star-lab.cc.gatech.edu/team/zhaodong-yang/">Zhaodong Yang</a><sup>1</sup>,
    Ai-Ping Hu<sup>1,2</sup>,
    <a href="https://harishravichandar.com/">Harish Ravichandar</a><sup>1</sup>
    <br>
    <sup>1</sup>Georgia Institute of Technology
    <sup>2</sup>Georgia Tech Research Institute
    <br>
</p>
<div align="center">
<a href='https://arxiv.org/abs/2510.15376'><img alt='arXiv' src='https://img.shields.io/badge/arXiv-2510.15376-red.svg'></a> &nbsp;&nbsp;&nbsp;&nbsp;
<a href='https://hal-zhaodong-yang.github.io/MultiMaterialWebsite/'><img alt='Project Website' src='https://img.shields.io/badge/Project-Website-8A2BE2'></a> &nbsp;&nbsp;&nbsp;&nbsp;
<a href='https://www.printables.com/model/1641449-3d-printing-parts-for-multi-material-manipulation'><img alt='3D Models' src='https://img.shields.io/badge/Printables-3D--Models-orange?logo=printables&logoColor=white'></a> &nbsp;&nbsp;&nbsp;&nbsp;
<img alt="ICRA 2026" src="https://img.shields.io/badge/Accepted-ICRA--2026-blue">
</div>

![first image](./media/088754_rp1.gif)

### Installation

```
conda create -n deformable python=3.9.19
conda activate deformable
pip install matplotlib
pip install scipy
pip install taichi
pip install stable-baselines3
```

For hardware deploy on UR5 robot:

```
pip install math3d ikpy imutils pyserial bitstring pymodbus pyrealsense2 opencv-python
```



### Residual Policy Training in Simulation

To run the simulation without residual policy:

```
python -m mpm3d.mpm3d_gym_wrapped.py
```



<img src="./media/RP1_gif.gif" style="zoom:80%;" />

Run the residual policy training:

```
python train_residual.py
```

To train with specific training steps and without rendering:

```
python train_residual.py --training_steps=50000 --headless
```

To evaluate the trained model:

```
python train_residual.py --eval --model_dir=./replace/with/your/checkpoint/directory
```





### 2D MPM-CPIC Interactive Example

```
python -m mpm2d.mpm2d.py
```

Drag the 2D "knife" with your mouse to cut through the material:

<img src="./media/mpm2d_interactive.gif" alt="2d mpm" style="zoom:67%;" />
