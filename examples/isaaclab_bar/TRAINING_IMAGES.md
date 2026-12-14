# Bar 双目图像增强

三个 IsaacLab Bar 的 JAX 训练配置默认关闭左右相机的随机几何增强。以下参数任选一个加到训练命令末尾。

- `--model.geometric-augmentation` 开启双目同步随机裁剪（保留宽高的 95%）、缩放回原尺寸和 ±5° 随机旋转。
- `--model.no-geometric-augmentation` 关闭上述增强，省略参数效果相同。

两种设置都保留训练时的颜色增强和原配置的固定尺寸预处理。验证和推理不使用随机增强。若要延续之前开启双目几何增强的实验，恢复训练时请显式添加开启参数。

## 保存训练时的增强图像

使用 JAX 训练脚本 `scripts/train.py`、`scripts/train_best_loss.py` 或
`scripts/train_best_val_loss.py` 时，在原有训练命令中加入：

```bash
--save-augmentation-images
```

不加此参数时默认不保存。该功能支持 `pi05_isaaclab_bar_lora`、`pi05_isaaclab_bar_100_lora` 和
`pi05_isaaclab_bar_lora_center_crop` 配置，需要单个训练进程。保存的样图遵循训练的几何增强开关。

启用后，开始或恢复训练的第一步保存一组，之后默认每 1000 步随机抽取一个训练样本，分别保存左右相机增强后的 PNG。图像默认保存在：

```text
/model/training_image_samples/<配置名>/<实验名>/
```

文件名包含训练前的步数、批次内的样本编号和相机名。要修改抽样间隔，例如每 2000 步，在命令中额外加入 `--augmentation-image-save-interval=2000`。可以用 `--augmentation-image-save-dir` 修改保存根目录。
