# Bar 双目图像增强

三个 IsaacLab Bar 的 JAX 训练配置默认关闭左右相机的随机几何增强。以下参数任选一个加到训练命令末尾。

- `--model.geometric-augmentation` 开启双目同步随机裁剪（保留宽高的 95%）、缩放回原尺寸和 ±5° 随机旋转。
- `--model.no-geometric-augmentation` 关闭上述增强，省略参数效果相同。

## 颜色增强

颜色增强与几何增强独立。`pi05_isaaclab_bar_100_lora` 默认关闭颜色和几何增强，无需额外参数。另两个 Bar 配置仍默认开启颜色增强。使用 `--model.color-augmentation` 可开启双目同步颜色增强。验证和推理只使用固定预处理。恢复训练时请沿用原实验的增强参数。

要关闭全部随机图像增强，在训练命令末尾加上 `--model.no-geometric-augmentation --model.no-color-augmentation`。

要只增强亮度和对比度，可添加以下参数。

```bash
--model.color-augmentation \
--model.color.brightness=0.3 \
--model.color.contrast=0.4 \
--model.color.saturation=0 \
--model.color.hue=0 \
--model.color.probability=0.5
```

各项参数取值范围为 0 到 1。强度设为 0 可关闭对应项。亮度、对比度、饱和度、色调的默认强度分别为 0.3、0.4、0、0.1。旧版 Augmax 没有应用饱和度计算结果，因此默认保持饱和度不变。现在显式设置非零饱和度即可启用。概率参数控制整组颜色增强，默认每对图像有 50% 的概率应用。总开关关闭时所有颜色参数均不生效。

## 保存训练时的增强图像

使用 JAX 训练脚本 `scripts/train.py`、`scripts/train_best_loss.py` 或
`scripts/train_best_val_loss.py` 时，在原有训练命令中加入：

```bash
--save-augmentation-images
```

不加此参数时默认不保存。该功能支持 `pi05_isaaclab_bar_lora`、`pi05_isaaclab_bar_100_lora` 和
`pi05_isaaclab_bar_lora_center_crop` 配置，需要单个训练进程。保存的样图遵循训练的几何和颜色增强设置。

启用后，开始或恢复训练的第一步保存一组，之后默认每 1000 步随机抽取一个训练样本，分别保存左右相机增强后的 PNG。图像默认保存在：

```text
/model/training_image_samples/<配置名>/<实验名>/
```

文件名包含训练前的步数、批次内的样本编号和相机名。要修改抽样间隔，例如每 2000 步，在命令中额外加入 `--augmentation-image-save-interval=2000`。可以用 `--augmentation-image-save-dir` 修改保存根目录。
