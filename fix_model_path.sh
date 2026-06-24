# 在你的 ubuntu 上执行此脚本
# 临时修复已构建镜像的模型路径

CONTAINER_NAME="fraud-temp"
IMAGE_NAME="fraud-detect:arm64"

# 1. 启动临时容器
echo "启动临时容器..."
docker run --name $CONTAINER_NAME $IMAGE_NAME sleep infinity

# 2. 复制模型到正确路径
echo "复制模型文件..."
docker cp $CONTAINER_NAME:/app/models/fallback_model/finetuned /tmp/finetuned_quantized
docker cp /tmp/finetuned_quantized $CONTAINER_NAME:/app/models/finetuned_quantized

# 3. 提交为新镜像
echo "提交新镜像..."
docker commit $CONTAINER_NAME $IMAGE_NAME

# 4. 清理
echo "清理临时容器..."
docker rm -f $CONTAINER_NAME

# 5. 验证
echo "验证模型文件..."
docker run --rm $IMAGE_NAME ls -la /app/models/finetuned_quantized/

echo "完成！现在可以使用修复后的镜像了。"