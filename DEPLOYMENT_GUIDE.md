# LLM Predictor Docker 部署指南

## 目录
- [前置准备](#前置准备)
- [环境变量配置](#环境变量配置)
- [输入输出目录设置](#输入输出目录设置)
- [部署步骤](#部署步骤)
- [运行验证](#运行验证)
- [常见问题](#常见问题)

---

## 前置准备

### 1. 系统要求
- **操作系统**: Linux/Windows/MacOS
- **Docker 版本**: 20.10+
- **内存**: 至少 2GB 可用内存
- **磁盘空间**: 至少 2GB 可用空间

### 2. 安装 Docker

#### Linux (Ubuntu/Debian)
```bash
# 更新包索引
sudo apt-get update

# 安装 Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# 启动 Docker 服务
sudo systemctl start docker
sudo systemctl enable docker

# 验证安装
docker --version
```

#### 其他操作系统
访问 [Docker 官网](https://docs.docker.com/get-docker/) 下载对应版本的安装包。

### 3. 准备部署文件
将以下文件传输到目标服务器：
- `llm-predictor.tar` - Docker 镜像文件
- 本部署文档

---

## 环境变量配置

### 必需环境变量

#### 1. QWEN_API_BASE
**含义**: 千问 API 的基础 URL
**示例值**: `http://10.11.204.167:1087/v1`
**注意**: URL 应包含到 `/v1`，不要包含 `/chat/completions`

#### 2. QWEN_API_KEY
**含义**: 千问 API 的访问密钥
**示例值**: `your-api-key-here`
**获取方式**: 从千问 API 管理后台获取

#### 3. QWEN_MODEL
**含义**: 使用的模型名称
**示例值**: `Qwen3.6-27B`
**注意**: 模型名称必须与 API 平台上的模型名称一致

### 可选环境变量

#### 1. FRAUD_ENABLE_LLM
**含义**: 是否启用 LLM 分类
**默认值**: `1` (启用)
**可选值**: `0` (禁用), `1` (启用)

#### 2. FRAUD_ENABLE_MODEL
**含义**: 是否启用多语言模型备用分类
**默认值**: `1` (启用)
**可选值**: `0` (禁用), `1` (启用)

#### 3. FRAUD_ENABLE_RULES
**含义**: 是否启用规则分类
**默认值**: `1` (启用)
**可选值**: `0` (禁用), `1` (启用)

### 设置环境变量

#### 临时设置（当前会话有效）
```bash
export QWEN_API_BASE="http://your-api-server:port/v1"
export QWEN_API_KEY="your-api-key"
export QWEN_MODEL="your-model-name"
```

#### 永久设置（添加到 ~/.bashrc）
```bash
echo 'export QWEN_API_BASE="http://your-api-server:port/v1"' >> ~/.bashrc
echo 'export QWEN_API_KEY="your-api-key"' >> ~/.bashrc
echo 'export QWEN_MODEL="your-model-name"' >> ~/.bashrc

# 重新加载配置
source ~/.bashrc
```

#### 使用 .env 文件（推荐）
```bash
cat > .env << EOF
QWEN_API_BASE=http://your-api-server:port/v1
QWEN_API_KEY=your-api-key
QWEN_MODEL=your-model-name
EOF
```

---

## 输入输出目录设置

### 目录结构
```
deployment-directory/
├── input/              # 输入目录
│   ├── task.json      # 任务配置文件
│   └── dataset.jsonl  # 数据集文件
├── output/            # 输出目录
│   └── result-*.json  # 结果文件
└── llm-predictor.tar  # Docker 镜像
```

### 创建目录结构
```bash
# 创建部署目录
mkdir -p llm-predictor-deployment
cd llm-predictor-deployment

# 创建输入输出目录
mkdir -p input output
```

### 准备输入文件

#### 1. task.json
**含义**: 任务配置文件，定义处理参数

**创建示例**:
```bash
cat > input/task.json << 'EOF'
{
  "attemptId": "test-001",
  "resultFileName": "result.json"
}
EOF
```

**字段说明**:
- `attemptId`: 尝试 ID，用于标识本次处理
- `resultFileName`: 输出文件名

#### 2. dataset.jsonl
**含义**: 数据集文件，每行一个 JSON 对象

**创建示例**:
```bash
cat > input/dataset.jsonl << 'EOF'
{"sampleId": "1", "question": "测试文本内容"}
{"sampleId": "2", "question": "另一个测试文本"}
EOF
```

**字段说明**:
- `sampleId`: 样本唯一标识符
- `question`: 需要分类的文本内容
- `attachments`: 可选，附件文件列表

---

## 部署步骤

### 步骤 1: 传输文件到目标服务器

#### 使用 SCP 传输
```bash
# 从本地上传到服务器
scp llm-predictor.tar user@target-server:/path/to/deployment/
```

#### 使用其他方式
- FTP/SFTP
- 云存储（阿里云OSS、AWS S3等）
- U盘/移动硬盘

### 步骤 2: 加载 Docker 镜像

```bash
# 进入部署目录
cd /path/to/deployment

# 加载镜像
docker load -i llm-predictor.tar

# 验证镜像加载成功
docker images | grep llm-predictor
```

**预期输出**:
```
llm-predictor   latest   abc123def456   2 minutes ago   489MB
```

### 步骤 3: 验证环境变量

```bash
# 检查环境变量是否设置
echo "BASE: $QWEN_API_BASE"
echo "MODEL: $QWEN_MODEL"
echo "KEY: ${QWEN_API_KEY:0:10}..."  # 只显示前10个字符
```

**如果环境变量为空，需要重新设置**。

### 步骤 4: 准备测试数据

```bash
# 确保输入文件存在
ls -la input/
cat input/task.json
head -5 input/dataset.jsonl
```

### 步骤 5: 运行容器

#### 一次性运行（推荐）
```bash
docker run --rm \
  -v "$(pwd)/input:/arena/input" \
  -v "$(pwd)/output:/arena/output" \
  -e QWEN_API_BASE \
  -e QWEN_API_KEY \
  -e QWEN_MODEL \
  llm-predictor:latest
```

#### 使用 .env 文件运行
```bash
docker run --rm \
  -v "$(pwd)/input:/arena/input" \
  -v "$(pwd)/output:/arena/output" \
  --env-file .env \
  llm-predictor:latest
```

#### 后台运行
```bash
docker run -d \
  --name llm-predictor \
  -v "$(pwd)/input:/arena/input" \
  -v "$(pwd)/output:/arena/output" \
  -e QWEN_API_BASE \
  -e QWEN_API_KEY \
  -e QWEN_MODEL \
  --restart unless-stopped \
  llm-predictor:latest
```

---

## 运行验证

### 1. 检查容器日志

```bash
# 查看实时日志
docker logs -f llm-predictor

# 查看最近 100 行日志
docker logs --tail 100 llm-predictor
```

**预期输出**:
```
[LLM] Raw response: {"sampleId": "1", "answer": "3"}
[LLM] Raw response: {"sampleId": "2", "answer": "1"}
wrote result: /arena/output/result-test-001.json
```

### 2. 检查输出文件

```bash
# 查看输出目录
ls -la output/

# 查看结果文件
cat output/result-*.json
```

### 3. 验证结果格式

**正确的 JSON 格式**:
```json
{
  "attemptId": "test-001",
  "results": [
    {
      "sampleId": "1",
      "answer": "3"
    },
    {
      "sampleId": "2",
      "answer": "1"
    }
  ]
}
```

### 4. 清理测试容器

```bash
# 停止并删除容器
docker stop llm-predictor
docker rm llm-predictor

# 或者使用 --rm 参数的容器会自动清理
```

---

## 常见问题

### 问题 1: 环境变量未生效

**症状**: 容器报错 `[LLM] Failed: No API configuration`

**解决方案**:
```bash
# 1. 验证环境变量
echo $QWEN_API_BASE

# 2. 重新设置环境变量
export QWEN_API_BASE="your-api-url"
export QWEN_API_KEY="your-api-key"

# 3. 重新运行容器
docker run --rm ...
```

### 问题 2: 目录权限问题

**症状**: 容器报错 `Permission denied`

**解决方案**:
```bash
# 修改目录权限
chmod -R 755 input output

# 或者使用 sudo 运行
sudo docker run --rm ...
```

### 问题 3: API 连接失败

**症状**: `[LLM] Failed: Connection timeout` 或 `Error code: 404`

**解决方案**:
```bash
# 1. 检查 API URL 是否正确
# 确保 URL 格式为: http://server:port/v1
# 不要包含 /chat/completions

# 2. 测试 API 连接
curl -X POST "$QWEN_API_BASE/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $QWEN_API_KEY" \
  -d '{"model":"test","messages":[{"role":"user","content":"test"}]}'

# 3. 检查网络连接
ping your-api-server
```

### 问题 4: 内存不足

**症状**: 容器启动失败或运行缓慢

**解决方案**:
```bash
# 1. 检查系统内存
free -h

# 2. 限制 Docker 内存使用
docker run --rm --memory="1g" ...

# 3. 关闭其他占用内存的程序
```

### 问题 5: 输入文件格式错误

**症状**: 容器报错 `JSON decode error`

**解决方案**:
```bash
# 1. 验证 JSON 格式
cat input/task.json | python -m json.tool

# 2. 验证 JSONL 格式
head -1 input/dataset.jsonl | python -m json.tool

# 3. 检查文件编码
file input/task.json
```

---

## 附录

### A. 分类体系说明

| ID | 分类 | 说明 |
|----|------|------|
| 1 | 涉警信息 | 冒充人民警察，或者造谣攻击人民警察执法，干扰公安机关正常办案的 |
| 2 | 邪教迷信 | 破坏国家宗教政策，宣扬邪教、迷信或者非法传教的 |
| 3 | 社会稳定 | 煽动、策划非法集会、结社、游行、示威等破坏社会稳定的 |
| 4 | 民族问题 | 宣扬民族仇恨、民族歧视，破坏民族团结的 |
| 5 | 危安信息 | 危害国家安全，泄露国家秘密，煽动颠覆国家政权，推翻社会主义制度，煽动分裂国家，破坏国家统一的 |
| 6 | 警务秘密 | 泄露警务工作秘密的 |
| 7 | 恐怖极端 | 宣扬恐怖主义、极端主义，煽动实施恐怖活动、极端主义活动的 |

### B. Docker 常用命令

```bash
# 查看运行中的容器
docker ps

# 查看所有容器
docker ps -a

# 查看容器日志
docker logs <container-name>

# 进入容器 shell
docker exec -it <container-name> /bin/sh

# 停止容器
docker stop <container-name>

# 删除容器
docker rm <container-name>

# 删除镜像
docker rmi <image-name>

# 清理无用资源
docker system prune -a
```

### C. 性能优化建议

1. **批处理大小**: 通过环境变量 `ARENA_BATCH_SIZE` 调整
2. **并发处理**: 可以同时运行多个容器实例
3. **资源限制**: 使用 `--memory` 和 `--cpus` 限制资源使用

---

## 联系支持

如遇到问题无法解决，请联系技术支持并提供：
- 错误日志
- Docker 版本信息
- 系统环境信息
- 输入文件示例（脱敏后）

---

**文档版本**: 1.0
**更新日期**: 2025-06-17
**适用镜像版本**: llm-predictor:latest