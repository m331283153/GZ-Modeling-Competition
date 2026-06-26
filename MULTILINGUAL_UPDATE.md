# 多语言有害内容分类器

## 更新说明

### 1. 模型更换

| 项目 | 原模型 | 新模型 |
|---|---|---|
| 模型名称 | 中文 BERT | XLM-RoBERTa base |
| 大小 | 295MB | ~270MB |
| 支持语言 | 仅中文 | **100+语言**（中文、英语、维语、藏语等） |
| 下载方式 | 打包在镜像中 | 首次运行自动下载，后续本地缓存 |

### 2. 支持的语言

- ✅ **中文** (Chinese)
- ✅ **英语** (English)
- ✅ **维吾尔语** (Uyghur)
- ✅ **藏语** (Tibetan)
- ✅ 另外 96+ 种语言

### 3. 文件修改清单

| 文件 | 修改内容 |
|---|---|
| `src/predictor.py` | 更换为多语言模型，添加自动下载和缓存逻辑 |
| `Dockerfile` | 移除内置模型，添加模型缓存目录 |
| `run.sh` | 添加模型缓存目录初始化 |
| `run.bat` | 添加模型缓存目录配置 |
| `requirements.txt` | 添加 huggingface-hub 依赖 |

### 4. 镜像大小

- **预估镜像大小**: 500-600MB（远低于1GB限制）
- **模型下载大小**: ~270MB（首次运行时下载）
- **本地缓存**: /app/models/xlm-roberta-base/

### 5. 使用方法

#### Docker 运行

```bash
docker run --rm \
  -v "$(pwd)/input:/arena/input" \
  -v "$(pwd)/output:/arena/output" \
  -v "$(pwd)/models:/app/models" \
  -e QWEN_API_BASE=your-api-base \
  -e QWEN_API_KEY=your-api-key \
  -e QWEN_MODEL=your-model-name \
  harmful-content-classifier:latest
```

**注意**:
- 挂载 `/app/models` 目录以实现模型持久化
- 首次运行会自动下载模型（需要网络连接）
- 后续运行直接从本地加载

#### 本地运行（Windows）

```batch
run.bat
```

#### 本地运行（Linux/macOS）

```bash
export MODEL_CACHE_DIR=models
python src/main.py
```

### 6. 环境变量

| 变量 | 说明 | 默认值 |
|---|---|---|
| `MODEL_CACHE_DIR` | 模型缓存目录 | `/app/models` |
| `HF_HUB_CACHE` | HuggingFace Hub缓存 | `/app/models/hub` |
| `TRANSFORMERS_CACHE` | Transformers缓存 | `/app/models/transformers` |
| `QWEN_API_BASE` | LLM API地址 | - |
| `QWEN_API_KEY` | LLM API密钥 | - |
| `QWEN_MODEL` | LLM模型名称 | - |

### 7. 分类策略

```
输入文本
    ↓
[1] 规则快速路径（高置信度关键词）→ 直接返回
    ↓ 未匹配
[2] LLM API（主要分类器）→ 返回结果
    ↓ 失败
[3] 多语言模型（xlm-roberta-base）→ 返回结果
    ↓ 失败
[4] 规则兜底 → 返回结果
    ↓ 失败
[5] 默认 → 返回 "3"（社会稳定）
```

### 8. 性能说明

| 模型 | 首次加载 | 推理速度 | 内存占用 |
|---|---|---|---|
| LLM API | 快 | 慢（网络请求） | 低 |
| XLM-RoBERTa | ~5秒（下载） | 快（本地） | ~1GB |

### 9. 构建镜像

```bash
docker build -t harmful-content-classifier:latest .
```

### 10. 导出镜像

```bash
docker save harmful-content-classifier:latest | gzip > harmful-content-classifier.tar.gz
```

### 11. 检查镜像大小

```bash
docker images harmful-content-classifier:latest
```

### 12. 故障排除

**问题**: 首次运行模型下载失败

**解决方案**:
1. 检查网络连接
2. 检查磁盘空间（需要至少500MB）
3. 手动预下载模型：
   ```bash
   python -c "from huggingface_hub import snapshot_download; snapshot_download('xlm-roberta-base', cache_dir='./models')"
   ```

**问题**: 模型文件损坏

**解决方案**:
1. 删除损坏的模型目录：
   ```bash
   rm -rf /app/models/xlm-roberta-base
   ```
2. 重启容器，系统会自动重新下载