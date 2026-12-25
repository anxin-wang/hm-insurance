# hm-insurance
保险商城智能体项目

## 监控与追踪
本项目集成 [Langfuse](https://langfuse.com) 实现 LLM 应用的端到端可观测性，包含以下功能：

- **追踪管理**：记录所有 LLM 调用链路与性能指标
- **Prompt 版本控制**：跟踪 prompt 变更与效果
- **评估体系**：内置用户反馈与自定义评估指标

### 配置步骤
1. 创建 `.env` 文件并添加配置：
```env
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

2. 启动服务后访问 `/health` 接口触发追踪：
```bash
curl http://localhost:8000/health
```

3. 在 [Langfuse 仪表盘](https://cloud.langfuse.com) 查看追踪数据

> 📌 注意：请将 `.env` 添加到 `.gitignore`，生产环境通过安全方式注入凭证