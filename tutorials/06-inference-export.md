# 教程 6：模型不断更换执行形态，还是“同一个模型”吗

> 目标时间：10.5 小时。  
> 开发目标：从同一个 Megatron-Core GPT 出发，让它经历 KV cache、动态批处理、HTTP、FP8 和
> TensorRT-LLM 编译；用逐层加强的语义等价性证据，而不是“服务返回 200”证明部署正确。

## 0. 训练正确，为什么部署后仍可能变成另一个模型（30 分钟）

部署会不断改变执行形态：KV cache 用历史状态代替重复计算，scheduler 把不同请求拼成 batch，
FP8 改变数值表示，TensorRT-LLM 又重排权重并编译 kernel。每一步都可能保持 shape 和 HTTP 状态
正常，却让 token 结果悄悄漂移。

所以本教程的问题不是“怎样导出 engine”，而是：**跨越这些表示变化后，我们凭什么仍称它为
同一个模型？** 我们把这句话拆成四个强度逐步增加、可单独证伪的判断：

1. `GPTInferenceWrapper` 的整段前向与增量 KV cache 给出同一个最后 token logits；
2. `MCoreEngine` 对 16 个请求的动态批处理结果与逐个 greedy 请求完全相同；
3. ModelOpt 的真实 FP8 calibration 后 logits cosine ≥ 0.98，并产出 TensorRT-LLM checkpoint；
4. `TRTLLMHelper` 构建的 engine 被 `ModelRunner` 真正加载，首个生成 token 与 MCore 一致。

先写下你认为每一级证据能排除什么、不能排除什么。例如 HTTP 200 只能证明请求边界存活，不能
证明权重映射正确；首 token 相同能强力约束完整 prompt 前向，却不证明长序列累积误差为零。

源码航标：`inference/model_inference_wrappers/gpt/gpt_inference_wrapper.py`、
`inference/engines/mcore_engine.py`、`inference/text_generation_controllers/`、
`inference/modelopt_support/` 和 `export/trtllm/trtllm_helper.py`。从一次请求的视角画出
`HTTP → MCoreEngine → controller → wrapper → GPTModel`。后面每一次异常，都可以沿这条链
判断是输入边界、调度状态、缓存索引还是模型执行出了问题。

## 1. 为什么故意使用随机权重（45 分钟）

如果用一个训练良好的模型，我们很容易用“回答看起来通顺”代替精确比较。这里故意固定随机
权重：它生成的文本没有产品价值，却是一台确定、敏感的测量仪；任何 cache 索引或权重转换错误
都能直接反映到 logits 与 token 上。

继续使用教程 1 生成的 SentencePiece 模型，但用一个很薄的 adapter 补上生成控制器所需接口。
推理模型仍是标准 `GPTModel`，没有用伪模型或 Transformers 替代。

```python path=tutorials/labs/common/mcore_lab/inference_lab.py step=generation-tokenizer
class GenerationTokenizer:
    def __init__(self, base: SentencePieceMegatronTokenizer):
        self.base = base
        self.vocab_size = base.vocab_size
        self.eod = base.eod
        self.bos = base.bos
        self.pad = base.pad

    def tokenize(self, text: str) -> list[int]:
        return self.base.tokenize(text).tolist()

    def detokenize(self, ids) -> str:
        return self.base.detokenize([int(token_id) for token_id in ids])
```

构建 2 层、hidden size 128 的小模型，把 batch×sequence 阈值设为 256。这个人为设置的分界会
让后续请求跨过动态批处理路径，但仍适合单张 4090 调试。先预测哪些 prompt 组合会越过它；这样
scheduler 的选择就成为可解释事件，而不是藏在 engine 内部的优化。

```python path=tutorials/labs/common/mcore_lab/inference_lab.py step=engine-stack
wrapper_config = InferenceWrapperConfig(
    hidden_size=hidden_size,
    inference_batch_times_seqlen_threshold=256,
    fp32_residual_connection=False,
    params_dtype=torch.float32,
    padded_vocab_size=tokenizer.vocab_size,
)
wrapper = GPTInferenceWrapper(model, wrapper_config)
controller = SimpleTextGenerationController(wrapper, tokenizer)
engine = MCoreEngine(controller, max_batch_size=4)
```

本实验验证的是执行语义、缓存与导出一致性，不是语言质量。若把“回答是否流畅”当正确性标准，
反而会掩盖首 token 已经漂移的转换错误。

## 2. KV cache：少算了历史，为什么结果不应改变（75 分钟）

完整前向在最后一个位置重新计算整个前缀；增量前向保存历史 key/value，只计算最后 token。两条
路径的计算量不同，但最后位置看到的上下文应完全相同。先把假设写成一句话：如果 cache 的
sequence offset、mask 与 K/V 内容都正确，最后 token logits 只应有浮点舍入差。

同一 prompt 先做完整前向，再做 `prefix + final token` 增量前向。两次都要调用
`prep_model_for_inference`，否则前一次实验残留的 cache 会污染对照组。
验收脚本会关闭 NGC 镜像默认强制开启的 TF32；否则完整序列 GEMM 与单 token GEMM 的不同 shape
可能产生约 `1e-4` 量级舍入差，掩盖本节真正要检查的 cache 索引与状态语义。

```python path=tutorials/labs/common/mcore_lab/inference_lab.py step=kv-cache-equivalence
wrapper.prep_model_for_inference(prompts_tokens=tokens)
full_input = wrapper.get_batch_for_context_window(0, tokens.shape[1])
full_logits = wrapper.run_one_forward_step(full_input)

wrapper.prep_model_for_inference(prompts_tokens=tokens)
prefix = wrapper.get_batch_for_context_window(0, tokens.shape[1] - 1)
wrapper.run_one_forward_step(prefix)
final_token = wrapper.get_batch_for_context_window(tokens.shape[1] - 1, tokens.shape[1])
cached_logits = wrapper.run_one_forward_step(final_token)
torch.testing.assert_close(full_logits[:, -1], cached_logits[:, -1], atol=1e-4, rtol=1e-4)
```

实跑最大绝对误差为 `2.384e-7`，比 `1e-4` 容差小得多。这个数字支持等价性假设，但还应验证
断言真的敏感：暂时注释第二次 `prep_model_for_inference`，残留 cache 会让比较失败。此时沿
context window 起止位置、attention mask shape 和 sequence offset 解释差异，再恢复实现。故障
实验使“prep 必须调用”从规则变成了对状态生命周期的理解。

## 3. 动态 batching：同一请求换了同伴，答案能不变吗（75 分钟）

动态 batching 的承诺很强：一个请求与谁同时运行、等待了几轮，都不应改变它的 greedy 结果。
构造 16 个不同中文 prompt，batch 上限为 4，因此引擎必须经历多轮调度。固定 `top_k=1` 排除
采样随机性；先预测每个请求可能经历的 waiting → active → completed 路径，再比较批量与串行。

```python path=tutorials/labs/common/mcore_lab/inference_lab.py step=dynamic-batching
params = CommonInferenceParams(
    num_tokens_to_generate=8,
    top_k=1,
    top_p=0.0,
    temperature=1.0,
)
batched = list(engine.generate(prompts, common_inference_params=params))
assert all(request.status == Status.COMPLETED for request in batched)
sequential = []
for text in prompts:
    newest = list(sequential_engine.generate([text], common_inference_params=params))[-1]
    sequential.append(newest.generated_text)
assert [request.generated_text for request in batched] == sequential
```

阅读 `InferenceRequest` 的状态转换，以及 `MCoreEngine.run_engine` 如何把 active、waiting、completed
请求交给 scheduler。练习分别把 `max_batch_size` 改为 1、2、8，结果必须不变；性能可以变。
这里会遇到一个不像“模型错误”的偏差：v0.10 的 `completed_request_pool` 会累积历史，
`generate()` 返回的是整个池的 values view；
因此先用 `list(...)` 冻结批量结果，并用独立的 `max_batch_size=1` engine 做单请求对照；每次只取
最后一个新增项。HTTP request/response 边界同样只返回本次新增的最后 N 项。

如果结果数量不断增加而 token 内容仍对，不要去调浮点容差；那是请求生命周期与返回视图的
口径问题。这个意外帮助我们把模型语义和 scheduler 状态分开。修正口径后，16 个批量结果与串行
结果逐项相同。

## 4. HTTP 层保护的是哪一类正确性（60 分钟）

HTTP 层无法修复错误 logits，但它能阻止无界输入把内部状态机拖入未定义区域。服务只暴露生成
参数，不暴露 Python 对象或模型路径；拒绝空 prompt、错误类型和大于 64 的生成长度。先分别
预测这些输入应属于 4xx 还是 5xx，再写边界：

```python path=tutorials/labs/common/mcore_lab/service.py step=http-contract
@app.post("/v1/generate")
def generate():
    payload = request.get_json(force=True)
    prompts = payload.get("prompts")
    if not isinstance(prompts, list) or not prompts or not all(isinstance(x, str) for x in prompts):
        return jsonify({"error": "prompts must be a non-empty list of strings"}), 400
    max_new_tokens = int(payload.get("max_new_tokens", 8))
    if not 1 <= max_new_tokens <= 64:
        return jsonify({"error": "max_new_tokens must be in [1, 64]"}), 400
    results = engine.generate(
        prompts,
        common_inference_params=CommonInferenceParams(
            num_tokens_to_generate=max_new_tokens,
            top_k=int(payload.get("top_k", 1)),
        ),
    )
```

先由自动验收调用 test client；再手动启动服务：

```bash
./tutorials/environment/run_local.sh \
  torchrun --standalone --nproc-per-node=1 -m mcore_lab.service \
  --tokenizer tutorials/data/wiki-zh/mcore_zh.model --port 8080
```

进程内 test client 让异常不会被“curl 返回 200”掩盖。随后另开终端发送合法和非法请求，记录
HTTP 状态、生成 token 数与耗时。实验服务绑定
`127.0.0.1`，没有认证、限流和多 worker 协调，不应直接暴露到公网。

## 5. FP8：允许数值近似，但近似到什么程度（90 分钟）

FP8 用更少的位表示激活和权重，性能收益来自硬件 kernel，但表示范围与精度也会改变。它不是
简单的 `.to(torch.float8_*)`：校准需要观察真实输入范围，决定量化尺度。我们的假设不再是逐值
相等，而是全 logits 方向高度一致、top-1 大部分不变。

本教程使用 v0.10 的 ModelOpt layer spec 和
state-dict hook，把 TE GPT 权重装入可量化模型，然后运行四轮真实 calibration forward。

```python path=tutorials/labs/common/mcore_lab/quantize_lab.py step=modelopt-fp8
reference = make_model(get_gpt_layer_with_transformer_engine_spec())
quantized = make_model(get_gpt_layer_modelopt_spec())
handle = quantized._register_load_state_dict_pre_hook(mcore_gpt_load_te_state_dict_pre_hook)
quantized.load_state_dict(reference.state_dict())
handle.remove()

config = mtq.FP8_DEFAULT_CFG
config["quant_cfg"]["*output_layer*"] = {"enable": False}
mtq.quantize(quantized, config, calibration_loop)
```

先预测输出层也量化会把误差直接放大到哪个决策，再将其保持非量化。实跑全 logits cosine 为
`0.99948084`，top-1 agreement 为 `0.90625`。这两个数说明“整体方向很接近”不等于“每个位置的
argmax 都相同”，也解释了为什么需要同时记录连续指标与离散决策。

cosine 低于 0.98 时立即失败。随后调用
`export_tensorrt_llm_checkpoint`，确认输出目录不是空目录。不要把导出成功误称为 engine 已构建：
这里得到的是 TensorRT-LLM checkpoint，下一步才产生 plan/engine。

## 6. 权重名字相同，不代表布局相同（75 分钟）

TensorRT-LLM 依赖与训练栈隔离，因此切换到固定的 export 容器。`core_v0.10.0` 发布于
2025-02-17，其 helper 使用模型专用 config 和新版 token builder API；基础镜像因此固定为同期、
搭载 TensorRT-LLM 0.17.0 的
`nvcr.io/nvidia/tritonserver:25.01-trtllm-python-py3`（见
[NVIDIA release compatibility matrix](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/introduction/compatibility.html)）。先让 helper 根据 MCore
模型配置生成一组权重与一份 pretrained config；TP=1 时数量必须都为 1。

```python path=tutorials/labs/common/mcore_lab/export_lab.py step=mcore-to-trtllm
helper = helper_for(model)
weights, configs = helper.get_trtllm_pretrained_config_and_model_weights(
    model_state_dict=model.state_dict(),
    dtype=DataType.float16,
    export_config=ExportConfig(inference_tp_size=1),
)
assert len(weights) == len(configs) == 1
```

MCore 和 TensorRT-LLM 都有 QKV、MLP 与 embedding，但 fused 维度的顺序和分片布局未必相同。
转换代码真正承担的是语义映射，而不是复制文件。先为一个 QKV tensor 手算 reshape/transpose
后的 shape，再对照 `TRTLLMHelper` 中 QKV、gated MLP、embedding/output layer 的映射。若只
根据“没有抛异常”判断，元素数相同但顺序错误的权重也能顺利生成 engine。

## 7. Engine 能加载之后，还要证明它算的是谁（90 分钟）

构建时显式给出 shape 上界与插件选择；engine 输出目录必须是新目录，以免旧 plan 混入本次
验收。

```python path=tutorials/labs/common/mcore_lab/export_lab.py step=build-engine
helper.build_and_save_engine(
    max_input_len=32,
    max_output_len=8,
    max_batch_size=4,
    engine_dir=str(engine_dir),
    trtllm_model_weights=weights[0],
    trtllm_model_config=configs[0],
    paged_kv_cache=True,
    remove_input_padding=True,
    max_seq_len=40,
    max_beam_width=1,
    gpt_attention_plugin="auto",
    gemm_plugin="auto",
)
```

随后用 `tensorrt_llm.runtime.ModelRunner.from_dir` 加载该目录并真实生成 4 个 token。0.17 的
Python runtime 用装饰器把参数包装为 `**kwargs`，不能依靠 `inspect.signature` 判断长度参数；
参考实现显式传入 `max_new_tokens=4`，并根据返回的 `sequence_lengths` 去掉预分配 padding。

```python path=tutorials/labs/common/mcore_lab/export_lab.py step=runtime-parity
sequence = generated_ids(engine_dir, prompt, eos=2, pad=0)
first_generated = sequence[len(prompt)]
if first_generated != reference_first:
    raise AssertionError(
        f"TensorRT first token {first_generated} != MCore first token {reference_first}"
    )
```

首 token 是同一 prompt 完整前向后的 argmax，不受后续自回归误差累积影响，因此是权重映射与
runtime 语义的最小强断言。实跑时 MCore 与 TRT-LLM 的首 token 都是 `245`，engine 随后生成
`[245, 13, 435, 394]`；目录包含 2 个真实文件，共 698,880 bytes。文件大小证明 engine 不是空壳，
首 token 等价证明它至少在这个 prompt 上保持了关键语义，二者缺一不可。

若首 token 不同，先从 tokenizer IDs、权重 transpose、dtype 和 plugin 配置逐层缩小范围，不要
用“随机模型本来就乱”解释。随机权重的 argmax 同样是确定事实。最后分别预热 5 次、计时 20 次，
记录 P50；性能用于认识当前系统，不设跨机器硬阈值。

## 8. 为什么环境版本也是模型语义的一部分（60 分钟）

训练侧推理、动态 batching、HTTP 和 FP8 在 train image 中运行：

```bash
./tutorials/environment/run_local.sh \
  ./tutorials/labs/tutorial-06/solution/run_inference.sh
```

engine 构建与运行在 export image 中运行：

```bash
MCORE_TUTORIAL_IMAGE=learning-megatron:export-v0.10 \
  ./tutorials/environment/run_local.sh \
  ./tutorials/labs/tutorial-06/solution/run_export.sh
```

这里固定 TensorRT-LLM 0.17 不是为了让读者背版本号，而是因为 helper API、builder 参数和 plugin
语义会随版本变化。环境版本进入 evidence，才能区分“模型转换错了”和“运行时协议已经变化”。
若本机显存压力过大，可以把相同命令交给 `run_super.sh`；不能把 export 步骤缩成“仅检查
checkpoint 文件”。最终验收会复算：

- KV cache 最后 token 最大绝对误差 ≤ `1e-4`；
- 16 个动态批处理请求全部 `COMPLETED`，且 greedy 文本逐项等于串行结果；
- HTTP 合法请求返回 4 个结果，非法请求返回 400；
- FP8 logits cosine ≥ 0.98，ModelOpt checkpoint 包含真实权重文件；
- engine 目录存在真实 plan/config 文件，并被 `ModelRunner` 加载；
- MCore 与 TensorRT-LLM 的首个生成 token 完全相等；
- 三份脱敏 evidence 分别记录 inference、ModelOpt 和 TensorRT-LLM 的命令、版本、GPU 与指标。

## 9. 复盘：你现在能独立判断哪一层出了问题（30 分钟）

回看整条链：KV cache 比较执行状态，动态 batching 比较调度不变量，HTTP 验证输入边界，FP8
测量数值近似，首 token 检验权重映射与 runtime。现在设想“HTTP 200，但第 5 个请求比串行多一
条结果”和“批量一致，但 TRT 首 token 改变”两个事故，说明你会从哪一层开始调查以及为什么。

真正生产化还需 checkpoint 加载、请求取消、streaming、并发 worker 协调、长度预算、鉴权、监控
和滚动发布。把它们分别放进 controller、scheduler、wrapper、runtime 或 HTTP 层，并为每项设计
一个可证伪的不变量。若你能这样扩展，而不是把逻辑堆进 route handler，就已经具备把新模型安全
带过部署边界的能力。
