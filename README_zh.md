# fast-bpe-rs

[![CI](https://github.com/zhixiangli/fast-bpe-rs/workflows/CI/badge.svg)](https://github.com/zhixiangli/fast-bpe-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-bpe-rs)](https://pypi.org/project/fast-bpe-rs/)
[![crates.io](https://img.shields.io/crates/v/fast-bpe-rs)](https://crates.io/crates/fast-bpe-rs)
[![docs.rs](https://img.shields.io/docsrs/fast-bpe-rs)](https://docs.rs/fast-bpe-rs)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/fast-bpe-rs/)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange)](https://crates.io/crates/fast-bpe-rs)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[English](README.md) | 中文

`fast-bpe-rs` 是一个基于 Apache-2.0 协议的 Rust 和 Python 库，用于字节级 Byte Pair Encoding（BPE）分词器训练与分词，支持零拷贝 PyArrow 字符串输入和调用方自定义的特殊 token。

当前仓库提供以下接口：

- Rust `BPE` 类型：`fast_bpe_rs::BPE`
- Python `BPE` 类：`from fast_bpe_rs import BPE`
- 通过 `train(...)` 从 Python 字符串训练
- 通过 `train_arrow(...)` 从 PyArrow 字符串数组训练
- `encode(...)`、`decode(...)` 和 `decode_to_string(...)`
- 具有固定 token ID 的自定义特殊 token

目前尚未提供模型保存/加载或合并规则导出 API。

## 环境要求

- Python `>= 3.10`
- Rust `>= 1.85`

## 安装

安装 Python 包：

```bash
pip install fast-bpe-rs
```

如需使用 `train_arrow(...)`，请安装包含 `pyarrow` 的 `arrow` 可选依赖：

```bash
pip install "fast-bpe-rs[arrow]"
```

如需直接使用 Rust crate：

```bash
cargo add fast-bpe-rs
```

## Python 快速开始

在 PyPI 上的包名为 `fast-bpe-rs`，Python 导入名为 `fast_bpe_rs`。

```python
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
bpe.train(258, ["banana banana"])

ids = bpe.encode("banana banana")
raw = bpe.decode(ids)
text = bpe.decode_to_string(ids)

print(ids)   # [257, 256, 97, 32, 257, 256, 97]
print(raw)   # b'banana banana'
print(text)  # banana banana
```

其中 token `256` 是学到的合并 `b'an'`（频次相同时按字典序最小的 `(left_id, right_id)` 打破平局），`257` 是 `b'ban'`。

## 分割正则（Split Patterns）

在 Python 中，`split_pattern` 为必填参数。每个正则匹配结果会成为一个独立分块（chunk），BPE 合并不会跨越分块边界。

常见选择：

- `r"(?s).+"`：将整条输入字符串视为单个可合并分块
- `r"\S+"`：仅在非空白连续片段内合并（会丢弃未匹配的空白字符，见下方警告）
- GPT 风格正则：更贴近常见的自然语言分词行为，同时保留空白字符

> **警告：** `fast-bpe-rs` 只会编码 `split_pattern` 匹配到的子串。使用 `r"\S+"` 时，未被匹配的空白字符（空格、制表符和换行符）会在编码阶段被静默丢弃。例如，用 `BPE(r"\S+")` 编码 `"go stop go"` 后再解码会得到 `b'gostopgo'`。如需无损往返编码，请使用同时匹配空白字符的正则（例如 `r"(?s).+"` 或下方的 GPT 风格正则）。

GPT 风格正则示例：

```python
GPT_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)

bpe = BPE(GPT_SPLIT_PATTERN)
```

Rust API 通过 `BPE::DEFAULT_SPLIT_PATTERN` 暴露相同的默认正则，并在 `BPE::default()` 与 `BPE::new(None, ...)` 中默认使用它。

## 特殊 Token

特殊 token 按字面量匹配（最长匹配优先），并始终保留你指定的固定 ID。

```python
from fast_bpe_rs import BPE

bpe = BPE(
    r"(?s).+",
    {
        "<pad>": 900,
        "<eos>": 901,
    },
)

bpe.train(905, ["a<pad>a", "<pad><eos><pad>"])
ids = bpe.encode("a<pad><eos>a")

print(ids)                     # [97, 900, 901, 97]
print(bpe.decode([900, 901]))  # b'<pad><eos>'
```

代码强制执行以下规则：

- 特殊 token ID 必须唯一
- 特殊 token ID 必须 `>= 256`
- 训练期间 `256..vocab_size` 范围内分配的新合并 ID 会跳过已预留的特殊 token ID
- 特殊 token 不会与相邻文本合并
- 特殊 token 之间不会互相合并

## 从 PyArrow 训练

Python 绑定支持直接从 PyArrow 字符串 `Array` 或 `ChunkedArray` 训练。

```python
import pyarrow as pa
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
docs = pa.array(["hello world", "hello there", "hello again"])

bpe.train_arrow(257, docs)
print(bpe.encode("hello world"))  # [256, 108, 108, 111, 32, 119, 111, 114, 108, 100]
```

使用说明：

- `train_arrow(...)` 支持 `string`（`Utf8`）、`large_string`（`LargeUtf8`）和 `string_view`（`Utf8View`）类型的 Arrow `Array` 与 `ChunkedArray`
- 空值（null）会被跳过
- 仅包含空白字符的字符串会被跳过
- 直接读取 Arrow 缓冲区，无需先将文本拷贝为 Python `str` 对象，且 Rust 训练期间会释放 Python GIL
- 对于 Parquet 文件，可先将文本列读入内存后传入（例如 `pyarrow.parquet.read_table(path, columns=["text"])["text"]`）

## Rust 快速开始

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::default();
bpe.train(257, ["banana banana"]);

let ids = bpe.encode("banana banana");
let bytes = bpe.decode(ids);

assert_eq!(bytes, b"banana banana");
```

如需在 Rust 中自定义分割正则或特殊 token：

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::new(
    Some(r"\S+"),
    Some([("<pad>", 900_u32), ("<eos>", 901_u32)]),
)
.expect("valid config");
```

## 公开 API

Python：

- `BPE(split_pattern, special_tokens=None)`
- `train(vocab_size, docs)`
- `train_arrow(vocab_size, arrow_data)`
- `encode(text) -> list[int]`
- `decode(token_ids) -> bytes`
- `decode_to_string(token_ids) -> str`

Rust：

- `BPE::default()`
- `BPE::new(split_pattern, special_tokens) -> Result<BPE, BPEError>`
- `BPE::train(vocab_size, docs)`
- `BPE::encode(text) -> Vec<u32>`
- `BPE::decode(token_ids) -> Vec<u8>`

## 行为说明

- 基础词表为原始字节范围 `0..=255`。
- `decode(...)` 会静默跳过未知的 token ID。
- 若解码后的字节不是合法 UTF-8，`decode_to_string(...)` 会抛出 `UnicodeDecodeError`。
- 再次调用 `train(...)` 或 `train_arrow(...)` 会替换此前学到的合并规则，同时保留基础字节词表和已配置的特殊 token。

## 为什么更快

与朴素 BPE 训练实现相比，`fast-bpe-rs` 在训练过程中避免了每轮重复扫描整个语料。

| 瓶颈 | 朴素实现 | `fast-bpe-rs` |
| --- | --- | --- |
| 查找最高频相邻对 | 每轮重新统计或扫描 | 使用频率桶维护当前最优候选对 |
| 应用合并 | 重写整个 token 数组 | 在稀疏链表结构中原地拼接（splice） |
| 更新相邻对频次 | 从头重建所有计数 | 仅更新受本次合并影响的相邻对 |
| 重复分块 | 逐份独立处理 | 对分块去重并按出现频次加权 |
| 初始统计 | 通常为串行 | 使用 Rayon 并行统计 |

整体而言，训练复杂度为 `O(N)` 的初始化加上每次学到合并后的局部 `O(k)` 更新，而不是反复进行 `O(N)` 全量重扫。

## 对比

与常见 BPE 库的功能对比（基于 `fast-bpe-rs` `v0.6.1`）：

| 库 | 协议 | 主要语言 | BPE 训练 | 零拷贝 PyArrow 输入 | 保存/加载或导出 | 适用场景 |
| --- | --- | --- | --- | --- | --- | --- |
| **fast-bpe-rs**（`v0.6.1`） | Apache-2.0 | Rust（PyO3 提供 Python 绑定） | 支持（字节级，Rayon 并行） | 支持（`train_arrow`，`Array` / `ChunkedArray`） | 暂不支持（已在 Issues 跟踪） | 从 Python 字符串或 PyArrow 数组进行内存内字节级 BPE 训练 |
| [openai/tiktoken](https://github.com/openai/tiktoken) | MIT | Rust + Python | 不支持（公开 API 仅推理） | 不支持 | 支持加载 `.tiktoken` / `mergeable_ranks` | 使用 OpenAI 或已导出 `mergeable_ranks` 词表的高速推理 |
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Rust（Python、Node.js、WASM） | `0.23`：支持（另含 WordPiece、Unigram、WordLevel）；`v1.0.x`：暂未提供 Python 训练（需锁定 `0.23` 训练，再在 `v1` 中加载保存的 `tokenizer.json`；Rust 需使用不稳定的 `tk-train` crate；JS 训练尚未确定） | 不支持（`0.23` 接受文件或 Python 字符串迭代器） | 支持（`tokenizer.json`；通过 `from_file` 加载独立的 `vocab.json`/`merges.txt` 仅限 `0.23`；`v1` 使用 `tokenizer.json` 或向 Python 模型构造函数传入 vocab/merges） | 完整分词流水线及 Hugging Face 生态 |
| [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | MIT | Rust（PyO3 提供 Python 绑定） | 支持（字节级，Rayon 并行） | 不支持（Python 字符串迭代器） | 支持（`get_mergeable_ranks` / `get_pattern`，可导出至 `tiktoken`） | 训练 GPT 风格 BPE 分词器并直接导出到 `tiktoken` |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT | Python | 支持（字节级，单线程） | 不支持 | 支持（`.model` / `.vocab` 文件） | 纯 Python 环境下学习、阅读与实验 BPE |
| [github/rust-gems](https://github.com/github/rust-gems)（`bpe`） | MIT | Rust | 不支持（推理 / 分块） | 不支持 | 支持（`serde` 序列化/反序列化） | 纯 Rust 环境的 BPE 编码、计数与文档分块 |

## 不适用场景与局限

- **暂不支持保存/加载或 `tiktoken` 合并规则导出**（已在 [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues) 跟踪）。当前训练结果仅保存在 `BPE` 实例的内存中。
- **暂未发布对比基准测试数据**（已在 [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues) 跟踪）。本仓库目前不包含与其他分词器的实测吞吐或内存对比。
- **单文档 `encode()` 当前优先保证正确性而非极限推理吞吐。** 目前没有 `encode_batch` API，且 `encode()` 每次只处理一条字符串（未释放 Python GIL，且每次调用都会重新编译分割正则）。
- **Rust crate 当前无条件启用了 `pyo3` 和 `mimalloc`**（已在 [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues) 跟踪）。`Cargo.toml` 无条件依赖 `pyo3` 与 `pyo3-log`，且 `src/lib.rs` 无条件将 `mimalloc` 注册为 `#[global_allocator]`，可能与下游 Rust 二进制的全局分配器冲突。
- **不支持 WordPiece、Unigram 或 SentencePiece。** 仅实现字节级 BPE。

## 常见问题（FAQ）

### 是否支持导出到 `tiktoken`？

截至 `v0.6.1` 暂不支持。`fast-bpe-rs` 目前尚未暴露 `mergeable_ranks`、保存/加载 API 或 `.tiktoken` 导出，相关功能已在 [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues) 中跟踪。

### 可以从 PyArrow 或 Parquet 训练吗？

对于内存中的 PyArrow 字符串列可以。安装 `fast-bpe-rs[arrow]` 后，可将 `string`、`large_string` 或 `string_view` 类型的 PyArrow `Array` 或 `ChunkedArray` 传入 `train_arrow(vocab_size, arrow_data)`。对于 Parquet 文件，可先通过 `pyarrow.parquet.read_table(path, columns=["text"])["text"]` 读取文本列再传入 `train_arrow(...)`。目前暂不支持流式 `RecordBatchReader` 输入。

### 为什么导入名是 `fast_bpe_rs`？

Python 模块名不能包含连字符。该包在 PyPI 和 crates.io 上的发布名为 `fast-bpe-rs`，而可导入的 Python 模块名和 Rust crate 名为 `fast_bpe_rs`。

### `r"\S+"` 会保留空格吗？

不会。`fast-bpe-rs` 只会编码 `split_pattern` 匹配到的子串，因此使用 `r"\S+"` 时，所有未被匹配的字符（包括空格、制表符和换行符）都会被静默丢弃。例如，用 `BPE(r"\S+")` 编码 `"go stop go"` 后解码会得到 `b'gostopgo'`。如需无损往返编码，请使用同时匹配空白字符的正则（例如 `r"(?s).+"` 或上方的 GPT 风格正则）。

### 特殊 token ID 是如何工作的？

构造 `BPE` 时传入 `{token: token_id}` 映射。每个 ID 必须唯一且 `>= 256`，以保证 `0..=255` 留给原始字节。训练时，新学到的合并规则会按顺序从 `256` 分配到 `vocab_size - 1`，并自动跳过已预留的特殊 token ID。特殊 token 按字面量匹配（最长匹配优先），保持你指定的精确 ID，且不会与相邻文本或彼此合并。

## 仓库说明

本仓库还包含：

- `python/tests/`：Python 绑定与一致性测试
- `python/train_hf_dataset.py`：在若干受支持的 Hugging Face 数据集上测量训练耗时的脚本

## 链接与许可协议

- PyPI：[https://pypi.org/project/fast-bpe-rs/](https://pypi.org/project/fast-bpe-rs/)
- crates.io：[https://crates.io/crates/fast-bpe-rs](https://crates.io/crates/fast-bpe-rs)
- docs.rs：[https://docs.rs/fast-bpe-rs](https://docs.rs/fast-bpe-rs)
- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)
- 更新日志：[CHANGELOG.md](CHANGELOG.md)
- 作者 / 更多项目：[https://github.com/zhixiangli](https://github.com/zhixiangli)
- 许可协议：[Apache-2.0](LICENSE)
