# Studio Search

**Find a project by what it does, even if you forgot its name.**

用一句中文找回旧项目。支持关键词搜索和本地语义检索。

This is a standalone extraction of the search component from a personal project dashboard. It searches a JSON catalog on your computer. It makes no network calls, scans no folders, and needs no account. The eight [sample projects](examples.json) are fictional.

## Try it in 30 seconds

Use Python 3.10+ in this directory. The default mode uses only the standard library.

```sh
python search.py "扫码核销" "租金" -k 1
```

```text
[lexical] 扫码核销
  0.3257  gate         入场助手
[lexical] 租金
  0.4201  rent         租约日历
```

## When the words differ

The event project mentions scanning a ticket at the door. A colleague might just type **店员验票** (staff checking tickets). On this sample the character-based search ranks a repair ticket first because it matches 员. The local encoder finds the event check-in project.

| Query | First semantic result | Cosine similarity |
| --- | --- | ---: |
| 店员验票 · check a ticket | 入场助手 | 0.6202 |
| 帮房东催租 · remind a tenant | 租约日历 | 0.6522 |
| 我想预约剪头发 · book a haircut | 造型师日程 | 0.6410 |
| 工厂排污台账 · emissions log | 排放日志 | 0.5731 |

These are local runs on the eight examples. Similarity measures proximity between vectors. It does not estimate accuracy on a different catalog.

## Enable semantic search

1. Install the optional Python dependencies with `python -m pip install -r requirements.txt`.
2. Save the original float32 [model.safetensors](https://huggingface.co/BAAI/bge-small-zh-v1.5/blob/main/model.safetensors) and [tokenizer.json](https://huggingface.co/BAAI/bge-small-zh-v1.5/blob/main/tokenizer.json) from [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) in a directory called `model`. Use a trusted checkpoint. The weights are distributed separately by BAAI.
3. Run the same query in each mode.

```sh
python search.py "店员验票" -k 2
python search.py --model ./model "店员验票" -k 2
```

[semantic.py](semantic.py) implements the four BERT layers in NumPy with eight attention heads, approximate GELU and a normalized 512-dimensional CLS vector. The tokenizer limits input to 110 tokens. No GPU or inference server is required.

## Bring your own catalog

Save a UTF-8 JSON array as `projects.json`. Give each project a unique string ID, a short title and a description of the work someone can do with it.

```json
[
  {"id": "desk", "title": "前台", "description": "查询访客预约，扫码确认到场。"}
]
```

```sh
python search.py --catalog projects.json "访客预约" --json
```

Keep private catalogs and model files outside the repository. Only the file selected by `--catalog` is indexed. The default is `examples.json`. Lexical search uses Chinese character unigrams and bigrams plus whole Latin words. Semantic mode ranks all records, even weak matches. Vectors are built in memory once per invocation, so pass multiple queries together for larger catalogs.

## Verify

```sh
python -m unittest -v
```

Nine tests run without dependencies. Set `STUDIO_MODEL` to the model folder to run four additional tests, including eight example queries. Tested with Python 3.11, NumPy 2.2.6 and tokenizers 0.23.3.

```powershell
$env:STUDIO_MODEL = "./model"
python -m unittest -v
```

## 中文快速说明

这个工具从个人工作台的项目检索模块中拆出。想查“扫码核销”，可直接运行 `python search.py "扫码核销"`。如果只记得用途，比如“店员验票”，可按上面的步骤准备本地模型，再运行 `python search.py --model ./model "店员验票"`。

项目清单由你自己指定。将示例中的三个字段替换成自己的项目编号、名称和用途，另存为私有文件即可。默认的八个项目都是虚构示例。程序只在内存中建立索引，退出后不保留查询记录。
