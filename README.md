# 意图目录张量

合成分类头按模型列提供分片分数，文旅服务端的响应目录可随语言头版本变化。交换包同时包含目录版本与训练步的行登记。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

已准备的测试检查交换包内容及 NumPy 对这些输入的解读。
