整体目标是合理的，但现在还不够“可执行”。如果直接把这 4 条交给 Agent，它很容易在权重调优、Recall@8 统计和 3 秒延迟上产生歧义。

我建议把系统明确成下面这个公式。

$$
S_{vector}
=
a_1 S_{name}
+
a_2 S_{image}
$$

$$
S_{keyword}
=
\frac{\text{命中的关键词数}}
{\text{Query关键词总数}}
$$

最终：

$$
S_{final}
=
a S_{vector}
+
b S_{keyword}
$$

其中最好强制：

$$
a_1+a_2=1
$$

$$
a+b=1
$$

否则你现在的四个参数实际上存在冗余。例如：

```text
a=0.8
a1=0.5
a2=0.5
b=0.2
```

本质就是：

```text
name  = 0.4
image = 0.4
keyword = 0.2
```

如果不加约束，Agent 可能试出：

```text
a=3.7
a1=8.2
a2=1.4
b=9.6
```

虽然排序可能有效，但权重没有可解释性。

我建议最终直接约束为：

```text
0 <= a1, a2, a, b <= 1

a1 + a2 = 1
a + b = 1
```

这样实际上只需要搜索两个自由参数：

```text
a1
a
```

因为：

```text
a2 = 1 - a1
b  = 1 - a
```

这样做权重搜索会简单很多。

你目前还需要补充几个很重要的信息：

1. 明确三个检索通道怎么计算。

名字向量检索：

```text
Query
 ↓
Text Embedding
 ↓
cosine
 ↓
Name Embedding
```

所以添加图片时需要同时预计算：

```text
image_embedding
name_embedding
```

数据库最好变成：

```text
images

id
name
image_path
image_embedding
name_embedding
category
```

注意 `name_embedding` 必须在图片加入数据库时计算，不能搜索的时候再算全部 name，否则延迟很差。

图片向量：

```text
S_image =
cos(
  embedText(query),
  image_embedding
)
```

名字向量：

```text
S_name =
cos(
  embedText(query),
  name_embedding
)
```

所以一次 Query 实际只需要：

```text
embedText(query)
```

一次。

2. 关键词检索需要明确“匹配什么”。

你现在说：

> 分词后寻找这几个关键词。

但是必须告诉 Agent：

```text
关键词匹配：
name？
原始 filename？
caption？
metadata？
```

如果第一版只是根据名字，我建议只搜索：

```text
name
```

例如：

```text
Query：
"帮我找蓝色高速公路背景"

分词：
蓝色
高速公路
背景
```

图片：

```text
name = 蓝色_高速公路_背景
```

命中：

```text
3 / 3 = 100%
```

另外，一个关键问题是：中文分词器不要机械地把型号拆坏。

例如：

```text
XG-13
IP-Adapter
GPT-5
RTX-4090
```

这些最好保持成一个 token。

所以 Agent 需要知道：

> 中文自然语言使用分词模型；英文、数字、连字符型号需要特殊 token preservation。

3. 三个 score 必须先统一尺度。

这一点非常重要。

关键词：

```text
0 ~ 1
```

但 cosine：

```text
-1 ~ 1
```

如果直接：

```text
a * vectorScore + b * keywordScore
```

可能不合理。

最简单可以先把 cosine 映射：

$$
S'_{cos}
=
\frac{S_{cos}+1}{2}
$$

得到：

```text
0 ~ 1
```

于是三项统一：

```text
S_name    ∈ [0,1]
S_image   ∈ [0,1]
S_keyword ∈ [0,1]
```

然后再融合。

4. 你目前最大的评测问题是“200 条 Query 不能既调参又测试”。

假如你：

```text
生成 200 Query
↓
不停调 a1/a2/a/b
↓
直到 Recall@8 = 95%
```

最后再在这 200 个 Query 上报告：

```text
Recall@8 = 95%
```

这个结果是不可信的。

因为这 200 条已经成为训练/调参数据了。

至少应该：

```text
200 queries

120 Train/Tuning
40 Validation
40 Test
```

而且：

```text
不同 IP 类别比例
```

三个集合都保持一致，即 stratified split。

如果数据允许，我更建议：

```text
200 条 tuning queries
+
额外 200 条完全不可见 test queries
```

最后的：

```text
Recall@8 >= 95%
```

必须是在 test set 上达到。

5. “从文件名生成问题”存在数据泄漏风险。

你说：

> 文件名 `_` split，取最后一个部分作为参考，然后演变几个查询。

例如：

```text
abc_IP01_red_car.png
```

得到：

```text
red_car
```

然后生成：

```text
red car
find red car
show me the red car
where is red car
```

这种 Query 很可能会让：

```text
name embedding
keyword matching
```

占巨大优势。

最后你测出来：

```text
Recall@8 = 99%
```

但真实用户：

```text
“我之前那张红色跑车停在路边的图”
```

可能完全搜不到。

所以建议 Query 至少分成：

```text
Exact：
red car

Keyword：
red sports car

Semantic：
a sports vehicle with a red body

Natural：
帮我找那张红色跑车的图片

Noisy：
red carr

Partial：
sports car
```

不需要每个类别一定都有，但测试集应该包含不同难度。

否则你的 Recall@8 会严重虚高。

6. 必须定义 Ground Truth。

Recall@8 必须知道：

```text
Query Q
↓
哪些 image 算 relevant？
```

如果你每个 Query 只有唯一正确图片：

$$
Recall@8 =
\frac{\text{正确图片是否出现在Top8}}
{\text{所有Query}}
$$

实际上这更接近：

```text
Hit@8 / Success@8
```

如果一个 Query 可以对应多张正确图片：

$$
Recall@8
=
\frac{|Relevant \cap Top8|}
{|Relevant|}
$$

这两个不是一回事。

你必须告诉 Agent你是哪一种。

如果你的“文件名作为答案”意味着：

```text
一个 Query → 一个唯一文件
```

建议评测直接写：

```text
Hit@1
Hit@3
Hit@5
Hit@8
MRR
```

同时保留：

```text
Recall@8
```

这样更完整。

尤其不能只看 Recall@8。

因为：

```text
正确答案排第8
```

和：

```text
正确答案排第1
```

Recall@8 都是成功。

但用户体验差很多。

7. 3 秒延迟需要定义口径。

Agent必须知道：

```text
3 秒包括什么？
```

建议定义成：

```text
从收到 Query
→
分词
→
Text Embedding
→
Name Vector Search
→
Image Vector Search
→
Keyword Search
→
Score Fusion
→
Top8

全过程 <= 3s
```

但是：

```text
第一次下载模型
第一次加载 CLIP
```

不要算。

模型应该：

```text
App启动
↓
load model
↓
常驻内存
```

然后测 warm query latency。

同时别只要求：

```text
average < 3s
```

最好改成：

```text
mean < 3s
P95 < 3s
```

甚至我觉得你这个本地检索系统目标可以更严格：

```text
Mean < 1s
P95 < 3s
```

否则平均值很容易掩盖慢请求：

```text
99次 0.5s
1次 30s
```

平均还是不到 1 秒。

8. 需要把数据规模告诉 Agent。

这是目前你最缺的一条。

至少告诉它：

```text
图片总数 N
平均图片大小
Embedding 维度
CPU/GPU
Node版本
是否使用 sqlite-vec
```

因为：

```text
1,000 张图片
```

在 TS 中全部暴力 cosine 没什么问题。

但如果：

```text
500,000 张
```

还：

```text
SELECT *
→ JS逐条 cosine
```

3 秒 SLA 很可能不合理。

到那时必须换：

```text
sqlite-vec / ANN
```

9. 权重优化方法也最好规定。

因为只有两个有效自由参数，所以不用搞复杂的机器学习。

例如：

```text
a1:
0, 0.05, 0.10 ... 1.0

a:
0, 0.05, 0.10 ... 1.0
```

一共：

```text
21 × 21 = 441
```

种组合。

每种跑完整 tuning set：

```text
Recall@8
MRR
Latency
```

然后选择：

```text
首先满足：
Recall@8 >= 95%
P95 < 3s

再最大化：
MRR
```

这会比让 Agent“自己不断尝试权重直到 95%”严谨很多。

我建议你最终给 Agent 的目标规格写成这样：

```text
实现一个混合图片检索系统。

数据源：
- 每张图片包含：
  - id
  - 原始 filename
  - name
  - image_path
  - category
  - image_embedding
  - name_embedding
- name 默认通过 filename 按 "_" split 后取最后一段生成，
  但必须保留完整原始 filename 作为 ground-truth identifier。

检索通道：

1. Image Vector Search
S_image = cosine(
    query_embedding,
    image_embedding
)

2. Name Vector Search
S_name = cosine(
    query_embedding,
    name_embedding
)

3. Keyword Search
- 使用分词模型将 query 转换为多个关键词。
- 型号、英文数字组合、连字符字符串尽量作为完整 token 保留。
- 每命中一个 keyword 得 1 分。
- S_keyword =
    matched_keyword_count / total_keyword_count

所有 score 必须归一化到 [0, 1]。

融合：

S_vector =
    a1 * S_name +
    a2 * S_image

S_final =
    a * S_vector +
    b * S_keyword

约束：

a1 + a2 = 1
a + b = 1

0 <= a1,a2,a,b <= 1

评测数据：

- 从所有 IP/category 中进行 stratified sampling。
- 保持各 IP/category 原始比例。
- 生成至少 200 条 query。
- 每个 query 必须保存：
  - query
  - ground_truth_filename
  - category
  - query_type
- Query 至少覆盖：
  exact / keyword / semantic /
  natural-language / partial / noisy。

禁止在最终 test query 上调权重。

数据划分：

tuning / validation / test

必须保持 category 比例基本一致。

权重优化：

使用 grid search 调整 a1 与 a；
a2 = 1-a1；
b = 1-a。

优化目标：

Primary:
Recall@8 >= 95%

Secondary:
最大化 MRR / Hit@1

Performance:
Mean latency < 3s
P95 latency < 3s

Latency 从接收到 query 开始，
包含 tokenize、embedding、全部检索和融合排序，
不包含模型首次下载和启动加载时间。

输出：

- 最佳 a1,a2,a,b
- Recall@1/3/5/8
- MRR
- 各 category Recall@8
- 各 query_type Recall@8
- Mean latency
- P50/P95 latency
- 最差失败案例
- 最佳权重下的完整测试结果
```

你还应该额外给 Agent **4 个信息**：总图片数量、`IP类别`具体指什么以及每类数量、一个真实文件名示例、运行机器 CPU/GPU/内存配置。拿到这几个信息以后，这个任务基本就已经足够明确，可以让 Agent 自己实现和迭代了。

还有一点：**“Recall@8 必须达到 95%”最好写成目标而不是保证条件。** 因为是否能达到 95% 最终取决于你的数据可分性、Embedding 模型和 Query 难度。正确的要求应该是“自动搜索最优权重，若验证集/测试集未达到 95%，输出瓶颈分析和失败样例”，而不是为了达到 95% 反复污染测试集。
