1.NER基础简介 NER又称作专名识别，是自然语言处理中的一项基础任务，应用范围非常广泛。命名实体一般指的是文本中具有特定意义或者指代性强的实体，通常包括人名、地名、组织机构名、日期时间、专有名词等。NER系统就是从非结构化的输入文本中抽取出上述实体，并且可以按照业务需求识别出更多类别的实体，比如产品名称、型号、价格等。因此实体这个概念可以很广，只要是业务需要的特殊文本片段都可以称为实体。

学术上NER所涉及的命名实体一般包括3大类（实体类，时间类，数字类）和7小类（人名、地名、组织机构名、时间、日期、货币、百分比）。

实际应用中，NER模型通常只要识别出人名、地名、组织机构名、日期时间即可，一些系统还会给出专有名词结果（比如缩写、会议名、产品名等）。货币、百分比等数字类实体可通过正则搞定。另外，在一些应用场景下会给出特定领域内的实体，如书名、歌曲名、期刊名等。

NER是NLP中一项基础性关键任务。从自然语言处理的流程来看，NER可以看作词法分析中未登录词识别的一种，是未登录词中数量最多、识别难度最大、对分词效果影响最大问题。同时NER也是关系抽取、事件抽取、知识图谱、机器翻译、问答系统等诸多NLP任务的基础。

（目前NER问题主要看成序列标注问题）
了解NER的发展可以参考https://www.cnblogs.com/robert-dlut/p/6847401.html

2.传统机器学习方法解决NER问题： 首先应对马尔可夫假设有一个地方简单的了解：markov假设是指在t状态的y只与t-1状态有关，与之前所有的状态无关。 还想对markov相关的一些了解可查看：https://baike.baidu.com/item/%E9%A9%AC%E5%B0%94%E5%8F%AF%E5%A4%AB%E9%93%BE/6171383?fr=aladdin

(1)HMM（Hidden Markov Model，隐马尔可夫模型）简介： HMM是一个五元组（O , Q , O0，A , B）:

　　O:{o1,o2,…,ot}是状态集合，也称为观测序列。

　　Q:{q1,q2,…,qv}是一组输出结果，也称为隐序列。

　　Aij = P(qj|qi)：转移概率分布

　　Bij = P(oj|qi)：发射概率分布

　　O0是初始状态，有些还有终止状态。

一些HMM算法及应用： 概率计算问题即模型评价问题——前向算法和后向算法 学习问题即参数估计问题——Baum-Welch算法 预测问题即解码问题——Viterbi算法 前向算法和后向算法详情参考https://www.cnblogs.com/sddai/p/8475424.html

Baum-Welch算法详情参考https://blog.csdn.net/u014688145/article/details/53046765

viterbi算法详情参考https://www.cnblogs.com/Denise-hzf/p/6612212.html

（2）MEMM（Maximum Entropy Markov Model，最大熵马尔可夫模型）简介： 针对HMM的缺点一是其为生成模型（generative model），二是不能使用更加复杂的feature，提出了MEMM模型。 详情参考http://wiki.swarma.net/index.php/%E6%9C%80%E5%A4%A7%E7%86%B5%E9%A9%AC%E5%B0%94%E5%8F%AF%E5%A4%AB%E6%A8%A1%E5%9E%8B

（3）CRF（conditional random field ，条件随机场）简介： 条件随机场（conditional random field，简称 CRF），是一种鉴别式机率模型，是随机场的一种，常用于标注或分析序列资料，如自然语言文字或是生物序列。 如同马尔可夫随机场，条件随机场为无向性之图模型，图中的顶点代表随机变量，顶点间的连线代表随机变量间的相依关系，在条件随机场当中，随机变量 Y 的分布为条件机率，给定的观察值则为随机变量 X。原则上，条件随机场的图模型布局是可以任意给定的，一般常用的布局是链接式的架构，链接式架构不论在训练（training）、推论（inference）、或是解码（decoding）上，都存在有效率的算法可供演算。 条件随机场跟隐马尔可夫模型常被一起提及，条件随机场对于输入和输出的机率分布，没有如隐马尔可夫模型那般强烈的假设存在。 线性链条件随机场应用于标注问题是由Lafferty等人与2001年提出的。 详情参考https://www.jiqizhixin.com/articles/2018-05-23-3

（4）HMM、MEMM、CRF三种模型的比较，详情参考https://www.cnblogs.com/hellochennan/p/6624509.html

3.在原有的CRF中加入神经网络：

（1）RNN+CRF

（2）CNN+CRF

（3）BILSTM+CRF

详情参考https://blog.csdn.net/scotfield_msn/article/details/60339415

4.近现代的NER解决方法：
（1）AM（Attention model，注意力模型）简介：
模拟人脑的注意力模型，对对象的关注并不是均衡的，而是有一定的权重比例。

AM模型及其变种：soft AM（主要用于文本处理，在求注意力分配概率分布的时候，对于输入句子X中任意一个单词都给出个概率，是个概率分布。）、hard AM（主要用于图像处理，直接从输入句子里面找到某个特定的单词，然后把目标句子单词和这个单词对齐，而其它输入句子中的单词硬性地认为对齐概率为0）、Global AM（其实就是soft AM，Decoder的过程中，每一个时间步的Context vector需要计算Encoder中每一个单词的注意力权重，然后加权得到）、Local AM（首先找到一个对其位置，然后在对其位置左右一个窗口内来计算注意力权重，最终加权得到Context vector）等。

四种注意力变体：加性注意力（additive attention）、乘法注意力（multiplicative attention）、自注意力（self attention）、关键值注意力（key-value attention）。

详情参考：https://blog.csdn.net/mpk_no1/article/details/72862348和https://www.cnblogs.com/fxjwind/p/9155789.html和https://www.cnblogs.com/robert-dlut/p/6847401.html

（2）数据标注用于NER问题可以大幅度提高NER的效果。

5.总结

目前将神经网络与 CRF 模型相结合的 NN/CNN/RNN-CRF 模型成为了目前 NER 的主流模型，相比CNN，RNN使用应更为广泛一点。
https://images2015.cnblogs.com/blog/670089/201705/670089-20170512215638238-1004917078.png

