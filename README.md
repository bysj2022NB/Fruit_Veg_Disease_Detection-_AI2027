# 计算机毕业设计YOLO12+多模态大模型(LLM)水果蔬菜病害检测分析预警系统 智慧农业 深度学习 人工智能(源码+文档+ppt+讲解)
# 基于「YOLO目标检测 + 多模态AI分析」的水果蔬菜病害智能检测分析预警系统


## 要求
### 源码有偿！一套(论文 PPT 源码+sql脚本+教程)

### 
### 加好友前帮忙start一下，并备注github有偿水果蔬菜病害检测系统27
### 我的QQ号是2827724252或者微信:code520888 或者 bysj2023nb

# 

### 加qq好友说明（被部分 网友整得心力交瘁）：
    1.加好友务必按照格式备注
    2.避免浪费各自的时间！
    3.当“客服”不容易，repo 主是体面人，不爆粗，性格好，文明人。

## 运行演示视频

https://www.bilibili.com/video/BV1M9KP65EAt

## 运行截图

![](0.png)
![](1.png)
![](2.png)
![](3.png)
![](4.png)
![](5.png)
![](6.png)
![](7.png)
![](8.png)
![](9.png)
![](10.png)
![](11.png)
![](12.png)
![](13.png)
![](14.png)
![](15.png)
![](16.png)
![](17.png)
![](18.png)



## 项目概述

本项目是一个基于人工智能技术的水果蔬菜病害智能检测分析预警系统，旨在通过先进的计算机视觉技术和深度学习模型，为果蔬采后流通、商超质检与生产教学等场景提供多类别果蔬目标的智能识别、病害辅助分析与预警服务。系统集成了图片检测、视频检测、实时检测、模型评估、模型管理、数据集管理等多项功能，构建了一个完整的水果蔬菜病害智能检测与预警服务平台。

### 核心创新点

1. **目标精准检测**: 支持水果蔬菜目标的智能识别和定位
2. **多模态检测方式**: 支持图片、视频、实时摄像头三种检测模式
3. **YOLO模型集成**: 集成YOLOv8/YOLO11/YOLO12/YOLO26等先进目标检测模型
4. **智能预警分析**: 基于AI的水果蔬菜目标自动识别、定位与分级预警
5. **分层权限管理**: 支持管理员和普通用户的差异化功能访问
6. **完整工作流程**: 从数据集管理到模型管理再到检测分析预警的完整闭环
7. **多模态大模型辅助分析**: 使用豆包doubao-seed-2.0-pro多模态大模型提供图片病害分析（结果评估+详细分析+农艺管理建议）、视频关键帧AI诊断、实时检测异常诊断三大场景，支持用户填写补充信息以引导分析方向
8. **模型评估系统**: 支持GT标签与预测结果对比，自动计算精度指标(Precision/Recall/mAP50)，生成可视化对比图，支持用户评分和筛选
9. **实时预警系统**: 支持ByteTrack多目标跟踪、会话级智能去重、AI异常诊断(发现异常记录+报警/未见异常仅记录/未开启诊断不记录)、严重程度五级分级(可忽略/轻微/中等/严重/紧急)、处理状态管理、实时通知预警、多维度筛选和批量操作

### 应用场景

- **生产基地与大棚**: 田间巡查图像、固定摄像头画面中的果蔬目标与可见病征辅助观察
- **采后与流通**: 分拣线、冷库出库、货架巡检等场景的批量图像与视频检测
- **商超与质检**: 进货验收、客诉举证图像的结构化记录与辅助判读
- **教育培训**: 用于果蔬计算机视觉与农艺信息化教学演示

## 技术架构

### 整体架构设计

系统采用前后端分离架构设计，分为前端展示层、后端业务层、算法服务层和文件存储层四个主要部分：

```
┌─────────────────┐    ┌─────────────────┐
│   前端层 (Vue3)  │────│  后端层 (Flask)  │
│   Port: 3000    │    │   Port: 5020    │
│ 果蔬检测预警管理UI  │    │  业务逻辑处理     │
│  检测结果展示     │    │  AI检测引擎      │
└─────────────────┘    └─────────────────┘
                                │
                       ┌─────────────────┐    ┌─────────────────┐
                       │  文件服务层       │    │   数据库层       │
                       │   Port: 5020    │    │   SQLite 3      │
                       │  图片视频存储     │    │ 检测预警记录数据  │
                       └─────────────────┘    └─────────────────┘
```

### 技术栈详解

#### 前端技术栈 (web-vue + Electron)
- **核心框架**: Vue 3.5.13 (Composition API) + Electron
- **UI组件库**: Element Plus 2.9.4
- **状态管理**: Pinia 2.3.1
- **路由管理**: Vue Router 4.5.0
- **HTTP客户端**: Axios 1.7.9
- **图表可视化**: ECharts 5.6.0
- **视频播放**: flv.js 1.6.2
- **构建工具**: Vite 6.1.0 + TypeScript 5.7.2
- **样式预处理**: Sass 1.84.0

#### 后端+算法端技术栈 (web-flask)
- **核心框架**: Flask (Python)
- **数据库**: SQLite 3
- **身份认证**: JWT
- **图像处理**: OpenCV + NumPy
- **深度学习**: YOLOv8/YOLO11/YOLO12
- **视频处理**: OpenCV视频流处理
- **实时检测**: 摄像头实时流处理

## 项目目录结构

### 后端目录结构 (web-flask)

```
web-flask/
├── algo/                       # 算法模块
│   └── llm/                    # 大语言模型模块
│       └── config.py           # LLM配置
├── routes/                     # 路由模块
│   ├── health.py               # HTTP 探活路由
│   ├── user.py                 # 用户管理路由
│   ├── detection.py            # 图片检测路由
│   ├── video_detection.py      # 视频检测路由
│   ├── realtime_detection.py   # 实时检测路由
│   ├── dataset.py              # 数据集管理路由
│   ├── model.py                # 模型管理路由
│   └── file.py                 # 文件管理路由
├── services/                   # 业务逻辑层
│   └── user_service.py         # 用户服务
├── utils/                      # 工具模块
│   ├── db.py                   # 数据库工具
│   ├── models.py               # 数据模型
│   ├── jwt_util.py             # JWT工具
│   ├── response.py             # 响应格式化工具
│   └── security_utils.py       # 安全工具
├── clients/                    # 外部服务客户端
│   └── file_client.py          # 文件服务客户端
├── weights/                    # 模型权重目录
│   ├── yolov8n.pt             # YOLOv8模型文件
│   ├── yolo11n.pt             # YOLO11模型文件
│   └── yolo12n.pt             # YOLO12模型文件
├── file_store/                 # 文件存储目录
├── temp/                       # 临时文件目录
├── app.py                      # 主应用程序
├── config.py                   # 配置文件
├── requirements.txt            # Python依赖
└── yyxz_sqlite.db              # SQLite数据库文件
```

## 核心功能模块

### 1. 用户管理系统

#### 功能特性
- **双重角色机制**: 支持管理员(role=1)和普通用户(role=0)两种角色
- **账号生命周期**: 管理员可创建账号、启用或禁用用户；后端禁止禁用当前登录管理员，已禁用账号的令牌会在下一次请求时失效
- **初始密码规则**: 新建账号的初始密码允许任意非空长度；密码、密钥等敏感值不在用户列表接口返回
- **JWT身份认证**: 基于JSON Web Token的无状态身份验证
- **用户信息管理**: 支持头像、真实姓名、联系方式等个人信息管理
- **状态管理**: 支持用户启用/禁用状态控制

#### 核心实现
```python
# 用户实体设计
class User:
    def __init__(self, db_user: Dict):
        self.id = db_user.get('id')
        self.username = db_user.get('username')
        self.password = db_user.get('password')
        self.real_name = db_user.get('real_name')
        self.phone = db_user.get('phone')
        self.email = db_user.get('email')
        self.avatar_bucket = db_user.get('avatar_bucket')
        self.avatar_object_key = db_user.get('avatar_object_key')
        self.role = db_user.get('role', 0)
        self.status = db_user.get('status', 1)
        self.create_time = db_user.get('create_time')
        self.update_time = db_user.get('update_time')
```

### 2. 水果蔬菜病害检测与预警系统

#### 当前数据集支持的果蔬类别

项目 `data/` 目录中的实际数据集包含 **36 类、3825 张果蔬图像**。其中水果类 11 类、蔬菜类 25 类；训练集 3115 张（81.44%）、验证集 351 张（9.18%）、测试集 359 张（9.39%）。

类别由目录名提供，按类别目录的字典序固定 `class_id 0～35`。训练、推理和前端中文映射必须使用同一顺序：

| class_id | 数据集目录名 | 中文名称 | 类型 | 训练集 | 验证集 | 测试集 | 合计 |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 | apple | 苹果 | 水果 | 68 | 10 | 10 | 88 |
| 1 | banana | 香蕉 | 水果 | 75 | 9 | 9 | 93 |
| 2 | beetroot | 甜菜根 | 蔬菜 | 88 | 10 | 10 | 108 |
| 3 | bell pepper | 彩椒 | 蔬菜 | 90 | 9 | 10 | 109 |
| 4 | cabbage | 卷心菜 | 蔬菜 | 92 | 10 | 10 | 112 |
| 5 | capsicum | 甜椒（Capsicum） | 蔬菜 | 89 | 10 | 10 | 109 |
| 6 | carrot | 胡萝卜 | 蔬菜 | 82 | 9 | 10 | 101 |
| 7 | cauliflower | 花椰菜 | 蔬菜 | 79 | 10 | 10 | 99 |
| 8 | chilli pepper | 辣椒 | 蔬菜 | 87 | 9 | 10 | 106 |
| 9 | corn | 玉米 | 蔬菜 | 87 | 10 | 10 | 107 |
| 10 | cucumber | 黄瓜 | 蔬菜 | 94 | 10 | 10 | 114 |
| 11 | eggplant | 茄子 | 蔬菜 | 84 | 10 | 10 | 104 |
| 12 | garlic | 大蒜 | 蔬菜 | 92 | 10 | 10 | 112 |
| 13 | ginger | 生姜 | 蔬菜 | 68 | 10 | 10 | 88 |
| 14 | grapes | 葡萄 | 水果 | 100 | 9 | 10 | 119 |
| 15 | jalepeno | 墨西哥辣椒 | 蔬菜 | 88 | 9 | 10 | 107 |
| 16 | kiwi | 猕猴桃 | 水果 | 88 | 10 | 10 | 108 |
| 17 | lemon | 柠檬 | 水果 | 82 | 10 | 10 | 102 |
| 18 | lettuce | 生菜 | 蔬菜 | 97 | 9 | 10 | 116 |
| 19 | mango | 芒果 | 水果 | 86 | 10 | 10 | 106 |
| 20 | onion | 洋葱 | 蔬菜 | 94 | 10 | 10 | 114 |
| 21 | orange | 橙子 | 水果 | 69 | 9 | 10 | 88 |
| 22 | paprika | 红甜椒（Paprika） | 蔬菜 | 83 | 10 | 10 | 103 |
| 23 | pear | 梨 | 水果 | 89 | 10 | 10 | 109 |
| 24 | peas | 豌豆 | 蔬菜 | 100 | 10 | 10 | 120 |
| 25 | pineapple | 菠萝 | 水果 | 99 | 10 | 10 | 119 |
| 26 | pomegranate | 石榴 | 水果 | 79 | 10 | 10 | 99 |
| 27 | potato | 马铃薯 | 蔬菜 | 77 | 10 | 10 | 97 |
| 28 | raddish | 萝卜 | 蔬菜 | 81 | 9 | 10 | 100 |
| 29 | soy beans | 大豆 | 蔬菜 | 97 | 10 | 10 | 117 |
| 30 | spinach | 菠菜 | 蔬菜 | 97 | 10 | 10 | 117 |
| 31 | sweetcorn | 甜玉米 | 蔬菜 | 91 | 10 | 10 | 111 |
| 32 | sweetpotato | 红薯 | 蔬菜 | 69 | 10 | 10 | 89 |
| 33 | tomato | 番茄 | 蔬菜 | 92 | 10 | 10 | 112 |
| 34 | turnip | 芜菁 | 蔬菜 | 98 | 10 | 10 | 118 |
| 35 | watermelon | 西瓜 | 水果 | 84 | 10 | 10 | 104 |

> 目录名 `jalepeno` 和 `raddish` 沿用原始数据集拼写，规范英文分别为 `jalapeno/jalapeño` 和 `radish`。为避免已训练模型的类别索引发生变化，训练目录名和模型内部类别名应保持不变，仅在前端显示层进行中文或规范英文映射。

#### 数据集任务边界

- **当前数据可直接用于**：按类别目录训练 36 类果蔬图像分类模型，例如 YOLO Classification（YOLO-CLS）。
- **当前数据不能直接用于**：YOLO目标检测训练。目录中没有目标边界框 `.txt` 标签，也没有检测任务所需的 `data.yaml`。
- **当前数据不包含病害标签**：类别仅表示果蔬种类，没有健康、病斑、虫害、腐烂或机械损伤等监督标签。因此，病害分析仍由多模态大模型完成；如需训练专用病害模型，必须另行补充病害类别和标注。
- **与系统检测链路的关系**：分类模型可用于单主体图片或检测框裁剪图的果蔬种类复核；图片、视频和实时画面中的目标定位与ByteTrack跟踪仍需要目标检测模型。

#### 数据质量检查与训练前处理

对 `data/` 的本地检查结果如下：

- 3825 张图像均可被图像库正常读取，分辨率跨度较大，宽度为 133～7360 像素，高度为 147～6351 像素。
- 训练集每类 68～100 张，最大与最小类别样本量约相差 1.47 倍，训练时应使用数据增强并关注少样本类别的召回率。
- 数据中存在 358 组完全重复图像，共有 910 个重复副本；按文件内容计算仅有 2915 张唯一图像，其中 333 组重复跨越训练、验证或测试划分。
- 验证集有 337/351 张（96.01%）与训练集完全重复；测试集有 344/359 张（95.82%）与训练集完全重复，357/359 张（99.44%）与训练集或验证集重复。
- 部分文件扩展名与真实编码格式不一致，并包含 RGB、RGBA、CMYK 和索引色等模式。训练前应统一转换为 RGB，并规范保存为 JPEG 或 PNG。

因此，**当前验证集和测试集不能用于报告可信的泛化精度**。正式训练前应先按文件哈希去重，再按类别分层重新划分互斥的训练集、验证集和测试集，建议比例为 8:1:1，并确保同一原图及其增强版本只能出现在一个划分中。

#### 已生成的清洗版本（2026年7月17日）

系统已执行清洗脚本并生成 `data/versions/fruit-vegetable-36-clean-v2`：

- 原始3,825张图片全部可解码，发现13个扩展名与真实编码不一致的文件。
- 按SHA-256得到2,915张唯一图片、358组完全重复图像和910份重复副本。
- 发现17组同一图片对应多个类别的标签冲突，未猜测其标签，而是从清洗版本全部排除并输出人工复核CSV。
- 同时按规范化RGB像素计算第二层SHA-256，发现2张“文件字节不同但解码像素相同”的隐性重复图像。
- 最终保留2,896张RGB JPEG，按固定随机种子42分层划分为训练2,318张、验证289张、独立测试289张。
- 36个类别在三个划分中均有样本，训练/验证/测试之间SHA-256重复数均为0。
- 同时输出 `manifest.csv`、完全重复组、跨类别冲突组、感知哈希疑似重复组、编码不匹配清单和 `report.json`。

该版本可以用于分类基线训练，但17组冲突仍应由数据负责人结合来源语义人工复核；人工复核结果必须形成新版本，不得原地修改v2。

#### 模型训练与评估口径

当前数据集应采用分类任务指标，不再使用原文中无法由本数据集复现的“2325 张测试图片、19976 个目标实例”和 Precision/Recall/mAP 检测指标。

- **分类训练指标**：Top-1 Accuracy、Top-5 Accuracy、Macro Precision、Macro Recall、Macro F1、各类别准确率和混淆矩阵。
- **检测训练指标**：只有在补充目标框标注并构建YOLO检测数据集后，才使用 Precision、Recall、mAP50 和 mAP50-95。
- **结果发布要求**：完成去重和重新划分后重新训练，在全程未参与训练和调参的独立测试集上评估，再把实际训练参数、最佳轮次和最终指标补充到本文档。

### 3. 多模态检测方式

#### 图片检测 (Image Detection)
- **功能特性**: 上传果蔬图片进行目标检测，并可进行AI病害分析与农艺管理建议生成
- **支持格式**: JPG, PNG等
- **检测流程**: 图片上传 → YOLO目标检测 → （可选）CLAHE图像增强 → （可选）AI病害分析（结果评估+详细分析）→ （可选）农艺管理建议生成 → 导出Word报告
- **补充信息**: 病害分析与农艺建议支持用户填写补充信息，LLM将结合补充信息进行针对性分析
- **结果评估**: AI病害分析会先给出结论性评估（如未见明显病害/病斑或虫害迹象/需田间复核等），再给出详细分析

#### 视频检测 (Video Detection)
- **功能特性**: 处理果蔬相关视频进行逐帧目标检测，并支持对关键帧进行AI异常诊断
- **支持格式**: MP4
- **处理流程**: 视频上传 → 异步逐帧YOLO检测 → 结果视频合成 → 关键帧截图保存
- **进度跟踪**: 实时显示处理进度和状态
- **AI诊断**: 视频处理完成后，支持对每个关键帧（有检测目标的帧）手动触发AI诊断，判断是否存在异常（final_result=1=发现异常，2=未见异常）

#### 实时检测 (Realtime Detection)
- **功能特性**: 连接电脑摄像头进行实时果蔬检测与异常预警（支持单摄像头）
- **实时处理**: 可调节的检测间隔(0.1-25秒)，启用AI诊断时自动增加4秒间隔避免请求堆积
- **目标跟踪**: 基于ByteTrack的多目标跟踪算法，每个目标分配唯一track_id
- **会话管理**: 每次开始检测生成新会话ID，新会话强制重新加载模型确保track_id从1开始
- **AI诊断机制**: 可选启用豆包doubao-seed-2.0-pro多模态大模型对YOLO检测目标进行病害与损伤相关异常诊断
  - 未开启AI诊断：YOLO检测到目标仅返回检测画面，不记录、不报警
  - 开启AI诊断且诊断发现异常(final_result=1)：记录+触发预警通知
  - 开启AI诊断且诊断未见异常(final_result=2)：记录，不触发预警
- **智能去重机制**: 基于会话和track_id的智能去重，可配置重复检测时间间隔(默认10分钟)
- **严重程度分级**: 五级分类(可忽略/轻微/中等/严重/紧急)，由AI诊断模型自动判定
- **处理状态管理**: 支持标记处理状态(未处理/已处理)和填写处理内容
- **实时通知**: 诊断发现异常(final_result=1)时发送通知，显示用户信息、检测数量和严重程度
- **图片保存**: 同时保存带检测框和原始整帧图，以及每个目标的裁剪图
- **记录筛选**: 支持按用户、严重程度、诊断结果(发现异常/未见异常)、处理状态等多维度筛选

### 4. 数据集管理系统

#### 数据集管理功能
- **数据集上传**: 支持ZIP格式数据集文件上传
- **任务类型识别**: 区分“类别子目录形式的分类数据集”和“images/labels形式的YOLO检测数据集”
- **分类数据验证**: 检查train/val/test划分、类别目录一致性、图片可读性、类别样本数量和重复图片
- **检测数据验证**: 检查图片与YOLO标签数量、标签格式、class_id范围和data.yaml完整性
- **状态管理**: 待验证/验证通过/验证失败三种状态
- **结构信息**: 自动提取划分数量、类别数量、类别名称、样本分布和异常文件信息

### 5. 模型管理系统

#### 支持的模型类型
- **目标检测模型**: yolov8n.pt、yolo11n.pt、yolo12n.pt、yolo26n.pt，用于图片、视频和实时画面的目标定位
- **图像分类模型**: yolov8n-cls.pt、yolo11n-cls.pt、yolo12n-cls.pt、yolo26n-cls.pt，用于当前36类果蔬数据集的种类识别
- **权重不可混用**: 检测模型输出边界框，分类模型输出整图类别概率，两类模型的训练数据格式和推理接口不同

### 6. 实时检测系统详解

#### 6.1 核心特性

##### ByteTrack多目标跟踪
- **算法特点**: 基于卡尔曼滤波的多目标跟踪算法
- **track_id持久化**: 每个检测目标分配唯一的track_id，在整个会话期间保持一致
- **会话隔离**: 每次开始检测生成新会话ID，新会话强制重新加载模型确保track_id从1开始

##### AI诊断机制
- **诊断模型**: 使用豆包doubao-seed-2.0-pro多模态大模型
- **诊断目标**: 对YOLO检测到的果蔬目标进行病斑、腐烂、虫害与机械伤等异常诊断（结论仅供参考，不可替代实验室检测）
- **判定结果**:
  - `final_result=0`: 未诊断（未开启AI诊断时YOLO检测的结果，不记录）
  - `final_result=1`: 发现异常（AI诊断确认存在明显病斑、腐烂、虫害或严重机械伤等，记录+报警）
  - `final_result=2`: 未见异常（AI诊断未见明显异常，记录但不报警）
- **严重程度判定**: AI诊断自动评估关注等级（可忽略/轻微/中等/严重/紧急）
- **性能优化**: 启用AI诊断时检测间隔自动增加4秒，避免请求堆积

##### 智能去重机制
- **去重维度**: 会话ID + track_id + 判定结果 + 时间间隔
- **去重规则**:
  - 新track_id：需要记录
  - 判定结果改变（如从真实目标变为误检）：需要记录
  - 时间间隔超过10分钟：需要记录
  - 其他情况：视为重复，不保存但仍返回检测结果图
- **内存缓存**: 使用会话级内存缓存替代数据库查询，显著提升性能
- **自动清理**: 会话超时（30分钟）自动清理缓存

##### 图片存储策略
系统为每条检测记录保存三类图片：
1. **结果图**: 带检测框和标签的整帧图（`frame_result_image`）
2. **原始图**: 不带任何标注的原始整帧图（`frame_original_image`）
3. **裁剪图**: 每个检测目标单独裁剪保存（`cropped_images`，JSON数组格式）

##### 实时预警通知
- **触发条件**: 检测到真实果蔬目标（final_result=1）时触发
- **通知内容**: 用户信息、检测数量、严重程度、时间戳
- **通知渠道**: 系统通知（已实现）、短信/邮件（模拟发送）
- **显示策略**: 最多保留2条通知，新通知自动替换旧通知

#### 6.2 工作流程

```
用户操作
  ↓
选择模型 → 设置参数(置信度、检测间隔、是否启用AI诊断) → 生成会话ID
  ↓
获取摄像头权限(640×480) → 初始化Canvas画布
  ↓
启动定时检测(根据检测间隔)
  ↓
【循环检测】
  捕获视频帧 → 转Base64 → 发送后端API
    ↓
  后端处理:
    检查会话ID(新会话重载模型) → YOLO检测+ByteTrack跟踪
      ↓
    未开启AI诊断 → 画框，返回画面(final_result=0)，不记录，不报警
      ↓
    开启AI诊断 → 调用Doubao-doubao-seed-2.0-pro诊断 → 判定final_result(1=发现异常,2=未见异常)和severity
      ↓
    会话级去重检查 → 绘制检测框 → 上传图片(三类)
      ↓
    保存记录(final_result=1或2，非重复时) → 仅final_result=1时发送预警通知
      ↓
  前端响应:
    更新画面 → 显示统计信息 → final_result=1触发预警动画 → 添加到检测列表
    (final_result=2记录以透明样式显示在检测列表中)
```

#### 6.3 检测记录管理

##### 记录字段
- **基础信息**: 用户ID、模型ID、模型名称、检测时间、置信度阈值
- **检测结果**: detection_result（JSON数组，含track_id、类别、置信度、bbox）
- **图片路径**: 结果图、原始图、裁剪图（JSON数组）
- **AI诊断**: llm_analysis（诊断分析文本）
- **判定信息**: final_result（1=发现异常/2=未见异常）、severity（严重程度）
- **处理状态**: handle_status（0=未处理/1=已处理）、handle_content（处理内容）

##### 筛选维度
- **按用户**: 管理员可查看所有用户记录，普通用户只看自己的
- **按严重程度**: 可忽略/轻微/中等/严重/紧急
- **按诊断结果**: 发现异常(1)/未见异常(2)
- **按处理状态**: 未处理/已处理
- **按时间范围**: 开始时间-结束时间
- **按记录ID**: 精确搜索

##### 批量操作
- **统一台账**: 可按图片、视频、实时三种来源及AI结论分页检索；管理员可查看全量，普通用户只查看自己的记录
- **单条安全删除**: 删除完成态记录时清理原始文件、结果文件、裁剪图和图片报告；视频处理中禁止删除
- **审计保留**: 已关联预警与操作日志不随记录删除，便于后续追溯
- **后续扩展**: 批量删除和清空记录需在增加二次确认、权限范围和审计策略后再开放

#### 6.4 预警管理

##### 预警列表
- **创建条件**: 仅AI结果为 `final_result=1` 的图片、视频关键帧或实时记录创建预警；同一来源去重
- **筛选条件**: 支持待处理、已处理、已忽略状态及五级严重程度筛选
- **排序规则**: 按严重程度（紧急>严重>中等>轻微>可忽略）→ 创建时间升序排序，优先暴露等待更久的高风险事项
- **显示数量**: 默认每页20条，可切换为50或100条

##### 处理流程
1. 查看预警详情（原始图、检测框图、裁剪图、AI诊断分析）
2. 填写处理内容（如"已隔离病果批次"、"已通知供应商复检"等）
3. 标记为已处理或忽略，并记录处置说明、操作者、处置时间和可选严重程度调整
4. 待处理列表中不再显示该预警；预警详情和操作审计仍可追溯

#### 6.5 性能优化

##### 检测间隔动态调整
```javascript
// 开启LLM验证
detectionInterval += 4  // 增加4秒，避免请求堆积

// 关闭LLM验证
detectionInterval -= 4  // 减少4秒，提升响应速度
if (detectionInterval < 0.1) {
    detectionInterval = 0.5  // 兜底最小值
}
```

##### 文件上传优化
- 直接上传字节流，避免创建临时文件
- 使用用户级bucket（`realtime-detection-{user_id}`）隔离数据
- 自动生成唯一文件名（UUID）

##### 内存缓存机制
- 会话检测缓存存储在内存中，避免高频数据库查询
- 定时清理过期会话（5分钟清理一次，30分钟超时）
- 重复检测仍返回结果图，保证画面流畅更新

### 7. 检测记录管理

#### 记录类型
- **图片检测记录**: 存储图片检测的历史记录与分析结果
- **视频检测记录**: 存储视频检测的处理记录与关键帧
- **实时检测记录**: 存储实时检测的会话记录与预警信息（详见6. 实时检测系统详解）
- **模型评估记录**: 存储模型评估的对比结果与精度指标

#### 记录内容
- **检测信息**: 检测时间、使用模型、置信度阈值
- **结果数据**: 果蔬类别、位置坐标、置信度分数
- **预警信息**: 严重程度等级、处理状态、LLM分析结果
- **文件存储**: 原始图片/视频和结果图片/视频、裁剪图
- **用户信息**: 检测用户、权限控制

### 8. 模型评估系统

> 本节描述的是**目标检测模型**评估流程，需要每张图片配套YOLO边界框标签。当前 `data/` 分类数据集没有边界框标签，不能直接进入本流程；当前数据训练出的分类模型应使用上一节所述的分类指标和混淆矩阵进行评估。

#### 功能特性
- **GT标签对比**: 上传YOLO格式标签文件与模型预测结果对比
- **精度指标计算**: 自动计算Precision、Recall、mAP50等评估指标
- **可视化对比图**: 生成GT框(绿色)与预测框(红色)叠加的对比图
- **用户评分**: 支持用户对评估结果进行1-5星主观评分和评语

#### 评估指标
- **Precision (精确率)**: 预测为正样本中真正为正样本的比例
- **Recall (召回率)**: 真实正样本中被正确预测的比例
- **mAP50**: IoU阈值为0.5时的平均精度

#### 评估流程
1. 上传待评估图片和对应的YOLO格式标签文件
2. 选择评估模型并设置置信度阈值
3. 系统进行模型推理并计算精度指标
4. 生成GT框与预测框的对比可视化图
5. 用户可对评估结果进行评分和评语
6. 保存评估记录便于后续查看和对比

---

## 主要功能介绍

### 1. 用户认证与权限控制

系统采用 JWT 实现无状态身份认证，支持管理员（role=1）和普通用户（role=0）两种角色。所有接口通过 `@token_required` 装饰器统一鉴权，普通用户只能操作自身数据。密码使用 MD5 哈希存储。

```
# 登录
user = db.query(username, MD5(password))
if not user or user.disabled: return error
token = JWT.encode({ user_id, role, exp: now+24h })
return success(token)

# 鉴权装饰器
@token_required:
    payload = JWT.decode(request.headers.Authorization)
    g.user_id, g.role = payload.user_id, payload.role

# 数据隔离（普通用户只查自己的记录）
if not is_admin():
    conditions += "user_id = g.user_id"
```

---

### 2. 图片检测完整流程

图片检测采用两阶段流程：**YOLO目标定位 → 对目标裁剪图进行36类分类复核**；CLAHE图像增强和豆包多模态可见异常分析均为可选能力。当前 `data/` 只有36类果蔬种类标签，没有bbox和病害标签，因此它只能训练分类复核模型，不能训练或评估目标定位、病害分类模型。目标定位必须导入外部提供且经校验的 `detect` 类型YOLO权重。

```
# Step1 YOLO目标定位（必须）
image = preprocess(upload)                         # RGBA→RGB
results = detection_yolo.predict(image, conf=threshold)
for box in results.boxes:
    # 裁剪检测目标（默认8%padding）并使用36类分类模型复核
    crop_image = extract_with_padding(image, box.xyxy, padding=0.08)
    top5 = classify_yolo.predict(crop_image) if classification_model else None
    final_class = resolve_final_class(box.class_name, top5, threshold=0.60)
    draw_rect_and_chinese_label(image, box, final_class)
    crop_key = file_store.upload(crop_image)
    db.insert(detection_crops, record_id, object_index, box.class_name, top5, final_class, bbox, crop_key)
upload(original_image, result_image)
# 保存检测原始类别、分类Top-5和最终类别；无目标时不调用分类或LLM

# Step2 CLAHE图像增强（可选）
lab = BGR→LAB(image)
lab[L] = CLAHE(clipLimit=3.0).apply(lab[L])        # 仅增强亮度通道
upload(LAB→BGR(lab))

# Step3 AI病害分析（可选，用户可填写补充信息）
# 弹出补充信息对话框，用户可输入种植与储运等补充描述（可留空）
supplemental_info = user_input_dialog()
result = DoubaoVL.analyze_defects(image_base64, detections, supplemental_info)
# 返回两段内容：
#   assessment: 结果评估
#   detail_analysis: 详细分析
db.patch(record_id, assessment=result.assessment, analysis_result=result.detail_analysis)

# Step4 农艺管理建议（可选，用户可填写补充信息）
supplemental_info = user_input_dialog()
suggestions = DoubaoVL.generate_suggestions(detail_analysis, supplemental_info)
# 更新数据库
db.patch(record_id, suggestions=suggestions)
```

---

### 3. 视频检测流程

视频检测采用**多进程异步架构**：主进程快速返回任务ID，子进程后台逐帧推理，前端轮询进度接口获取百分比。支持帧率采样（跳帧）和自适应MP4编码器选择（avc1 → mp4v → H264）。视频处理完成后，用户可对每个关键帧手动触发AI诊断。

```
# 主进程：创建任务，启动子进程后立即返回
record_id = db.insert(status=PENDING)
Process(target=video_process, args=(record_id, ...)).start()
return success(record_id)

# 子进程：逐帧推理（不调用LLM）
frame_interval = max(1, original_fps / target_fps)  # 帧率采样间隔
while frame = cap.read():
    if frame_idx % frame_interval == 0:
        out.write(YOLO(frame))                       # 推理并写入结果视频
        if len(detections) > 0:
            # 上传带框帧图和原始帧图，写入关键帧记录（llm_analysis=NULL, final_result=0）
            db.insert(video_detection_frames, frame_index, detections, final_result=0)
    if frame_idx % 10 == 0:
        db.update(record_id, progress=frame_idx/total)  # 每10帧更新进度

upload(result_video) → db.update(status=COMPLETED)

# 进度查询（前端轮询）
return { progress: processed/total * 100, status }

# AI诊断（用户对单个关键帧手动触发，视频处理完成后）
image = file_store.get(frame.original_image_bucket, frame.original_image_object_key)
result = DoubaoVL.diagnose_abnormality(image_base64, frame.detections)
# final_result: 1=发现异常, 2=未见异常
db.update(video_detection_frames, frame_id, llm_analysis=result.reason,
          final_result=1 if result.has_abnormal else 2, severity=result.severity)
```

---

### 4. 实时检测流程

前端定时(默认0.5秒,可调0.1-25秒)将摄像头帧以Base64上传，后端使用**ByteTrack**跟踪检测。启用AI诊断时自动增加4秒间隔避免请求堆积。实现**会话级智能去重**：同track_id+相同判定+10分钟内=重复不保存，但仍返回检测结果图实时显示。

```
# 会话管理(新会话强制重载模型,确保track_id从1开始)
if session_id not in session_cache or is_new_session(session_id):
    force_reload_model(model_id)
    session_cache[session_id] = {}

# 每帧处理
image = base64_decode(request.image_data)
results = model.track(image, persist=True, tracker="bytetrack.yaml")

# 未检测到目标：直接返回
if len(yolo_detections) == 0:
    return { has_detection: False, final_result: 0 }

# [可选]AI诊断
if enable_llm_verify:
    llm_result = DoubaoVL.diagnose_abnormality(image, yolo_detections)
    # 1=发现异常(记录+报警), 2=未见异常(仅记录)
    final_result = 1 if llm_result.has_abnormal else 2
    severity = llm_result.severity  # 可忽略/轻微/中等/严重/紧急
else:
    # 未开启AI诊断：不记录，不报警，仅返回检测画面
    return { has_detection: True, final_result: 0, result_image: base64(image) }

# 会话级去重检查（检查track_id+final_result+时间间隔）
if check_need_record_in_session(session_id, current_track_class_map, final_result):
    update_session_cache(...)
    # 上传三类图片:结果图、原始图、裁剪图
    file_store.upload(result_image, original_image, cropped_images)
    db.insert(realtime_detection_detections, {
        user_id, model_id, detection_result,
        llm_analysis, final_result, severity,
        handle_status: 0,  # 0=未处理
        ...
    })
    # 仅发现异常时发送预警通知
    if final_result == 1:
        notification_sent = build_notification(user_info, detection_count, severity)
else:
    # 重复检测，不保存但返回结果图供实时显示
    return { result_image: base64(image), final_result, llm_analysis, severity }

return {
    frame_image_url,            # 带框帧图（来自存储）
    frame_original_image_url,   # 原始帧图
    has_detection, detection_count,
    record_id,                  # 新记录ID
    final_result, severity,
    llm_analysis, notification_sent  # notification_sent仅final_result=1时非空
}
```

---

### 5. 数据集管理

系统支持分类与检测两类训练数据。当前项目自带的 `data/` 为**图像分类数据集**，采用 `train/validation/test/类别名/图片` 结构；直接使用Ultralytics YOLO分类训练前，应将 `validation` 目录规范为 `val`，或由训练代码显式映射到验证集。目标检测数据集则采用 `train/val/test` 下分别包含 `images` 和 `labels` 的YOLO结构，并提供 `data.yaml`。

上传ZIP后系统异步识别任务类型、验证结构并提取统计信息。状态流转：待验证(0) → 验证通过(1) / 验证失败(2)。

```
# 上传后立即返回，异步验证
zip_key = file_store.upload(zip_file)
db.insert(datasets, status=0, task_type="auto")
thread.run(validate, dataset_id)

# 分类数据集验证
if has_class_directories(dataset_root / "train"):
    task_type = "classify"
    split_dirs = map_splits(train="train", val="validation", test="test")
    class_names = sorted(list_class_directories(split_dirs.train))
    check_same_classes(split_dirs)
    check_readable_images(split_dirs)
    check_duplicate_hashes_across_splits(split_dirs)
    is_valid = len(class_names) > 1 and train_images > 0

# 目标检测数据集验证
elif has_images_and_labels(dataset_root):
    task_type = "detect"
    check_data_yaml(dataset_root / "data.yaml")
    check_image_label_pairs(["train", "val", "test"])
    check_yolo_label_format_and_class_ids()
    is_valid = train_images > 0 and train_images == train_labels

db.update(dataset_id, status=1 if is_valid else 2,
          task_type=task_type,
          structure_info=json(dataset_statistics))
```

---

### 6. 模型管理

支持完整模型生命周期：创建 → 训练 → 评估 → 发布。状态流转：新建(0) → 训练中(1) → 训练完成(2) → 已发布(3)。

模型任务类型必须与数据集一致：

- 当前 `data/` 使用 `*-cls.pt` 分类预训练权重，训练36类果蔬种类识别模型。
- 目标检测数据集使用普通 `*.pt` 检测预训练权重，训练负责目标定位的检测模型。
- 分类模型可用于整图或目标裁剪图的类别复核，不能替代实时检测中的边界框定位和ByteTrack跟踪。

```
# 训练流程（后台进程执行）
assert model.status==0 and dataset.status==1
dataset_path = extract_zip(file_store.get(dataset.zip))

db.update(model_id, status=TRAINING)

if dataset.task_type == "classify":
    # 当前data目录：按类别子目录训练
    dataset_path = normalize_validation_dir(dataset_path, source="validation", target="val")
    base_weights = weights_dir / model.base_model  # 例如 yolo11n-cls.pt
    results = YOLO(base_weights).train(
        data=dataset_path,
        epochs=...,
        imgsz=...,
        batch=...
    )
    # 记录Top-1/Top-5、Macro F1、混淆矩阵和各类别结果

elif dataset.task_type == "detect":
    base_weights = weights_dir / model.base_model  # 例如 yolo11n.pt
    results = YOLO(base_weights).train(
        data=dataset_path / "data.yaml",
        epochs=...,
        imgsz=...,
        batch=...
    )
    # 记录Precision、Recall、mAP50和mAP50-95

model_key = file_store.upload("models", "weights/best.pt")
db.update(model_id, status=COMPLETED,
          model_key=model_key,
          metrics=json(results.metrics))

# 发布（仅管理员）
assert is_admin() and model.status == 2
assert evaluation_passed(model_id)
db.update(model_id, status=3)
```

#### 当前36类数据集的推荐训练步骤

1. 按文件内容哈希去除重复图片，特别是跨训练、验证和测试集的重复。
2. 对去重后的图片按类别分层重新划分互斥的 `train/val/test`，建议比例为8:1:1。
3. 将全部图片解码后统一转换为RGB；规范扩展名和真实编码格式，记录无法转换的异常文件。
4. 固定并保存 `class_id → 英文目录名 → 中文名称` 映射，训练后不得随意调整顺序。
5. 使用分类预训练权重进行迁移学习；对训练集应用适度的缩放、裁剪、翻转和颜色扰动，对验证集和测试集只做确定性预处理。
6. 以验证集选择最佳权重和超参数，以独立测试集一次性报告Top-1、Top-5、Macro F1、各类别指标和混淆矩阵。
7. 对 `bell pepper/capsicum/paprika`、`chilli pepper/jalepeno`、`corn/sweetcorn` 等视觉和语义相近类别重点检查混淆情况，必要时清洗标签或重新定义类别边界。

当前工程已完成上述1～4步和训练/评估流水线验证。系统会使用最终像素去重版本执行
1个Epoch的冒烟训练。最终v2冒烟结果为独立测试集Top-1 37.02%、Top-5 68.86%、
Macro F1 32.27%；该结果仅用于证明后台任务、权重保存、36类顺序、独立测试评估和
Top-5接口可运行，模型已标记为停用，**不得作为正式模型精度或发布依据**。正式YOLO11n-CLS
基线训练已于2026年7月17日完成，设置最大100 Epoch、早停20，实际在第36个Epoch因连续20轮
无提升结束，最佳权重来自第16个Epoch。独立测试集（289张）结果为Top-1 **86.51%**、Top-5
**98.27%**、Macro Precision **87.48%**、Macro Recall **85.89%**、Macro F1 **85.86%**。模型仍应由
管理员人工确认发布，并建议继续完成多组实验比较。

### 演示用伪检测模型（非真实定位模型）

在未提供真实 `detect` 权重且用户明确同意仅用于联调的前提下，工程已从该36类分类数据生成
`fruit-vegetable-36-pseudo-detect-v1`：每张图片只生成一个覆盖画面98%的合成bbox。基于该数据训练的
`fruit-vegetable-36-pseudo-detect v0.1.0` 已发布为当前默认检测模型，用于让图片、视频和实时接口能够
返回bbox并验证“定位→裁剪→36类分类复核”的工程链路。

该模型8轮训练的伪标签测试 mAP50 为 **0.7683**，该数值**仅反映模型对合成全图框的拟合，不能表示真实
果蔬定位精度、召回率或病害检测能力**。源数据没有病害标签，模型也不具备病害识别能力；投入真实使用前必须
以真实bbox与病害标注数据训练/验证并替换该模型。

---

### 7. 模型评估流程

通过上传图片和YOLO格式标签文件，系统自动对比**GT真值框**与**模型预测框**，计算精度指标并生成可视化对比图。

> 该流程仅适用于带边界框标签的目标检测数据集。当前 `data/` 只能按分类任务评估，不能用其类别目录替代YOLO目标框标签。

```
# Step1 解析YOLO标签文件
label_lines = label_file.read().strip().split('\n')
gt_boxes = []
for line in label_lines:
    class_id, x_center, y_center, width, height = line.split()
    # 归一化坐标 → 像素坐标
    x1, y1, x2, y2 = yolo_to_xyxy(x_center, y_center, width, height, img_w, img_h)
    gt_boxes.append({ class_id, bbox: [x1, y1, x2, y2] })

# Step2 模型预测
results = YOLO(model).predict(image, conf=threshold)
pred_boxes = [{ class_id, bbox: box.xyxy, confidence: box.conf } for box in results.boxes]

# Step3 计算IoU并匹配GT框与预测框
matches = []
for gt in gt_boxes:
    best_iou = 0
    best_pred = None
    for pred in pred_boxes:
        if pred.class_id == gt.class_id:
            iou = calc_iou(gt.bbox, pred.bbox)
            if iou > best_iou:
                best_iou = iou
                best_pred = pred
    if best_iou > 0.5:  # IoU阈值
        matches.append({ gt, pred: best_pred, iou: best_iou })

# Step4 计算精度指标
precision = len(matches) / len(pred_boxes) if pred_boxes else 0
recall = len(matches) / len(gt_boxes) if gt_boxes else 0
avg_iou = mean([m.iou for m in matches]) if matches else 0
mAP50 = calculate_mAP(matches, iou_threshold=0.5)

# Step5 绘制对比图（GT框=绿色，预测框=红色）
for gt in gt_boxes:
    draw_box(image, gt.bbox, color=GREEN, label="GT")
for pred in pred_boxes:
    draw_box(image, pred.bbox, color=RED, label=f"{pred.class_name} {pred.confidence:.2f}")
upload(compare_image)

# Step6 保存评估记录
db.insert(evaluation_records, {
    origin_image, compare_image, label_content,
    detection_result: json(pred_boxes),
    metrics: json({ precision, recall, mAP50, avg_iou }),
    score: user_score,  # 用户1-5星评分
    comment: user_comment
})
```
