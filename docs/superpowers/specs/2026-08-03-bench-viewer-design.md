# Bench 电路查看器设计文档

日期：2026-08-03

## 1. 目标

为 `smartestATPG-main` 增加一个 Windows 桌面 `.exe` 工具，用于解析 `bench` 文件并图形化查看电路连接关系。

第一版目标：

- 输入为 `bench` 文件，格式参考仓库 `test/` 目录中的样例
- 提供图形化交互界面，展示门和连线的关系
- 采用简化 EDA 风格的门图形
- 支持缩放、缩小、平移、单击选中 gate 或连线
- 支持类似 Verdi 的 `fanin / fanout` 逐步展开查看
- 面向小到中等规模电路，重点优化查看体验而不是编辑能力

第一版不包含：

- 编辑 gate、修改连线、保存回 bench
- 多选、框选、复杂布局调节
- 超大规模电路性能优化
- 多跳自动 cone 展开

## 2. 用户场景

目标用户通过桌面应用打开一个 `.bench` 文件后，可以：

- 直接看到该电路的图形化连接关系
- 在左侧列表中搜索并定位某个 gate
- 在中间画布中缩放和平移查看电路
- 单击 gate 查看其基础属性
- 单击连线查看该 net 的源和目标
- 通过右侧属性面板按钮或画布内快捷入口，展开某个 gate 的直接 `fanin` 或 `fanout`

## 3. 技术路线

第一版采用：

- `Python`
- `PySide6`
- `Qt Graphics View`
- `PyInstaller` 打包为 Windows `.exe`

选择原因：

- 适合本地图形化桌面工具
- 对缩放、平移、图元选中、自定义绘制支持成熟
- 比 Electron 更轻，且更适合这种 2D 电路画布交互

## 4. 界面结构

主界面采用三栏布局。

### 4.1 左侧面板

包含两部分：

- 文件信息区
  - 当前文件名
  - gate 数量
  - PI 数量
  - PO 数量
- 节点列表区
  - 支持按 gate 名称搜索
  - 点击列表项后，画布定位到对应 gate 并选中

### 4.2 中间画布

主工作区负责显示电路图。

支持：

- 鼠标滚轮缩放
- 拖动画布平移
- 单击选中 gate
- 单击选中连线
- 显示 gate 图元和连线图元
- 选中 gate 后显示左右展开热点

### 4.3 右侧属性面板

第一版只显示基础信息。

选中 gate 时显示：

- 名称
- 类型
- 输入列表
- 输出 net
- 是否为 PI
- 是否为 PO

选中连线时显示：

- net 名称
- 源 gate
- 目标 gate

同时提供操作按钮：

- `Show Fanin`
- `Show Fanout`
- `Expand Both`

### 4.4 顶部工具栏

第一版提供：

- `Open Bench`
- `Fit View`
- `Zoom In`
- `Zoom Out`
- `Reset View`
- `Show Full Graph`

## 5. 数据模型

第一版采用逻辑层和显示层分离。

### 5.1 LogicNode

表示一个逻辑节点，包含：

- `name`
- `type`
- `input_names`
- `output_name`
- `is_primary_input`
- `is_primary_output`

说明：

- `INPUT(x)` 解析为 PI 节点
- `OUTPUT(x)` 作为 PO 标记记录在对应输出 net 上，并映射到其驱动 gate

### 5.2 CircuitGraph

表示整张电路图，包含：

- `nodes_by_name`
- `node_order`
- `fanin_map`
- `fanout_map`
- `edges`
- `primary_inputs`
- `primary_outputs`

其中：

- `fanin_map[A]` 表示直接驱动 `A` 的节点列表
- `fanout_map[A]` 表示 `A` 直接驱动的节点列表
- `edges` 用于画布绘制和连线选中

## 6. Bench 解析规则

输入格式仿照 `test/` 中 bench 文件。

第一版支持：

- 注释行：`# ...`
- 输入声明：`INPUT(name)`
- 输出声明：`OUTPUT(name)`
- 门定义：`out = TYPE(in1, in2, ...)`

第一版支持的门类型至少包括：

- `INPUT`
- `OUTPUT`
- `NOT`
- `BUF`
- `AND`
- `NAND`
- `OR`
- `NOR`
- `XOR`
- `XNOR`

若遇到未支持门类型：

- 解析阶段给出错误提示
- 不进入绘图流程

## 7. 绘图与门符号

第一版使用简化 EDA 风格。

原则：

- 保持门类型可辨识
- 优先保证密集图中的可读性
- 不追求完全仿真教材式原理图外形

建议图元表现：

- `PI`：矩形或圆角矩形输入节点
- `PO`：矩形或圆角矩形输出节点
- `NOT`：简化三角形加反相标记
- `AND/NAND`：简化与门外形
- `OR/NOR`：简化或门外形
- `XOR/XNOR`：在 OR 基础上增加前导弧线或简化标识
- `BUF`：简化缓冲器外形

每个 gate 图元应显示：

- gate 名称
- 必要时显示 gate 类型

## 8. 布局策略

第一版采用按拓扑 level 的分层布局。

规则：

- PI 放在最左侧
- PO 放在最右侧
- 其余 gate 按逻辑深度从左到右排布
- 同层 gate 按稳定顺序排列，优先使用解析顺序或名称顺序

优点：

- 结果稳定、可预测
- 易于实现
- 适合 netlist 查看器

第一版不做复杂自动美化布线，只要求：

- 连线尽量清楚
- 交叉尽可能少
- 对小中规模电路可读

## 9. 交互设计

### 9.1 基础交互

- 鼠标滚轮：缩放
- 拖动空白区域：平移
- 单击 gate：选中 gate，并在右侧显示属性
- 单击连线：选中连线，并在右侧显示属性

### 9.2 选中高亮

- 选中 gate 时，gate 本体高亮
- 选中连线时，线条高亮，同时高亮两端节点

### 9.3 Verdi 风格展开交互

第一版同时支持两种入口。

#### 入口 A：右侧属性面板

选中 gate 后，用户可点击：

- `Show Fanin`
- `Show Fanout`
- `Expand Both`

#### 入口 B：画布内快捷热点

选中 gate 后：

- gate 左侧显示 `fanin` 展开热点
- gate 右侧显示 `fanout` 展开热点
- 点击左侧热点展开直接 `fanin`
- 点击右侧热点展开直接 `fanout`

### 9.4 展开行为定义

第一版展开定义为一跳展开：

- 若目标邻接 gate 尚未显示，则创建 gate 图元和连线图元
- 若目标已显示，则不重复创建，只执行高亮
- 展开后自动将新增 gate 放到当前 gate 左侧或右侧合适位置
- 当前 gate、展开出的邻接 gate、以及对应连接线一起高亮

### 9.5 视图控制

- `Fit View`：适配当前已显示图元
- `Reset View`：回到默认视图状态
- `Show Full Graph`：显示整个电路图

## 10. 显示模式

第一版支持两种模式：

### 10.1 全图模式

对较小电路可直接显示全部 gate 和连线。

### 10.2 渐进展开模式

对更复杂的图，用户可从一个节点出发，逐步展开 `fanin/fanout` 关系。

默认策略：

- 第一版允许保留“初始全图显示”
- 同时提供逐步展开能力
- 后续若需要，可新增“初始仅显示局部”模式

## 11. 错误处理

第一版需要明确处理以下情况：

- bench 文件不存在
- 文件编码或读取失败
- bench 语法格式不合法
- 出现未知 gate 类型
- 引用不存在的输入 net

处理方式：

- 弹出清晰错误对话框
- 不崩溃
- 保留应用主窗口可继续打开其他文件

## 12. 代码结构建议

建议在仓库内新增独立模块：

```text
bench_viewer/
  app.py
  main_window.py
  models/
    bench_parser.py
    circuit_graph.py
  layout/
    level_layout.py
  graphics/
    scene.py
    gate_items.py
    edge_items.py
    interaction.py
  panels/
    left_panel.py
    property_panel.py
  services/
    expand_controller.py
    selection_controller.py
  assets/
    icons/
```

各部分职责：

- `models/`：解析 bench，维护电路数据模型
- `layout/`：负责 level 布局
- `graphics/`：负责画布和图元绘制
- `panels/`：负责左右面板
- `services/`：负责选择、展开等交互逻辑

## 13. 实现顺序

建议按以下顺序开发：

1. 完成 `bench_parser`
2. 完成 `circuit_graph`
3. 完成 `level_layout`
4. 完成基础画布与 gate/edge 绘制
5. 完成缩放、平移、点选、属性联动
6. 完成 `fanin/fanout` 展开
7. 完成工具栏和文件打开流程
8. 完成 `.exe` 打包

## 14. 验收标准

第一版完成后，应满足以下验收条件：

- 能正确打开仓库 `test/` 中的 bench 文件
- 能在窗口中看到门和连接关系
- 能使用缩放、平移查看图形
- 能单击 gate 或连线并显示对应属性
- 能通过右侧按钮展开某个 gate 的直接 `fanin/fanout`
- 能通过 gate 左右热点展开某个 gate 的直接 `fanin/fanout`
- 展开后不会重复创建已显示节点
- 可打包为 Windows `.exe` 并在目标环境运行

## 15. 后续扩展方向

后续版本可继续扩展：

- 多跳 `fanin cone / fanout cone`
- 高亮路径追踪
- 搜索后自动高亮路径
- 保存布局
- 超大规模图的分块加载
- bench 编辑与导出
- 故障点、测试点、ATPG 结果联动显示
