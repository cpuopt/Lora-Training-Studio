# Six candidates → three full directions (Annotation Drawer)

目标组件：`training-ui/frontend/src/features/dataset/AnnotationDialog.vue` + `CaptionerConfig.vue`
核心改造：居中 Modal → 右侧抽屉（Drawer）、控件语义升级（Checkbox → Switch / Segmented / Slider+Input / Stepper）、双阶段（Tag / Unloading / VLM）进度条与 EWMA 预计剩余时间（ETA）。

---

## Candidate 1 · 单列分组抽屉 + 顶部实时管线进度条 (`dir-1.html`) → FULL
- **定位**: Compact Inspector Drawer（560px 宽，对齐现有 Studio 紧凑审美）。
- **结构**:
  - 固定 Header：标题 + 数据集路径 + 自动保存状态 + 关闭。
  - 顶部可停靠管线进度卡：运行/有历史任务时自动展开，使用**双段比例进度条**（Tag 段 + Unload 过渡节点 + VLM 段），下方展示 EWMA 预计剩余时间与预计完成时刻、实际推理设备（CUDA / GPU ID / 回退警告）及可折叠处理记录。
  - 滚动 Body：1px 细线分组（`Booru · eva02-large-tagger-v3`、`自然语言 · VLM`），所有开关改用 Switch，推理环境与输出格式改用 Segmented 控件，阈值改用 Slider + 数值联动，并发/GPU/最多标签改用 Stepper。
  - 固定 Footer：左侧 `包含子目录` Switch，右侧 `开始打标` / `停止打标`。
- **取舍**: 信息密度高、配置与进度同屏可见，适合希望一眼看到所有开关和当前进度的用户；VLM 提示词展开后页面较长，需要滚动。

## Candidate 2 · 可折叠摘要卡片 + 双轨并行进度监控 (`dir-2.html`) → FULL
- **定位**: Accordion Summary Cards & Dual-Track Telemetry（620px 宽）。
- **结构**:
  - Body 由两个**可折叠摘要卡片**组成（`Booru 标签通道`、`自然语言 VLM 通道`），卡片头部内置通道总开关 Switch 与当前配置摘要胶囊（如 `CUDA · GPU 0 · 0.35 / 0.85`、`qwen2.5-vl-7b · 并发 4`），折叠后依然一目了然。
  - 底部/状态区采用**双轨垂直分阶段进度条**（Track 1: Tagger 进度与速率 `张/秒`；Track 2: VLM 进度、并发槽位与速率），合算总 ETA；处理记录支持按 `全部 / 成功 / 失败` 过滤。
- **取舍**: 折叠不常用的通道后视觉极度清爽，双轨进度条对两阶段各自耗时对比最直观；但同时展开两个通道时卡片嵌套层级略深。

## Candidate 3 · 双标签工作台抽屉「配置 / 运行与记录」 (`dir-3.html`) → FULL
- **定位**: Two-Tab Drawer Workspace（580px 宽）。
- **结构**:
  - Header 内嵌 **2-Tab 切换**（`打标配置` / `运行与记录`），运行中 tab 带实时脉冲计数徽章。点击 `开始打标` 自动切入 `运行与记录` 页。
  - `打标配置` 页：专注配置表单与提示词编辑器，无进度条与日志干扰。
  - `运行与记录` 页：专属监控视图——三步阶段时间轴（`1. Tagger 推理` → `2. 卸载释放显存` → `3. VLM 并发描述`）、大号等宽数字看板（已完成/总数、预计剩余、预计完成时刻、活跃并发槽位）、以及占满剩余高度的处理记录流。
- **取舍**: 配置与监控完全解耦，运行时监控视野最大、最不拥挤；但需要在两个 Tab 间切换才能边跑边看配置参数。

---

## 备选候选（未展开为独立 HTML）
- **Candidate 4 · 极窄 440px 抽屉 + 弹出式提示词编辑框**: 适合小屏，但提示词多行编辑在 440px 内过于局促。
- **Candidate 5 · 底部抽屉（Bottom Sheet）**: 与右侧数据集列表的空间映射不如右侧抽屉直接。
- **Candidate 6 · 全屏分栏向导（Step 1 选择通道 → Step 2 参数 → Step 3 运行）**: 打标配置按项目自动保存，用户常直接点开即运行，向导步数过多反而增加点击成本。

---

## 前端 ETA 计算方案（EWMA 指数加权移动平均）
后端 `/api/annotations/jobs/{id}` 当前不返回时间戳，因此由前端在 `poll()` 轮询时维护阶段速率状态：
1. **分阶段独立采样**：分别维护 `tagging` 与 `vlm` 两个阶段的 `{ lastCount, lastTime, ewmaRate }`（`α = 0.3`）。切换阶段（如进入 `unloading` 或 `vlm`）时重置当前阶段采样，避免 Tagger 的高速率污染 VLM 的低速率估算。
2. **速率更新**：每次 `poll()` 若 `deltaCount > 0` 且 `deltaSec > 0.2`，计算瞬时速率 `instRate = deltaCount / deltaSec`，更新 `ewmaRate = ewmaRate ? (0.3 * instRate + 0.7 * ewmaRate) : instRate`。
3. **剩余时间计算**：
   - 仅运行单通道，或处于 `vlm` 阶段：`remainingSec = (phaseTotal - phaseDone) / ewmaRate`；样本不足（`< 2` 次有效增量）时显示 `待估算…`。
   - 同时运行 `booru + nl` 且处于 `tagging` 阶段：Tagging 阶段可精确估算本阶段剩余时间（`tagRemainingSec = (total - tagged) / tagRate`），由于 VLM 速率受外部 API/并发影响无法从 Tagger 推断，此时显示：`Tag 阶段剩余约 X 秒（VLM 阶段待开始后估算）`。
   - `unloading` 阶段：显示 `正在卸载 Tagger 模型，即将进入 VLM 阶段…`。
4. **预计完成时刻**：`new Date(Date.now() + remainingSec * 1000)` 格式化为 `HH:MM`（或跨天带日期）。
