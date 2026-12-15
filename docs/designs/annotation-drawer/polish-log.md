# Polish Log · Annotation Drawer

## Round 1 · 合并优化版 (`dir-2.html`，备份 `dir-2-v1.html`)
本轮改动最大的三处：
1. **补齐完整 VLM 配置表单**：在方向 2 的 VLM 折叠卡片内接入与 `CaptionerConfig.vue` 对齐的全部控件（并发数 Stepper、API 基址/Key、清除 Key 开关、视觉模型获取、最大 Tokens 与超时 Stepper、喂入 Danbooru 标签开关及其双套用户提示词联动、输出格式 Segmented、提示词预设增删改），并让卡片头部摘要胶囊随配置实时更新。
2. **升级遥测看板与 VLM 并发槽位**：在双轨进度条上方加入方向 3 的三格 KPI（按启用通道加权的总进度、EWMA 预计剩余时间、预计完成时刻 `HH:MM`），在 VLM 进度条下方加入随并发数动态生成的「VLM 并发槽位 (`n/N 活跃`)」槽位灯。
3. **修复卸载过渡态与 EWMA 模拟**：修复原 `dir-2.html` 中 `unloadBridge` 始终隐藏的问题，去掉 emoji 装饰（`⏳`），并加入「空闲 / Tagger 阶段 / 卸载过渡 / VLM 并发 / 失败回退 / 完成」6 种可交互状态与真实的 `α=0.3` EWMA 速率估算。

## Round 2 · 底部固定可折叠 Dock (`dir-2.html`)
本轮改动最大的三处：
1. **进度与记录固定到底部 Dock**：将 `#telBox` 与 `#logBox` 移出滚动表单区 `.d-body`，放入固定在 `.d-footer` 上方的 `#bottomDock`（`max-height: 60vh` 自带滚动），改用平铺细线分区。
2. **双面板可折叠 + 折叠态分段进度条**：进度面板默认展开、记录面板默认折叠；进度面板折叠后切换为 `dir-1` 风格的分段进度条（Tag 段 + 卸载圆点 + VLM 段）与紧凑计数行，只启用单通道时自动隐藏对应段与卸载节点。
3. **模拟状态全量联动**：新增 `renderMini()` 同步更新折叠态分段条、卸载圆点与头部的剩余时间摘要，并阻止点击记录筛选 Segmented 时误触折叠。
