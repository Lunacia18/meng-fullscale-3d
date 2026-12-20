# 「梦」(Meng) — 等身比例 3D 二次元角色绑定模型 (v1.0)

> **核心定位：等身比例（身高约 `1.65 m` / ~`6.6` 头身，非二头身 / Q 版小人）的「梦」3D 角色 Blender 绑定模型。**
>
> 说明：本模型基于原创立绘 `梦-初始立绘资源.png` 及三视图生成的三维底模进行二次改造与精细绑骨，相比专业商业级手工精模仍有粗糙之处，目前作为 `v1.0` 基线开源共享，供学习交流、动画测试与二次完善。编舞与 MMD 舞台动画工程已独立拆分，不混入本模型仓库。

![梦 · 等身全身与手势实拍检验](validation/meng_tight_contact_fullbody.png)

---

## 仓库内容

| 路径 | 说明 |
| :--- | :--- |
| `Meng_Imported_Rigged.blend` | **主模型与绑定工程文件（v1.0，Blender 5.3+）**：等身 `165 cm` 完整网格 + 全部 4K 贴图内嵌打包 + `71` 根骨骼 + `17` 组面部表情/口型形态键 + 方案甲双层眼部/3D 眼球/眉毛绑定 + CC0 四边面移植双手与 10 片原立绘美甲 |
| `梦-初始立绘资源.png` | 原始角色设定参考立绘 |
| `renders/Meng_Eye_Brow_Rig_Proof.png` | 眼部（眨眼 / Wink / 笑眼 / 3D 眼球转动）与眉毛表情绑定展示 |
| `renders/Meng_Hand_Before_After_Comparison.png` | 手部无痕移植修复前后（张开 / 并拢 / 握拳 / 指点 / 合掌）对比 |
| `renders/Meng_ONNX_EndSide_Rigging_Proof.png` | 端侧 ONNX 关键点辅助口部与指骨绑定展示 |
| `validation/` | 全身比例匹配实拍图、多视角白模/法线/BVH 穿模审计图、手部 4 块手掌分解凸包（`meng_hand_mujoco_hulls.json`）及 ONNX / SAM 2.1 分割掩码 |
| `scripts/` | 角色绑骨、端侧分割、眼眉外科手术、3D 图割袖口分离与 CC0 手部移植脚本（`10` / `12` / `13` / `14` / `15` / `17` / `19` / `20`） |

---

## 模型与绑定规格

- **角色比例**：**等身少女比例**（站立高度 `1.65 m`，约 `6.6` 头身，区别于二头身 Q 版小人模型），所有 4K 贴图已打包至 `.blend` 文件内部，开箱即用。
- **骨架结构（`71` 根骨骼）**：
  - 标准全身主干与四肢（`Root` / `Center` / `Groove` / `Pelvis` / `Spine` / `Chest` / `Neck` / `Head` / `Shoulder` / `UpperArm` / `LowerArm` / `Hand` / `Thigh` / `Shin` / `Foot` / `Toe`）；
  - 独立面部控制骨（`Eye.L/R` 3D 眼球、`Brow_Inner/Outer.L/R`、`Jaw`、`Lip_Upper/Lower`、`Mouth_Corner.L/R`）、光环（`Halo`）与 5 根裙摆骨（`Skirt_Side/Back`）；
  - 完整 `30` 根三节手指骨（左右手各 `Thumb/Index/Middle/Ring/Pinky 1..3`，开启双四元数保体积蒙皮 `use_deform_preserve_volume`）。
- **面部形态键（`17` 组 Shape Keys）**：
  - 口型：`Mouth_A`、`Mouth_I`、`Mouth_U`、`Mouth_E`、`Mouth_O`、`Mouth_Smile`；
  - 眼部：`Blink`、`Wink_L`、`Wink_R`、`Eye_Smile`、`Eye_Half`（双层外科分离，闭眼无面颊污渍）；
  - 眉毛：`Brow_Up`、`Brow_Down`、`Brow_Sad`、`Brow_Angry`、`Brow_Cheerful`（BFS 拓扑隔离刘海，动眉不牵扯刘海）。
- **手部与美甲**：
  - 使用 **3D 加权图割（Dinic Max-Flow Min-Cut）** 将 AI 原手与梦的荷叶边蕾丝袖口无损分离，无缝移植标准 CC0 1.0 四边面二次元手部（经 `1× Catmull-Clark` 细分平滑，并内嵌 `36 mm` 瓷白手臂至镂空袖口内），补全 10 片冰蓝/兰紫渐变杏仁美甲。
  - 配套导出 4 块手掌解剖分解凸包（`validation/meng_hand_mujoco_hulls.json`），可直接接入 MuJoCo 等物理接触求解器消除合掌/握拳穿模。

---

## 获取与使用

本仓库使用 **Git LFS** 托管 `.blend` 与大图资源，克隆前请确认已安装 `git-lfs`：

```bash
git lfs install
git clone https://github.com/Lunacia18/meng-fullscale-3d.git
```

下载完成后直接使用 **Blender 5.3+**（或相近版本）打开 `Meng_Imported_Rigged.blend` 即可查看模型、摆姿或重定向动画。

---

## 致谢与素材来源说明

- 手部基础四边面拓扑参考并移植自 VRM 1.0 Consortium 官方开源示例 `VRM1_Constraint_Twist_Sample.vrm`（**CC0 1.0**）。
- 已知局限：原始底模由三视图 3D 生成后再经算法与手工修整，局部布线密度偏高（全身网格约 197 万面，暂未做游戏级低模重拓扑与布料物理烘焙），欢迎后续继续优化。
