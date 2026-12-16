# meshwright

**给 AI Agent 用的 3D 资产编辑工具：改动范围先声明，改完留回执。**

[English](README.md)

AI 编程 Agent 很会现写一段 Python 或 `bpy` 脚本去改 3D 模型，但它们常常注意不到：
脚本顺手把顶点重新编了号、把贴图重新编码了、还把一段动画弄丢了。meshwright 是一个
小巧的命令行工具加 Python 包，让这些常见的活变得可检查：

- **查询**：毫秒级读出 GLB 的骨骼、动画轨（可按任意时间取样）、按骨统计的蒙皮权重、
  形态键、材质和贴图，输出一行 JSON。
- **比较**：按“通道”比较两版 GLB（顶点、法线、UV、权重、骨骼、动画轨、形态键、
  材质、贴图……），和二进制缓冲的排布方式无关。
- **编辑**：不经过 Blender 等 DCC 软件直接改 GLB。每种编辑先**声明**自己只动哪些通道；
  写出后先回读核对，通过了才落盘；同时写一份 `receipt.json`，记下输入、输出、
  允许改的通道和实际改了的通道。
- **后台跑 Blender**：只有一个入口。只接受脚本文件，检查版本，超时会杀掉整个进程树，
  每次运行都有日志，退出码能分清“输入被检查拦下”和“Blender 崩了”。

仓库里还带一份 [Agent Skill](skills/meshwright/SKILL.md)，告诉 Agent 什么时候该用哪条命令。

## 安装

```bash
pip install git+https://github.com/kiakun-collab/meshwright   # 暂未发布到 PyPI
mw --help
```

需要 Python 3.11+ 和 NumPy。只有 `mw blender ...` 需要 Blender，GLB 相关命令完全不启动它。
Blender 相关的辅助函数针对 **Blender 5.x**（测试在 5.2 上跑）。

## 快速上手

仓库的 `tests/data/` 里有几个合成的小模型，由 `tests/fixtures/build.py` 用代码生成，
不含任何第三方美术资产。在仓库根目录：

```bash
mw q tests/data/humanoid.glb                                   # 网格、动画、骨骼数
mw q tests/data/humanoid.glb bones --match arm --fields name,parent
mw q tests/data/humanoid.glb tracks --clip walk --match UpLeg --time 0.25
mw q tests/data/humanoid.glb weights --mesh Body --by bone --match Left
mw inspect tests/data/humanoid.glb                             # 影响数、显存估算、坏切线
```

声明范围后编辑，再证明别的东西没动：

```bash
mw edit add-bone tests/data/humanoid.glb --spec examples/specs/tail_bone.json --out work/1
mw edit track work/1/model.glb --spec examples/specs/tail_wag.json --out work/2
mw q work/2/receipt.json --fields status,allowed_channels,changed_channels
mw diff tests/data/humanoid.glb work/2/model.glb
```

用 Python 一次做几处修改，只做一次核对后的写出：

```python
from meshwright.glb import Edit

edit = Edit("in.glb")
(tail,) = edit.add_bone(bones=[{"name": "Tail", "parent": "Hips", "translation": [0, 0, -0.1]}])
edit.write_track(animation="walk", node=tail, path="rotation", times=[0, 1],
                 values=[[0, 0, 0, 1], [0, 0, 0, 1]])
edit.write("out.glb")   # 核对不过会抛出带 code 的 CheckError，并且什么都不写
```

通过声明式场景语法或受控入口跑 Blender（覆盖除 VSE 剪辑外的全部核心功能）：

```bash
mw scene verbs                         # 列出全部 80 个 Blender 5.x 声明式动词（空间感知/拼图速览/影视配方/快照回滚/镜头/渲染/建模/修改器/灯光/材质/骨骼动画/物理/合成/多格式 IO）
mw scene info scene.blend --detailed   # 查看物体、相机、灯光、材质、时间线与渲染设置
mw scene place scene.blend --name Cup --on-top-of Table --align center --out out.blend   # 关系式摆放（自动贴顶/贴地/对齐，免手算坐标）
mw scene check scene.blend clash --objects Props --against Table                         # BVH 穿模检测 / 表面间距 / 相机视锥与遮挡检查
mw scene look scene.blend --target Table --sheet --mode clay --out sheet.png             # 一键输出带标签的四视图/多机位拼图 Contact Sheet
mw scene preset scene.blend light --preset top_chiaroscuro --target Table --out out.blend   # 一键高阶影视配方（布光/运镜/材质/散布）
mw scene camera scene.blend --dolly 0.8 --pan 10 --aim Hero --out moved.blend --render preview.png
mw scene render scene.blend --out out.png --engine cycles --samples 32 --gpu
mw scene apply scene.blend --spec ops.json --out out.blend --receipt receipt.json        # 一次启动执行整套多步管线
mw scene diff before.blend after.blend --out diff.json                                   # 按通道对比两版 .blend 的结构差异
mw scene convert model.blend model.glb                                                   # 跨格式互转 BLEND/GLB/FBX/OBJ/STL/PLY/USD/Alembic
mw scene daemon start --blend scene.blend   # 常驻无头 Blender 守护进程（默认自动启用，空闲自动退出；用 '-' 内存会话毫秒级连续操作）
mw scene checkpoint v1 && mw scene camera - --dolly 0.5 && mw scene rollback v1          # 命名快照与毫秒级一键回滚，最后 `mw scene save out.blend` 落盘
mw mcp --blend scene.blend                  # 超薄零依赖 stdio MCP 服务（9 个结构化工具覆盖 80 动词，3–15ms 直连常驻无头引擎）
mw scene repl --blend scene.blend           # 流式 JSONL 管道直连常驻引擎（零单次 Python 进程启动开销）

mw blender doctor                      # 会用哪个 Blender、什么版本、能不能用（Windows 自动发现 5.x 版本目录）
mw blender new work/fix.py             # 从模板生成脚本：导入 GLB → 你的修改 → 导出并回读核对
mw blender check work/fix.py           # 找出 Blender 4.1–5.x 已删除的接口；装了 ruff/pyright 就一起跑
mw blender run work/fix.py --timeout 300 --out-dir work -- in.glb out.glb result.json
mw blender run work/inspect.py --blend scene.blend --out-dir work    # 先打开已有 .blend 再执行脚本
```

更多例子见 [`examples/`](examples/)。

## 退出码

| 码 | 含义 | 怎么办 |
| ---: | --- | --- |
| 0 | 成功，或成功但有警告 | 看回执里的警告 |
| 2 | 被拦下：检查不通过 | 按提示改输入 |
| 1 | 出错：工具或 Blender 失败 | 看日志；原样重试没用 |
| 3 | 没有要做的事 | — |
| 124 | 超时：进程树已被杀掉 | 调大 `--timeout` 或拆分任务 |

环境变量、设计取舍和开发说明见[英文 README](README.md)。

## 许可证

按目录分两种：

- 除 `src/meshwright/bpy_ops/` 以外的全部代码用 **Apache-2.0**，包括 GLB 工具、命令行和
  Blender 调用器，它们都不 import `bpy`。
- `src/meshwright/bpy_ops/`（在 Blender 里运行、调用其 Python 接口的代码）用
  **GPL-3.0-or-later**，和 Blender 基金会对使用 `bpy` 的脚本的立场一致。

每个源文件头部都有 SPDX 标注。以上不构成法律意见。
