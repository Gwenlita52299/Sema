# 《盲域默契：冰与火的协议进化》Blind Sync: Fire & Water

80 秒动画短片，两个版本共用同一条时间轴：

| 文件 | 内容 |
| --- | --- |
| `blind-sync.html` | 2D 版，单文件，浏览器直接打开即可播放（R 进入纯净录屏模式，ESC 退出） |
| `blind-sync-3d.mp4` | 3D 版成片：场景、角色、机关由 Blender 渲染，迷雾 / 气泡 / HUD / 字幕 / 粒子由 2D 版合成 |
| `blender/` | 3D 版的全部生成脚本 |

## 原创设定

- **阿烬 Cinder**：提灯小孩。灯罩脑袋、铸铁灯盖、头顶一簇灯芯火。怕水。
- **阿汐 Rill**：潮汐小孩。背着螺旋贝壳、珍珠触角、珊瑚色围巾。怕岩浆。
- **潮汐钟楼**：陶土砖墙、铜绿平台、黄铜传动齿轮。

规则：两人没有碰撞体积，可以重叠穿过；绿毒对两人都致命；压感按钮松开即回缩；拉杆是锁存开关；死亡时化作黑烟并弹出 Retry。

## 重新渲染 3D 版

需要 Python（`bpy numpy pillow OpenEXR`）、Node（`playwright`）和 ffmpeg，在 `film/blender` 目录运行：

```bash
node export_timeline.js timeline.json
python3 check_rules.py timeline.json
python blind_sync_3d.py --render 0 1920 --out plates --res 960 --spp 6
node composite.js plates video.mp4
node render_audio.js score.wav
ffmpeg -i video.mp4 -i score.wav -c:v libx264 -crf 22 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart ../blind-sync-3d.mp4
```

渲染可以中断后续渲（已有的帧会跳过）。提高 `--res` / `--spp` 可以得到更清晰的底片。
`check_rules.py` 会报告 4 处触碰禁忌液体，都是剧本里的死亡（6.7 / 8.5 / 10.4 / 34.7 秒）。
生成可在 Blender 里打开的场景：`python blind_sync_3d.py --blend scene.blend --frame 58`。
