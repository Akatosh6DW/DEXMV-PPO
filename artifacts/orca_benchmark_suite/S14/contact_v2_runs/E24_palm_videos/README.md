# S14圆柱抗推：主要手心演示

六个MP4直接放在本目录，可整体移动；没有另复制一套视频或压缩包。
全部960×720、20帧/秒，已用ffprobe核对帧数与时长，并用ffmpeg完整解码。
外观版和碰撞体版使用同一条保存轨迹，后者蓝色显示碰撞几何，不是另外训练的策略。

| 演示 | 外观 | 碰撞体 | 时长与终点 |
| --- | --- | --- | --- |
| 旧策略，初态140008 | [播放](S14_cylinder_push960_frozen_parent_seed140008_palm_visual_fail.mp4) | [播放](S14_cylinder_push960_frozen_parent_seed140008_palm_collision_fail.mp4) | 10.35秒，失物终止 |
| 新策略，同初态140008 | [播放](S14_cylinder_push960_E24_s14012_seed140008_palm_visual_sustained_pass.mp4) | [播放](S14_cylinder_push960_E24_s14012_seed140008_palm_collision_sustained_pass.mp4) | 14.25秒，恢复合格抓持后持续4秒 |
| 新策略，初态140014，接触标准失败 | [播放](S14_cylinder_push960_E24_s14012_seed140014_palm_visual_fail.mp4) | [播放](S14_cylinder_push960_E24_s14012_seed140014_palm_collision_fail.mp4) | 13.60秒，恢复后首次失去严格指腹合格标签 |

新策略使用E24训练种子14012，其完整开发成绩为12/16，不是挑出的最好14/16种子。
140008是三个重复共同新增成功中编号最小的初态；这是说明性案例，不代表独立成功率。
原始评估每例40秒，视频只是短片；首帧为第一个控制步完成后的0.05秒。

特别注意：140014到40秒物体仍留在手上，`alive=True`，但严格三指指腹条件不再达标。
其`final_valid=False`指合格抓持失效，不等于物理仿真终止或物体掉落。
因此视频虽然看起来还“拿着”，仍按事先登记标准标失败，不能把它讲成掉落视频。

完整统计见[三重复CPU报告](../E24_cpu_three_repeat_analysis/README.md)，
全时段动作与失败解释见[动作分析](../E24_action_analysis/README.md)。
`videos.json`列出哈希、帧数、时长、成功标签和元数据位置；三个子目录只保留对应静帧与渲染元数据。
视频由核验过的完整16例批次重放生成，不是另外换成单例评估。
