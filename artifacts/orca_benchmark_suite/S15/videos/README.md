# S15手心视频目录

新版视频带实际外力矢量：箭头起于物体质心，世界坐标力方向，长度0.01m/N；画面显示N数值。
显示的是前一个50ms控制区间施加的力，状态图像位于该区间末端；撤力后箭头消失。
这些是已保存轨迹的渲染，不是另跑的独立成功试验。

## 优先查看：已修正箭头的F01末点视频

任务均为圆柱抓持、10秒受到9.6N推力，seed16011基础训练163840末点，手心视角。
同一个物理初态161001、相同实际力时间线；残差网络含参考输入，网络观测编码不与BC组逐项相同。

|策略|外观|碰撞体|片长与截断|
|---|---|---|---|
|视频参考加残差PPO|[播放](F01_base_residual_s16011_case161001/S15_cylinder_push960_base_residual_train16011_step163840_case161001_palm_visual_pass.mp4)|[播放](F01_base_residual_s16011_case161001/S15_cylinder_push960_base_residual_train16011_step163840_case161001_palm_collision_pass.mp4)|14.2秒，施力结束后再保持4秒；完整40秒评估通过。|
|BC后PPO|[播放](F01_base_guided_s16011_case161001/S15_cylinder_push960_base_guided_train16011_step163840_case161001_palm_visual_fail.mp4)|[播放](F01_base_guided_s16011_case161001/S15_cylinder_push960_base_guided_train16011_step163840_case161001_palm_collision_fail.mp4)|24.6秒，保存到恢复后再次失去严格指腹接触；不是物体必然掉落。|

四个文件均960x720、20fps，残差284帧、BC492帧；ffprobe和完整ffmpeg解码通过。
每条片段仅4帧实际受力，世界力约(+8.2194,+4.9599,0)N，其余时间外力为0。
箭头采用修正后的三维几何及同端点可透视覆盖，源SHA与逐帧力在各目录render.json。
为同时展示推力及随后的接触失效，选取这个已保存案例；它不是随机抽样成功率，也不是新增抗扰分支的训练成果。
该首个基础重复的全部八例正常/持续抗推末点：BC为0/8及0/8，残差为8/8及7/8；完整曲线见[D31](../D31_first_base_repeat/README.md)。

**历史显示问题：**下列P01/A01六个MP4的原生三维箭头偏短一半；真实施力和N字幕未改变。
有可透视覆盖的版本，其覆盖端点正确。旧视频未覆盖重写，不再作为正确尺度的示例。
修正与真实像素测试见[箭头核验说明](../../../../docs/experiments/S15/force_video_audit.md)。

## 早期策略视频（旧版箭头显示）

| 视频 | 内容 |
| --- | --- |
| [外观版](P01_residual_case161000/S15_cylinder_push960_base_residual_train16001_step20480_case161000_palm_visual_pass.mp4) | 基础视频残差策略，尚未增加抗扰分支；第一保存初态161000，10秒受9.6N推力，稳定后保留4秒。 |
| [碰撞体版](P01_residual_case161000/S15_cylinder_push960_base_residual_train16001_step20480_case161000_palm_collision_pass.mp4) | 同一条物理轨迹，显示碰撞几何，不是另一种策略。 |
| [抗扰训练后失败例，外观](A01_residual_case161002_failure/S15_cylinder_push960_adapt_residual_train16002_step20480_case161002_palm_visual_fail.mp4) | A01残差加新抗扰分支；161002受推后失物，保存到10.4秒真实终止。 |
| [抗扰训练后失败例，碰撞体](A01_residual_case161002_failure/S15_cylinder_push960_adapt_residual_train16002_step20480_case161002_palm_collision_fail.mp4) | 同一失败轨迹的碰撞几何版，不隐藏失败。 |
| [三方向推扰，外观](P01_residual_triple6_case161000/S15_cylinder_triple6_base_residual_train16001_step20480_case161000_palm_visual_pass.mp4) | 基础视频残差策略，8/16/24秒依次受到世界坐标+X/+Y/-X方向6N推力，各0.2秒。新增可透视箭头，最后一次受推后保留4秒。 |
| [三方向推扰，碰撞体](P01_residual_triple6_case161000/S15_cylinder_triple6_base_residual_train16001_step20480_case161000_palm_collision_pass.mp4) | 同一轨迹的碰撞几何版，不能当作另一个独立成功样本。 |

基础成功两版均960x720、20fps、284帧、14.2秒；新增失败两版208帧、10.4秒，分辨率/帧率相同。ffprobe与ffmpeg完整解码已通过。
源实验是P01_base_residual_s16001的20480末点，完整40秒开发结果为3/4持续抗推。
本视频用于说明力的可视化，不是新增抗扰网络的效果证明。

逐帧力值、作用点及文件SHA见同子目录`render.json`，没有再复制一套MP4。

新增三次推扰两版均为960x720、20fps、564帧、28.2秒；已逐帧完整解码，并核对12个非零外力帧及三种方向。
来源是D06已保存的CPU评估轨迹，不是为了拍摄新增试验或新增抗扰网络；完整40秒结果仍在D06中。

## 新版可见性与多次推扰支持

新版渲染器在真实三维箭头外，增加同一世界端点的可透视投影覆盖，避免箭头被圆柱遮住。
图中明确标为X-ray force overlay；长度仍按0.01m/N在三维空间定义，屏幕长度会随相机投影变化。
上方历史MP4没有覆盖重写。新版三方向外观/碰撞体静帧见
[静帧核验目录](../D16_triple_force_visible_overlay)，此目录暂不是MP4。

多次扰动使用`render_s15_push.py --schedule-evaluation ...`：成功短片包含最后一次扰动后稳定4秒；
失败在最早终止、接触违规或恢复判定失败处停止，不跳过中间失败。原单次`--run ... --step ...`用法保留。
