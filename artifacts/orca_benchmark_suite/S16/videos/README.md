# 低摩擦三连推视频

圆柱接触摩擦降至基准的60%。第8、16、24秒分别沿世界坐标系`+X`、`+Y`、`−X`施加6 N外力，各持续0.2秒。此视频展示残差PPO父策略叠加固定时刻训练出的抗扰分支，开发初态170200，三次都合格恢复并保持。片段在最后一次恢复后约四秒结束。

- [外观版，手心视角](friction60_triple6_residual_pass/S15_cylinder_friction60_triple6N_adapt_residual_train16021_step61440_case170200_palm_visual_pass.mp4)
- [碰撞体版，手心视角](friction60_triple6_residual_pass/S15_cylinder_friction60_triple6N_adapt_residual_train16021_step61440_case170200_palm_collision_pass.mp4)
- [逐帧力与视频生成记录](friction60_triple6_residual_pass/render.json)

箭头来自保存的`applied_force`，比例为1 N对应1 cm世界坐标长度。画面标注刚刚结束的50 ms控制区间，停止施力后箭头消失。 [第二次施力示例帧](friction60_triple6_residual_pass/visual_step0321.png)
