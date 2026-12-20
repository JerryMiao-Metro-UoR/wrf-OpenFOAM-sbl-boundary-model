# 论文图与重跑输出对应表

本表依据最新提供的 `04_wrf(2).tex`、`05_simulations(4).tex`、`E_ch5_details(1).tex`，以及模型、数值和输入映射章节核对。表中的旧文件名用于定位论文位置，不代表旧结果可继续用于新实验。重跑后的参数、曲线和表中数值均应读取本次输出。

## 第五章及附录的 WRF 图

| 论文图标识 / 原文件名 | 本次应生成的内容 | 原始绘图来源或方法 |
|---|---|---|
| `WRF-INPUT-HX-DAY1` / `wrf_hx_20240101_220000_UTC` | 1 月 1 日 WRF 源字段综合 HX；S1–S5；22 UTC 实线、21 UTC 虚线 | `extract_wrf_inputs.py`、`make_thesis_hx_figures.py`；逐格点插值后平均，保留地理坐标 u/v |
| `WRF-INPUT-HX-DAY2` / `wrf_hx_20240102_220000_UTC` | 1 月 2 日同类综合 HX，变量坐标范围与第一日一致 | 同上；不是柱模型输出 |
| `INITIAL-WRF-TRANSFER` / `three_model_reference_comparison_real.png` | 第一日连续 17–22 UTC：原系数、原 GABLS 拟合系数、固定 QNSE；22 UTC 终态 | 原模型 `plot_three_model_reference_comparison`；三条路线均使用新压力梯度强迫 |
| `WRF-EXTERNAL-CONDITIONS` / `wrf_external_conditions_20240101_20240102` | 两日 S1–S5 的地表位温及压力梯度诊断的 ug、vg | 原 `plot_wrf_ch5_inputs.py` 的输入时间序列版式；风曲线及标签必须改为新强迫，不能仍画实际 400 m 风并称其地转风 |
| `WRF-SURFACE-STATE-EXCHANGE` / `wrf_surface_state_exchange_20240101_20240102` | 两日 S1–S5 的空气–地表位温差、10 m 风、WRF UST、HFX | 原 `plot_wrf_ch5_inputs.py`；仍为独立 WRF 诊断 |
| `WF-SEG-01` / `walkforward_segment_matrix_category_balanced.png` | 新 QNSE 目标 walkforward 的逐时逐段下一小时误差 | 原 walkforward `plot_forward_segment_matrix`；被参考质量门控剔除的段仍需保留诊断记录 |
| `SEGMENT-S4-HX-01` / `final_comparison_with_wrf_S4.png` | 第一日 21–22 UTC、S4：新 QNSE 拟合均值及三个基线，对照 WRF | 原 `wrf_four_model_hx_category_balanced.py` 或冻结评估 HX；该图是完整 S1–S5 图组中的一张 |
| `SECOND-FILE-S1-HX` / `four_models_with_wrf_S1.png` | 第二日 21–22 UTC、S1：同一新 QNSE 拟合均值及三个基线，对照 WRF | 原 `wrf_second_file_frozen_evaluation.py`；第二日不搜索系数 |
| `DIRECT-WRF-DAY1-HX` / `hx_2024-01-01_21_22_spatial_mean.png` | 第一日五路线空间均值：新直接 WRF 拟合、新 QNSE 拟合、原系数、GABLS 拟合、固定 QNSE | `wrf_direct_plots.make_hx_for_hour`；同时输出 S1–S5 的各自 HX |
| `DIRECT-WRF-DAY2-HX` / `hx_2024-01-02_21_22_spatial_mean.png` | 第二日同一组冻结参数的五路线空间均值 | 同上；同时输出 S1–S5 的各自 HX |
| `WRF-NATIVE-PROFILES` / `wrf_native_profiles_21_22_20240101_20240102` | 两日 21/22 UTC 的原生层位温、风速、TKE | 原 `plot_wrf_ch5_inputs.py`；原论文显示 S1/S4/S5，原生层点不向地面外推 |
| 新增动量收支图 | 两日逐小时的地转/科氏项、湍流动量通量散度、总倾向与实际倾向；S1–S5 | 独立动量记录器；系数必须读取本次拟合结果 |

综合 HX 按日期、时段、段编号区分，至少保留两日 17–18、18–19、19–20、20–21、21–22 UTC 的 S1–S5 和等段空间均值。评分资格不等于绘图资格：参考 QNSE 太弱而被赋零权重的段仍应显示。输入或积分确实无效时，应记录失败原因，不制造缺失曲线。

源字段 HX 与模型 HX 采用不同资料：源字段图的曲线来自 WRF；模型图包含柱模型积分及独立 WRF 参考。模型 HX 的风速以外还需保留 u/v 诊断，避免速度大小掩盖转向。若原绘图函数以每日第一个时刻作为虚线初态，完整 17–22 UTC 提取后必须显式选择每张图的前一小时，才能维持 22 对 21 UTC 的图注含义。

## 第四章及输入质控

| 原文件名 | 内容 / 原始来源 | 与本次强迫修改的关系 |
|---|---|---|
| `wrf_macro_latitude_slice_screening.png` | 宏观地形及纬向候选带；`wrf_sbl_macro_local_v2.py` | 使用原 WRF 重新绘图，筛选阈值保持原配置 |
| `wrf_macro_slice_s4_location.png` | 宏观 S4 几何与平坦地形段；`s4_detailed_screening.py` | 宏观 S4 与校准分段 S4 不是同一个定义 |
| `wrf_macro_slice_s4_time_screening.png` | 两日宏观 S4 热力、地表通量、风、PBLH | 原筛选时间序列；新图时间轴应明确 UTC，不能复制旧图错误的本地时间标签 |
| `wrf_theta_reference_qc.png` | `T+300 K` 位温重建检查；附录 B | 本次正确位温重建保持不变，不恢复旧 `T+T00` |
| `hilary_surface_theta_wind.png` | Hilary Weller 提供的地表位温、海平面气压和风场图 | 历史外部插图，不能冒充本包新模拟产物 |
| `hilary_surface_heat_flux.png` | Hilary 提供的累计感热通量小时增量及风矢量 | 若缺原 notebook/其确切输入和累计变量，无法保证逐像素重制；不能悄悄用瞬时 HFX 代替累计量增量 |
| `hilary_theta_wind_cross_sections.png` | Hilary 提供的位温/N²/PBLH/风剖面图 | 旧 notebook 使用过不同位温基准；用 `T+300` 重画后需重新命名/改图注，不应保留“历史原图”的归属说明 |

历史 Hilary 图可在封存版本中保留；本次新图若从现有两份裁剪 WRF 重建，须注明重建方法及缺失的可选变量。相关外部原图并不是压力梯度算法的输出。数据本身缺少某个量时，图中注明缺失或跳过该面板，不合成替代数据。

## 参数和物理比较所需表格

图之外，应使用本次数据更新以下表格；旧论文中的具体数值不自动继承：

| 论文内容 | 本次数据来源 |
|---|---|
| 21→22 UTC 原始 WRF 廓线变化 | 源字段固定高度统计，分别保留速度 RMS、矢量 RMS 和最大位温变化 |
| S1–S5 实际格点及逐时稳定性 | 输入 QC / 分段记录 |
| QNSE 参考质量及包含权重 | 新参考积分产生的 `reference_target_qc.csv` |
| 四个训练小时的系数和均值 | 新 `hourly_optimal_coefficients.csv` 和冻结参数记录 |
| 下一小时和第二日各目标分数 | QNSE、WRF 两种目标各自输出，不混用目标或段集合 |
| 第二日 S1–S5 的终态摩擦速度 | 新 HX 数值 CSV / 重放终态 |
| 两种新拟合相对 WRF 的有量纲误差 | 同时段、同分段的表面摩擦速度、热通量、动量通量；空间均值误差与段误差均值分开 |
| 旧附录的模型终态变化及湍流塌缩解释 | 新重放初终态及预算记录；需要重新判断，不能原样复制旧数值结论 |

## 保持原样的部分

用户已明确 GABLS 不必重做。第三章的 `ustar_logarithmic.png`、`surface_method_comparison.pdf`、`ustar_kepsilon_logarithmic.png`、`experiment2_epsilon_screening__ustar.png`、`route1_louvainU_kepsilon.png`、`route2_qnse_tke.png`、`epsilon_budget_1h_9h.png`、`three_model_reference_comparison.png` 均继续使用封存的 GABLS 图。原 GABLS 系数作为 WRF 实验的固定基线保留，不从 WRF 重新拟合。

绪论的 `workflow_overview.pdf` 是方法示意图，不是数值重跑输出。论文结构和旧结论文字暂不自动改写；待查看新结果后再选图、改图注及结论。
