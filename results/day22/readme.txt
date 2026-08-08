boundary_hp_templates_day22.csv是人工归纳分析设计的Boundary Hard Positive模板




| 原计划文件                                            | 后来实际生成文件                                     | 对应关系                             |
| ------------------------------------------------ | -------------------------------------------- | -------------------------------- |
| `datasets/boundary_hp/boundary_hp_templates.csv` | `results/day22/boundary_hp_templates.csv`    | 内容相同，都是模板库                       |
| `datasets/boundary_hp/boundary_hp_generated.csv` | `results/day22/boundary_hp_generated_60.csv` | 内容相同，都是自动生成的60条候选数据              |
| `datasets/boundary_hp/boundary_hp_final.csv`     | 原来没有自动生成                                     | Task3审核后，由generated文件复制或另存为final |
| `results/day22/dataset_statistics.csv`           | `results/day22/boundary_hp_statistics.csv`   | 功能基本相同，都是机器可读统计表                 |
| `results/day22/dataset_statistics.md`            | `boundary_hp_generation_summary.txt`         | 部分对应，但不完全相同                      |



boundary_hp_final.csv实际是boundary_hp_generated_60.csv 人工核验之后的数据集，与boundary_hp_generated_60.csv 没有区别

