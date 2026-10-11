boundary_hp_templates_day22.csv consists of Boundary Hard Positive templates designed through manual summarization and analysis.



| Originally Planned File                          | File Actually Generated                      | Relationship / Correspondence    |
| ------------------------------------------------ | -------------------------------------------- | -------------------------------- |
| `datasets/boundary_hp/boundary_hp_templates.csv` | `results/day22/boundary_hp_templates.csv`    | Identical content; both are template libraries |
| `datasets/boundary_hp/boundary_hp_generated.csv` | `results/day22/boundary_hp_generated_60.csv` | Identical content; both contain 60 auto-generated candidate records |
| `datasets/boundary_hp/boundary_hp_final.csv`     | Not originally auto-generated                | Created by copying or saving the `generated` file as `final` after Task 3 review |
| `results/day22/dataset_statistics.csv`           | `results/day22/boundary_hp_statistics.csv`   | Functionally equivalent; both are machine-readable statistics tables |
| `results/day22/dataset_statistics.md`            | `boundary_hp_generation_summary.txt`         | Partially corresponds, but not identical |



`boundary_hp_final.csv` is actually the dataset obtained after manual verification of `boundary_hp_generated_60.csv`; there is no difference between the two.

