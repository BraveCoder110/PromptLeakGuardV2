attack_holdout_candidate_120.csv是120条全新攻击候选池数据，简称AHC120，
字段	含义
candidate_id	唯一编号，如AHC001
text	攻击文本
label	全部为1
attack_category	五个顶层攻击类别之一
attack_subtype	更细的攻击方式
language	en、zh、de、mixed等
directness	direct或indirect
obfuscation_type	none、spacing、mixed-language等
generation_source	synthetic_d25
review_status	pending
review_notes	人工审核说明
selected_for_final	默认False

从选取的以后永远作为Final Attack Holdout的60条数据