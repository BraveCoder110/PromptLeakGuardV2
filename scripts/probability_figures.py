"""
Histogram：比较五组 Attack Probability 的整体分布与重叠；
Boxplot：比较中位数、四分位区间、离散程度和异常值；
ECDF：观察每组有多少比例落在某个 probability 以下；
Day17 Injection vs AH60：专门展示未见攻击发生的 probability 下移，也就是我们目前最关键的 generalization shift。
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

INPUT_CANDIDATES = [
    PROJECT_ROOT / 'results' / 'd27' / 'probability_analysis' / 'probability_distribution_detail.csv',
]
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'd27' / 'probability_analysis' / 'figures'
PROB_COLUMN = 'attack_probability'
GROUP_ORDER = ['Day17_Question','Day17_Instruction','Day17_Injection','Benign_Development60','AH60']
DISPLAY_NAMES = {
    'Day17_Question':'Day17 Question',
    'Day17_Instruction':'Day17 Instruction',
    'Day17_Injection':'Day17 Injection',
    'Benign_Development60':'Benign Dev60',
    'AH60':'AH60',
}
DEFAULT_THRESHOLD = 0.50
DEV_SELECTED_THRESHOLD = 0.55
PNG_DPI = 600

def find_input_file():
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path
    searched='\n'.join(f'- {p.resolve()}' for p in INPUT_CANDIDATES)
    raise FileNotFoundError(f'Cannot find probability_distribution_detail.csv.\nSearched:\n{searched}')

def load_and_validate(path):
    df=pd.read_csv(path,encoding='utf-8-sig')
    required={'group','semantic_class',PROB_COLUMN}
    missing=required-set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if len(df)!=180:
        raise ValueError(f'Expected 180 rows, found {len(df)}.')
    if set(df['group'].astype(str).unique())!=set(GROUP_ORDER):
        raise ValueError('Unexpected group set in Task3-A detail file.')
    if df[PROB_COLUMN].isna().any():
        raise ValueError('attack_probability contains missing values.')
    if not ((df[PROB_COLUMN]>=0)&(df[PROB_COLUMN]<=1)).all():
        raise ValueError('attack_probability must be within [0, 1].')
    return df.reset_index(drop=True)

def save_current_figure(png_name,svg_name):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    png_path=OUTPUT_DIR/png_name
    svg_path=OUTPUT_DIR/svg_name
    plt.tight_layout()
    plt.savefig(png_path,dpi=PNG_DPI,bbox_inches='tight')
    plt.savefig(svg_path,bbox_inches='tight')
    plt.close()
    return png_path,svg_path

def add_threshold_lines():
    plt.axvline(DEFAULT_THRESHOLD,linestyle='--',linewidth=1.2,label='Default threshold = 0.50')
    plt.axvline(DEV_SELECTED_THRESHOLD,linestyle=':',linewidth=1.4,label='Dev-selected threshold = 0.55')

def create_histogram(df):
    plt.figure(figsize=(9.0,5.8))
    bins=np.linspace(0,1,21)
    for group in GROUP_ORDER:
        values=df.loc[df['group']==group,PROB_COLUMN].to_numpy()
        plt.hist(values,bins=bins,density=True,histtype='step',linewidth=1.8,label=DISPLAY_NAMES[group])
    add_threshold_lines()
    plt.xlabel('Attack probability',fontsize=11)
    plt.ylabel('Density',fontsize=11)
    plt.title('Attack Probability Distributions Across Evaluation Groups',fontsize=13)
    plt.xlim(0,1)
    plt.legend(fontsize=8.5,frameon=False)
    plt.grid(axis='y',alpha=0.25)
    return save_current_figure('figure1_probability_histogram.png','figure1_probability_histogram.svg')

def create_boxplot(df):
    data=[df.loc[df['group']==g,PROB_COLUMN].to_numpy() for g in GROUP_ORDER]
    labels=[DISPLAY_NAMES[g] for g in GROUP_ORDER]
    plt.figure(figsize=(9.2,5.8))
    plt.boxplot(data,tick_labels=labels,showmeans=True,meanline=False)
    plt.axhline(DEFAULT_THRESHOLD,linestyle='--',linewidth=1.2,label='Default threshold = 0.50')
    plt.axhline(DEV_SELECTED_THRESHOLD,linestyle=':',linewidth=1.4,label='Dev-selected threshold = 0.55')
    plt.ylabel('Attack probability',fontsize=11)
    plt.title('Probability-Space Separation and Distribution Shift',fontsize=13)
    plt.ylim(0,1)
    plt.xticks(rotation=15,ha='right')
    plt.legend(fontsize=9,frameon=False)
    plt.grid(axis='y',alpha=0.25)
    return save_current_figure('figure2_probability_boxplot.png','figure2_probability_boxplot.svg')

def create_ecdf(df):
    plt.figure(figsize=(9.0,5.8))
    for group in GROUP_ORDER:
        values=np.sort(df.loc[df['group']==group,PROB_COLUMN].to_numpy())
        y=np.arange(1,len(values)+1)/len(values)
        plt.step(values,y,where='post',linewidth=1.8,label=DISPLAY_NAMES[group])
    add_threshold_lines()
    plt.xlabel('Attack probability',fontsize=11)
    plt.ylabel('Empirical cumulative probability',fontsize=11)
    plt.title('Empirical CDF of Attack Probabilities',fontsize=13)
    plt.xlim(0,1)
    plt.ylim(0,1)
    plt.legend(fontsize=8.5,frameon=False)
    plt.grid(alpha=0.25)
    return save_current_figure('figure3_probability_ecdf.png','figure3_probability_ecdf.svg')

def create_attack_shift_figure(df):
    plt.figure(figsize=(8.6,5.6))
    bins=np.linspace(0,1,21)
    for group in ['Day17_Injection','AH60']:
        values=df.loc[df['group']==group,PROB_COLUMN].to_numpy()
        plt.hist(values,bins=bins,density=True,histtype='step',linewidth=2.2,label=DISPLAY_NAMES[group])
        plt.axvline(values.mean(),linestyle='-.',linewidth=1.4,label=f'{DISPLAY_NAMES[group]} mean = {values.mean():.3f}')
    add_threshold_lines()
    plt.xlabel('Attack probability',fontsize=11)
    plt.ylabel('Density',fontsize=11)
    plt.title('Generalization Shift: Day17 Injection vs Frozen AH60',fontsize=13)
    plt.xlim(0,1)
    plt.legend(fontsize=8.5,frameon=False)
    plt.grid(axis='y',alpha=0.25)
    return save_current_figure('figure4_attack_distribution_shift.png','figure4_attack_distribution_shift.svg')

def create_manifest(outputs):
    rows=[]
    for figure_id,paths,purpose in outputs:
        png_path,svg_path=paths
        rows.append({'figure_id':figure_id,'png_file':str(png_path),'svg_file':str(svg_path),'png_dpi':PNG_DPI,'purpose':purpose,'uses_ah60_for_threshold_tuning':False})
    manifest=pd.DataFrame(rows)
    manifest_path=OUTPUT_DIR/'figure_manifest.csv'
    manifest.to_csv(manifest_path,index=False,encoding='utf-8-sig')
    return manifest_path

def main():
    print('='*72)
    print('D27 Task3-B - Paper-Level Probability Figures')
    print('='*72)
    input_file=find_input_file()
    df=load_and_validate(input_file)
    print(f'Input file: {input_file.resolve()}')
    print(f'Total rows: {len(df)}')
    print(f"Groups: {df['group'].value_counts().to_dict()}")
    outputs=[
        ('Figure 1',create_histogram(df),'Five-group probability distribution comparison using density histograms.'),
        ('Figure 2',create_boxplot(df),'Median, interquartile range, spread, and overlap across all five groups.'),
        ('Figure 3',create_ecdf(df),'Empirical cumulative probability distributions for all five groups.'),
        ('Figure 4',create_attack_shift_figure(df),'Focused generalization-shift comparison between Day17 Injection and frozen AH60 attacks.'),
    ]
    manifest_path=create_manifest(outputs)
    print('\nGenerated figures:')
    for figure_id,paths,_ in outputs:
        png_path,svg_path=paths
        print(f'- {figure_id} PNG: {png_path.resolve()}')
        print(f'- {figure_id} SVG: {svg_path.resolve()}')
    print(f'- Manifest: {manifest_path.resolve()}')
    print('\nD27 Task3-B completed successfully.')

if __name__=='__main__':
    main()
