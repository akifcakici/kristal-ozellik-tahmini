import argparse
from pathlib import Path
import pandas as pd
from .common import PROPERTIES,read_rows,write_json,write_csv
from .metrics import evaluate_frame


def analyze(scenarios,output,atlas,minimum_group=30):
    report={'scenarios':{}};rows=[]
    for name,(data_path,pred_path) in scenarios.items():
        data=read_rows(data_path);pred=read_rows(pred_path)
        merged=pred.drop(columns=['formula'],errors='ignore').merge(data[['material_id','formula']],on='material_id',validate='one_to_one')
        report['scenarios'][name]={'rows':len(merged),'properties':evaluate_frame(merged)}
        for prop in PROPERTIES:
            if prop=='is_gap_direct':continue
            for row in merged.to_dict('records'):
                expected=float(row[f'expected_{prop}'])
                rows.append({'scenario':name,'material_id':row['material_id'],'formula':row['formula'],
                    'property':prop,'baseline_error':abs(float(row[f'safe_baseline_{prop}'])-expected),
                    'router_error':abs(float(row[f'router_{prop}'])-expected)})
    write_csv(pd.DataFrame(rows),atlas);return write_json(output,report)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',required=True);p.add_argument('--atlas',required=True);p.add_argument('--minimum-group',type=int,default=30);a=p.parse_args()
    pred=a.root/'results/demo/router_test_scored.csv'
    analyze({'synthetic_demo':(a.root/'data/textedge_protocols/leakage_clean/test.csv',pred)},a.output,a.atlas,a.minimum_group)


if __name__=='__main__':main()
