import argparse
from pathlib import Path
from .common import read_rows,write_csv,write_json
from .prediction_router_v2 import EXPERT_FILES

VALIDATION_FILES=tuple(v.format(split='validation') for v in EXPERT_FILES.values())
TEST_FILES=tuple(v.format(split='test') for v in EXPERT_FILES.values())


def subset_prediction_artifacts(source,validation,test,output):
    report={}
    for split,path,files in (('validation',validation,VALIDATION_FILES),('test',test,TEST_FILES)):
        ids=set(read_rows(path).material_id);report[split]={}
        for name in files:
            source_path=Path(source)/name
            if not source_path.exists():continue
            df=read_rows(source_path);df=df.loc[df.material_id.isin(ids)]
            write_csv(df,Path(output)/name);report[split][name]={'rows':len(df)}
    return write_json(Path(output)/'subset_manifest.json',report)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source-results',required=True);p.add_argument('--validation',required=True);p.add_argument('--test',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args()
    subset_prediction_artifacts(a.source_results,a.validation,a.test,a.output_dir)


if __name__=='__main__':main()
