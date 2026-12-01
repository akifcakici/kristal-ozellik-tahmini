import argparse
import os
from .common import read_rows,write_json,sha256
from .metrics import evaluate_frame


def evaluate_ood_subset(holdout,predictions,output,strategy='ood'):
    if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1':
        raise ValueError('Post-hoc OOD subsets of seen scored tests are not a publication blind benchmark')
    ids=read_rows(holdout);pred=read_rows(predictions)
    if set(ids.material_id)-set(pred.material_id):raise ValueError('Missing OOD predictions')
    subset=pred.loc[pred.material_id.isin(ids.material_id)]
    return write_json(output,{'prediction_rows':len(subset),'router_refit_on_test':False,
        'strategy':strategy,'source_prediction_sha256':sha256(predictions),'properties':evaluate_frame(subset)})


def main():
    p=argparse.ArgumentParser();p.add_argument('--holdout','--holdout-test',dest='holdout',required=True);p.add_argument('--predictions',required=True);p.add_argument('--output',required=True);p.add_argument('--strategy',default='ood');a=p.parse_args()
    evaluate_ood_subset(a.holdout,a.predictions,a.output,a.strategy)


if __name__=='__main__':main()
