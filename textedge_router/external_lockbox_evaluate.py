import argparse
import os
from .common import PROPERTIES,read_rows,read_json,write_json,sha256
from .metrics import evaluate_frame


def evaluate(predictions,sealed_labels,output):
    if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1':
        raise ValueError('Use publication_benchmark score with all-cohort prediction freeze and provenance checks')
    manifest=read_json(str(predictions)+'.manifest.json')
    if manifest['sha256']!=sha256(predictions):raise ValueError('Frozen predictions changed')
    pred=read_rows(predictions);labels=read_rows(sealed_labels)
    if set(pred.material_id)-set(labels.material_id):raise ValueError('Missing sealed labels')
    labels=labels[['material_id',*PROPERTIES]].rename(columns={p:'expected_'+p for p in PROPERTIES})
    merged=pred.merge(labels,on='material_id',validate='one_to_one')
    report={'prediction_rows':len(merged),'synthetic':manifest.get('synthetic',False),
            'router_refit_on_test':False,'prediction_sha256':sha256(predictions),
            'sealed_labels_sha256':sha256(sealed_labels),'properties':evaluate_frame(merged)}
    return write_json(output,report)


def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--sealed-labels',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    evaluate(a.predictions,a.sealed_labels,a.output)


if __name__=='__main__':main()
