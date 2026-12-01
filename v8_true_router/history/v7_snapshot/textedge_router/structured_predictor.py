import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from .common import PROPERTIES,numeric,read_rows,write_csv,sha256
from .composition import fractional_composition

ELEMENTS='H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Og'.split()


def features(df):
    rows=[]
    for formula in df.formula:
        c=fractional_composition(formula)
        rows.append([c.get(e,0) for e in ELEMENTS]+[len(c),sum(v*v for v in c.values())])
    return np.array(rows,dtype=float)


def train_model(train):
    models={};x=features(train)
    for prop in PROPERTIES:
        y=numeric(train[prop]);valid=y.notna()
        if not valid.any(): raise ValueError(f'No train labels for {prop}')
        model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=2,random_state=17,n_jobs=1)
        models[prop]=model.fit(x[valid],y[valid])
    return models


def predict(models,evaluation):
    out=pd.DataFrame({'material_id':evaluation.material_id})
    for prop in PROPERTIES: out[f'prediction_{prop}']=models[prop].predict(features(evaluation))
    out['prediction_is_gap_direct']=out.prediction_is_gap_direct.clip(0,1)
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--evaluation',required=True)
    p.add_argument('--output',required=True);p.add_argument('--model-input');p.add_argument('--model-output');p.add_argument('--evaluation-split');a=p.parse_args()
    models=joblib.load(a.model_input) if a.model_input else train_model(read_rows(a.train))
    if a.model_output: joblib.dump(models,a.model_output)
    train=read_rows(a.train)
    synthetic=bool('synthetic' in train and train.synthetic.astype(str).str.lower().eq('true').any())
    write_csv(predict(models,read_rows(a.evaluation)),a.output,expert='structured',train_sha256=sha256(a.train),synthetic=synthetic)


if __name__=='__main__':main()
