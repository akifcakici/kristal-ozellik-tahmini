import argparse
from .lexical_predictor import index_from_database
from .retrieval import run_expert


def main():
    p=argparse.ArgumentParser();p.add_argument('--database',required=True);p.add_argument('--evaluation',required=True)
    p.add_argument('--output',required=True);p.add_argument('--neighbors',type=int,default=8);p.add_argument('--candidate-limit',type=int,default=128)
    p.add_argument('--build-graph',action='store_true');a=p.parse_args()
    run_expert(index_from_database(a.database),a.evaluation,a.output,'graph',a.neighbors)


if __name__=='__main__':main()
