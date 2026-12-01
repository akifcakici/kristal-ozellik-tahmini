import argparse
from .retrieval import load_index,run_expert


def main():
    p=argparse.ArgumentParser();p.add_argument('--index-uri',required=True);p.add_argument('--evaluation',required=True)
    p.add_argument('--output',required=True);p.add_argument('--neighbors',type=int,default=8);p.add_argument('--evaluation-split')
    p.add_argument('--llmprop-root');p.add_argument('--checkpoint');a=p.parse_args()
    run_expert(load_index(a.index_uri),a.evaluation,a.output,'vector',a.neighbors)


if __name__=='__main__':main()
