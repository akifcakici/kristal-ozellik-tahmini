import argparse
from .retrieval import build_dense_index, load_index
from .common import read_rows, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--train');p.add_argument('--index-uri',required=True)
    p.add_argument('--evaluation');p.add_argument('--output');p.add_argument('--evaluation-split')
    p.add_argument('--llmprop-root');p.add_argument('--checkpoint');p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--validation');p.add_argument('--test');a=p.parse_args()
    index=build_dense_index(a.train,a.index_uri) if a.train else load_index(a.index_uri)
    if a.evaluation and a.output:
        write_json(a.output,{'backend':'tfidf_cosine_reconstructed','rows':len(read_rows(a.evaluation)),
                             'train_rows':len(index.train),'evaluation_split':a.evaluation_split})


if __name__=='__main__':main()
