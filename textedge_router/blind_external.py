import argparse
from .common import blind_features, read_rows, write_csv


def main():
    p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    write_csv(blind_features(read_rows(a.features)),a.output,labels_removed=True)


if __name__=='__main__':main()
