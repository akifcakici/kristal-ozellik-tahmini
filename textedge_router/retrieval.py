"""CPU retrieval experts with persisted train-only corpus and auditable neighbors."""
from pathlib import Path
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .common import PROPERTIES, numeric, read_rows, sha256, texts, write_csv, write_json
from .composition import fractional_composition, weighted_jaccard
from .qa_experts import reciprocal_rank_fusion


class RetrievalIndex:
    def __init__(self, train):
        if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1':
            raise ValueError('Legacy TF-IDF/demo retrieval is forbidden in publication mode')
        self.train = train.reset_index(drop=True).copy()
        if self.train.empty: raise ValueError('Empty training corpus')
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,4), max_features=12000)
        self.matrix = self.vectorizer.fit_transform(texts(self.train))
        self.lexical = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b', sublinear_tf=True)
        self.lexical_matrix = self.lexical.fit_transform(texts(self.train))
        self.compositions = [fractional_composition(f) for f in self.train.formula]
        # Real material-element bipartite adjacency, used by graph retrieval.
        self.element_nodes = {}
        for i, composition in enumerate(self.compositions):
            for element in composition: self.element_nodes.setdefault(element,set()).add(i)

    def ranks(self, row, method, neighbors=8, hypothesis=None):
        query=f'{row.get("formula","")} {row.get("description","")}'
        scores=cosine_similarity(self.vectorizer.transform([query]),self.matrix)[0]
        lexical=cosine_similarity(self.lexical.transform([query]),self.lexical_matrix)[0]
        eligible=[i for i,mid in enumerate(self.train.material_id) if mid!=row['material_id']]
        order=lambda values: sorted(eligible,key=lambda i:(-values[i],self.train.iloc[i].material_id))
        vector_order=order(scores); lexical_order=order(lexical)
        if method=='vector': ranked=vector_order
        elif method=='lexical': ranked=lexical_order
        elif method=='hybrid': ranked=reciprocal_rank_fusion(vector_order[:128],lexical_order[:128])
        elif method=='graph':
            composition=fractional_composition(row['formula'])
            candidates=set().union(*(self.element_nodes.get(e,set()) for e in composition))
            ranked=sorted((i for i in eligible if i in candidates),key=lambda i:(
                -weighted_jaccard(composition,self.compositions[i]),-scores[i],self.train.iloc[i].material_id))
            if not ranked: ranked=vector_order
        elif method=='hyde':
            if not hypothesis: return [], [], float(1-scores[vector_order[0]]) if vector_order else 1.
            hs=cosine_similarity(self.vectorizer.transform([hypothesis]),self.matrix)[0]
            ranked=reciprocal_rank_fusion(vector_order[:128],order(hs)[:128],lexical_order[:128])
        else: raise ValueError(f'Unknown retrieval expert: {method}')
        ranked=ranked[:neighbors]
        weights=[max(0.001,float(scores[i])) for i in ranked]
        return ranked,weights,float(1-scores[vector_order[0]]) if vector_order else 1.

    def predict(self, evaluation, method, neighbors=8, hypotheses=None):
        rows=[]
        for row in evaluation.to_dict('records'):
            hypothesis=(hypotheses or {}).get(row['material_id'])
            ids,weights,distance=self.ranks(row,method,neighbors,hypothesis)
            result={'material_id':row['material_id'],'neighbor_count':len(ids),'nearest_distance':distance,
                    'neighbor_ids':'|'.join(self.train.iloc[ids].material_id), 'retrieval_corpus_split':'train'}
            for prop in PROPERTIES:
                values=numeric(self.train.iloc[ids][prop]).to_numpy(dtype=float) if ids and prop in self.train else np.array([])
                valid=np.isfinite(values)
                result[f'prediction_{prop}']=float(np.average(values[valid],weights=np.array(weights)[valid])) if valid.any() else np.nan
            rows.append(result)
        return pd.DataFrame(rows,columns=['material_id','neighbor_count','nearest_distance','neighbor_ids','retrieval_corpus_split',
                                        *[f'prediction_{p}' for p in PROPERTIES]])


def build_dense_index(train_path,index_uri):
    root=Path(index_uri);root.mkdir(parents=True,exist_ok=True)
    index=RetrievalIndex(read_rows(train_path));joblib.dump(index,root/'index.joblib')
    write_json(root/'manifest.json',{'backend':'tfidf_cosine_reconstructed','corpus_split':'train',
        'train_sha256':sha256(train_path),'train_rows':len(index.train),'is_official_t5_embedding':False,
        'synthetic':bool('synthetic' in index.train and index.train.synthetic.astype(str).str.lower().eq('true').any())})
    return index


def load_index(index_uri):
    # Only load locally generated trusted artifacts. joblib is not an interchange format.
    return joblib.load(Path(index_uri)/'index.joblib')


def run_expert(index,evaluation,output,method,neighbors=8,hypotheses=None,synthetic=False):
    df=index.predict(read_rows(evaluation),method,neighbors,hypotheses)
    synthetic = synthetic or bool('synthetic' in index.train and index.train.synthetic.astype(str).str.lower().eq('true').any())
    write_csv(df,output,expert=method,corpus_split='train',synthetic=synthetic,
              backend='reconstructed_cpu',evaluation_sha256=sha256(evaluation))
    return df
