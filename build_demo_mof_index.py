"""Build small synthetic graph tables using the existing MOF graph builder."""
from pathlib import Path
from expanded_pipeline import StableGraph
from textedge_router.common import ROOT,write_json,sha256


def build_demo_graph(root=ROOT):
    output=Path(root)/'mof_graphrag_expanded/demo/output';output.mkdir(parents=True,exist_ok=True)
    graph=StableGraph()
    for number,element in enumerate(('Zn','Cu','Fe'),1):
        mof=f'MOF::SYNTHETIC{number}';metal=f'ELEMENT::{element}'
        graph.entity(mof,'MOF',f'Synthetic MOF fixture {number}; metal {element}. Not a real experimental record.')
        graph.entity(metal,'ELEMENT',f'Metal element {element}')
        graph.fact(mof,metal,'HAS_METAL',f'Synthetic MOF uses {element}.','Synthetic demonstration fact.','')
    tables=graph.frames();hashes={}
    for name,frame in zip(('entities','relationships','text_units'),tables):
        path=output/f'{name}.parquet';frame.to_parquet(path,index=False);hashes[name]=sha256(path)
    return write_json(output/'manifest.json',{'synthetic':True,'not_research_evidence':True,
        'mofs':3,'entities':len(tables[0]),'relationships':len(tables[1]),'sha256':hashes,
        'microsoft_graphrag_runtime_index':False})


if __name__=='__main__':print(build_demo_graph())
