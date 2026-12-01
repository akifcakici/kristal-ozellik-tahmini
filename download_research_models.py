"""Acquire official public TextEdge archive and a portable Ollama CPU runtime."""
from pathlib import Path
import argparse,json,zipfile
import requests
from restore_public_data import download
from textedge_router.common import ROOT,write_json

def get_textedge():
    import gdown
    directory=ROOT/'external/LLM-Prop/official_artifacts';directory.mkdir(parents=True,exist_ok=True)
    target=directory/'textedge_official_archive.zip'
    if not target.exists():
        gdown.download(id='13lKJKWopYUAvydqOYJ3-OCJXWMa6kO7J',output=str(target),quiet=False,resume=True)
    with zipfile.ZipFile(target) as archive:
        print('\n'.join(archive.namelist()),flush=True)
        destination=(directory/'extracted').resolve();destination.mkdir(parents=True,exist_ok=True)
        for entry in archive.infolist():
            path=(destination/entry.filename).resolve()
            if not path.is_relative_to(destination):raise ValueError('Unsafe archive path')
        archive.extractall(destination)
    write_json(directory/'download.json',{'source':'https://drive.google.com/uc?export=download&id=13lKJKWopYUAvydqOYJ3-OCJXWMa6kO7J',
        'official_reference':'https://github.com/vertaix/LLM-Prop','synthetic':False})

def get_ollama():
    response=requests.get('https://api.github.com/repos/ollama/ollama/releases/latest',timeout=45);response.raise_for_status()
    release=response.json();assets=release['assets']
    asset=next(a for a in assets if a['name']=='ollama-windows-amd64.zip')
    print(release['tag_name'],asset['name'],asset['size'],flush=True)
    target=ROOT/'external/ollama'/asset['name']
    download(asset['browser_download_url'],target)
    with zipfile.ZipFile(target) as archive:
        for entry in archive.infolist():
            # This host has no Nvidia GPU. Extract the official executable and CPU libraries only.
            name=entry.filename.replace('\\','/')
            if 'cuda' in name.lower() or 'vulkan' in name.lower() or 'rocm' in name.lower():continue
            destination=(target.parent/name).resolve()
            if not destination.is_relative_to(target.parent.resolve()):raise ValueError('Unsafe archive path')
            archive.extract(entry,target.parent)
    write_json(target.parent/'release.json',{'version':release['tag_name'],'asset':asset,'cpu_only_extraction':True})

def get_paper_artifact(asset):
    import gdown
    directory=ROOT/'external/LLM-Prop/official_artifacts';directory.mkdir(parents=True,exist_ok=True)
    file_id={'checkpoints':'1JXwQXDiKrgOOnrrB-MoztwenIzwkY5Xg','paper-data':'1W05grjzuUc3u3nuEkXYs_rcsIH1nabmS'}[asset]
    target=directory/(asset+'.zip')
    if not target.exists():gdown.download(id=file_id,output=str(target),quiet=False,resume=True)
    with zipfile.ZipFile(target) as archive:
        destination=(directory/'paper_release').resolve();destination.mkdir(parents=True,exist_ok=True)
        for entry in archive.infolist():
            if not (destination/entry.filename).resolve().is_relative_to(destination):raise ValueError('Unsafe archive path')
        print('\n'.join(archive.namelist()),flush=True);archive.extractall(destination)
    write_json(directory/(asset+'-source.json'),{'official_paper':'https://www.nature.com/articles/s41524-025-01536-2',
        'folder':'https://drive.google.com/drive/folders/1YCDBzwjwNRIc1FRkB662G3Y5AOWaokUG','file_id':file_id,'synthetic':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('asset',choices=['textedge','ollama','checkpoints','paper-data']);args=p.parse_args()
    if args.asset=='textedge':get_textedge()
    elif args.asset=='ollama':get_ollama()
    else:get_paper_artifact(args.asset)
