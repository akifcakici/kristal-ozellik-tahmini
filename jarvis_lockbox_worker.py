"""Isolated input projection and real Robocrystallographer, no property models."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import zipfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('versions', 'extract', 'describe'))
    p.add_argument('source', nargs='?')
    p.add_argument('output', nargs='?')
    a = p.parse_args()
    if a.phase == 'versions':
        print(json.dumps({n: importlib.metadata.version(n) for n in
            ('robocrys', 'pymatgen', 'numpy', 'ijson')}))
        return
    if a.phase == 'describe':
        from pymatgen.core import Structure
        from robocrys import StructureCondenser, StructureDescriber
        atoms = json.loads(Path(a.source).read_text(encoding='utf-8'))
        structure = Structure(atoms['lattice_mat'], atoms['elements'], atoms['coords'],
                              coords_are_cartesian=atoms.get('cartesian', False))
        text = StructureDescriber().describe(StructureCondenser().condense_structure(structure))
        Path(a.output).write_text(json.dumps({'description': text}, ensure_ascii=False), encoding='utf-8')
        return
    import ijson
    from ijson.common import ObjectBuilder
    from tqdm import tqdm
    db = sqlite3.connect(a.output)
    db.execute('create table if not exists inputs(jid text primary key,atoms text)')
    db.execute('create table if not exists completion(done integer)')
    if db.execute('select count(*) from completion').fetchone()[0]:
        print('[cache] Input-only JARVIS geometry projection complete.', flush=True)
        db.close()
        return
    with zipfile.ZipFile(a.source) as archive:
        names = [n for n in archive.namelist() if n.endswith('.json')]
        if len(names) != 1:
            raise ValueError('Expected one source JSON; do not guess dataset members.')
        with archive.open(names[0]) as stream, tqdm(desc='Project source ID/atoms only', unit='structure') as bar:
            jid, atoms, builder, depth = None, None, None, 0
            for prefix, event, value in ijson.parse(stream, use_float=True):
                if prefix == 'item' and event == 'start_map':
                    jid, atoms = None, None
                elif prefix == 'item.jid' and event == 'string':
                    jid = value
                if prefix == 'item.atoms' and event == 'start_map':
                    builder, depth = ObjectBuilder(), 0
                if builder is not None:
                    builder.event(event, value)
                    if event in ('start_map', 'start_array'):
                        depth += 1
                    elif event in ('end_map', 'end_array'):
                        depth -= 1
                    if depth == 0:
                        raw = builder.value
                        # Never retain energy/gap/volume or other outcome fields.
                        atoms = {k: raw[k] for k in ('lattice_mat', 'elements', 'coords', 'cartesian') if k in raw}
                        builder = None
                if prefix == 'item' and event == 'end_map':
                    if not jid or atoms is None:
                        raise ValueError('Source record missing genuine JARVIS ID/atoms.')
                    encoded = json.dumps(atoms, allow_nan=False)
                    old = db.execute('select atoms from inputs where jid=?', (jid,)).fetchone()
                    if old and old[0] != encoded:
                        raise ValueError('Duplicate or changed source geometry: ' + jid)
                    db.execute('insert or ignore into inputs values (?,?)', (jid, encoded))
                    bar.update(1)
                    if bar.n % 1000 == 0:
                        db.commit()
    db.execute('insert into completion values (1)')
    db.commit()
    db.close()


if __name__ == '__main__':
    main()
