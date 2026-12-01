"""Small indexed-QA fixtures; expected answers stay outside runtime features."""
from .common import read_rows, PROPERTIES, numeric
from .policy import Intent


def build_split_benchmark(path, split, per_intent=2):
    df=read_rows(path)
    if df.empty: return []
    rows=[]
    for intent in Intent:
        for i in range(per_intent):
            row=df.iloc[i%len(df)]; prop=PROPERTIES[i%3]
            value=numeric(df[prop]).iloc[i%len(df)]
            if value != value: continue
            other=df.iloc[(i+1)%len(df)]
            questions={
                Intent.DIRECT_LOOKUP:f'What is the {prop} of {row.material_id}?',
                Intent.SEMANTIC:f'Find a material matching this description: {row.description}',
                Intent.COMPARISON:f'Compare {prop} for {row.material_id} and {other.material_id}.',
                Intent.AGGREGATION:f'What is the average {prop}?',
                Intent.CROSS_PROPERTY:f'Find the correlation between band_gap and volume for {row.material_id}.',
                Intent.MULTI_HOP:f'Between {row.material_id} and {other.material_id}, select the larger-volume crystal, then give its band_gap.',
            }
            if intent==Intent.AGGREGATION: expected={'value':float(numeric(df[prop]).mean())}
            elif intent==Intent.SEMANTIC: expected={'material_id':row.material_id}
            elif intent==Intent.COMPARISON:
                expected={'values':{r.material_id:float(numeric(df[prop]).loc[r.name]) for r in (row,other)}}
            elif intent==Intent.CROSS_PROPERTY:
                expected={'band_gap':float(row.band_gap),'volume':float(row.volume)}
            elif intent==Intent.MULTI_HOP:
                chosen=max((row,other),key=lambda r:float(r.volume)); expected={'material_id':chosen.material_id,'band_gap':float(chosen.band_gap)}
            else: expected={'value':float(value)}
            rows.append({'id':f'{split}-{intent.value}-{i}','split':split,'intent':intent.value,
                         'question':questions[intent],'required_fields':list(expected),'expected':expected})
    return rows
