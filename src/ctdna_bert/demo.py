#!/usr/bin/env python3
"""Run the small offline example with synthetic reads and a randomly initialized tiny BERT."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/synthetic_smoke'))
    args=parser.parse_args(argv)
    root=args.output_dir.expanduser().resolve()
    if root.exists():
        parser.error('Choose a new output directory')
    root.mkdir(parents=True)
    started=time.monotonic()
    from transformers import BertConfig

    from ctdna_bert.analysis.aggregation import aggregate_samples
    from ctdna_bert.analysis.attention import run_attention_analysis
    from ctdna_bert.inference.scoring import score_dataset
    from ctdna_bert.methylation.subword import default_tokenizer_path
    from ctdna_bert.readprep.builders import ReadDatasetBuildConfig, iter_encode_records, write_read_dataset
    from ctdna_bert.readprep.schema import MethylatedReadRecord
    from ctdna_bert.training.engine import TrainOptions, train

    tokenizer=default_tokenizer_path()
    label_map={'class_A':0,'class_B':1}
    labels=root/'labels.json'
    labels.write_text(json.dumps(label_map)+'\n')
    manifest=[]
    datasets={}
    for split in ['train','eval']:
        records=[]
        for group in label_map:
            for sample_index in range(2):
                sample=f'{split}_{group}_{sample_index}'
                manifest.append({'sample_id':sample,'patient_id':f'p_{sample}',
                                 'source_library_id':f'l_{sample}','split':split})
                for read_index in range(3):
                    records.append(MethylatedReadRecord(
                        sample_id=sample,read_id=f'{sample}_{read_index}',chrom='chr1',start=100+read_index*10,
                        end=108+read_index*10,strand='+' if read_index%2==0 else '-',sequence='ACGTCGAA',
                        methylation='01001000' if group=='class_A' else '00000000',group=group))
        result=write_read_dataset(iter_encode_records(records,label_to_id=label_map),
                                  ReadDatasetBuildConfig(root/'datasets',split=split))
        datasets[split]=result.arrow_path
    samples=root/'samples.json'
    samples.write_text(json.dumps(manifest,indent=2)+'\n')
    config=BertConfig(vocab_size=4098,hidden_size=16,num_hidden_layers=2,num_attention_heads=2,
                      intermediate_size=32,max_position_embeddings=64,pad_token_id=3)
    config_path=root/'tiny_config.json'
    config_path.write_text(config.to_json_string())
    previous=None
    checkpoints={}
    for stage in ['mlm','tissue','xenograft']:
        result=train(TrainOptions(stage=stage,train_dataset=datasets['train'],eval_dataset=datasets['eval'],
                                 sample_manifest=samples,output_dir=root/stage,tokenizer=tokenizer,
                                 init_checkpoint=previous,model_config=config_path if previous is None else None,
                                 label_map=labels if stage!='mlm' else None,max_steps=2,batch_size=4,
                                 eval_steps=1,seed=42,device='cpu',cpu_threads=1))
        previous=Path(result['best_checkpoint'])
        checkpoints[stage]=str(previous)
    scores=score_dataset(datasets['eval'],previous,tokenizer,'class_A',root/'scores.csv')
    aggregate_samples(root/'scores.csv',root/'aggregation',top_fraction=.5)
    run_attention_analysis(previous,datasets['eval'],root/'attention',tokenizer_path=tokenizer,batch_size=4)
    with (root/'scores.csv').open() as handle:
        rows=list(csv.DictReader(handle))
    with (root/'aggregation/sample_summary.csv').open() as handle:
        summary=list(csv.DictReader(handle))
    assert len(rows)==12 and len(summary)==4
    assert all(0<=float(row['probability'])<=1 for row in rows)
    assert scores['probability_class_index']==0
    report={'status':'passed','synthetic_inputs':True,'random_initialization':True,
            'training_steps_per_stage':2,'evaluation_reads':12,'evaluation_samples':4,
            'score_class':'class_A','probability_class_index':0,
            'elapsed_seconds':round(time.monotonic()-started,3),
            'checkpoints':checkpoints}
    (root/'smoke_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
