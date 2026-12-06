import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_experiment import key,norm
from pretrain import PackedData

def test_normalized_document_key():
 assert key('Ａ  test\ntext')==key('A test text')
 assert key('different')!=key('A test text')

def test_resume_data_position(tmp_path):
 p=tmp_path/'x.bin';np.arange(800,dtype=np.uint16).tofile(p)
 a=PackedData(p,8,42)
 for _ in range(37):a.batch(3)
 b=PackedData(p,8,42,start_pos=111)
 for _ in range(20):assert np.array_equal(a.batch(3),b.batch(3))

def test_empty_stream_rejected(tmp_path):
 import pytest
 p=tmp_path/'x.bin';np.arange(3,dtype=np.uint16).tofile(p)
 with pytest.raises(ValueError):PackedData(p,8,42)

def test_full_ngram_pair_count():
 import subprocess
 exe=Path(__file__).resolve().parents[2]/'results/preparation/ngram_scan'
 text=' '.join('word'+str(i) for i in range(30))
 result=subprocess.run([str(exe)],input='E\teval\t'+text+'\nT\ttrain\t'+text.upper()+'\n',text=True,capture_output=True,check=True)
 row=result.stdout.strip().split('\t')
 assert row==['train','eval','23','23','23']
 assert 'COMPLETE scanned 1 eval_docs 1' in result.stderr
