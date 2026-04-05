PAN/
├── dataset/
│   ├── train.jsonl
│   └── val.jsonl
├── model/
│   ├── detector_base.py
│   ├── tfidf.py
│   └── ...
├── train/
│   ├── cli.py
│   ├── evaluator.py
│   └── train_tfidf.py
├── utils/
└── pyproject.toml

1、环境准备
cd /d "C:\Users\pinglun liu\OneDrive\Desktop\PAN"
set PYTHONPATH=.       #windows
$env:PYTHONPATH="."    #powershell
2、训练模型
python -m train.train_tfidf
3、创建验证集预测结果文件夹
mkdir out-tfidf
4、执行预测
python -m train.cli tfidf dataset\val.jsonl out-tfidf -o s3d.jsonl(保存文件名) -t 0.05
5、创建预测评价指标文件夹
mkdir eval-out
6、计算评价指标
python train\evaluator.py out-tfidf\s3d.jsonl dataset\val.jsonl eval-out（保存文件名）