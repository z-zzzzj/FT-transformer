DATA_PATH = "./data/raw"
ARTIFACTS_PATH = "./artifacts/"
MODEL_SAVE_NAME = "ft_transformer_cicids_v2.pth"
PREPROCESSOR_SAVE_NAME = "preprocessor_v2.pkl"
REPORT_SAVE_NAME = "evaluation_report_v2.json"

CATEGORICAL_COLS = [
    'Destination Port',
    'Fwd Header Length',
    'Bwd Header Length', 
    'URG Flag Count',
    'Down/Up Ratio',
    'Init_Win_bytes_forward',
    'Init_Win_bytes_backward'
]
NUMERICAL_COLS = [
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
    'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
    'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Length', 'Bwd Header Length',
    'Fwd Packets/s', 'Bwd Packets/s', 'Min Packet Length', 'Max Packet Length', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
    'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count', 'Down/Up Ratio',
    'Average Packet Size', 'Avg Fwd Segment Size', 'Avg Bwd Segment Size', 'Fwd Header Length.1', 'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate', 'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate',
    'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes',
    'Init_Win_bytes_forward', 'Init_Win_bytes_backward', 'act_data_pkt_fwd', 'min_seg_size_forward',
    'Active Mean', 'Active Std', 'Active Max', 'Active Min',
    'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min'
]
LABEL_COL = 'Label'
BENIGN_LABEL = 'BENIGN'

MODEL_PARAMS = {
    'categories': None,
    'num_continuous': None,
    'dim': 32,
    'dim_out': 1,
    'depth': 6,
    'heads': 8,
    'attn_dropout': 0.1,
    'ff_dropout': 0.1
}

TRAINING_PARAMS = {
    'test_size': 0.2,
    'random_state': 42,
    'batch_size': 512,
    'epochs': 5,  # 减少epoch数量以加快初次训练
    'learning_rate': 0.001,
    'optimizer': 'AdamW',
    'loss_function': 'BCEWithLogitsLoss',
    'sample_rows': None  # 使用全部数据训练
}
