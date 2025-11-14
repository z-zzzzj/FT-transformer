import numpy as np
import os
import json
import torch
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler
import math

import config
from data_loader import load_data
from preprocessor import DataPreprocessor
from dataset import TabularDataset
from model import build_model
from engine import train_one_epoch, evaluate

# 1. 初始化
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"Using device: {device}")

torch.manual_seed(config.TRAINING_PARAMS['random_state'])

# 2. 数据准备
logging.info("Loading data...")
df = load_data(config.DATA_PATH, sample_rows=config.TRAINING_PARAMS.get('sample_rows'))

cols = list({*config.CATEGORICAL_COLS, *config.NUMERICAL_COLS, config.LABEL_COL})
existing_cols = [c for c in cols if c in df.columns]
df = df[existing_cols]


logging.info("Label distribution:")
logging.info(df[config.LABEL_COL].value_counts())

logging.info("Preprocessing data...")
preprocessor = DataPreprocessor(
    categorical_cols=config.CATEGORICAL_COLS,
    numerical_cols=config.NUMERICAL_COLS,
    label_col=config.LABEL_COL,
    benign_label=config.BENIGN_LABEL
)

try:
    train_df, test_df = train_test_split(
        df,
        test_size=config.TRAINING_PARAMS['test_size'],
        random_state=config.TRAINING_PARAMS['random_state'],
        stratify=df[config.LABEL_COL]
    )
except ValueError:
    train_df, test_df = train_test_split(
        df,
        test_size=config.TRAINING_PARAMS['test_size'],
        random_state=config.TRAINING_PARAMS['random_state']
    )

preprocessor.fit(train_df)

x_cat_train, x_num_train, y_train = preprocessor.transform(train_df)
x_cat_test, x_num_test, y_test = preprocessor.transform(test_df)

config.MODEL_PARAMS['categories'] = tuple(preprocessor.categories)
config.MODEL_PARAMS['num_continuous'] = len(config.NUMERICAL_COLS)
logging.info(f"Categories: {config.MODEL_PARAMS['categories']}, num_continuous: {config.MODEL_PARAMS['num_continuous']}")

os.makedirs(config.ARTIFACTS_PATH, exist_ok=True)
preprocessor.save(os.path.join(config.ARTIFACTS_PATH, config.PREPROCESSOR_SAVE_NAME))

train_dataset = TabularDataset(x_cat_train, x_num_train, y_train)
test_dataset = TabularDataset(x_cat_test, x_num_test, y_test)

pos = int(y_train.sum())
neg = int(len(y_train) - pos)
# 移除WeightedRandomSampler，只使用pos_weight处理类别不平衡
train_loader = DataLoader(train_dataset, batch_size=config.TRAINING_PARAMS['batch_size'], shuffle=True, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=config.TRAINING_PARAMS['batch_size'], shuffle=False, pin_memory=True)

# 3. 模型训练
logging.info("Building model...")
model = build_model(config.MODEL_PARAMS).to(device)

pos_weight = torch.tensor(math.sqrt(neg / max(1, pos)), device=device)
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.TRAINING_PARAMS['learning_rate'])

best_f1 = 0
for epoch in range(config.TRAINING_PARAMS['epochs']):
    train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
    test_loss, metrics = evaluate(model, test_loader, loss_fn, device)

    logging.info(f"Epoch {epoch+1}/{config.TRAINING_PARAMS['epochs']}: Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Acc: {metrics['accuracy']:.4f}, Prec: {metrics['precision']:.4f}, Rec: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}, Thr: {metrics['threshold']:.2f}, CM: tn={metrics['tn']}, fp={metrics['fp']}, fn={metrics['fn']}, tp={metrics['tp']}")

    if metrics['f1'] > best_f1:
        best_f1 = metrics['f1']
        torch.save(model.state_dict(), os.path.join(config.ARTIFACTS_PATH, config.MODEL_SAVE_NAME))
        logging.info(f"Saved best model with F1-score: {best_f1:.4f}")

# 4. 产物保存
logging.info("Saving final evaluation report...")
with open(os.path.join(config.ARTIFACTS_PATH, config.REPORT_SAVE_NAME), 'w') as f:
    json.dump(metrics, f, indent=4)

logging.info("Training finished.")


    # 为了调试，暂时只实例化模型，不进行训练
model.eval()
with torch.no_grad():
    for x_cat_b, x_num_b, y_b in test_loader:
        x_cat_b, x_num_b = x_cat_b.to(device), x_num_b.to(device)
        logits = model(x_cat_b, x_num_b).squeeze()
        probs = torch.sigmoid(logits).cpu().numpy()
        logging.info(f"Sample probs: {probs[:10].tolist()}")
        break

# train_loader, test_loader = create_dataloaders(train_df, test_df, preprocessor, config.TRAINING_PARAMS['batch_size'])
#
# logging.info("Building model...")
# model = build_model(config.MODEL_PARAMS)
#
# logging.info("Starting training...")
# trained_model, history = train(model, train_loader, test_loader, config.TRAINING_PARAMS)
#
# logging.info("Training finished. Evaluating model...")
# report = evaluate(trained_model, test_loader)
# logging.info(f"Evaluation report:\n{report}")
#
# logging.info("Saving artifacts...")
# save_artifacts(trained_model, preprocessor, report, config.ARTIFACTS_PATH, config.MODEL_SAVE_NAME, config.PREPROCESSOR_SAVE_NAME, config.REPORT_SAVE_NAME)
# logging.info("Artifacts saved.")
