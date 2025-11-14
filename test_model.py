#!/usr/bin/env python3
"""
网络流量异常检测模型测试脚本
使用最佳模型对测试集进行全面评估并生成详细报告
"""

import os
import json
import torch
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, f1_score, 
    precision_score, recall_score, accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

# 设置matplotlib中文字体和全局配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 导入项目模块
import config
from data_loader import load_data
from preprocessor import DataPreprocessor
from dataset import TabularDataset
from model import build_model
from engine import evaluate
from torch.utils.data import DataLoader

def setup_logging():
    """设置日志配置"""
    log_filename = f"test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(config.ARTIFACTS_PATH, log_filename), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_preprocessor():
    """加载预处理器"""
    logger = logging.getLogger(__name__)
    
    preprocessor_path = os.path.join(config.ARTIFACTS_PATH, config.PREPROCESSOR_SAVE_NAME)
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"预处理器文件不存在: {preprocessor_path}")
    
    preprocessor = DataPreprocessor.load(preprocessor_path)
    logger.info(f"成功加载预处理器: {preprocessor_path}")
    return preprocessor

def load_best_model(device, preprocessor):
    """加载最佳模型"""
    logger = logging.getLogger(__name__)
    
    # 使用预处理器更新模型参数
    config.MODEL_PARAMS['categories'] = preprocessor.categories
    config.MODEL_PARAMS['num_continuous'] = len(config.NUMERICAL_COLS)
    logger.info(f"更新模型参数 - categories: {config.MODEL_PARAMS['categories']}, num_continuous: {config.MODEL_PARAMS['num_continuous']}")
    
    # 构建模型架构
    model = build_model(config.MODEL_PARAMS).to(device)
    
    # 加载模型权重
    model_path = os.path.join(config.ARTIFACTS_PATH, config.MODEL_SAVE_NAME)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    logger.info(f"成功加载最佳模型: {model_path}")
    return model

def prepare_test_data(preprocessor, device):
    """准备测试数据"""
    logger = logging.getLogger(__name__)
    
    # 加载完整数据集
    logger.info("加载完整数据集...")
    df = load_data(config.DATA_PATH)
    logger.info(f"数据集大小: {len(df)} 行")
    
    # 检查标签分布
    label_dist = df[config.LABEL_COL].value_counts()
    logger.info(f"标签分布:\n{label_dist}")
    
    # 划分训练集和测试集（使用相同的随机种子确保一致性）
    from sklearn.model_selection import train_test_split
    
    train_df, test_df = train_test_split(
        df, 
        test_size=config.TRAINING_PARAMS['test_size'],
        random_state=config.TRAINING_PARAMS['random_state'],
        stratify=df[config.LABEL_COL]
    )
    
    logger.info(f"训练集大小: {len(train_df)} 行")
    logger.info(f"测试集大小: {len(test_df)} 行")
    
    # 预处理测试数据
    logger.info("预处理测试数据...")
    x_cat_test, x_num_test, y_test = preprocessor.transform(test_df)
    
    logger.info(f"测试集类别特征形状: {x_cat_test.shape}")
    logger.info(f"测试集数值特征形状: {x_num_test.shape}")
    logger.info(f"测试集标签形状: {y_test.shape}")
    
    # 创建测试数据加载器
    test_dataset = TabularDataset(x_cat_test, x_num_test, y_test)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.TRAINING_PARAMS['batch_size'], 
        shuffle=False
    )
    
    return test_loader, y_test

def detailed_evaluation(model, test_loader, device, y_true):
    """进行详细的模型评估"""
    logger = logging.getLogger(__name__)
    
    model.eval()
    all_predictions = []
    all_probabilities = []
    all_labels = []
    
    with torch.no_grad():
        for x_cat, x_num, labels in test_loader:
            x_cat, x_num, labels = x_cat.to(device), x_num.to(device), labels.to(device)
            
            outputs = model(x_cat, x_num)
            probabilities = torch.sigmoid(outputs).cpu().numpy()
            predictions = (probabilities > 0.5).astype(int)
            
            all_predictions.extend(predictions)
            all_probabilities.extend(probabilities)
            all_labels.extend(labels.cpu().numpy())
    
    # 转换为numpy数组
    y_pred = np.array(all_predictions).flatten()
    y_prob = np.array(all_probabilities).flatten()
    y_true = np.array(all_labels).flatten()
    
    # 计算详细指标
    results = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'classification_report': classification_report(y_true, y_pred, target_names=['BENIGN', 'DDoS']),
        'y_true': y_true,
        'y_pred': y_pred,
        'y_prob': y_prob
    }
    
    return results

def plot_results(results, save_dir):
    """生成评估图表"""
    logger = logging.getLogger(__name__)
    
    # 设置中文字体和图表样式
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    sns.set_style("whitegrid")
    
    # 1. 混淆矩阵热力图
    plt.figure(figsize=(10, 8))
    cm = results['confusion_matrix']
    
    plt.subplot(2, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['BENIGN', 'DDoS'], 
                yticklabels=['BENIGN', 'DDoS'])
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 添加百分比注释
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            percentage = cm[i, j] / total * 100
            plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='red')
    
    # 2. ROC曲线
    plt.subplot(2, 2, 2)
    fpr, tpr, _ = roc_curve(results['y_true'], results['y_prob'])
    auc_score = results['roc_auc']
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC Curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    # 3. 精确率-召回率曲线
    plt.subplot(2, 2, 3)
    precision, recall, _ = precision_recall_curve(results['y_true'], results['y_prob'])
    
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 4. 预测概率分布
    plt.subplot(2, 2, 4)
    benign_probs = results['y_prob'][results['y_true'] == 0]
    ddos_probs = results['y_prob'][results['y_true'] == 1]
    
    plt.hist(benign_probs, bins=50, alpha=0.7, label='BENIGN', color='green', density=True)
    plt.hist(ddos_probs, bins=50, alpha=0.7, label='DDoS', color='red', density=True)
    plt.xlabel('Prediction Probability')
    plt.ylabel('Density')
    plt.title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'model_evaluation_plots.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    logger.info(f"评估图表已保存: {plot_path}")

def generate_report(results, save_dir):
    """生成详细的测试报告"""
    logger = logging.getLogger(__name__)
    
    report = {
        'test_timestamp': datetime.now().isoformat(),
        'model_info': {
            'model_name': config.MODEL_SAVE_NAME,
            'preprocessor_name': config.PREPROCESSOR_SAVE_NAME,
            'categories_count': len(config.CATEGORICAL_COLS),
            'numerical_features_count': len(config.NUMERICAL_COLS)
        },
        'dataset_info': {
            'test_size': len(results['y_true']),
            'benign_samples': int((results['y_true'] == 0).sum()),
            'ddos_samples': int((results['y_true'] == 1).sum()),
            'imbalance_ratio': float((results['y_true'] == 0).sum() / (results['y_true'] == 1).sum())
        },
        'performance_metrics': {
            'accuracy': float(results['accuracy']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1_score': float(results['f1_score']),
            'roc_auc': float(results['roc_auc'])
        },
        'confusion_matrix': results['confusion_matrix'].tolist(),
        'classification_report': results['classification_report']
    }
    
    # 保存JSON报告
    report_path = os.path.join(save_dir, 'detailed_test_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    logger.info(f"详细报告已保存: {report_path}")
    return report

def print_summary_report(results):
    """打印简洁的摘要报告"""
    logger = logging.getLogger(__name__)
    
    cm = results['confusion_matrix']
    tn, fp, fn, tp = cm.ravel()
    
    logger.info("="*60)
    logger.info("[TARGET] 网络流量异常检测模型测试报告")
    logger.info("="*60)
    logger.info(f"[CHART] 基础指标:")
    logger.info(f"   准确率 (Accuracy):  {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    logger.info(f"   精确率 (Precision): {results['precision']:.4f} ({results['precision']*100:.2f}%)")
    logger.info(f"   召回率 (Recall):    {results['recall']:.4f} ({results['recall']*100:.2f}%)")
    logger.info(f"   F1分数 (F1-Score):  {results['f1_score']:.4f} ({results['f1_score']*100:.2f}%)")
    logger.info(f"   AUC-ROC:           {results['roc_auc']:.4f}")
    
    logger.info(f"\n[CLIPBOARD] 混淆矩阵:")
    logger.info(f"                 预测")
    logger.info(f"真实      BENIGN    DDoS")
    logger.info(f"BENIGN    {tn:6d}    {fp:6d}")
    logger.info(f"DDoS      {fn:6d}    {tp:6d}")
    
    logger.info(f"\n[MAGNIFIER] 详细分析:")
    logger.info(f"   真正例 (TP):  {tp:3d} - 正确识别的DDoS攻击")
    logger.info(f"   真负例 (TN):  {tn:3d} - 正确识别的正常流量")
    logger.info(f"   假正例 (FP):  {fp:3d} - 误报为攻击的正常流量")
    logger.info(f"   假负例 (FN):  {fn:3d} - 漏检的DDoS攻击")
    
    logger.info(f"\n[WARNING] 业务影响分析:")
    logger.info(f"   误报率: {fp/(fp+tn)*100:.2f}% - 正常流量被误判为攻击的比例")
    logger.info(f"   漏检率: {fn/(fn+tp)*100:.2f}% - 攻击流量未被检测出的比例")
    
    if results['f1_score'] >= 0.99:
        logger.info(f"\n[PARTY] 性能评级: 优秀 (F1 ≥ 0.99)")
    elif results['f1_score'] >= 0.95:
        logger.info(f"\n[CHECK] 性能评级: 良好 (F1 ≥ 0.95)")
    else:
        logger.info(f"\n[LIGHTNING] 性能评级: 需改进 (F1 < 0.95)")
    
    logger.info("="*60)

def main():
    """主函数"""
    # 设置
    setup_logging()
    logger = logging.getLogger(__name__)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")
    
    # 确保输出目录存在
    os.makedirs(config.ARTIFACTS_PATH, exist_ok=True)
    
    try:
        # 1. 加载模型和预处理器
        logger.info("1. 加载模型和预处理器...")
        preprocessor = load_preprocessor()
        model = load_best_model(device, preprocessor)
        
        # 2. 准备测试数据
        logger.info("2. 准备测试数据...")
        test_loader, y_true = prepare_test_data(preprocessor, device)
        
        # 3. 进行详细评估
        logger.info("3. 进行详细评估...")
        results = detailed_evaluation(model, test_loader, device, y_true)
        
        # 4. 生成报告和图表
        logger.info("4. 生成报告和图表...")
        report = generate_report(results, config.ARTIFACTS_PATH)
        plot_results(results, config.ARTIFACTS_PATH)
        
        # 5. 打印摘要报告
        print_summary_report(results)
        
        logger.info("[CHECK] 测试完成！所有结果已保存到 artifacts/ 目录")
        
    except Exception as e:
        logger.error(f"测试过程中出现错误: {str(e)}")
        raise

if __name__ == "__main__":
    main()