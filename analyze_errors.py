import os
import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import confusion_matrix
import torch
from torch.utils.data import DataLoader
import joblib

from config import NUMERICAL_COLS, CATEGORICAL_COLS, LABEL_COL, MODEL_PARAMS
from data_loader import load_data
from dataset import TabularDataset
from preprocessor import DataPreprocessor
from model import build_model

def setup_logging():
    """设置日志配置"""
    log_filename = f"error_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path = os.path.join("./artifacts", log_filename)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_model_and_preprocessor(device):
    """加载模型和预处理器"""
    logger = logging.getLogger(__name__)
    
    # 加载预处理器
    preprocessor_path = "./artifacts/preprocessor_v2.pkl"
    preprocessor = joblib.load(preprocessor_path)
    logger.info(f"成功加载预处理器: {preprocessor_path}")
    
    # 更新模型参数
    MODEL_PARAMS['categories'] = preprocessor.categories
    MODEL_PARAMS['num_continuous'] = len(NUMERICAL_COLS)
    logger.info(f"更新模型参数 - categories: {preprocessor.categories}, num_continuous: {len(NUMERICAL_COLS)}")
    
    # 加载模型
    model_path = "./artifacts/ft_transformer_cicids_v2.pth"
    model = build_model(MODEL_PARAMS).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    logger.info(f"成功加载模型: {model_path}")
    
    return model, preprocessor

def get_misclassified_samples(model, test_loader, device, preprocessor):
    """获取误分类样本"""
    logger = logging.getLogger(__name__)
    logger.info("开始分析误分类样本...")
    
    model.eval()
    all_predictions = []
    all_probabilities = []
    all_labels = []
    all_features = []
    
    with torch.no_grad():
        for categorical_data, numerical_data, labels in test_loader:
            categorical_data = categorical_data.to(device)
            numerical_data = numerical_data.to(device)
            labels = labels.to(device)
            
            outputs = model(categorical_data, numerical_data)
            probabilities = torch.sigmoid(outputs).squeeze()
            predictions = (probabilities > 0.5).long()
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # 保存原始特征用于分析 (只保存数值特征用于简化分析)
            all_features.extend(numerical_data.cpu().numpy())
    
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_labels = np.array(all_labels)
    all_features = np.array(all_features)
    
    # 找出误分类样本
    misclassified_mask = all_predictions != all_labels
    misclassified_indices = np.where(misclassified_mask)[0]
    
    logger.info(f"总误分类样本数: {len(misclassified_indices)}")
    
    # 分析误分类类型
    false_positives = np.where((all_predictions == 1) & (all_labels == 0))[0]  # 正常流量被误判为攻击
    false_negatives = np.where((all_predictions == 0) & (all_labels == 1))[0]  # 攻击被误判为正常
    
    logger.info(f"误报 (正常→攻击): {len(false_positives)} 个")
    logger.info(f"漏报 (攻击→正常): {len(false_negatives)} 个")
    
    return {
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'true_labels': all_labels,
        'features': all_features,
        'misclassified_indices': misclassified_indices,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }

def analyze_feature_distributions(df, misclassified_indices, true_labels, predictions, save_dir):
    """分析误分类样本的特征分布"""
    logger = logging.getLogger(__name__)
    logger.info("分析特征分布...")
    
    # 获取误分类样本
    misclassified_df = df.iloc[misclassified_indices].copy()
    misclassified_df['predicted_label'] = predictions[misclassified_indices]
    misclassified_df['true_label'] = true_labels[misclassified_indices]
    misclassified_df['error_type'] = misclassified_df.apply(
        lambda row: 'False Positive' if row['true_label'] == 0 and row['predicted_label'] == 1 else 'False Negative', 
        axis=1
    )
    
    # 分析关键特征
    key_features = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 
                   'Flow Bytes/s', 'Flow Packets/s', 'Fwd Packet Length Mean',
                   'Bwd Packet Length Mean', 'Flow IAT Mean', 'Fwd IAT Mean']
    
    available_features = [f for f in key_features if f in df.columns]
    
    # 创建特征分布图
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.ravel()
    
    for i, feature in enumerate(available_features[:9]):
        ax = axes[i]
        
        # 绘制正常样本、误报和漏报的分布
        normal_data = df[df['Label'] == 'BENIGN'][feature].dropna()
        normal_data = normal_data[np.isfinite(normal_data)]  # 移除无穷值
        
        fp_data = misclassified_df[misclassified_df['error_type'] == 'False Positive'][feature].dropna()
        fp_data = fp_data[np.isfinite(fp_data)]
        
        fn_data = misclassified_df[misclassified_df['error_type'] == 'False Negative'][feature].dropna()
        fn_data = fn_data[np.isfinite(fn_data)]
        
        if len(normal_data) > 0:
            ax.hist(normal_data, bins=50, alpha=0.5, label='Normal (Correct)', color='green', density=True)
        if len(fp_data) > 0:
            ax.hist(fp_data, bins=30, alpha=0.7, label='False Positive', color='red', density=True)
        if len(fn_data) > 0:
            ax.hist(fn_data, bins=30, alpha=0.7, label='False Negative', color='orange', density=True)
        
        ax.set_title(f'{feature}', fontsize=10)
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'error_analysis_feature_distributions.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    logger.info(f"特征分布图已保存: {plot_path}")
    
    return misclassified_df

def analyze_error_patterns(misclassified_df, save_dir):
    """分析误分类模式"""
    logger = logging.getLogger(__name__)
    logger.info("分析误分类模式...")
    
    # 统计不同错误类型的数量
    error_stats = misclassified_df['error_type'].value_counts()
    logger.info(f"误分类统计: {error_stats.to_dict()}")
    
    # 分析误报样本的特征
    fp_samples = misclassified_df[misclassified_df['error_type'] == 'False Positive']
    fn_samples = misclassified_df[misclassified_df['error_type'] == 'False Negative']
    
    # 计算关键统计信息
    analysis = {}
    
    if len(fp_samples) > 0:
        analysis['false_positives'] = {
            'count': len(fp_samples),
            'avg_flow_duration': fp_samples['Flow Duration'].mean(),
            'avg_flow_bytes_s': fp_samples['Flow Bytes/s'].mean(),
            'avg_flow_packets_s': fp_samples['Flow Packets/s'].mean(),
            'avg_fwd_packet_length': fp_samples['Fwd Packet Length Mean'].mean(),
            'avg_bwd_packet_length': fp_samples['Bwd Packet Length Mean'].mean()
        }
    
    if len(fn_samples) > 0:
        analysis['false_negatives'] = {
            'count': len(fn_samples),
            'avg_flow_duration': fn_samples['Flow Duration'].mean(),
            'avg_flow_bytes_s': fn_samples['Flow Bytes/s'].mean(),
            'avg_flow_packets_s': fn_samples['Flow Packets/s'].mean(),
            'avg_fwd_packet_length': fn_samples['Fwd Packet Length Mean'].mean(),
            'avg_bwd_packet_length': fn_samples['Bwd Packet Length Mean'].mean()
    }
    
    # 保存分析结果
    analysis_path = os.path.join(save_dir, 'error_analysis_results.json')
    with open(analysis_path, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    
    logger.info(f"错误分析结果已保存: {analysis_path}")
    
    # 打印详细分析
    logger.info("\n=== 误报分析 (正常流量被误判为攻击) ===")
    if len(fp_samples) > 0:
        logger.info(f"样本数量: {len(fp_samples)}")
        logger.info(f"平均流持续时间: {fp_samples['Flow Duration'].mean():.2f}")
        logger.info(f"平均流字节率: {fp_samples['Flow Bytes/s'].mean():.2f}")
        logger.info(f"平均流数据包率: {fp_samples['Flow Packets/s'].mean():.2f}")
        logger.info(f"平均前向包长度: {fp_samples['Fwd Packet Length Mean'].mean():.2f}")
        logger.info(f"平均后向包长度: {fp_samples['Bwd Packet Length Mean'].mean():.2f}")
    
    logger.info("\n=== 漏报分析 (攻击被误判为正常流量) ===")
    if len(fn_samples) > 0:
        logger.info(f"样本数量: {len(fn_samples)}")
        logger.info(f"平均流持续时间: {fn_samples['Flow Duration'].mean():.2f}")
        logger.info(f"平均流字节率: {fn_samples['Flow Bytes/s'].mean():.2f}")
        logger.info(f"平均流数据包率: {fn_samples['Flow Packets/s'].mean():.2f}")
        logger.info(f"平均前向包长度: {fn_samples['Fwd Packet Length Mean'].mean():.2f}")
        logger.info(f"平均后向包长度: {fn_samples['Bwd Packet Length Mean'].mean():.2f}")
    
    return analysis

def create_probability_analysis_plot(misclassified_df, save_dir):
    """创建预测概率分析图"""
    logger = logging.getLogger(__name__)
    logger.info("创建预测概率分析图...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. 误分类样本的预测概率分布
    ax1 = axes[0, 0]
    fp_probs = misclassified_df[misclassified_df['error_type'] == 'False Positive']['prediction_probability']
    fn_probs = misclassified_df[misclassified_df['error_type'] == 'False Negative']['prediction_probability']
    
    if len(fp_probs) > 0:
        ax1.hist(fp_probs, bins=20, alpha=0.7, label='False Positives', color='red')
    if len(fn_probs) > 0:
        ax1.hist(fn_probs, bins=20, alpha=0.7, label='False Negatives', color='orange')
    
    ax1.set_xlabel('Prediction Probability')
    ax1.set_ylabel('Count')
    ax1.set_title('Prediction Probabilities of Misclassified Samples')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 预测概率vs真实标签
    ax2 = axes[0, 1]
    scatter_colors = ['red' if x == 'False Positive' else 'orange' for x in misclassified_df['error_type']]
    ax2.scatter(range(len(misclassified_df)), misclassified_df['prediction_probability'], 
               c=scatter_colors, alpha=0.6)
    ax2.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Decision Threshold')
    ax2.set_xlabel('Sample Index')
    ax2.set_ylabel('Prediction Probability')
    ax2.set_title('Prediction Probabilities of Misclassified Samples')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 误报样本的预测概率分布
    ax3 = axes[1, 0]
    if len(fp_probs) > 0:
        ax3.hist(fp_probs, bins=20, alpha=0.7, color='red', edgecolor='black')
        ax3.axvline(x=fp_probs.mean(), color='darkred', linestyle='--', 
                   label=f'Mean: {fp_probs.mean():.3f}')
    ax3.set_xlabel('Prediction Probability')
    ax3.set_ylabel('Count')
    ax3.set_title('False Positive Prediction Probabilities')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 漏报样本的预测概率分布
    ax4 = axes[1, 1]
    if len(fn_probs) > 0:
        ax4.hist(fn_probs, bins=20, alpha=0.7, color='orange', edgecolor='black')
        ax4.axvline(x=fn_probs.mean(), color='darkorange', linestyle='--', 
                   label=f'Mean: {fn_probs.mean():.3f}')
    ax4.set_xlabel('Prediction Probability')
    ax4.set_ylabel('Count')
    ax4.set_title('False Negative Prediction Probabilities')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'error_analysis_probability_plots.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    logger.info(f"概率分析图已保存: {plot_path}")

def main():
    """主函数"""
    logger = setup_logging()
    logger.info("开始误分类样本分析...")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 加载模型和预处理器
    model, preprocessor = load_model_and_preprocessor(device)
    
    # 加载测试数据
    logger.info("加载测试数据...")
    df = load_data("./data/raw")
    
    # 分割训练集和测试集
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[LABEL_COL])
    
    # 预处理测试数据
    test_cat, test_num, test_labels = preprocessor.transform(test_df)
    
    # 创建数据加载器
    test_dataset = TabularDataset(test_cat, test_num, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=1024, shuffle=False)
    
    # 获取误分类样本信息
    error_info = get_misclassified_samples(model, test_loader, device, preprocessor)
    
    # 分析特征分布
    misclassified_df = analyze_feature_distributions(
        test_df, 
        error_info['misclassified_indices'],
        error_info['true_labels'],
        error_info['predictions'],
        "./artifacts"
    )
    
    # 添加预测概率
    misclassified_df['prediction_probability'] = error_info['probabilities'][error_info['misclassified_indices']]
    
    # 分析误分类模式
    analysis = analyze_error_patterns(misclassified_df, "./artifacts")
    
    # 创建概率分析图
    create_probability_analysis_plot(misclassified_df, "./artifacts")
    
    logger.info("误分类样本分析完成!")

if __name__ == "__main__":
    main()