import os
import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime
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
    log_filename = f"error_analysis_simple_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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

def get_misclassified_samples(model, test_loader, device):
    """获取误分类样本"""
    logger = logging.getLogger(__name__)
    logger.info("开始分析误分类样本...")
    
    model.eval()
    all_predictions = []
    all_probabilities = []
    all_labels = []
    all_indices = []
    
    sample_idx = 0
    with torch.no_grad():
        for batch_idx, (categorical_data, numerical_data, labels) in enumerate(test_loader):
            categorical_data = categorical_data.to(device)
            numerical_data = numerical_data.to(device)
            labels = labels.to(device)
            
            outputs = model(categorical_data, numerical_data)
            probabilities = torch.sigmoid(outputs).squeeze()
            predictions = (probabilities > 0.5).long()
            
            batch_size = len(labels)
            batch_indices = list(range(sample_idx, sample_idx + batch_size))
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_indices.extend(batch_indices)
            
            sample_idx += batch_size
    
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_labels = np.array(all_labels)
    all_indices = np.array(all_indices)
    
    # 找出误分类样本
    misclassified_mask = all_predictions != all_labels
    misclassified_indices = all_indices[misclassified_mask]
    
    logger.info(f"总误分类样本数: {len(misclassified_indices)}")
    
    # 分析误分类类型
    false_positives = all_indices[(all_predictions == 1) & (all_labels == 0)]  # 正常流量被误判为攻击
    false_negatives = all_indices[(all_predictions == 0) & (all_labels == 1)]  # 攻击被误判为正常
    
    logger.info(f"误报 (正常→攻击): {len(false_positives)} 个")
    logger.info(f"漏报 (攻击→正常): {len(false_negatives)} 个")
    
    return {
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'true_labels': all_labels,
        'all_indices': all_indices,
        'misclassified_indices': misclassified_indices,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }

def analyze_misclassified_samples(df, error_info, save_dir):
    """分析误分类样本的特征"""
    logger = logging.getLogger(__name__)
    logger.info("分析误分类样本的特征...")
    
    # 获取误分类样本
    misclassified_df = df.iloc[error_info['misclassified_indices']].copy()
    misclassified_df['predicted_label'] = error_info['predictions'][error_info['misclassified_indices']]
    misclassified_df['true_label_binary'] = error_info['true_labels'][error_info['misclassified_indices']]
    misclassified_df['prediction_probability'] = error_info['probabilities'][error_info['misclassified_indices']]
    
    # 创建错误类型标签
    def get_error_type(row):
        if row['true_label_binary'] == 0 and row['predicted_label'] == 1:
            return 'False Positive'
        elif row['true_label_binary'] == 1 and row['predicted_label'] == 0:
            return 'False Negative'
        else:
            return 'Correct'
    
    misclassified_df['error_type'] = misclassified_df.apply(get_error_type, axis=1)
    
    # 分析误报样本
    fp_samples = misclassified_df[misclassified_df['error_type'] == 'False Positive']
    fn_samples = misclassified_df[misclassified_df['error_type'] == 'False Negative']
    
    logger.info(f"\n=== 误报分析 (正常流量被误判为攻击) ===")
    if len(fp_samples) > 0:
        logger.info(f"样本数量: {len(fp_samples)}")
        
        # 分析关键特征
        key_features = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 
                       'Flow Bytes/s', 'Flow Packets/s', 'Fwd Packet Length Mean',
                       'Bwd Packet Length Mean', 'Flow IAT Mean', 'Fwd IAT Mean']
        
        available_features = [f for f in key_features if f in df.columns]
        
        for feature in available_features[:5]:  # 只分析前5个特征
            if feature in fp_samples.columns:
                # 移除无穷值和异常值
                fp_feature_data = fp_samples[feature].replace([np.inf, -np.inf], np.nan).dropna()
                if len(fp_feature_data) > 0:
                    logger.info(f"{feature}:")
                    logger.info(f"  平均值: {fp_feature_data.mean():.2f}")
                    logger.info(f"  中位数: {fp_feature_data.median():.2f}")
                    logger.info(f"  标准差: {fp_feature_data.std():.2f}")
                    logger.info(f"  最小值: {fp_feature_data.min():.2f}")
                    logger.info(f"  最大值: {fp_feature_data.max():.2f}")
        
        # 分析预测概率分布
        fp_probs = fp_samples['prediction_probability']
        logger.info(f"预测概率统计:")
        logger.info(f"  平均值: {fp_probs.mean():.4f}")
        logger.info(f"  中位数: {fp_probs.median():.4f}")
        logger.info(f"  最小值: {fp_probs.min():.4f}")
        logger.info(f"  最大值: {fp_probs.max():.4f}")
        logger.info(f"  接近决策边界的样本(0.45-0.55): {len(fp_probs[(fp_probs >= 0.45) & (fp_probs <= 0.55)])}")
    
    logger.info(f"\n=== 漏报分析 (攻击被误判为正常流量) ===")
    if len(fn_samples) > 0:
        logger.info(f"样本数量: {len(fn_samples)}")
        
        for feature in available_features[:5]:  # 只分析前5个特征
            if feature in fn_samples.columns:
                # 移除无穷值和异常值
                fn_feature_data = fn_samples[feature].replace([np.inf, -np.inf], np.nan).dropna()
                if len(fn_feature_data) > 0:
                    logger.info(f"{feature}:")
                    logger.info(f"  平均值: {fn_feature_data.mean():.2f}")
                    logger.info(f"  中位数: {fn_feature_data.median():.2f}")
                    logger.info(f"  标准差: {fn_feature_data.std():.2f}")
                    logger.info(f"  最小值: {fn_feature_data.min():.2f}")
                    logger.info(f"  最大值: {fn_feature_data.max():.2f}")
        
        # 分析预测概率分布
        fn_probs = fn_samples['prediction_probability']
        logger.info(f"预测概率统计:")
        logger.info(f"  平均值: {fn_probs.mean():.4f}")
        logger.info(f"  中位数: {fn_probs.median():.4f}")
        logger.info(f"  最小值: {fn_probs.min():.4f}")
        logger.info(f"  最大值: {fn_probs.max():.4f}")
        logger.info(f"  接近决策边界的样本(0.45-0.55): {len(fn_probs[(fn_probs >= 0.45) & (fn_probs <= 0.55)])}")
    
    # 保存误分类样本数据
    misclassified_sample_path = os.path.join(save_dir, 'misclassified_samples.csv')
    misclassified_df.to_csv(misclassified_sample_path, index=False)
    logger.info(f"误分类样本数据已保存: {misclassified_sample_path}")
    
    return misclassified_df

def generate_error_insights(misclassified_df, save_dir):
    """生成错误洞察报告"""
    logger = logging.getLogger(__name__)
    logger.info("生成错误洞察报告...")
    
    fp_samples = misclassified_df[misclassified_df['error_type'] == 'False Positive']
    fn_samples = misclassified_df[misclassified_df['error_type'] == 'False Negative']
    
    insights = {
        'timestamp': datetime.now().isoformat(),
        'total_misclassified': len(misclassified_df),
        'false_positives': len(fp_samples),
        'false_negatives': len(fn_samples),
        'false_positive_rate': len(fp_samples) / len(misclassified_df) if len(misclassified_df) > 0 else 0,
        'false_negative_rate': len(fn_samples) / len(misclassified_df) if len(misclassified_df) > 0 else 0,
        'key_findings': []
    }
    
    # 误报洞察
    if len(fp_samples) > 0:
        fp_near_boundary = len(fp_samples[(fp_samples['prediction_probability'] >= 0.45) & 
                                        (fp_samples['prediction_probability'] <= 0.55)])
        
        insights['key_findings'].append({
            'type': 'false_positive',
            'count': len(fp_samples),
            'near_decision_boundary': int(fp_near_boundary),
            'percentage_near_boundary': float((fp_near_boundary / len(fp_samples)) * 100),
            'avg_probability': float(fp_samples['prediction_probability'].mean()),
            'suggestion': f"有{fp_near_boundary}个误报样本(占{fp_near_boundary/len(fp_samples)*100:.1f}%)接近决策边界，考虑调整阈值或增强特征"
        })
    
    # 漏报洞察
    if len(fn_samples) > 0:
        fn_near_boundary = len(fn_samples[(fn_samples['prediction_probability'] >= 0.45) & 
                                        (fn_samples['prediction_probability'] <= 0.55)])
        
        insights['key_findings'].append({
            'type': 'false_negative',
            'count': len(fn_samples),
            'near_decision_boundary': int(fn_near_boundary),
            'percentage_near_boundary': float((fn_near_boundary / len(fn_samples)) * 100),
            'avg_probability': float(fn_samples['prediction_probability'].mean()),
            'suggestion': f"有{fn_near_boundary}个漏报样本(占{fn_near_boundary/len(fn_samples)*100:.1f}%)接近决策边界，这些可能是难以区分的边缘案例"
        })
    
    # 保存洞察报告
    insights_path = os.path.join(save_dir, 'error_insights.json')
    with open(insights_path, 'w', encoding='utf-8') as f:
        json.dump(insights, f, indent=2, ensure_ascii=False)
    
    logger.info(f"错误洞察报告已保存: {insights_path}")
    
    # 打印总结
    logger.info("\n=== 错误分析总结 ===")
    logger.info(f"总误分类数: {insights['total_misclassified']}")
    logger.info(f"误报: {insights['false_positives']} ({insights['false_positive_rate']*100:.1f}%)")
    logger.info(f"漏报: {insights['false_negatives']} ({insights['false_negative_rate']*100:.1f}%)")
    
    for finding in insights['key_findings']:
        logger.info(f"\n{finding['type']}:")
        logger.info(f"  {finding['suggestion']}")
    
    return insights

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
    error_info = get_misclassified_samples(model, test_loader, device)
    
    # 分析误分类样本
    misclassified_df = analyze_misclassified_samples(test_df, error_info, "./artifacts")
    
    # 生成错误洞察
    insights = generate_error_insights(misclassified_df, "./artifacts")
    
    logger.info("误分类样本分析完成!")

if __name__ == "__main__":
    main()