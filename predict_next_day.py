import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datetime import datetime
from preprocess import StockDataPreprocessor


# ======================================
# 核心预测函数
# ======================================
def predict_next_trading_day(model, preprocessor: StockDataPreprocessor, recent_data_df, target_col='close', seq_len=30,
                             n_samples=200):
    """预测下一个交易日收盘价"""
    model.eval()

    print("🔧 预测 - 确保特征顺序一致")

    # 1. 应用特征工程 - 修复：添加verbose=False参数
    df_with_features = preprocessor._create_features(recent_data_df.copy(), verbose=False)

    print(f"   预测特征数: {len(df_with_features.columns)}")
    print(f"   训练特征数: {len(preprocessor.feature_cols)}")

    # 2. 确保特征顺序与训练时一致
    if hasattr(preprocessor, 'feature_cols') and preprocessor.feature_cols is not None:
        print("   检查特征顺序...")

        # 检查是否所有训练特征都存在
        missing_features = [f for f in preprocessor.feature_cols if f not in df_with_features.columns]
        extra_features = [f for f in df_with_features.columns if f not in preprocessor.feature_cols]

        if missing_features:
            print(f"   ⚠️ 缺失特征: {missing_features}")
            # 添加缺失特征
            for feat in missing_features:
                df_with_features[feat] = 0.0

        if extra_features:
            print(f"   ⚠️ 多余特征: {extra_features}")
            # 删除多余特征
            df_with_features = df_with_features.drop(columns=extra_features)

        # 重新排序以匹配训练顺序
        df_with_features = df_with_features[preprocessor.feature_cols]
        print(f"   ✅ 特征重排序完成")

    # 3. 标准化
    print("   标准化...")

    try:
        scaled_data = preprocessor.scaler.transform(df_with_features)
        print(f"   ✅ 标准化成功，形状: {scaled_data.shape}")
    except Exception as e:
        print(f"❌ 标准化失败: {e}")

        # 诊断
        print(f"   诊断信息:")
        print(f"     df_with_features形状: {df_with_features.shape}")
        print(f"     df_with_features列: {df_with_features.columns.tolist()}")

        if hasattr(preprocessor.scaler, 'n_features_in_'):
            print(f"     Scaler期望特征数: {preprocessor.scaler.n_features_in_}")

        raise

    # 创建输入序列
    X_input = scaled_data[-seq_len:, :].reshape(1, seq_len, -1)

    # 预测
    device = next(model.parameters()).device
    X_tensor = torch.FloatTensor(X_input).to(device)

    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred_scaled = model(X_tensor, sample=True).cpu().numpy()
            predictions.append(pred_scaled)

    predictions = np.array(predictions)
    pred_mean_scaled = np.mean(predictions, axis=0).item()
    pred_std_scaled = np.std(predictions, axis=0).item()

    # 反标准化
    target_idx = preprocessor.feature_cols.index(target_col)
    pred_mean_array = np.zeros((1, len(preprocessor.feature_cols)))
    pred_std_array = np.zeros((1, len(preprocessor.feature_cols)))
    pred_mean_array[0, target_idx] = pred_mean_scaled
    pred_std_array[0, target_idx] = pred_std_scaled

    pred_mean_original = preprocessor.scaler.inverse_transform(pred_mean_array)[0, target_idx]
    pred_std_original = pred_std_array[0, target_idx] / preprocessor.scaler.scale_[target_idx]

    # 计算统计量
    latest_price = recent_data_df[target_col].iloc[-1]
    day_before_price = recent_data_df[target_col].iloc[-2] if len(recent_data_df) > 1 else latest_price

    prediction_dict = {
        'time': datetime.now().date(),
        'newest price': latest_price,
        'predict price': pred_mean_original,
        'predict change': pred_mean_original - latest_price,
        '预测涨跌幅%': ((pred_mean_original - latest_price) / latest_price) * 100,
        'predict uncertainty': pred_std_original,
        '95% belief_low': pred_mean_original - 1.96 * pred_std_original,
        '95% belief_high': pred_mean_original + 1.96 * pred_std_original,
        '区间宽度': 2 * 1.96 * pred_std_original,
        '相对区间宽度%': (2 * 1.96 * pred_std_original / pred_mean_original) * 100,
        '预测置信度': 1.0 - min(pred_std_original / abs(pred_mean_original - latest_price)
                                if pred_mean_original != latest_price else 1.0, 1.0),
        '昨日涨跌幅%': ((latest_price - day_before_price) / day_before_price) * 100,
        '采样次数': n_samples
    }

    return prediction_dict


def format_prediction_report(prediction_dict, stock_name="股票"):
    """格式化预测报告"""
    report = f"""
{'=' * 60}
{stock_name} 下一个交易日预测报告
{'=' * 60}

📅 预测信息:
    预测日期: {prediction_dict['time']}
    最新实际价格: ¥{prediction_dict['newest price']:.2f}
    昨日涨跌幅: {prediction_dict['昨日涨跌幅%']:+.2f}%

📈 预测结果:
    预测价格: ¥{prediction_dict['predict price']:.2f}
    预测变化: {prediction_dict['predict change']:+.4f} ({prediction_dict['预测涨跌幅%']:+.2f}%)
    预测不确定性: ±{prediction_dict['predict uncertainty']:.4f}

🎯 置信区间 (95%):
    下限: ¥{prediction_dict['95% belief_low']:.2f}
    上限: ¥{prediction_dict['95% belief_high']:.2f}
    区间宽度: ¥{prediction_dict['区间宽度']:.2f} ({prediction_dict['相对区间宽度%']:.1f}%)

📊 预测质量:
    预测置信度: {prediction_dict['预测置信度'] * 100:.1f}%
    采样次数: {prediction_dict['采样次数']}
"""

    # 交易建议
    pred_change = prediction_dict['预测涨跌幅%']
    confidence = prediction_dict['预测置信度']

    report += f"""
{'=' * 60}
交易建议:
"""

    if confidence > 0.8 and pred_change > 1.5:
        report += "     强烈买入信号 (高置信度看涨，预期涨幅>1.5%)"
    elif confidence > 0.8 and pred_change > 0.5:
        report += "     买入信号 (高置信度温和看涨)"
    elif confidence > 0.8 and pred_change < -1.5:
        report += "     强烈卖出信号 (高置信度看跌，预期跌幅>1.5%)"
    elif confidence > 0.8 and pred_change < -0.5:
        report += "     卖出信号 (高置信度温和看跌)"
    elif confidence > 0.6:
        report += "     持有观望 (中等置信度)"
    else:
        report += "    ️  建议空仓观望 (低置信度，市场不确定性高)"

    report += f"\n{'=' * 60}"
    return report


def visualize_prediction(prediction_dict, recent_prices, stock_name="股票"):
    """可视化预测结果"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 近期走势
    ax = axes[0, 0]
    recent_dates = recent_prices.index[-20:] if len(recent_prices) >= 20 else recent_prices.index
    recent_values = recent_prices.values[-20:] if len(recent_prices) >= 20 else recent_prices.values

    ax.plot(recent_dates, recent_values, 'b-', linewidth=2, label='recent price')
    ax.scatter([recent_dates[-1]], [recent_values[-1]], color='red', s=100,
               zorder=5, label='newest price')

    # 添加预测点
    if isinstance(recent_dates[0], (pd.Timestamp, datetime)):
        next_date = recent_dates[-1] + pd.Timedelta(days=1)
    else:
        next_date = len(recent_dates)

    ax.scatter([next_date], [prediction_dict['predict price']], color='green', s=150,
               marker='*', zorder=6, label='predict price')

    ax.errorbar([next_date], [prediction_dict['predict price']],
                yerr=[[prediction_dict['predict price'] - prediction_dict['95% belief_low']],
                      [prediction_dict['95% belief_high'] - prediction_dict['predict price']]],
                color='green', capsize=10, capthick=2, elinewidth=2,
                label='95% belief')

    ax.set_xlabel('time')
    ax.set_ylabel('price')
    ax.set_title(f'{stock_name} - recent price predict')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12, top=0.95, left=0.08, right=0.95)
    if isinstance(recent_dates[0], (pd.Timestamp, datetime)):
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    # 2. 预测分布
    ax = axes[0, 1]
    from scipy.stats import norm
    x = np.linspace(prediction_dict['95% belief_low'] * 0.9,
                    prediction_dict['95% belief_high'] * 1.1, 1000)
    pdf = norm.pdf(x, prediction_dict['predict price'], prediction_dict['predict uncertainty'])

    ax.plot(x, pdf, 'b-', linewidth=2)
    ax.fill_between(x, pdf, alpha=0.3, color='blue')
    ax.axvline(x=prediction_dict['predict price'], color='red', linestyle='--',
               label=f"predict: {prediction_dict['predict price']:.2f}")
    ax.axvline(x=prediction_dict['newest price'], color='green', linestyle='--',
               label=f"now: {prediction_dict['newest price']:.2f}")
    mask = (x >= prediction_dict['95% belief_low']) & (x <= prediction_dict['95% belief_high'])
    ax.fill_between(x[mask], pdf[mask], alpha=0.5, color='orange', label="95% belief")

    ax.set_xlabel('price')
    ax.set_ylabel('probability attribution')
    ax.set_title('predict price attribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. 预测摘要
    ax = axes[1, 0]
    ax.axis('off')
    summary_text = f"""
    predict abstract:

    latest price: ¥{prediction_dict['newest price']:.2f}
    predict price: ¥{prediction_dict['predict price']:.2f}
    predict change %: {prediction_dict['预测涨跌幅%']:+.2f}%

    uncertainty: ±{prediction_dict['predict uncertainty']:.4f}
    belief width: {prediction_dict['相对区间宽度%']:.1f}%
    predict belief: {prediction_dict['预测置信度'] * 100:.1f}%
    """
    ax.text(0.1, 0.5, summary_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # 4. 交易信号
    ax = axes[1, 1]
    ax.axis('off')

    pred_change = prediction_dict['预测涨跌幅%']
    confidence = prediction_dict['预测置信度']
    direction = "bullish" if pred_change > 0 else "bearish"

    if confidence > 0.8 and abs(pred_change) > 1.5:
        signal = f"strongly {direction}"
        color = 'lightgreen'
    elif confidence > 0.7 and abs(pred_change) > 0.8:
        signal = f" {direction}"
        color = 'lightblue'
    elif confidence > 0.6:
        signal = "wait"
        color = 'wheat'
    else:
        signal = "sell"
        color = 'lightgray'

    signal_text = f"""
    trade signal:

    {signal}

    signal intension: {confidence * 100:.0f}%
    predict direction: {direction}
    predict ranging: {abs(pred_change):.1f}%

    advice:
    {signal}
    """

    ax.text(0.1, 0.5, signal_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))

    plt.suptitle(f'{stock_name} - next trade day price predict', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()