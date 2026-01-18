# evaluation.py
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def ordinal_loss(y_true, y_pred):
    """有序损失函数：对相邻评分误差惩罚轻，非相邻惩罚重"""
    error = np.abs(y_true - y_pred)
    # 惩罚系数：误差1（相邻）→1，误差2→2.5，误差≥3→5
    penalty = np.where(error==1, 1, np.where(error==2, 2.5, 5))
    return np.mean(error * penalty)

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# 【创新8】分层误差归因分析
def stratified_error_analysis(y_test, y_pred, X_test, df):
    """按质量评分分层分析预测误差"""
    error_df = pd.DataFrame({
        'true_quality': y_test,
        'pred_quality': y_pred,
        'error': np.abs(y_test - y_pred),
        'alcohol': X_test['alcohol'].values,
        'comprehensive_taste': X_test['comprehensive_taste'].values
    })

    # 按真实质量分组计算误差
    error_by_quality = error_df.groupby('true_quality')['error'].agg(['mean', 'std', 'max']).round(4)
    print("\n===== 分层误差分析 =====")
    print(error_by_quality)

    # 可视化1：分层误差分布
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='true_quality', y='error', data=error_df)
    plt.title('不同质量评分的预测误差分布')
    plt.xlabel('真实质量评分')
    plt.ylabel('绝对误差')
    plt.savefig('stratified_error.png')
    plt.show()

    # 可视化2：误差与核心特征的关系
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    sns.scatterplot(x='alcohol', y='error', hue='true_quality', data=error_df, ax=ax1)
    ax1.set_title('酒精度与预测误差的关系')
    sns.scatterplot(x='comprehensive_taste', y='error', hue='true_quality', data=error_df, ax=ax2)
    ax2.set_title('综合品鉴评分与预测误差的关系')
    plt.tight_layout()
    plt.savefig('error_feature_relation.png')
    plt.show()

    return error_df


def feature_interaction_analysis(model, X_train, feature_names, df):  # 新增df参数
    """分析核心特征的交互效应（以GBR为例）"""
    # 提取特征重要性
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'named_estimators_'):
        # Stacking模型取GBR的重要性（替换xgb为gbr）
        importances = model.named_estimators_['gbr'].feature_importances_
    else:
        print("无法提取特征重要性")
        return

    # 核心特征筛选（Top10）
    top_features = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(10)

    print("\n===== Top10特征重要性 =====")
    print(top_features)

    # 可视化1：Top10特征重要性
    plt.figure(figsize=(12, 6))
    sns.barplot(x='importance', y='feature', data=top_features)
    plt.title('核心特征重要性排名（含领域特征）')
    plt.savefig('top_feature_importance.png')
    plt.show()

    # 可视化2：核心特征交互效应（酒精度×综合品鉴评分）
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x='alcohol',
        y='comprehensive_taste',
        hue='quality',
        size='acidity_balance',
        data=df,
        palette='viridis',
        alpha=0.7
    )
    plt.title('核心特征交互效应：酒精度×综合品鉴评分（颜色=质量，大小=酸度平衡）')
    plt.savefig('feature_interaction.png')
    plt.show()


# 【创新10】业务落地建议生成
def business_recommendation(error_df, df):
    """基于分析结果生成红酒品质优化建议"""
    print("\n===== 业务落地建议 =====")
    # 1. 低质量红酒优化（质量≤4）
    low_quality = df[df['quality'] <= 4]
    print("1. 低质量红酒优化建议：")
    print(
        f"   - 酒精度提升至≥{low_quality['alcohol'].quantile(0.75):.2f}（当前均值：{low_quality['alcohol'].mean():.2f}）")
    print(
        f"   - 挥发性酸度控制在≤{low_quality['volatile acidity'].quantile(0.25):.2f}（当前均值：{low_quality['volatile acidity'].mean():.2f}）")

    # 2. 中等质量红酒提优（质量=5-6）
    mid_quality = df[df['quality'].between(5, 6)]
    print("2. 中等质量红酒提优建议：")
    print(f"   - 综合品鉴评分提升至≥{mid_quality['comprehensive_taste'].quantile(0.75):.2f}（重点优化香气评分）")
    print(
        f"   - 酸度平衡控制在{mid_quality['acidity_balance'].quantile(0.5):.2f}±0.5（当前中位数：{mid_quality['acidity_balance'].median():.2f}）")

    # 3. 模型应用建议
    print("3. 模型落地建议：")
    print("   - 生产端：用模型预测批次品质，提前筛选高风险批次优化工艺")
    print("   - 销售端：基于品鉴特征制定差异化定价策略（口感评分高的产品溢价10%-15%）")


# 基础评估函数
def evaluate_model(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    # 现在可以正常调用ordinal_loss
    ord_loss = ordinal_loss(y_true, y_pred)

    print(f"\n===== {model_name} 评估结果 =====")
    print(f"平均绝对误差（MAE）：{mae:.4f}")
    print(f"均方根误差（RMSE）：{rmse:.4f}")
    print(f"决定系数（R²）：{r2:.4f}")
    print(f"定制有序损失：{ord_loss:.4f}")

    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'ordinal_loss': ord_loss}


# 分析层面主函数
def evaluation_pipeline(lr_model, gbr_best, stacking_model, X_test, X_test_scaled, y_test, df):
    # 1. 各模型预测
    y_pred_lr = lr_model.predict(X_test_scaled)
    y_pred_gbr = gbr_best.predict(X_test)  # 替换xgb为gbr
    y_pred_stack = stacking_model.predict(X_test)

    # 2. 模型评估
    lr_metrics = evaluate_model("线性回归", y_test, y_pred_lr)
    gbr_metrics = evaluate_model("调优GBR", y_test, y_pred_gbr)  # 替换xgb为gbr
    stack_metrics = evaluate_model("Stacking融合模型", y_test, y_pred_stack)

    # 3. 分层误差分析（最优模型：Stacking）
    error_df = stratified_error_analysis(y_test, y_pred_stack, X_test, df)

    # 4. 特征交互分析
    feature_names = df.drop('quality', axis=1).columns
    feature_interaction_analysis(stacking_model, X_test, feature_names, df)  # 补充df参数

    # 5. 业务落地建议
    business_recommendation(error_df, df)

    # 6. 模型对比可视化
    metrics_df = pd.DataFrame({
        'model': ['线性回归', '调优GBR', 'Stacking融合'],  # 替换xgb为gbr
        'MAE': [lr_metrics['mae'], gbr_metrics['mae'], stack_metrics['mae']],
        'RMSE': [lr_metrics['rmse'], gbr_metrics['rmse'], stack_metrics['rmse']],
        'R²': [lr_metrics['r2'], gbr_metrics['r2'], stack_metrics['r2']]
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    # MAE/RMSE对比
    metrics_df.melt(id_vars='model', value_vars=['MAE', 'RMSE']).pipe(
        sns.barplot, x='model', y='value', hue='variable', ax=ax1
    )
    ax1.set_title('模型误差指标对比')
    # R²对比
    sns.barplot(x='model', y='R²', data=metrics_df, ax=ax2)
    ax2.set_title('模型R²对比')
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    plt.show()

    return stack_metrics