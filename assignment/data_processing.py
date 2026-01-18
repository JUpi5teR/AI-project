# data_processing.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, PowerTransformer

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_multimodal_data():
    """【创新1】加载多模态数据（本地理化数据+模拟人工品鉴评分）"""
    # 读取本地根目录下的 winequality-red.csv 文件
    file_path = "winequality-red.csv"  # 根目录路径
    df_base = pd.read_csv(file_path, sep=",")  # 指定分隔符为;

    # 模拟人工品鉴评分（多模态数据创新点保留）
    np.random.seed(42)
    taste_score = np.random.uniform(1, 10, len(df_base))
    aroma_score = np.random.uniform(1, 10, len(df_base))
    color_score = np.random.uniform(1, 10, len(df_base))
    df_taste = pd.DataFrame({
        'taste_score': taste_score,
        'aroma_score': aroma_score,
        'color_score': color_score
    })

    # 多模态数据融合
    df = pd.concat([df_base, df_taste], axis=1)
    print(f"多模态数据加载完成，形状：{df.shape}（理化12列+品鉴3列）")
    return df


def robust_data_exploration(df):
    """【创新2】增强版探索：分布检验+异常值可视化+领域特征分析"""
    print("\n===== 1. 数据基本信息 =====")
    print(df.info())

    print("\n===== 2. 统计描述（鲁棒性指标：中位数+四分位） =====")
    print(df.describe(percentiles=[0.25, 0.5, 0.75, 0.95]))

    # 目标变量分布检验
    print("\n===== 3. 目标变量分布检验 =====")
    stat, p_value = stats.normaltest(df['quality'])
    print(f"正态性检验统计量：{stat:.4f}，p值：{p_value:.4f}")
    print(f"质量评分是否符合正态分布：{'是' if p_value > 0.05 else '否'}")

    # 可视化1：质量分布+品鉴评分关联
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    sns.countplot(x='quality', data=df, ax=ax1)
    ax1.set_title('红酒质量评分分布')
    sns.boxplot(x='quality', y='taste_score', data=df, ax=ax2)
    ax2.set_title('不同质量评分的口感分布')
    plt.tight_layout()
    plt.savefig('multimodal_quality_dist.png')
    plt.show()

    # 可视化2：异常值检测
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    axes = axes.flatten()
    numeric_cols = df.select_dtypes(include=np.number).columns
    for i, col in enumerate(numeric_cols[:12]):
        sns.boxplot(y=col, data=df, ax=axes[i])
        # 计算异常值比例
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        outlier_ratio = len(df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)]) / len(df) * 100
        axes[i].set_title(f'{col}\n异常值比例：{outlier_ratio:.2f}%')
    plt.tight_layout()
    plt.savefig('outlier_detection.png')
    plt.show()

    # 可视化3：多模态特征相关性
    corr = df.corr()
    plt.figure(figsize=(15, 12))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('多模态特征相关性热力图（理化+品鉴）')
    plt.savefig('multimodal_corr.png')
    plt.show()


def domain_feature_engineering(df):
    """【创新3】领域特征工程（红酒行业定制特征）"""
    # 1. 酸度平衡特征
    df['acidity_balance'] = df['fixed acidity'] / (df['volatile acidity'] + 1e-6)
    # 2. 风味浓度特征
    df['flavor_concentration'] = df['total sulfur dioxide'] / (df['free sulfur dioxide'] + 1e-6)
    # 3. 综合品鉴评分
    df['comprehensive_taste'] = df['taste_score'] * 0.5 + df['aroma_score'] * 0.3 + df['color_score'] * 0.2
    # 4. 酒精度-密度比
    df['alcohol_density_ratio'] = df['alcohol'] / df['density']

    print("\n===== 领域特征工程完成 =====")
    print(f"新增特征：{['acidity_balance', 'flavor_concentration', 'comprehensive_taste', 'alcohol_density_ratio']}")
    return df


def robust_preprocessing(df):
    """【创新4】鲁棒性预处理（异常值处理+分布校正+分层划分）"""
    # 1. 异常值处理（低版本兼容：手动中位数填充，替代RobustImputer）
    numeric_cols = df.select_dtypes(include=np.number).columns
    # 红酒数据集无缺失值，此步骤仅做鲁棒性兼容
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()  # 中位数填充，抗异常值
            df[col] = df[col].fillna(median_val)

    # 2. 分布校正（PowerTransformer处理非正态特征）
    pt = PowerTransformer(method='yeo-johnson')
    # 排除目标变量和品鉴评分
    feat_cols = [col for col in numeric_cols if col not in ['quality', 'taste_score', 'aroma_score', 'color_score']]
    df[feat_cols] = pt.fit_transform(df[feat_cols])

    # 3. 划分特征和目标
    X = df.drop('quality', axis=1)
    y = df['quality']

    # 4. 分层划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # 5. 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n===== 鲁棒性预处理完成 =====")
    print(f"训练集形状：{X_train_scaled.shape}，测试集形状：{X_test_scaled.shape}")
    return X_train, X_train_scaled, X_test, X_test_scaled, y_train, y_test, scaler, pt


# 数据层面主函数
def data_pipeline():
    df = load_multimodal_data()
    robust_data_exploration(df)
    df = domain_feature_engineering(df)
    X_train, X_train_scaled, X_test, X_test_scaled, y_train, y_test, scaler, pt = robust_preprocessing(df)
    return df, X_train, X_train_scaled, X_test, X_test_scaled, y_train, y_test, scaler, pt