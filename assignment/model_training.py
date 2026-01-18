# model_training.py
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, StackingRegressor, \
    GradientBoostingRegressor  # 用GBR替代XGBoost（避免安装问题）
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error


# 【创新5】定制化损失函数（适配有序分类的回归任务）
def ordinal_loss(y_true, y_pred):
    """有序损失函数：对相邻评分误差惩罚轻，非相邻惩罚重"""
    error = np.abs(y_true - y_pred)
    # 惩罚系数：误差1（相邻）→1，误差2→2.5，误差≥3→5
    penalty = np.where(error == 1, 1, np.where(error == 2, 2.5, 5))
    return np.mean(error * penalty)


# 【创新6】AutoML超参数调优（改用GBR+单线程+简化网格）
def auto_tune_gbr(X_train, y_train):
    """梯度提升回归（GBR）超参数自动调优（适配中文路径）"""
    # 简化超参数网格：减少调优时间，避免并行错误
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.1],
        'subsample': [0.8, 0.9]
    }
    gbr_model = GradientBoostingRegressor(random_state=42)
    grid_search = GridSearchCV(
        estimator=gbr_model,
        param_grid=param_grid,
        cv=3,  # 简化为3折交叉验证（加快速度）
        scoring='neg_mean_squared_error',
        n_jobs=1,  # 关键：禁用并行，解决中文路径编码错误
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    print("\n===== GBR调优结果 =====")
    print(f"最优参数：{grid_search.best_params_}")
    print(f"最优交叉验证分数：{-grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


# 【创新7】模型融合（Stacking）
def stacking_ensemble(X_train, y_train):
    """Stacking融合模型：基模型（GBR+随机森林）+元模型（线性回归）"""
    # 基模型
    base_models = [
        ('gbr', auto_tune_gbr(X_train, y_train)),  # 用GBR替代XGBoost（无需安装额外库）
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42))  # 简化随机森林参数
    ]
    # 元模型
    meta_model = LinearRegression()
    # Stacking融合
    stacking_model = StackingRegressor(
        estimators=base_models,
        final_estimator=meta_model,
        cv=3,  # 简化3折
        n_jobs=1  # 单线程
    )
    # 训练融合模型
    stacking_model.fit(X_train, y_train)

    # 交叉验证评估融合模型
    cv_scores = cross_val_score(stacking_model, X_train, y_train, cv=3, scoring='r2', n_jobs=1)
    print("\n===== Stacking融合模型交叉验证 =====")
    print(f"3折R²均值：{cv_scores.mean():.4f}，标准差：{cv_scores.std():.4f}")
    return stacking_model


# 方法层面主函数
def model_pipeline(X_train, X_train_scaled, y_train):
    # 1. 基础模型（线性回归）
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)

    # 2. 调优后的GBR（替代XGBoost）
    gbr_best = auto_tune_gbr(X_train, y_train)

    # 3. Stacking融合模型
    stacking_model = stacking_ensemble(X_train, y_train)

    return lr_model, gbr_best, stacking_model