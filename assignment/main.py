# main.py
from data_processing import data_pipeline
from model_training import model_pipeline
from evaluation import evaluation_pipeline


# main.py
def main():
    """高阶版红酒质量分析项目主流程"""
    print("===== 高阶版红酒质量分析项目启动 =====")

    # 1. 数据层面
    df, X_train, X_train_scaled, X_test, X_test_scaled, y_train, y_test, scaler, pt = data_pipeline()

    # 2. 方法层面（返回的是lr_model, gbr_best, stacking_model）
    lr_model, gbr_best, stacking_model = model_pipeline(X_train, X_train_scaled, y_train)

    # 3. 分析层面（将xgb_best改为gbr_best）
    best_metrics = evaluation_pipeline(lr_model, gbr_best, stacking_model, X_test, X_test_scaled, y_test, df)

    print("\n===== 项目完成 =====")
    print(f"最优模型（Stacking）核心指标：R²={best_metrics['r2']:.4f}，定制有序损失={best_metrics['ordinal_loss']:.4f}")

if __name__ == "__main__":
    main()