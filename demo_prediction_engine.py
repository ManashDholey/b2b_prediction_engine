"""Reproducible B2B revenue forecasting and win-back classification demo."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ARTIFACT = Path(__file__).resolve().parent / 'artifacts/prediction_engine.joblib'
TERRITORIES = ['US-EAST', 'US-WEST', 'US-CENTRAL']
FEATURES = ['recency_days', 'order_count', 'avg_order_value', 'tenure_months',
            'spend_per_order_log', 'US-WEST', 'US-CENTRAL']
STAT_MODELS = ('OLS', 'GLS', 'GLM')


def generate_data(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        'customer_id': [f'C{i:04d}' for i in range(n)],
        'territory': rng.choice(TERRITORIES, n),
        'recency_days': rng.integers(1, 181, n),
        'order_count': rng.poisson(12, n) + 1,
        'avg_order_value': rng.lognormal(6.5, 0.85, n),
        'tenure_months': rng.integers(3, 121, n),
    })
    df['spend_per_order_log'] = np.log1p(df['avg_order_value'])
    aov = df['avg_order_value'].to_numpy()
    mean = aov * (1 + 0.22 * df['order_count'] + 0.012 * df['tenure_months'])
    mean *= np.exp(-df['recency_days'] / 240)
    # Multiplicative gamma noise: positive, skewed, increasing variance.
    df['next_90d_revenue'] = mean * rng.gamma(5, 0.2, n)
    logit = -0.6 + 0.032 * df['recency_days'] - 0.19 * df['order_count']
    logit -= 0.009 * df['tenure_months']
    df['win_back_label'] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return df


def statistical_analysis(df: pd.DataFrame) -> None:
    outliers = np.abs(stats.zscore(df['avg_order_value'])) > 2.5
    t, p = stats.ttest_ind(df.loc[df.win_back_label == 1, 'order_count'],
                          df.loc[df.win_back_label == 0, 'order_count'],
                          equal_var=False)
    print(f'Extreme AOV outliers: {outliers.sum()}')
    print(f'Welch t-test: t={t:.4f}, p={p:.4g}')


def make_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    if not df['territory'].isin(TERRITORIES).all():
        raise ValueError('Unknown territory')
    x = df.copy()
    x['spend_per_order_log'] = np.log1p(x['avg_order_value'])
    for territory in TERRITORIES[1:]:
        x[territory] = (x['territory'] == territory).astype(float)
    return x[features].astype(float)


def train_and_evaluate(df: pd.DataFrame) -> None:
    train, test = train_test_split(df, test_size=0.2, random_state=42,
                                   stratify=df['win_back_label'])
    xtr, xte = (make_features(d, FEATURES) for d in (train, test))
    scaler = StandardScaler()
    ztr, zte = scaler.fit_transform(xtr), scaler.transform(xte)
    str_, ste = (sm.add_constant(z, has_constant='add') for z in (ztr, zte))
    ytr, yte = train.next_90d_revenue.to_numpy(), test.next_90d_revenue.to_numpy()
    ctr, cte = train.win_back_label, test.win_back_label

    ols = sm.OLS(ytr, str_).fit()
    # Auxiliary log-variance regression, using training residuals only.
    vdesign = sm.add_constant(np.log1p(xtr[['avg_order_value']].to_numpy()),
                              has_constant='add')
    variance_fit = sm.OLS(np.log(np.maximum(ols.resid ** 2, 1e-8)), vdesign).fit()
    sigma = np.exp(variance_fit.predict(vdesign))
    sigma = np.maximum(sigma, 1e-8)
    models = {
        'OLS': ols,
        'GLS': sm.GLS(ytr, str_, sigma=sigma).fit(),
        'GLM': sm.GLM(ytr, str_, family=sm.families.Gamma(
            link=sm.families.links.Log())).fit(),
        'LassoCV': LassoCV(cv=5, max_iter=20000, random_state=42).fit(ztr, ytr),
        'ElasticNetCV': ElasticNetCV(cv=5, l1_ratio=[0.1, 0.5, 0.9, 1.0],
                                     max_iter=20000, random_state=42).fit(ztr, ytr),
        'RandomForestRegressor': RandomForestRegressor(n_estimators=150,
            min_samples_leaf=3, random_state=42, n_jobs=-1).fit(xtr, ytr),
        'RandomForestClassifier': RandomForestClassifier(n_estimators=150,
            min_samples_leaf=3, class_weight='balanced', random_state=42,
            n_jobs=-1).fit(xtr, ctr),
    }
    rows = []
    for name, model in models.items():
        if name == 'RandomForestClassifier':
            continue
        design = ste if name in STAT_MODELS else xte if name.startswith('Random') else zte
        pred = model.predict(design)
        rows.append({'Model': name, 'MAE': mean_absolute_error(yte, pred),
                     'RMSE': np.sqrt(mean_squared_error(yte, pred)),
                     'R2': r2_score(yte, pred)})
    print('\nRegression test metrics:')
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    prob = models['RandomForestClassifier'].predict_proba(xte)[:, 1]
    print('\nClassification test metrics (threshold=0.60):')
    print(f'ROC_AUC={roc_auc_score(cte, prob):.3f}, F1={f1_score(cte, prob >= .60):.3f}')
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'scaler': scaler, 'features': FEATURES, 'models': models}, ARTIFACT)
    print(f'\nSaved bundle: {ARTIFACT}')


def predict_new_accounts(new_df: pd.DataFrame) -> pd.DataFrame:
    bundle = joblib.load(ARTIFACT)  # Only load trusted artifacts.
    x = make_features(new_df, bundle['features'])
    z = bundle['scaler'].transform(x)
    s = sm.add_constant(z, has_constant='add')
    result = new_df[['customer_id']].copy()
    for name, model in bundle['models'].items():
        if name == 'RandomForestClassifier':
            result['win_back_probability'] = model.predict_proba(x)[:, 1]
        else:
            design = s if name in STAT_MODELS else x if name.startswith('Random') else z
            result[name] = model.predict(design)
    result['tag'] = np.where(result.win_back_probability >= .60, 'Win-Back', 'Expand')
    return result


def main() -> None:
    df = generate_data()
    statistical_analysis(df)
    train_and_evaluate(df)
    new_accounts = pd.DataFrame([
        ['NEW-001', 'US-EAST', 150, 4, 900, 18],
        ['NEW-002', 'US-WEST', 8, 28, 1800, 72],
        ['NEW-003', 'US-CENTRAL', 65, 12, 650, 36],
    ], columns=['customer_id', 'territory', 'recency_days', 'order_count',
                'avg_order_value', 'tenure_months'])
    print('\nOnline inference (reloaded models):')
    print(predict_new_accounts(new_accounts).to_string(index=False,
          float_format=lambda x: f'{x:.3f}'))
    print('\nInterview talking points:')
    print('1. OLS is an interpretable baseline; feasible GLS handles unequal variance;')
    print('   Gamma GLM models positive, skewed revenue with a log link.')
    print('2. Lasso/Elastic Net regularize coefficients; random forest captures nonlinearities.')
    print('3. Balanced RF classification ranks win-back candidates; persistence separates serving from training.')


if __name__ == '__main__':
    main()
