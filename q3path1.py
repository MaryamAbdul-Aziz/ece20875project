import pandas
import numpy as np
from sklearn.mixture import GaussianMixture 
from sklearn.preprocessing import StandardScaler

dataset_1 = pandas.read_csv('behavior-performance.tsv', sep='\t')
everything_features = ['fracSpent', 'fracComp', 'fracPlayed', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs', 's']
behavior_features = ['fracSpent', 'fracComp', 'fracPlayed', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs']

video_data = dataset_1.drop(columns=["userID"])

video_filtered = []
for VidID in video_data['VidID'].unique():
    video_rows = video_data[video_data['VidID'] == VidID]

    for feature in behavior_features:
        q75, q25 = np.percentile(video_rows[feature], [75, 25])
        IQR = q75 - q25
        low_outlier = q25 - 1.5 * IQR
        high_outlier = q75 + 1.5 * IQR

        is_outlier = (video_rows[feature] < low_outlier) | (video_rows[feature] > high_outlier)
        video_rows.loc[is_outlier, feature] = np.nan

    video_filtered.append(video_rows)

video_data = pandas.concat(video_filtered, ignore_index=True)

video_aggregate = []

for VidID in video_data['VidID'].unique():
    video_rows = video_data[video_data['VidID'] == VidID]
    row = {'VidID': VidID}
    for feature in everything_features:
        if feature in behavior_features:
            row[feature] = video_rows[feature].median()
        else:
            row[feature] = video_rows[feature].mean()
    video_aggregate.append(row)
video_aggregate = pandas.DataFrame(video_aggregate)

# Non-clustering prediction model

# use correlation coefficient to determine correlation of feature with s
r = video_aggregate[behavior_features].corrwith(video_aggregate['s'])

# find weight based on r value
weights = r/r.abs().sum()

# find percentile of each feature per student, then combine percentiles together
percentiles = video_aggregate[behavior_features].rank(pct=True)
combined_score = (percentiles*weights).sum(axis=1)

# use a linear line to determine the estimated s based on combined percentiles
m, y = np.polyfit(combined_score, video_aggregate['s'], 1)
percentile_data = video_aggregate
percentile_data['estimated_s'] = m*combined_score+y




print(video_aggregate[:20])

"""""
def debug_video_stats(data, feature):
    stats = data.groupby('VidID')[feature].agg(
        ['mean', 'std', 'min', 'max', 'median']
    )

    print(f"\nStatistics for feature: {feature}")
    print(stats.to_string())

    return stats

#debug_video_stats(video_data, 'numRWs')
"""""


def calculate_errors(data):
    # Actual and predicted values
    actual = data['s']
    predicted = data['estimated_s']

    # Individual errors
    errors = actual - predicted

    # Collective errors
    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    print("\n========== COLLECTIVE ERROR ==========")
    print(f"MAE:  {mae:.4f}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # Error for every video
    print("\n========== ERROR BY VIDEO ==========")

    video_errors = data[['VidID']].copy()
    video_errors['MAE'] = np.abs(errors)
    video_errors['Squared Error'] = errors ** 2

    video_errors = video_errors.groupby('VidID').agg(
        MAE=('MAE', 'mean'),
        MSE=('Squared Error', 'mean')
    )

    video_errors['RMSE'] = np.sqrt(video_errors['MSE'])

    print(video_errors.to_string())

    return video_errors

percentile_data['estimated_s'] = m * combined_score + y

errors = calculate_errors(percentile_data)
