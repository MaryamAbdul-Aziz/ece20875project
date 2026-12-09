import pandas
import numpy as np
from sklearn.mixture import GaussianMixture 
from sklearn.preprocessing import StandardScaler

'''
The following is the starting code for path1 for data reading to make your first step easier.
'dataset_1' is the clean data for path1.
'''

#Part 1
#Cluster students by video-watching behavior

dataset_1 = pandas.read_csv('behavior-performance.tsv', sep='\t')
clean_data = []

for userID in dataset_1['userID'].unique(): #picks users that appear at least 5 times in the data set 
    user_rows = dataset_1[dataset_1['userID'] == userID]
    count = len(user_rows)

    if count >= 5:
        clean_data.append(user_rows)

clean_data = pandas.concat(clean_data, ignore_index=True)
clean_data = clean_data.drop(columns=["VidID"]) #drop VidID 

#cleans out global outliers 
cap_frac_Spent = clean_data['fracSpent'].quantile(0.93)
clean_data.loc[clean_data['fracSpent'] > cap_frac_Spent, 'fracSpent'] = np.nan
cap_frac_Comp = clean_data['fracComp'].quantile(0.99)
clean_data.loc[clean_data['fracComp'] > cap_frac_Comp, 'fracComp'] = np.nan
cap_frac_Played = clean_data['fracPlayed'].quantile(0.93)
clean_data.loc[clean_data['fracPlayed'] > cap_frac_Played, 'fracPlayed'] = np.nan
cap_frac_Paused = clean_data['fracPaused'].quantile(0.93)
clean_data.loc[clean_data['fracPaused'] > cap_frac_Paused, 'fracPaused'] = np.nan

#cap_num_Pauses = clean_data['numPauses'].quantile(0.99)
#clean_data.loc[clean_data['numPauses'] > cap_num_Pauses, 'numPauses'] = np.nan
#cap_numRWs = clean_data['numRWs'].quantile(0.99)
#clean_data.loc[clean_data['numRWs'] > cap_numRWs, 'numRWs'] = np.nan
#cap_numFFs = clean_data['numFFs'].quantile(0.99)
#clean_data.loc[clean_data['numFFs'] > cap_numFFs, 'numFFs'] = np.nan

everything_features = ['fracSpent', 'fracComp', 'fracPlayed', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs', 's']
behavior_features = ['fracSpent', 'fracComp', 'fracPlayed', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs']
filtered_data = []

#cleans outliers for each user using IQR 
for userID in clean_data['userID'].unique():
    user_rows = clean_data[clean_data['userID'] == userID]

    for feature in behavior_features:
        q75, q25 = np.percentile(user_rows[feature], [75, 25])
        IQR = q75 - q25
        low_outlier = q25 - 1.5 * IQR
        high_outlier = q75 + 1.5 * IQR

        is_outlier = (user_rows[feature] < low_outlier) | (user_rows[feature] > high_outlier)
        user_rows.loc[is_outlier, feature] = np.nan

    filtered_data.append(user_rows)
    #filtered_data['s'] = user_rows['s']

clean_data = pandas.concat(filtered_data, ignore_index=True)

aggregate_data = []
s_data = []

#aggregates user data using median
for userID in clean_data['userID'].unique():
    user_rows = clean_data[clean_data['userID'] == userID]
    row = {'userID': userID}
    for feature in everything_features:
        if feature in behavior_features:
            row[feature] = user_rows[feature].median()
        else:
            row[feature] = user_rows[feature].mean()
    aggregate_data.append(row)
aggregate_data = pandas.DataFrame(aggregate_data)

#drops users with NaN values in any of the behavior features and creates new table for GMM evaluation without userID
aggregate_data = aggregate_data.dropna().reset_index(drop=True)
gmm_data = aggregate_data.drop(columns=["userID"])
gmm_data = gmm_data.drop(columns=["s"]) 
gmm_data[['numPauses', 'numRWs', 'numFFs']] = np.log1p(gmm_data[['numPauses', 'numRWs', 'numFFs']])

#normalizes the data using StandardScaler for gmm evaluation
scaler = StandardScaler()
scaled_values = scaler.fit_transform(gmm_data)
gmm_data = pandas.DataFrame(scaled_values, columns=gmm_data.columns, index=gmm_data.index)
gmm_data.insert(0, "userID", aggregate_data["userID"])

#finds best number of clusters
n_components = range(2, 30)
gm = GaussianMixture(n_components = n_components[0], random_state = 0).fit(gmm_data[behavior_features])
best_bic = gm.bic(gmm_data[behavior_features])
best_no_clusters = n_components[0]

bic_values = []
for k in n_components:
    gm = GaussianMixture(n_components = k, random_state = 0).fit(gmm_data[behavior_features])
    bic = gm.bic(gmm_data[behavior_features])
    bic_values.append(bic)
    if bic < best_bic:
        best_bic = bic
        best_no_clusters = k

#assigns users to clusters 
gm = GaussianMixture(n_components = 12, random_state = 0).fit(gmm_data[behavior_features])
gmm_data['cluster'] = gm.predict(gmm_data[behavior_features])

#print([(k, round(b)) for k, b in zip(n_components, bic_values)])
#print(gmm_data['cluster'].value_counts().sort_index())
#print(best_no_clusters)
#print(len(aggregate_data))
#print(aggregate_data[aggregate_data['fracSpent'].isna()])
#print(gmm_data[:20].to_string())
#print(mean)
#print(dataset_1['numFFs'].describe(percentiles=[0.5, 0.9, 0.93, 0.95, 0.99, 0.999]))
# print(dataset_1[:35].to_string())  # This line will print out the first 35 rows of your data

#Part 2
#Predict average quiz performance with and without cluster information
# average_scores = dataset_1.groupby('userID')['s'].mean()

# Non-clustering prediction model

# use correlation coefficient to determine correlation of feature with s
r = aggregate_data[behavior_features].corrwith(aggregate_data['s'])

# find weight based on r value
weights = r/r.abs().sum()

# find percentile of each feature per student, then combine percentiles together
percentiles = aggregate_data[behavior_features].rank(pct=True)
combined_score = (percentiles*weights).sum(axis=1)

# use a linear line to determine the estimated s based on combined percentiles
m, y = np.polyfit(combined_score, aggregate_data['s'], 1)
percentile_data = aggregate_data
percentile_data['estimated_s'] = m*combined_score+y


# Clustering prediction model

cluster_predict = aggregate_data
cluster_predict['cluster'] = gmm_data['cluster']
train = cluster_predict.sample(frac=0.8, random_state=0)
test = cluster_predict.drop(train.index)

cluster_medians = train.groupby('cluster')['s'].median()
overall_median= train['s'].median()
test_pred = test['cluster'].map(cluster_medians)
test_pred = test_pred.fillna(overall_median)

error_clusters = (test['s'] - test_pred).abs().mean()
error_baseline = (test['s'] - overall_median).abs().mean()



percentiles = aggregate_data[behavior_features].rank(pct=True)

errors = []
for seed in range(20):
    train = aggregate_data.sample(frac=0.8, random_state=seed)
    test = aggregate_data.drop(train.index)
    overall_mean = train['s'].mean()

    # baseline
    error_baseline = (test['s'] - overall_mean).abs().mean()

    # clusters
    cluster_means = train.groupby('cluster')['s'].mean()
    cluster_pred = test['cluster'].map(cluster_means).fillna(overall_mean)
    error_clusters = (test['s'] - cluster_pred).abs().mean()

    # weighted-percentile line
    r = train[behavior_features].corrwith(train['s'])
    weights = r / r.abs().sum()
    combined_score = (percentiles * weights).sum(axis=1)
    slope, intercept = np.polyfit(combined_score[train.index], train['s'], 1)
    line_pred = slope * combined_score[test.index] + intercept
    error_line = (test['s'] - line_pred).abs().mean()

    errors.append([error_baseline, error_clusters, error_line])

results = pandas.DataFrame(errors, columns=['baseline', 'clusters', 'line'])
print(results.mean())
print((results['clusters'] < results['baseline']).sum(), (results['line'] < results['baseline']).sum())

#print(weights)
#print(percentile_data[:20])
#print(error_clusters, error_baseline)


#Part 3
#Predict individual quiz outcomes for each video


#Part 4
#AI-assisted investigation