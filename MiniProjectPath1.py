import pandas
import numpy as np

'''
The following is the starting code for path1 for data reading to make your first step easier.
'dataset_1' is the clean data for path1.
'''
dataset_1 = pandas.read_csv('behavior-performance.tsv', sep='\t')
clean_data = []

for userID in dataset_1['userID'].unique():
    user_rows = dataset_1[dataset_1['userID'] == userID]
    count = len(user_rows)

    if count >= 5:
        clean_data.append(user_rows)

clean_data = pandas.concat(clean_data, ignore_index=True)
clean_data = clean_data.drop(columns=["VidID"])

behavior_features = ['fracSpent', 'fracComp', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs']
filtered_data = []

for userID in clean_data['userID'].unique():
    user_rows = clean_data[clean_data['userID'] == userID]

    for feature in behavior_features:
        q75, q25 = np.percentile(user_rows[feature], [75, 25])
        IQR = q75 - q25
        low_outlier = q25 - 1.5 * IQR
        high_outlier = q75 + 1.5 * IQR

        user_rows = user_rows[(user_rows[feature] >= low_outlier) & (user_rows[feature] <= high_outlier)]

    filtered_data.append(user_rows)

clean_data = pandas.concat(filtered_data, ignore_index=True)

print(clean_data[:15].to_string())
# print(dataset_1[:35].to_string())  # This line will print out the first 35 rows of your data



#Part 1
#Cluster students by video-watching behavior


#Part 2
#Predict average quiz performance with and without cluster information
# average_scores = dataset_1.groupby('userID')['s'].mean()


#Part 3
#Predict individual quiz outcomes for each video


#Part 4
#AI-assisted investigation
