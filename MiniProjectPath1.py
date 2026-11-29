import pandas

'''
The following is the starting code for path1 for data reading to make your first step easier.
'dataset_1' is the clean data for path1.
'''
dataset_1 = pandas.read_csv('behavior-performance.tsv', sep='\t')
# print(dataset_1[:35].to_string())  # This line will print out the first 35 rows of your data


#Part 1
#Cluster students by video-watching behavior
behavior_features = ['fracSpent', 'fracComp', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs']


#Part 2
#Predict average quiz performance with and without cluster information
average_scores = dataset_1.groupby('userID')['s'].mean()


#Part 3
#Predict individual quiz outcomes for each video


#Part 4
#AI-assisted investigation
