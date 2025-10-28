import pandas as pd
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor

def student_details():
    studentName = "Chong Jun Wei"
    studentId = "22025530"
    return studentName, studentId

def load_file():
    df = pd.read_csv("dataset.csv")
    df.columns = ["cache", "channelmin", "channelmax", "publishedperformance", "estimatedperformance"]
    return df

def train_clustering_model(df):
    kmModel = KMeans(n_clusters=5)
    kmModel.fit(df[["publishedperformance", "estimatedperformance"]])
    return kmModel

def test_clustering_model(df, kmModel):
    outcome = kmModel.predict(df[["publishedperformance", "estimatedperformance"]][:10])
    return outcome

def add_clustering_result_to_data(df, kmModel):
    cluster_prediction = kmModel.predict(df[["publishedperformance", "estimatedperformance"]])
    cluster_labels = ['a', 'b', 'c', 'd', 'e']
    df['cresult'] = [cluster_labels[i] for i in cluster_prediction]
    return df

def train_decision_tree(df):
    dtModel = DecisionTreeRegressor(max_depth=5)
    dtModel.fit(df[["channelmin","channelmax"]], df["estimatedperformance"])
    return dtModel

def test_decision_tree(df, dtModel):
    df["dresult"] = dtModel.predict(df[["channelmin","channelmax"]])
    return df

def save_to_file(df):
    df.to_csv('result.csv', header=True, index=False)

if __name__ == "__main__":
    sname, sid = student_details()
    print(f"You are {sname} with student ID {sid}")

    df = load_file()
    kmModel = train_clustering_model(df)
    results = test_clustering_model(df, kmModel)
    df = add_clustering_result_to_data(df, kmModel)

    dtModel = train_decision_tree(df)
    df = test_decision_tree(df, dtModel)
    save_to_file(df)
