import os
import csv
import math
import numpy as np
import torch
import torch.nn as nn

DATA = "/content/drive/MyDrive/oil-volatility-project/data/processed"
MODEL_PATH = "best_gnn.pt"
MARKET_FEATURES = ["rv_d", "rv_w", "rv_m"]
TARGET = "rv_next5"
HIDDEN_SIZE = 32
EMBEDDING_SIZE = 16
LEARNING_RATE = 0.005
EPOCHS = 2000
PATIENCE = 100

class GNN(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.layer1 = nn.Linear(feature_count, HIDDEN_SIZE)
        self.layer2 = nn.Linear(HIDDEN_SIZE, EMBEDDING_SIZE)
        self.output = nn.Linear(EMBEDDING_SIZE + len(MARKET_FEATURES), 1)

    def embed(self, features, adjacency):
        x = self.layer1(features)
        x = torch.matmul(adjacency, x)
        x = torch.relu(x)
        x = self.layer2(x)
        x = torch.matmul(adjacency, x)
        return torch.mean(x, dim=1)

    def forward(self, features, adjacency, market):
        embedding = self.embed(features, adjacency)
        combined = torch.cat([embedding, market], dim=1)
        prediction = self.output(combined)
        return prediction[:, 0]

def read_data(filename):
    path = os.path.join(DATA, filename)
    data = []
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            data.append(row)
    return data

def get_stats(train):
    mean = {}
    std = {}
    for column in MARKET_FEATURES:
        values = []
        for row in train:
            values.append(float(row[column]))

        mean[column] = sum(values) / len(values)
        total = 0
        for value in values:
            total += (value - mean[column]) ** 2
        std[column] = math.sqrt(total / (len(values) - 1))

    return mean, std

def prepare_data(data, date_index, features, adjacency, mean, std):
    days = []
    market = []
    target = []

    for row in data:
        date = row["date"]
        days.append(date_index[date])
        values = []

        for column in MARKET_FEATURES:
            value = float(row[column])
            value = (value - mean[column]) / std[column]
            values.append(value)

        market.append(values)
        volatility = float(row[TARGET])
        target.append(math.log(volatility))

    result = {}
    result["features"] = features[days]
    result["adjacency"] = adjacency[days]
    result["market"] = torch.tensor(market, dtype=torch.float32)
    result["target"] = torch.tensor(target, dtype=torch.float32)
    return result

def predict(model, data):
    return model(data["features"], data["adjacency"], data["market"])

def train_model(model, train, val):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    mse = nn.MSELoss()
    best_loss = float("inf")
    count = 0

    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        predicted = predict(model, train)
        loss = mse(predicted, train["target"])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            predicted = predict(model, val)
            val_loss = mse(predicted, val["target"]).item()

        if val_loss < best_loss:
            best_loss = val_loss
            count = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            count += 1

        if epoch % 100 == 0:
            print("Epoch", epoch, "validation loss:", round(val_loss, 4))
        if count >= PATIENCE:
            print("Stopped at epoch", epoch)
            break

    print("Best validation loss:", round(best_loss, 4))
    model.load_state_dict(torch.load(MODEL_PATH))

def save_embeddings(dates, embeddings):
    path = os.path.join(DATA, "embeddings.csv")
    header = ["date"]
    for i in range(EMBEDDING_SIZE):
        header.append("gnn_" + str(i))

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for i in range(len(dates)):
            row = [dates[i]]
            for value in embeddings[i]:
                row.append(float(value))
            writer.writerow(row)

    print("Saved embeddings to", path)

def main():
    torch.manual_seed(42)
    graphs = np.load(os.path.join(DATA, "graphs.npz"))
    dates = graphs["dates"]
    features = torch.tensor(graphs["features"], dtype=torch.float32)
    adjacency = torch.tensor(graphs["adjacency"], dtype=torch.float32)

    date_index = {}
    for i in range(len(dates)):
        date_index[dates[i]] = i

    train = read_data("train.csv")
    val = read_data("val.csv")
    mean, std = get_stats(train)

    train_data = prepare_data(train, date_index, features, adjacency, mean, std)
    val_data = prepare_data(val, date_index, features, adjacency, mean, std)

    model = GNN(features.shape[2])
    train_model(model, train_data, val_data)

    model.eval()
    with torch.no_grad():
        embeddings = model.embed(features, adjacency)
    save_embeddings(dates, embeddings)

if __name__ == "__main__":
    main()