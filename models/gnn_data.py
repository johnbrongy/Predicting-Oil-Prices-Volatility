import os
import numpy as np
import pandas as pd

DATA = "/content/drive/MyDrive/oil-volatility-project/data/processed"
TRAIN_END = "2021-12-31"

FEATURES = [
    "events", "goldstein", "tone",
    "mentions", "conflict", "cooperation"
]

COUNT_FEATURES = ["events", "mentions", "conflict", "cooperation"]

def make_index(values):
    index = {}
    for i, value in enumerate(values):
        index[value] = i

    return index

def make_node_features(nodes, date_index, country_index):
    features = np.zeros((len(date_index), len(country_index), len(FEATURES)))
    values = nodes[FEATURES].values

    for date, country, value in zip(nodes["date"], nodes["country"], values):
        day = date_index[date]
        place = country_index[country]
        features[day, place] = value

    return features

def scale_features(features, dates):
    is_train = (dates <= TRAIN_END).values

    train_features = features[is_train]
    train_features = train_features.reshape(-1, len(FEATURES))

    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)

    scaled = (features - mean) / std

    return scaled

def make_adjacency(edges, date_index, country_index):
    size = len(country_index)
    adjacency = np.zeros((len(date_index), size, size))

    for date, actor1, actor2, events in zip(edges["date"], edges["actor1"], edges["actor2"], edges["events"]):
        day = date_index[date]
        first = country_index[actor1]
        second = country_index[actor2]
        adjacency[day, first, second] = events

    return adjacency

def normalize_adjacency(adjacency):
    size = adjacency.shape[1]
    identity = np.eye(size)

    for day in range(len(adjacency)):
        matrix = adjacency[day]
        matrix = matrix + matrix.T
        matrix = np.log1p(matrix)
        matrix = matrix + identity

        degree = matrix.sum(axis=1)
        scale = np.diag(1 / np.sqrt(degree))

        adjacency[day] = scale @ matrix @ scale

    return adjacency

def main():
    market = pd.read_csv(os.path.join(DATA, "market.csv"))
    nodes = pd.read_csv(os.path.join(DATA, "nodes.csv"))
    edges = pd.read_csv(os.path.join(DATA, "edges.csv"))

    dates = market["date"]
    countries = sorted(nodes["country"].unique())

    nodes = nodes[nodes["date"].isin(dates)].copy()
    edges = edges[edges["date"].isin(dates)]

    for column in COUNT_FEATURES:
        nodes[column] = np.log1p(nodes[column])

    date_index = make_index(dates)
    country_index = make_index(countries)

    features = make_node_features(nodes, date_index, country_index)
    features = scale_features(features, dates)

    adjacency = make_adjacency(edges, date_index, country_index)
    adjacency = normalize_adjacency(adjacency)

    path = os.path.join(DATA, "graphs.npz")
    np.savez(path, dates=list(dates), countries=countries, features=features, adjacency=adjacency)

    print("Days:", len(dates))
    print("Countries:", len(countries))
    print("Node features:", features.shape)
    print("Adjacency:", adjacency.shape)
    print("Saved to", path)

if __name__ == "__main__":
    main()
