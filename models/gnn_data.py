import os
import csv
import math
import statistics
import numpy as np

DATA = "/content/drive/MyDrive/oil-volatility-project/data/processed"
TRAIN_END = "2021-12-31"

FEATURES = [
    "events", "goldstein", "tone",
    "mentions", "conflict", "cooperation"
]

COUNT_FEATURES = ["events", "mentions", "conflict", "cooperation"]

def make_index(values):
    index = {}

    for i in range(len(values)):
        index[values[i]] = i

    return index


def get_features(nodes, date_index, country_index):
    days = len(date_index)
    countries = len(country_index)

    features = np.zeros((days, countries, len(FEATURES)))

    for row in nodes:
        date = row["date"]
        country = row["country"]

        if date not in date_index:
            continue

        day = date_index[date]
        i = country_index[country]

        for j in range(len(FEATURES)):
            column = FEATURES[j]
            value = float(row[column])

            if column in COUNT_FEATURES:
                value = math.log(1 + value)

            features[day, i, j] = value

    return features

def standardize(features, dates):
    days = len(dates)
    countries = len(features[0])

    for k in range(len(FEATURES)):
        train = []

        for day in range(days):
            if dates[day] <= TRAIN_END:
                for i in range(countries):
                    train.append(float(features[day, i, k]))

        mean = statistics.mean(train)
        std = statistics.pstdev(train)

        if std == 0:
            std = 1

        for day in range(days):
            for i in range(countries):
                value = features[day, i, k]
                features[day, i, k] = (value - mean) / std

    return features

def normalize(matrix):
    size = len(matrix)

    for i in range(size):
        for j in range(i, size):
            total = matrix[i, j] + matrix[j, i]
            value = math.log(1 + total)

            matrix[i, j] = value
            matrix[j, i] = value

    for i in range(size):
        matrix[i, i] += 1

    degree = []

    for row in matrix:
        degree.append(sum(row))

    for i in range(size):
        for j in range(size):
            matrix[i, j] /= math.sqrt(degree[i] * degree[j])

    return matrix

def get_adjacency(date_index, country_index):
    days = len(date_index)
    countries = len(country_index)

    adjacency = np.zeros((days, countries, countries))
    path = os.path.join(DATA, "edges.csv")

    with open(path, newline="") as file:
        edges = csv.DictReader(file)

        for row in edges:
            date = row["date"]

            if date not in date_index:
                continue

            day = date_index[date]
            i = country_index[row["actor1"]]
            j = country_index[row["actor2"]]
            adjacency[day, i, j] = float(row["events"])

    for day in range(days):
        adjacency[day] = normalize(adjacency[day])

    return adjacency

def main():
    dates = []

    with open(os.path.join(DATA, "market.csv"), newline="") as file:
        market = csv.DictReader(file)

        for row in market:
            dates.append(row["date"])

    with open(os.path.join(DATA, "nodes.csv"), newline="") as file:
        nodes = list(csv.DictReader(file))

    countries = set()

    for row in nodes:
        countries.add(row["country"])

    countries = sorted(countries)
    date_index = make_index(dates)
    country_index = make_index(countries)
    features = get_features(nodes, date_index, country_index)
    features = standardize(features, dates)
    adjacency = get_adjacency(date_index, country_index)

    path = os.path.join(DATA, "graphs.npz")

    np.savez(path, dates=dates, countries=countries, features=features, adjacency=adjacency)

    print("Days:", len(dates))
    print("Countries:", len(countries))
    print("Node features:", features.shape)
    print("Adjacency:", adjacency.shape)
    print("Saved to", path)

if __name__ == "__main__":
    main()