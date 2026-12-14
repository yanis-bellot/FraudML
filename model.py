import keras


def MLP(data, hidden=(64, 32), dropout=0.0):
    model = keras.Sequential([keras.layers.Input(shape=(data.X_train.shape[1],)),])
    for units in hidden:
        model.add(keras.layers.Dense(units, activation="relu"))
        if dropout:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy", keras.metrics.AUC(curve="PR", name="pr_auc"), keras.metrics.Precision(name="precision")])
    return model


