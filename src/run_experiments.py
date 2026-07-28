from train import train_model

results = []

# Baseline
train_loss, val_loss = train_model(lr=0.001, epochs=100, run_name="baseline")
results.append({"experiment": "baseline (lr=0.001)", "train_loss": train_loss, "val_loss": val_loss})

# Experiment 1: Higher learning rate
train_loss, val_loss = train_model(lr=0.01, epochs=100, run_name="lr_high")
results.append({"experiment": "lr=0.01", "train_loss": train_loss, "val_loss": val_loss})

# Experiment 2: Lower learning rate
train_loss, val_loss = train_model(lr=0.0001, epochs=100, run_name="lr_low")
results.append({"experiment": "lr=0.0001", "train_loss": train_loss, "val_loss": val_loss})

train_loss, val_loss = train_model(lr=0.001, epochs=300, run_name="more_epochs")
results.append({"experiment": "epochs=300", "train_loss": train_loss, "val_loss": val_loss})

print("\n--- Experiment Results ---")

train_loss, val_loss = train_model(lr=0.01, epochs=100, dropout=0.3, run_name="dropout_highlr")
results.append({"experiment": "lr=0.01 + dropout=0.3", "train_loss": train_loss, "val_loss": val_loss})

train_loss, val_loss = train_model(lr=0.001, epochs=300, dropout=0.2, run_name="epochs300_dropout")
results.append({"experiment": "epochs=300 + dropout=0.2", "train_loss": train_loss, "val_loss": val_loss})

# Experiment 6: Batch size test (best config so far + batch_size=32)
train_loss, val_loss = train_model(lr=0.001, epochs=300, dropout=0.2, batch_size=32, run_name="batch32")
results.append({"experiment": "epochs=300 + dropout=0.2 + batch=32", "train_loss": train_loss, "val_loss": val_loss})

# Experiment 7: Smaller architecture (best config so far + smaller net)
train_loss, val_loss = train_model(lr=0.001, epochs=300, dropout=0.2, hidden1=8, hidden2=4, run_name="smaller_net")
results.append({"experiment": "epochs=300 + dropout=0.2 + smaller net (8,4)", "train_loss": train_loss, "val_loss": val_loss})

# Experiment 8: Larger architecture (best config so far + bigger net)
train_loss, val_loss = train_model(lr=0.001, epochs=300, dropout=0.2, hidden1=32, hidden2=16, run_name="larger_net")
results.append({"experiment": "epochs=300 + dropout=0.2 + larger net (32,16)", "train_loss": train_loss, "val_loss": val_loss})

for r in results:
    print(r)