import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from src.preprocess import fetch_data, load_data
from src.split import split_data
from src.train import Bank_Marketing, evaluate, get_metrics, get_prediction, select_best_threshold

def WRS(dataset, y_array, batch_size):
    y_int = torch.tensor(y_array, dtype=torch.long)
    class_counts = torch.bincount(y_int, minlength=2).float()
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y_int]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)

if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_data(fetch_data())
    train_loader, val_loader, test_loader, num_features, _, _ = split_data(df)

    y_train = train_loader.dataset.y.numpy().ravel()
    train_loader = WRS(
        train_loader.dataset, y_train, batch_size=train_loader.batch_size
    )

    model = Bank_Marketing(num_feature=num_features, hidden_size=41, dropout_rate=0.3).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 100
    best_val_loss = float("inf")
    best_state = None
    val_losses = []
    train_losses = []
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_X), batch_y.float())
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, loss_fn, device=device)
        train_losses.append(avg_loss)
        val_losses.append(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch + 1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f}")

    model.load_state_dict(best_state)
    print(f"Best model loaded from epoch {best_epoch} with validation loss {best_val_loss:.4f}")

    best_threshold, val_metrics = select_best_threshold(model, val_loader, device=device)
    test_preds, _, y_test = get_prediction(model, test_loader, threshold=best_threshold, device=device)
    test_metrics = get_metrics(y_test.numpy(), test_preds.numpy())

    print(f"\nChosen threshold (validation): {best_threshold:.2f}")
    print("Validation Metrics:", val_metrics)
    print("Test Metrics:", test_metrics)