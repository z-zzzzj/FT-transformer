import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    total = len(dataloader)
    log_every = max(1, total // 10)
    for i, (x_cat, x_num, y) in enumerate(dataloader, 1):
        x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)

        optimizer.zero_grad()
        outputs = model(x_cat, x_num)
        loss = loss_fn(outputs.squeeze(), y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if i % log_every == 0:
            current = total_loss / i
            print(f"Train progress: {i}/{total}, avg_loss={current:.4f}")
    return total_loss / len(dataloader)

def evaluate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0
    all_probs = []
    all_labels = []
    with torch.no_grad():
        total = len(dataloader)
        log_every = max(1, total // 10)
        for i, (x_cat, x_num, y) in enumerate(dataloader, 1):
            x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)

            outputs = model(x_cat, x_num)
            logits = outputs.squeeze()
            loss = loss_fn(logits, y)
            total_loss += loss.item()
            probs = torch.sigmoid(logits)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            if i % log_every == 0:
                current = total_loss / i
                print(f"Eval progress: {i}/{total}, avg_loss={current:.4f}")

    best_f1 = -1
    best_thr = 0.5
    for t in [i/100 for i in range(10, 91, 5)]:
        preds = (torch.tensor(all_probs) > t).int().numpy()
        f = f1_score(all_labels, preds, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_thr = t
    final_preds = (torch.tensor(all_probs) > best_thr).int().numpy()
    accuracy = accuracy_score(all_labels, final_preds)
    precision = precision_score(all_labels, final_preds, zero_division=0)
    recall = recall_score(all_labels, final_preds, zero_division=0)
    f1 = f1_score(all_labels, final_preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(all_labels, final_preds).ravel()
    return total_loss / len(dataloader), {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 'threshold': best_thr, 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
